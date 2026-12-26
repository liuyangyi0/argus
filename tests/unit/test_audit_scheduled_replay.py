"""Audit scheduled and legacy replays with synthetic traces and no model access."""

import json

import pytest

from scripts.audit_scheduled_replay import _repeat_failures, audit, compare, main
from scripts.perf5_schedule import PtsScheduler


@pytest.fixture
def replay(tmp_path):
    pub = [[i, i / 10, i / 10] for i in range(8)]
    fast = [
        dict(i=i, pts=t, start=t, end=t + 0.01, fast_called=bool(i),
             pass_slow=bool(i), slow_enqueued=i in (1, 2, 4, 6), q=1, alerts=[])
        for i, t, _ in pub
    ]
    slow = [
        dict(i=i, pts=t, start=t + 0.02, end=t + 0.08, views=28,
             calls=[[50, False, 0.4]], alerts=[])
        for i, t, _ in pub if i in (1, 2, 4, 6, 7)
    ]
    for i in (0, 1):
        slow[i]["alerts"].append(dict(
            alert_id=f"alert-{i}", event_group_id="same", frame_number=slow[i]["i"],
            detection_type="persistent_change", detected_objects=[{"bbox": [2, 4, 8, 10]}],
        ))
    fast[3]["alerts"].append(dict(
        alert_id="quick", event_group_id="different", frame_number=3,
        detection_type="projectile", detected_objects=[],
    ))
    stats = dict(period_s=0.2, skip_initial=False, capacity=2, closed=True,
                 offered=7, selected=4, skipped=3, overflow=0, missing_ticks=0,
                 drained_last=1, taken=5, pending=0, peak_pending=1)
    meta = dict(video_sha256="a" * 64, model_sha256="b" * 64, gpu="test",
                complete=True, eof=True, input_frames=8, schedule=stats,
                backend={"expected": "torch-cuda", "actual": "torch-cuda"},
                capacity=2, peak_q=1, fast_frames=8, dropped=[], fast_called=7,
                fast_elapsed=fast[-1]["end"], elapsed=0.8, fast_alerts=1, slow_alerts=2,
                slow_offered=7, slow_frames=5, slow_replaced=0, cuda_views=140)

    def write(name="test"):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        for file, value in (("result", meta), ("published", pub)):
            (folder / f"{file}.json").write_text(json.dumps(value), encoding="utf8")
        for file, rows in (("timings", fast), ("slow", slow)):
            (folder / f"{file}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf8",
            )
        return folder

    return write, meta, fast, slow, pub


def test_repeat_gate_preserves_report_and_requires_each_source(replay, capsys):
    write, meta, fast, slow, _ = replay
    a = str(write("a"))
    fast[0]["end"] += 0.001
    slow[0]["end"] += 0.001
    b = str(write("b"))
    assert main([a, b, "--require-stable"]) == 0
    assert json.loads(capsys.readouterr().out)["failures"] == []
    assert main([a, b, "--normal-regression"]) == 1
    assert "missing normal" in json.loads(capsys.readouterr().out)["failures"][0]
    meta["video_sha256"] = "c" * 64
    assert main([a, b, str(write("c")), "--require-stable"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert len(result["runs"]) == 3 and len(result["failures"]) == 1
    with pytest.raises(SystemExit) as err:
        main([a, a, "--require-stable"])
    assert err.value.code == 2


@pytest.mark.parametrize("flag", ["--require-stable", "--normal-regression"])
@pytest.mark.parametrize("copied", ["fast", "slow", "both", "tag", "legacy"])
def test_strict_gate_rejects_copied_evidence(replay, capsys, flag, copied):
    write, meta, fast, slow, _ = replay
    if copied != "legacy":
        meta["args"] = {"tag": "trial-1"}
    first = str(write("first"))
    if copied not in ("legacy", "tag"):
        meta["args"]["tag"] = "trial-2"
    if copied in ("slow", "tag"):
        fast[0]["end"] += 0.001
    if copied in ("fast", "tag"):
        slow[0]["end"] += 0.001
    # Copying clocks with regenerated notification IDs still counts as a
    # duplicate. A non-strict comparison remains available for inspection.
    fast[3]["alerts"][0]["alert_id"] = "renamed"
    slow[0]["alerts"][0]["alert_id"] = "also-renamed"
    second = str(write("other"))
    assert main([first, second]) == 0
    capsys.readouterr()
    assert main([first, second, flag]) == 1
    failures = json.loads(capsys.readouterr().out)["failures"]
    assert any("duplicate fast timings" in f for f in failures) == (copied in ("fast", "both", "legacy"))
    assert any("duplicate slow timings" in f for f in failures) == (copied in ("slow", "both", "legacy"))
    assert any("duplicate replay tag" in f for f in failures) == (copied == "tag")


@pytest.mark.parametrize("key", ["slow_indices", "cuda_indices", "dropped", "period_s",
                                 "missing_ticks", "overflow", "groups", "notifications",
                                 "fast_notifications", "slow_notifications"])
def test_regression_must_not_be_offset_by_other_runs(replay, key):
    write, _, fast, slow, _ = replay
    base = dict(audit(write("control")), schedule=None)
    fast[0]["end"] += 0.001
    slow[0]["end"] += 0.001
    a = audit(write("a"))
    fast[0]["end"] += 0.001
    slow[0]["end"] += 0.001
    b = audit(write("b"))
    assert not _repeat_failures([base, a, b], require_baseline=True)
    if key.endswith("_indices"):
        b[key] = b[key][1:]
    elif key in ("period_s", "missing_ticks", "overflow"):
        b["schedule"][key] += 1
    else:
        b[key] += 1
    assert _repeat_failures([base, a, b], require_baseline=True)


def test_schedule_matches_real_producer_and_separates_groups(replay, capsys):
    write, meta, fast, slow, _ = replay
    scheduler = PtsScheduler(period_s=0.2)
    for row in fast:
        if row["pass_slow"]:
            selected = scheduler.offer(row["i"], row["pts"], None)
            assert selected == row["slow_enqueued"]
            if selected:
                assert scheduler.take()[0] == row["i"]
    scheduler.close(drain_last=True)
    assert scheduler.take()[0] == 7
    assert scheduler.stats() == meta["schedule"]
    assert main([str(write()), "--fail-on-drop"]) == 0
    r = json.loads(capsys.readouterr().out)["runs"][0]
    assert r["slow_indices"] == r["cuda_indices"] == [1, 2, 4, 6, 7]
    assert r["notifications"] == 3 and r["groups"] == 2
    assert r["events"][1]["group"] == r["events"][2]["group"]
    assert r["slow_wait_p95_ms"] == 20
    assert r["cuda_calls_per_s"] == 6.25
    assert r["cuda_views_per_s"] == 175
    assert r["cuda_p95_ms"] == 50
    assert r["slow_p95_ms"] == 80
    assert r["guard_skipped"] == 1


@pytest.mark.parametrize("key,value", [
    ("period_s", 0), ("period_s", float("nan")), ("period_s", 0.1), ("capacity", 0),
    ("closed", False), ("taken", 4), ("pending", 1), ("missing_ticks", 1),
    ("overflow", 1), ("skipped", False), ("offered", 9), ("drained_last", 0),
    ("selected", 5), ("peak_pending", 2), ("skip_initial", 1),
])
def test_rejects_false_scheduler_counts(replay, key, value):
    write, meta, *_ = replay
    meta["schedule"][key] = value
    with pytest.raises(ValueError):
        audit(write())


@pytest.mark.parametrize("fault", [
    "off_tick", "guard", "duplicate_id", "wrong_slow_frame", "too_early", "null_group",
    "sampled", "not_cuda", "failed_call", "replaced", "no_schedule", "bad_clock",
])
def test_rejects_contradictory_evidence(replay, fault):
    write, meta, fast, slow, _ = replay
    if fault == "off_tick":
        fast[2]["slow_enqueued"] = False
        fast[3]["slow_enqueued"] = True
    elif fault == "guard":
        fast[0]["slow_enqueued"] = True
    elif fault == "duplicate_id":
        slow[0]["alerts"][0]["alert_id"] = "quick"
    elif fault == "wrong_slow_frame":
        slow[2].update(i=3, pts=0.3)
    elif fault == "too_early":
        slow[-1]["start"] = slow[-1]["pts"]
    elif fault == "null_group":
        slow[0]["alerts"][0]["event_group_id"] = None
    elif fault == "sampled":
        meta["sampled"] = True
    elif fault == "not_cuda":
        meta["backend"]["actual"] = "openvino"
    elif fault == "failed_call":
        slow[-1]["calls"][0][1] = True
    elif fault == "replaced":
        meta["slow_replaced"] = 2
    elif fault == "no_schedule":
        del meta["schedule"]
    else:
        fast[5]["start"] = 0.2
    with pytest.raises(ValueError):
        audit(write())


def test_legacy_and_scheduled_runs_share_timeline_and_compare_frames(replay):
    write, meta, fast, slow, pub = replay
    scheduled = write("scheduled")
    del meta["schedule"]
    meta["slow_replaced"] = 2
    for row in fast:
        del row["slow_enqueued"]
    slow[2].update(i=3, pts=0.3, views=0, calls=[])
    meta["cuda_views"] -= 28
    legacy = write("legacy")
    comparison = compare([legacy, scheduled])["comparisons"][0]
    assert comparison["slow"] == dict(common=4, identical=False, only_before=[3], only_after=[4])
    assert comparison["cuda"]["only_before"] == []
    pub[5][1] = fast[5]["pts"] = 0.49
    with pytest.raises(ValueError, match="source PTS"):
        compare([scheduled, write("corrupted")])
    meta["video_sha256"] = "d" * 64
    assert not compare([scheduled, write("other")])["comparisons"]


def test_skip_initial_optional_drain_and_empty_ticks(replay):
    write, meta, fast, slow, _ = replay
    fast[1]["slow_enqueued"] = False
    fast[4].update(pass_slow=False, slow_enqueued=False)
    fast[5]["pass_slow"] = False
    slow[:] = [slow[1], slow[3]]
    meta.update(slow_alerts=1, slow_offered=5, slow_frames=2, cuda_views=56)
    meta["schedule"].update(skip_initial=True, drained_last=0, offered=5,
                            selected=2, missing_ticks=1, taken=2)
    assert audit(write())["slow_indices"] == [2, 6]


def test_unreported_overflow_and_impossible_watermarks(replay, capsys):
    write, meta, fast, slow, _ = replay
    # Frame 1 is in service, frame 2 waits. The new tick at 4 cannot enter.
    slow.pop(2)
    slow[0]["end"] = 0.45
    slow[1].update(start=0.45, end=0.58)
    fast[4]["slow_enqueued"] = False
    meta.update(slow_frames=4, cuda_views=112)
    meta["schedule"].update(capacity=1, selected=3, overflow=1, taken=4)
    assert main([str(write()), "--fail-on-drop"]) == 1
    assert json.loads(capsys.readouterr().out)["runs"][0]["schedule"]["overflow"] == 1
    meta["schedule"]["capacity"] = 2
    with pytest.raises(ValueError, match="impossible FIFO overflow"):
        audit(write())


def test_fifo_never_exceeds_capacity_even_when_counts_match(replay):
    write, meta, _, slow, _ = replay
    # Offer 4 must precede frame 5's fast start. Worker is still on frame 1,
    # so frame 2 cannot have left the only waiting slot by the time 4 enters.
    slow[0]["end"] = 0.51
    slow[1].update(start=0.51, end=0.56)
    slow[2].update(start=0.56, end=0.62)
    meta["schedule"]["capacity"] = 1
    with pytest.raises(ValueError, match="capacity exceeded"):
        audit(write())
