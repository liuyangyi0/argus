"""The audit must not label an incomplete run as zero-loss."""

import json
import sys

import pytest

from scripts.audit_split_replay import audit, main


@pytest.fixture
def logs(tmp_path):
    pub = [[i, i / 10, i / 10] for i in range(5)]
    meta = {
        "video_sha256": "a" * 64, "model_sha256": "b" * 64, "gpu": "test",
        "complete": True, "eof": True, "input_frames": 5,
        "backend": {"expected": "torch-cuda", "actual": "torch-cuda"},
        "capacity": 2, "peak_q": 1, "fast_frames": 4, "dropped": [1],
        "fast_called": 3, "fast_elapsed": 0.5, "elapsed": 0.8, "fast_alerts": 1, "slow_alerts": 0,
        "slow_offered": 3, "slow_frames": 1, "slow_replaced": 2, "cuda_views": 28,
    }
    fast = [
        dict(i=i, pts=pts, start=pts, end=(i + 1) / 10, q=1,
             fast_called=i != 0, pass_slow=i != 0, alerts=[])
        for i, pts, _ in pub if i != 1
    ]
    fast[-1]["alerts"] = [{"frame_number": 4, "detection_type": "projectile"}]
    slow = [
        dict(i=4, pts=0.4, start=0.5, end=0.8, views=28, calls=[[300, False, 0.3]], alerts=[])
    ]

    def write():
        for name, data in (("published", pub), ("result", meta)):
            (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf8")
        for name, data in (("timings", fast), ("slow", slow)):
            (tmp_path / f"{name}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in data), encoding="utf8"
            )
        return tmp_path

    return write, meta, fast, slow, pub


def test_distinguishes_drop_skip_and_coalescing(logs):
    report = audit(logs[0]())
    assert report["fast_fps"] == 6
    assert report["dropped"] == report["guard_skipped"] == 1
    assert report["slow_replaced"] == 2
    assert report["drop_pct"] == 20
    assert report["cuda_calls"] == 1
    assert report["fast_p95_ms"] == 100
    assert report["slow_p95_ms"] == 400


@pytest.mark.parametrize("field,value", [
    ("eof", False), ("complete", False), ("fast_elapsed", 0.02),
    ("sampled", True), ("args", {"stride": 2}), ("args", {"stride": True}),
    ("backend", {"expected": "torch-cuda", "actual": "openvino"}),
    ("dropped", []), ("dropped", [1, 1]), ("dropped", [7]),
    ("peak_q", 3), ("cuda_views", 0), ("slow_replaced", 0), ("fast_alerts", 0),
    ("elapsed", 0.79), ("elapsed", float("inf")), ("dropped", [True]),
    ("slow_frames", True), ("gpu", "  "), ("video_sha256", "a" * 63), ("model_sha256", "x" * 64),
])
def test_rejects_summary_drift(logs, field, value):
    write, meta, *_ = logs
    meta[field] = value
    with pytest.raises(ValueError):
        audit(write())


@pytest.mark.parametrize("change", [
    "duplicate", "stale_alert", "wrong_lane", "overlap", "time_travel",
    "incomplete_inference", "inference_failed", "not_offered",
])
def test_rejects_corrupt_trace(logs, change):
    write, _, fast, slow, _ = logs
    if change == "duplicate":
        fast[1]["i"] = 0
    elif change == "stale_alert":
        fast[-1]["alerts"][0]["frame_number"] = 3
    elif change == "wrong_lane":
        fast[-1]["alerts"][0]["detection_type"] = "persistent"
    elif change == "overlap":
        fast[1]["end"] = 0.4
    elif change == "time_travel":
        slow[0]["start"] = 0.25
    elif change == "incomplete_inference":
        slow[0]["calls"] = []
    elif change == "inference_failed":
        slow[0]["calls"][0][1] = True
    else:
        slow[0].update(i=0, pts=0)
    with pytest.raises(ValueError):
        audit(write())


@pytest.mark.parametrize("field,value", [
    ("fast_called", 1), ("pass_slow", "false"), ("q", True), ("ms", 1),
    ("stages", {}), ("stages", {"motion": -1}), ("direct", True),
    ("start", float("nan")), ("end", float("inf")),
])
def test_rejects_invalid_fast_fields(logs, field, value):
    write, _, fast, _, _ = logs
    fast[-1][field] = value
    with pytest.raises(ValueError):
        audit(write())


def test_rejects_fast_notification_without_detection(logs):
    write, _, fast, _, _ = logs
    fast[-1]["alerts"].clear()
    fast[0]["alerts"] = [{"frame_number": 0, "detection_type": "projectile"}]
    with pytest.raises(ValueError, match="without fast call"):
        audit(write())


@pytest.mark.parametrize("start,end", [(0.39, 0.4), (0.41, 0.4), (0.4, 0.41)])
def test_decode_must_fit_between_publication_and_fast_start(logs, start, end):
    write, _, fast, _, _ = logs
    fast[-1].update(decode_start=start, decoded=end)
    with pytest.raises(ValueError, match="decode clock"):
        audit(write())


@pytest.mark.parametrize("item", [
    [True, 0.1, 0.1], [1, 0.0, 0.1], [1, 0.1, 0.09], [1, 0.1, 0.25],
    [1, float("nan"), 0.1], [1, 0.1, float("inf")],
])
def test_rejects_invalid_publication_even_for_dropped_frame(logs, item):
    write, _, _, _, pub = logs
    pub[1] = item
    with pytest.raises(ValueError, match="invalid publication"):
        audit(write())


def test_first_pts_must_be_relative_to_replay_start(logs):
    write, _, fast, _, pub = logs
    pub[0] = [0, 0.01, 0.01]
    fast[0].update(pts=0.01, start=0.01)
    with pytest.raises(ValueError, match="invalid publication"):
        audit(write())


def test_slow_cannot_start_between_publication_and_offer(logs):
    write, _, _, slow, _ = logs
    slow[0]["start"] = 0.49
    with pytest.raises(ValueError, match="before fast completion"):
        audit(write())


def test_last_offer_cannot_be_counted_as_replaced(logs):
    write, _, _, slow, _ = logs
    slow[0].update(i=3, pts=0.3)
    with pytest.raises(ValueError, match="slow frame accounting"):
        audit(write())


def test_last_offer_can_precede_last_source_frame(logs):
    write, meta, fast, slow, _ = logs
    fast[-1]["pass_slow"] = False
    meta.update(slow_offered=2, slow_replaced=1)
    slow[0].update(i=3, pts=0.3)
    assert audit(write())["slow_consumed"] == 1


@pytest.mark.parametrize("busy_until", [0.39, 0.42])
def test_replaced_frame_cannot_survive_while_slow_worker_busy(logs, busy_until):
    write, meta, fast, slow, _ = logs
    fast[0].update(fast_called=True, pass_slow=True)
    meta.update(fast_called=4, slow_offered=4, slow_frames=3, slow_replaced=1)
    slow[:0] = [
        dict(i=0, pts=0, start=0.1, end=busy_until, views=0, calls=[], alerts=[]),
        dict(i=2, pts=0.2, start=0.43, end=0.49, views=0, calls=[], alerts=[]),
    ]
    # Frame 3 has entered the slot by the time fast processing of frame 4
    # begins (0.4). A worker free at 0.39 could have taken frame 2 before that.
    if busy_until < 0.4:
        assert audit(write())["slow_consumed"] == 3
    else:
        with pytest.raises(ValueError, match="already replaced"):
            audit(write())


@pytest.mark.parametrize("call", [
    [-1, False, 0.3], [301, False, 0.3], [100, False, float("nan")], [300, False],
])
def test_rejects_invalid_model_call(logs, call):
    write, _, _, slow, _ = logs
    slow[0]["calls"] = [call]
    with pytest.raises(ValueError, match="incomplete CUDA"):
        audit(write())


def test_cli_compares_full_pts_only_for_matching_sources(logs, monkeypatch, capsys):
    write, meta, _, _, pub = logs
    folder = write()
    previous = folder / "previous"
    previous.mkdir()
    for path in folder.glob("*.json*"):
        (previous / path.name).write_bytes(path.read_bytes())
    monkeypatch.setattr(sys, "argv", ["audit", str(previous), str(folder)])
    # The dropped frame is absent from both lane logs, but its source PTS matters.
    pub[1][1] = 0.085
    write()
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "source PTS changed" in capsys.readouterr().err
    meta["video_sha256"] = "c" * 64
    write()
    main()
    assert len(json.loads(capsys.readouterr().out)) == 2
