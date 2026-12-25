"""Replay a few measured detector points, without shipping the source recordings."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from argus.capture.camera import FrameData
from argus.validation.alert_shadow_replay import serialize
from scripts import check_fast_pass_regression as gate
from test_glint_shadow import _pair_with_review, _result


@pytest.fixture
def trace():
    frozen = json.loads(gate.FIXTURE.read_text(encoding="utf-8"))
    meta = {k: frozen[k] for k in ("ranges", "source")}
    meta.update(frames=1241, stats={"captured": 1241}, failures=0)
    diagnostics = {}
    logs = {}
    for name, a, b in frozen["ranges"]:
        for i in range(a, b + 1):
            diagnostics[i] = dict(
                i=i,
                part=name,
                scene="stable",
                outcome="normal",
                shadow="observed",
                reason="",
                alignment=[0, 0],
            )
            if name != "warmup":
                logs[i] = dict(i=i, alerts=[])
    return meta, diagnostics, logs, frozen["passes"]


def _save(folder, trace):
    meta, diagnostics, logs, _ = trace
    (folder / "fast.json").write_text(json.dumps(meta), encoding="utf-8")
    for suffix, records in [("diagnostics", diagnostics), ("new", logs)]:
        (folder / f"fast-{suffix}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in records.values()), encoding="utf-8"
        )


def _alarm(i, b):
    return dict(id=f"test-{i}", type="projectile", boxes=[b])


def _fill(trace):
    _, diag, logs, passes = trace
    for p in passes:
        if (i := p["first_match"]) is not None:
            logs[i]["alerts"] = [_alarm(i, p["trajectory"][-1]["bbox"])]
            diag[i]["shadow"] = "projectile_recovery"


def test_primary_exercises_all_34_deadlines_independently_of_peer(trace, tmp_path):
    _, _, logs, passes = trace
    _save(tmp_path, trace)  # The peer has no alerts at all.
    deadlines = json.loads(gate.FIXTURE.with_name("all_pass_baseline.json").read_bytes())
    for p in passes:
        i = deadlines["first_match"][p["id"]]
        logs[i]["alerts"] = [_alarm(i, p["boxes_by_frame"][str(i)])]

    def check_primary():
        path = tmp_path / "fast-old.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in logs.values()), encoding="utf-8")
        return gate.check_replay(path, primary=True)

    result = check_primary()
    assert result["passed"] and result["matched"] == result["required"] == 34
    assert not gate.check_replay(tmp_path)["passed"]
    added = next(p["id"] for p in passes if p["first_match"] is None)
    logs[deadlines["first_match"][added]]["alerts"] = []
    result = check_primary()
    assert not result["passed"] and result["lost"] == [added]


@pytest.mark.parametrize("control", [False, True], ids=["recorded", "high_confidence_control"])
def test_real_trajectory_and_strong_observations_go_through_shadow_grader(trace, tmp_path, control):
    """Only the three observations are retained per hit. Gaps receive empty input."""
    _, diag, logs, passes = trace
    main, peer, _ = _pair_with_review()
    branch = main.attach_glass_alert_shadow(
        peer,
        recover_fast=True,
        suppress_glints=True,
        suppress_stationary=True,
        multilight=True,
        short_residue=True,
    )
    image = np.full((1080, 1920, 3), 85, np.uint8)
    main._on_alert = MagicMock()
    assert len(passes) == 34 and sum(len(p["boxes_by_frame"]) for p in passes) == 336
    for p in passes:
        if p["first_match"] is None:
            continue
        branch.reset()
        points = {sample["i"]: sample for sample in p["trajectory"]}
        assert len(points) == 3 and max(points) == p["first_match"]
        for i in range(min(points), max(points) + 1):
            data = FrameData(image, "test_cam", i / 30, i, (1920, 1080))
            branch.begin(data)
            branch.observe_fast(i, data.timestamp, [points[i]] if i in points else [], image)
            branch.finish(data, eligible=True)
            assert not branch.failures
            if i != p["first_match"]:
                assert not branch.alerts
        assert len(branch.alerts) == 1, p["id"]
        assert branch.alerts[0].frame_number == i
        logs[i]["alerts"] = [serialize(branch.alerts[0])]
        diag[i]["shadow"] = branch.state
    # The recorded F01-3 single observation is below the immediate alert floor.
    # A synthetic high-confidence control still exercises the original bypass.
    strong = next(p["strong"] for p in passes if "strong" in p)
    assert strong["confidence"] == 0.604449
    if control:
        strong = dict(strong, confidence=0.8)
    i = strong["i"]
    branch.reset()
    main._fast_motion.process = MagicMock(return_value=_result([strong]))
    main.process_frame(FrameData(image, "test_cam", i / 30, i, (1920, 1080)))
    assert branch.state == "projectile_bypass" and not branch.fast_paths
    if control:
        assert len(main._last_emitted_alerts) == len(branch.alerts) == 1
        assert serialize(main._last_emitted_alerts[0])["boxes"] == [strong["bbox"]]
        assert serialize(branch.alerts[0])["boxes"] == [strong["bbox"]]
        main._on_alert.assert_called_once()
    else:
        assert not main._last_emitted_alerts and not branch.alerts and not branch.glint_rejections
        main._on_alert.assert_not_called()
    assert peer.stats.alerts_emitted == 0
    logs[i]["alerts"] = [serialize(a) for a in branch.alerts]
    diag[i]["shadow"] = branch.state
    _save(tmp_path, trace)
    report = tmp_path / "report.json"
    assert gate.main([str(tmp_path / "fast-new.jsonl"), "--output", str(report)]) == 0
    summary = json.loads(report.read_text(encoding="utf8"))
    assert summary["passed"] and summary["scored_frames"] == 1151
    assert len(summary["retained"]) == summary["required"] == summary["matched"] == 23


def test_new_hits_cannot_compensate_for_lost_or_delayed_original_ids(trace, tmp_path):
    _fill(trace)
    _, _, logs, passes = trace
    gained, lost, late = passes[:3]
    t = gained["start"]
    logs[t]["alerts"] = [_alarm(t, gained["boxes_by_frame"][str(t)])]
    logs[lost["first_match"]]["alerts"] = []
    t = late["first_match"]
    logs[t]["alerts"] = []
    j = min(int(n) for n in late["boxes_by_frame"] if int(n) > t)
    logs[j]["alerts"] = [_alarm(j, late["boxes_by_frame"][str(j)])]
    _save(tmp_path, trace)
    result = gate.check_replay(tmp_path)
    assert result["matched"] == 23 and result["lost"] == ["F01-2"]
    assert result["late"] == ["F01-3"] and result["gained"] == ["F01-1"]
    assert not result["passed"] and gate.main([str(tmp_path)]) == 1


@pytest.mark.parametrize("fault", ["wrong_type", "wrong_box", "no_box", "gap", "global_motion"])
def test_only_same_frame_fast_location_counts(trace, tmp_path, fault):
    _fill(trace)
    _, diag, logs, passes = trace
    item = passes[1]
    i = item["first_match"]
    alert = logs[i]["alerts"][0]
    if fault == "wrong_type":
        alert["type"] = "persistent_change"
    elif fault == "wrong_box":
        alert["boxes"] = [item["boxes_by_frame"][str(i - 1)]]
    elif fault == "no_box":
        alert["boxes"] = []
    elif fault == "gap":
        gap = next(k for k in range(item["start"], i) if str(k) not in item["boxes_by_frame"])
        logs[gap]["alerts"] = logs[i]["alerts"]
        logs[i]["alerts"] = []
    else:
        diag[i]["reason"] = "global_motion"
    _save(tmp_path, trace)
    assert gate.check_replay(tmp_path)["lost"] == ["F01-2"]


def test_earlier_aligned_match_is_allowed(trace, tmp_path):
    _fill(trace)
    _, diag, logs, passes = trace
    item = passes[1]
    i = item["start"]
    logs[item["first_match"]]["alerts"] = []
    x, y, u, v = item["boxes_by_frame"][str(i)]
    diag[i]["alignment"] = [35, 0]
    logs[i]["alerts"] = [_alarm(i, [x - 35, y, u - 35, v])]
    _save(tmp_path, trace)
    assert gate.check_replay(tmp_path)["passed"]


@pytest.mark.parametrize(("width", "passed"), [(30, True), (29, False)])
def test_iou_threshold_is_inclusive_without_rounding(width, passed):
    item = dict(id="test", start=8, end=8, first_match=8, boxes_by_frame={"8": [0, 0, 100, 100]})
    diagnostics = {8: dict(alignment=[0, 0], reason="", shadow="projectile_bypass")}
    matches = gate._match(item, diagnostics, {8: [_alarm(8, [0, 0, width, 100])]})
    assert (matches["first_match"] == 8) is passed


@pytest.mark.parametrize(
    "fault",
    [
        "sha",
        "ranges",
        "failures",
        "counts",
        "gap",
        "diag_gap",
        "blocked",
        "excluded",
        "duplicate",
        "bad_alignment",
        "wrong_frame",
        "failed_shadow",
        "bad_box",
        "conflict",
    ],
)
def test_invalid_evidence_is_not_scored(trace, tmp_path, fault):
    _fill(trace)
    meta, diag, logs, _ = trace
    if fault == "sha":
        meta["source"] = "0" * 64
    elif fault == "ranges":
        meta["ranges"][1][1] += 1
    elif fault == "failures":
        meta["failures"] = 1
    elif fault == "counts":
        meta["stats"]["captured"] -= 1
    elif fault == "gap":
        del logs[2740]
    elif fault == "diag_gap":
        del diag[0]
    elif fault == "blocked":
        diag[2911]["outcome"] = "blocked"
    elif fault == "excluded":
        logs[2911]["score_eligible"] = False
    elif fault == "duplicate":
        logs[3211]["alerts"][0]["id"] = "test-2911"
    elif fault == "bad_alignment":
        diag[2911]["alignment"] = [None, 0]
    elif fault == "wrong_frame":
        logs[2911]["alerts"][0]["frame_number"] = 2910
    elif fault == "failed_shadow":
        diag[2911]["shadow"] = "error:ValueError"
    elif fault == "bad_box":
        logs[2911]["alerts"][0]["boxes"] = [[0, 0, 0, 3]]
    elif fault == "conflict":
        logs[2911]["alerts"][0]["objects"] = []
    _save(tmp_path, trace)
    assert gate.main([str(tmp_path)]) == 2
