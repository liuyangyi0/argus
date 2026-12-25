"""Primary glare veto must be local to one measured, unprotected flash."""

from copy import deepcopy
import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from argus.prefilter.material_mask import MaterialGlassMask
from argus.prefilter.primary_glint import PrimaryGlintReview
from scripts.check_event_decisions import FIXTURE, _check_online, check_normal_glints
from test_glass_alert_shadow import _frame
from test_glint_shadow import _flash, _point, _result
from test_primary_recovery_pipeline import _primary, _weak_crossing


def _glass():
    return np.ones((480, 640), dtype=bool)


def _alert():
    return dict(
        type="projectile",
        boxes=[_point()["bbox"]],
        objects=[
            dict(
                class_name="fast_projectile",
                track_id=1,
                bbox=_point()["bbox"],
                trajectory_points=[dict(x=300, y=200, t=3 / 30)],
                speed_px_per_sec=240,
                object_safety_alert_contributed=False,
            )
        ],
    )


def _gate(mask=None, coarse=None):
    if mask is None:
        mask = _glass()
    if coarse is None:
        coarse = mask
    regions = MaterialGlassMask("cam", mask, coarse_mask=coarse)
    return PrimaryGlintReview(regions, _flash())


def _step(gate, i, *, stream=1, x=300, protected=False, selected=False, alert=None):
    kw = dict(index=i, timestamp=i / 30, stream=stream)
    targets = {tuple(_point()["bbox"])} if protected else set()
    frame = _flash(x)
    gate.observe(frame, [_point(x, selected=selected)], corroborated=targets, **kw)
    return gate.review(_alert() if alert is None else alert, frame, **kw)


@pytest.mark.parametrize(
    "case",
    [
        "recovered",
        "safety",
        "multi",
        "trajectory",
        "corroborated",
        "gap",
        "stream",
        "ordinary",
        "no_coarse_vote",
        "missing_history",
        "no_selection",
        "unknown_speed",
    ],
)
def test_independent_protections(case):
    mask, coarse = _glass(), _glass()
    if case == "ordinary":
        mask[:] = coarse[:] = False
    if case == "no_coarse_vote":
        coarse[:] = False
    gate = _gate(mask, coarse)
    alert = _alert()
    obj = alert["objects"][0]
    if case == "recovered":
        obj["recovery_origin"] = "three_points"
    if case == "safety":
        obj["object_safety_alert_contributed"] = True
    if case == "multi":
        alert["objects"].append(dict(obj, track_id=2))
    if case == "trajectory":
        obj["trajectory_points"].insert(0, dict(x=260, y=200, t=2 / 30))
    if case == "unknown_speed":
        obj["speed_px_per_sec"] = None
    if case != "missing_history":
        _step(gate, 1)
        _step(gate, 2)
    r = _step(
        gate,
        4 if case == "gap" else 3,
        stream=2 if case == "stream" else 1,
        protected=case == "corroborated",
        selected=case != "no_selection",
        alert=alert,
    )
    assert r["keep"]


def test_two_nearby_panes_never_vote_for_each_other():
    mask = _glass()
    mask[:, 292] = False
    gate = _gate(mask)
    for i in (1, 2):
        _step(gate, i, x=285)
    assert _step(gate, 3, selected=True)["keep"]


def test_requires_bound_reference_and_preserves_recovered_motion():
    main, _ = _primary()
    main._scene_guard_reference_frame = None
    with pytest.raises(ValueError):
        main.enable_primary_glint_review(_glass(), _glass())
    main._scene_guard_reference_frame = _flash()
    with pytest.raises(ValueError):
        main.enable_primary_glint_review(_glass(), _glass()[:320])
    main.enable_primary_glint_review(_glass(), _glass())
    assert _weak_crossing(main) is not None
    main._on_alert.assert_called_once()


@pytest.mark.parametrize("case", ["repeat", "changed_reference", "failure", "mixed"])
def test_primary_after_grade_before_callback_without_peer(case):
    main, _ = _primary()
    main._scene_guard_reference_frame = _flash()
    main.enable_primary_glint_review(_glass(), _glass())
    targets = [_point(), _point(480)] if case == "mixed" else [_point()]
    strong = _result(targets)
    for n, c in enumerate(strong.candidates, 1):
        c.track_id = n
        c.trajectory = [(100.1, *c.centroid)]
        c.speed_px_per_sec = 240.0
    main._fast_motion.process = MagicMock(
        side_effect=[
            _result([_point(selected=False)]),
            _result([_point(selected=False)]),
            strong,
        ]
    )
    for i in (1, 2):
        assert main.process_frame(_frame(_flash(300), i)) is None
    if case == "changed_reference":
        main._scene_guard_reference_frame = _flash()
    if case == "failure":
        main._primary_glints.review = MagicMock(side_effect=RuntimeError("review failed"))
    hit = main.process_frame(_frame(_flash(300, 480), 3))
    lane = main.event_evidence(3)["main"]
    if case in {"failure", "changed_reference"}:
        assert hit is not None
        main._on_alert.assert_called_once()
        assert not lane.get("glints_before_delivery")
        return
    (record,) = lane["glints_before_delivery"]
    assert record["reason"] == "repeated_glint"
    assert record["alert"]["boxes"] == [_point()["bbox"]]
    if case == "mixed":
        assert hit is not None
        assert hit.detected_objects[0]["bbox"] == _point(480)["bbox"]
        main._on_alert.assert_called_once_with(hit)
        return
    assert hit is None and not main._last_emitted_alerts and not main.stats.alerts_emitted
    main._on_alert.assert_not_called()
    main._persist_alert_recording.assert_not_called()
    _check_online(lane, [], [], 3)
    corrupted = deepcopy(lane)
    corrupted["glints_before_delivery"][0]["route"]["coarse"] = 0.0
    with pytest.raises(ValueError, match="glint evidence"):
        _check_online(corrupted, [], [], 3)


def test_normal_gate_matches_each_box_and_disallows_silent_drops():
    fixture = json.loads((FIXTURE.parent / "primary_glint_baseline.json").read_bytes())
    before = [(i, tuple(b)) for i, b in fixture["projectiles"]]
    lo, hi = fixture["review_frames"]
    kept = [r for r in before if not lo <= r[0] < hi]
    removed = [r for r in before if lo <= r[0] < hi]
    args = fixture["source"], fixture["frames"]
    result = check_normal_glints(*args, kept, removed)
    assert result == dict(before=43, after=7, rejected=36, burst_before=36, burst_after=0)
    with pytest.raises(ValueError, match="glass burst returned"):
        check_normal_glints(*args, kept + removed[:1], removed[1:])
    with pytest.raises(ValueError, match="pre-review"):
        check_normal_glints(*args, kept, removed[1:])
    with pytest.raises(ValueError, match="pre-review"):
        check_normal_glints(*args, kept[1:] + kept[1:2], removed)
    with pytest.raises(ValueError, match="wrong normal"):
        check_normal_glints(args[0], args[1] - 1, kept, removed)
