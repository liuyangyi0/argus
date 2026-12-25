"""Exercise the real primary and optional peer graders with synthetic frames."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from argus.alerts.grader import DetectionType
from argus.anomaly.detector import AnomalyResult
from argus.prefilter.fast_motion import FastMotionCandidate, FastMotionResult
from argus.prefilter.fast_recovery import FastTrajectoryRecovery, consistent_speed
from argus.prefilter.mog2 import PreFilterResult
from test_glass_alert_shadow import _fast_event, _frame, _pair, _static_event
from test_glass_fast_recovery import weak
from test_temporal_projectile import _image


def _primary(*, peer_recovery=None):
    main, peer = _pair()
    for lane in (main, peer):
        lane.camera_config.detection_shadow.trajectory = True
    main.enable_fast_recovery()
    branch = None
    if peer_recovery is not None:
        branch = main.attach_glass_alert_shadow(
            peer,
            recover_fast=peer_recovery,
            normalize_motion=True,
            temporal_recovery=peer_recovery,
        )
    main.enable_event_evidence()
    main._on_alert = MagicMock()
    main._persist_alert_recording = MagicMock()
    return main, branch


def _weak_crossing(main, *, analyze_last=False):
    # 40 px per frame at 640 x 480 is 3600 px/s at the reference width.
    main._fast_motion.process = MagicMock(
        side_effect=[FastMotionResult(review_candidates=[weak(x)]) for x in (40, 80, 120)]
    )
    image = np.full((480, 640, 3), 90, np.uint8)
    for i in (4, 5):
        assert main.process_frame(_frame(image.copy(), i)) is None
    if analyze_last:
        main._prefilter.process.return_value = PreFilterResult(has_change=True, change_ratio=0.2)
        return _static_event(main, image, 1)
    return main.process_frame(_frame(image.copy(), 6))


@pytest.mark.parametrize("analyze_last", [False, True], ids=["mog2_skip", "normal_inference"])
def test_recovery_dispatches_without_a_peer_on_both_normal_exits(analyze_last):
    main, _ = _primary()
    with patch.object(
        main._alert_grader, "decay_unobserved", wraps=main._alert_grader.decay_unobserved
    ) as decay:
        hit = _weak_crossing(main, analyze_last=analyze_last)
    assert hit is not None and hit.detection_type == DetectionType.PROJECTILE
    assert hit.frame_number == 6
    assert hit.category == "projectile"
    (obj,) = hit.detected_objects
    assert obj["recovery_origin"] == "three_points"
    assert obj["bbox"] == [115, 96, 125, 104]
    assert [p["x"] for p in obj["trajectory_points"]] == [40, 80, 120]
    assert main.stats.alerts_emitted == 1
    assert main.stats.frames_analyzed == 1
    assert main._last_emitted_alerts == [hit]
    main._on_alert.assert_called_once_with(hit)
    main._persist_alert_recording.assert_called_once_with(hit)
    # One zone, one decay pass for each of three frames.
    assert decay.call_count == 3
    paired = main.event_evidence(6)
    assert paired["shadow"] is None
    (grade,) = paired["main"]["grades"]
    assert grade["alert_id"] == hit.alert_id
    assert grade["targets"][0]["origin"] == "three_points"
    assert ("projectile", grade["incident_key"]) in decay.call_args.kwargs["observed_incidents"]


@pytest.mark.parametrize("peer_recovery", [False, True])
def test_primary_recovery_neither_injects_into_nor_disables_peer(peer_recovery):
    main, branch = _primary(peer_recovery=peer_recovery)
    hit = _weak_crossing(main)
    assert hit is not None
    main._on_alert.assert_called_once_with(hit)
    paired = main.event_evidence(6)
    assert len(paired["main"]["grades"]) == 1
    assert branch.failures == 0
    assert branch.peer.stats.alerts_emitted == 0
    if not peer_recovery:
        assert not branch.alerts
        assert not paired["shadow"]["grades"]
        return
    (peer_alert,) = branch.alerts
    assert peer_alert is not hit
    assert peer_alert.alert_id != hit.alert_id
    assert peer_alert.detected_objects[0]["shadow_origin"] == "three_points"
    assert "recovery_origin" not in peer_alert.detected_objects[0]
    assert "shadow_origin" not in hit.detected_objects[0]
    (grade,) = paired["shadow"]["grades"]
    assert grade["alert_id"] == peer_alert.alert_id


def test_temporal_foreground_recovers_without_native_review_boxes():
    main, _ = _primary()
    main._fast_motion.process = MagicMock(return_value=FastMotionResult(review_candidates=[]))
    for i, x in enumerate([None] * 6 + [20, 50, 80, 110]):
        hit = main.process_frame(_frame(_image(x), i))
        if i != 8:
            assert hit is None
            continue
        assert hit is not None
        (obj,) = hit.detected_objects
        assert obj["recovery_origin"] == "temporal_three_points"
        assert obj["bbox"] == [80, 100, 96, 120]
    main._on_alert.assert_called_once()


def test_mixed_zone_preserves_static_and_appearance_and_only_mirrors_original_inputs():
    main, branch = _primary(peer_recovery=False)
    image = np.full((480, 640, 3), 90, np.uint8)
    data = _frame(image, 4)
    branch.begin(data)
    for lane in (main, branch.peer):
        lane._alert_grader._config.early_warning.require_detection_or_classifier = False
    static = dict(
        class_name="static_foreign",
        confidence=0.99,
        bbox=[20, 20, 80, 80],
        independent_visual_alert_eligible=True,
        independent_visual_score=0.99,
    )
    recovered = dict(
        class_name="fast_projectile",
        confidence=0.51,
        bbox=[115, 96, 125, 104],
        projectile_alert_score=0.96,
        track_id=-1,
        recovery_origin="three_points",
    )
    heat = np.zeros(image.shape[:2], dtype=np.float32)
    heat[300:350, 420:480] = 0.98
    with patch.object(
        main._alert_grader, "decay_unobserved", wraps=main._alert_grader.decay_unobserved
    ) as decay:
        alert = main._evaluate_zones(
            data,
            AnomalyResult(0.98, heat, True, 0.7),
            image,
            detected_objects=[static],
            recovered_projectiles=[recovered],
        )
    decay.assert_called_once()
    assert alert is not None
    assert len(alert._secondary_zone_alerts) == 2
    by_type = {a.detection_type: a for a in main._last_zone_alerts}
    assert set(by_type) == {
        DetectionType.PROJECTILE,
        DetectionType.ANOMALY,
        DetectionType.PERSISTENT_CHANGE,
    }
    for kind, source in (
        (DetectionType.PROJECTILE, recovered),
        (DetectionType.PERSISTENT_CHANGE, static),
    ):
        (localized,) = by_type[kind].detected_objects
        assert {key: localized[key] for key in source} == source
        assert not localized["object_safety_alert_contributed"]
    assert by_type[DetectionType.PROJECTILE].heatmap[300:350, 420:480].max() == 0
    assert by_type[DetectionType.ANOMALY].heatmap[96:104, 115:125].max() == 0
    assert branch.failures == 0
    assert {a.detection_type for a in branch.alerts} == {
        DetectionType.ANOMALY,
        DetectionType.PERSISTENT_CHANGE,
    }


def test_recovery_failure_cannot_swallow_native_projectile():
    main, branch = _primary(peer_recovery=True)
    with patch.object(main._fast_recovery, "observe", side_effect=RuntimeError("test failure")):
        hit = _fast_event(main)
    assert hit is not None and hit.detection_type == DetectionType.PROJECTILE
    assert "recovery_origin" not in hit.detected_objects[0]
    assert "fast_recovery" in main._auxiliary_errors
    assert len(branch.alerts) == 1 and branch.failures == 0
    assert main._last_emitted_alerts == [hit]
    main._on_alert.assert_called_once_with(hit)


def test_continuing_native_endpoint_is_merged_before_callback_but_not_lost_from_evidence():
    main, _ = _primary()
    first = _weak_crossing(main)
    # A subsequent single native streak continues the same trajectory.
    image = np.full((480, 640, 3), 90, np.uint8)
    tail = FastMotionCandidate(
        bbox=(155, 96, 165, 104),
        centroid=(160, 100),
        area_px=80,
        streak_length_px=10,
        confidence=0.87,
        track_id=9,
        trajectory=[(100 + 7 / 30, 160, 100)],
    )
    main._fast_motion.process = MagicMock(
        return_value=FastMotionResult(
            has_detection=True,
            candidates=[tail],
            max_confidence=0.87,
            review_candidates=[dict(weak(160), selected=True)],
        )
    )
    assert main.process_frame(_frame(image, 7)) is None
    assert main._last_emitted_alerts == []
    main._on_alert.assert_called_once_with(first)
    main._persist_alert_recording.assert_called_once_with(first)
    lane = main.event_evidence(7)["main"]
    (link,) = lane["merged_before_delivery"]
    assert link["first_id"] == first.alert_id
    assert link["first_frame"] == 6
    assert link["alert"]["id"] == lane["grades"][0]["alert_id"]


@pytest.mark.parametrize(
    "xs, expected",
    [
        ((40, 160, 180), False),
        ((40, 160, 200), True),
    ],
)
def test_unequal_frame_intervals_use_measured_velocity(xs, expected):
    points = [dict(t=t / 30, x=x, y=100) for t, x in zip((0, 3, 4), xs, strict=True)]
    assert bool(consistent_speed(dict(trajectory_points=points), (480, 640))) == expected


@pytest.mark.parametrize("cut", ["gap", "stream", "blocked", "selected"])
def test_recovery_never_borrows_from_previous_epoch_or_replaces_native(cut):
    image = np.zeros((480, 640, 3), np.uint8)
    engine = FastTrajectoryRecovery(18)
    for i, x in enumerate((40, 80, 120)):
        index = i + int(cut == "gap" and i == 2)
        stream = "new" if cut == "stream" and i == 2 else "first"
        rows = [dict(weak(x), selected=(cut == "selected" and i == 2))]
        if cut == "blocked" and i == 1:
            rows = None
        assert engine.observe(image, rows, index=index, timestamp=index / 30, stream=stream) == []


def test_default_primary_does_not_promote_shadow_weak_candidates():
    main, _ = _pair()
    main._on_alert = MagicMock()
    assert _weak_crossing(main) is None
    main._on_alert.assert_not_called()
