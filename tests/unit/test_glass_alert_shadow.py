"""Integration checks for the dispatch-free peer, with two real incident graders."""

from concurrent.futures import Future
from unittest.mock import MagicMock, patch
import time

import numpy as np
import pytest

import test_pipeline_core as fixtures
from argus.alerts.grader import AlertGrader, DetectionType
from argus.anomaly.detector import AnomalyResult
from argus.anomaly.glass_confirmation import GlassConfirmation
from argus.config.schema import FastMotionConfig, TemporalConfirmation
from argus.core.frame_identity import build_frame_identity
from argus.core.glass_alert_shadow import GlassAlertShadow
from argus.person.detector import ObjectDetectionResult
from argus.prefilter.mog2 import PreFilterResult


def _pair(*, fast=True, wait_static=False):
    cam, cfg = fixtures._make_configs()
    cam.fps_target = 30
    cam.fast_motion = FastMotionConfig(
        enabled=fast,
        process_width=320,
        min_confidence=0.55,
        instant_alert_score=0.96,
        required_resolution=(640, 480),
    )
    if not fast:
        # Admit a single static observation to exercise the shadow's own
        # continuity test independently of scorer and CUSUM warmup.
        cam.persistent_change.enabled = True
        if not wait_static:
            cam.persistent_change.min_persistence_seconds = 0
            cam.persistent_change.min_persistence_frames = 1
        cfg.temporal = TemporalConfirmation(
            evidence_threshold=0.5, spatial_continuity_enabled=False
        )
    primary = fixtures._build_pipeline(cam, cfg)
    peer = fixtures._build_pipeline(cam.model_copy(deep=True), cfg.model_copy(deep=True))
    for pipeline in (primary, peer):
        pipeline._alert_grader = AlertGrader(cfg.model_copy(deep=True))
        pipeline._last_heartbeat_time = time.monotonic()
        pipeline._prefilter.process.return_value = PreFilterResult(
            has_change=False, change_ratio=0.0
        )
    return primary, peer


def _frame(image, i):
    data = fixtures._make_frame_data(image, frame_number=i)
    data.timestamp = 100 + i / 30
    return data


def _fast_event(primary):
    frame = np.full((480, 640, 3), 96, np.uint8)
    assert primary.process_frame(_frame(frame, 1)) is None
    changed = frame.copy()
    changed[160:168, 300:315] = 255
    return primary.process_frame(_frame(changed, 2))


def _static_event(primary, image, step, **identity):
    objects, anomaly = Future(), Future()
    objects.set_result(ObjectDetectionResult(has_persons=False))
    anomaly.set_result(AnomalyResult(0.1, None, False, 0.7))
    with patch.object(primary, "_inference_executor") as executor:
        executor.submit.side_effect = [objects, anomaly]
        data = _frame(image.copy(), step * 6)
        if identity:
            data.identity = build_frame_identity(
                camera_id=data.camera_id,
                source_declared="fixture.mp4",
                frame_index=data.frame_number,
                capture_monotonic_ts=data.timestamp,
                **identity,
            )
        return primary.process_frame(data)


def test_paired_event_evidence_keeps_independent_grades_and_no_second_dispatch():
    import json

    primary, peer = _pair()
    primary.attach_glass_alert_shadow(peer)
    primary.enable_event_evidence()
    primary._on_alert = MagicMock()
    first = _fast_event(primary)
    paired = primary.event_evidence(2)
    assert primary._event_evidence.engine is not peer._event_evidence.engine
    assert paired["main"]["stream"] == paired["shadow"]["stream"]
    assert paired["main"]["events"][0]["alert"]["id"] == first.alert_id
    for lane in ("main", "shadow"):
        event, = paired[lane]["events"]
        assert event["action"] == "open"
        assert event["first_frame"] == 2
        assert event["event_id"] in {g["alert_id"] for g in paired[lane]["grades"]}
    json.dumps(paired, allow_nan=False)
    primary._on_alert.assert_called_once()
    with pytest.raises(ValueError, match="missing event evidence"):
        primary.event_evidence(1)


def test_event_recorder_failure_invalidates_comparison_only():
    primary, peer = _pair()
    primary.attach_glass_alert_shadow(peer)
    primary.enable_event_evidence()
    primary._on_alert = MagicMock()
    with patch.object(primary._event_evidence, "grade", side_effect=RuntimeError("failed")):
        assert _fast_event(primary) is not None
    primary._on_alert.assert_called_once()
    with pytest.raises(ValueError, match="missing event evidence"):
        primary.event_evidence(2)
    primary.attach_glass_alert_shadow(None)
    assert peer._event_evidence is None


def test_projectile_uses_both_real_graders_on_same_frame_without_second_dispatch():
    primary, peer = _pair()
    branch = primary.attach_glass_alert_shadow(peer)
    assert isinstance(branch, GlassAlertShadow)
    primary._on_alert = MagicMock()
    with patch.object(branch.guard, "observe", wraps=branch.guard.observe) as observe:
        main = _fast_event(primary)
    assert main is not None and main.triggered_by_early_warning
    assert branch.state == "projectile_bypass"
    assert branch.failures == 0
    (shadow,) = branch.alerts
    assert main is not shadow
    assert shadow.triggered_by_early_warning
    assert main.detection_type == shadow.detection_type == DetectionType.PROJECTILE
    assert main.anomaly_score == shadow.anomaly_score
    assert main.frame_number == shadow.frame_number == 2
    assert main.detected_objects == shadow.detected_objects
    assert shadow.detected_objects is not main.detected_objects
    assert primary._last_emitted_alerts == [main]
    assert primary.stats.alerts_emitted == 1
    assert peer.stats.alerts_emitted == 0
    primary._on_alert.assert_called_once()
    assert all(call.kwargs["index"] != 2 for call in observe.call_args_list)
    peer._prefilter.process.assert_not_called()
    primary._anomaly_detector.predict.assert_not_called()
    assert primary.attach_glass_alert_shadow(None) is None
    assert primary._glass_alert_shadow is None


def test_static_confirmation_holds_only_peer_then_uses_its_own_dedup_state():
    primary, peer = _pair(fast=False)
    branch = primary.attach_glass_alert_shadow(peer)
    empty = np.full((480, 640, 3), 80, dtype=np.uint8)
    primary._persistent_change.set_reference(empty)
    item = empty.copy()
    item[90:150, 140:220] = 210
    main = _static_event(primary, item, 1)
    assert main is not None and main.detection_type == DetectionType.PERSISTENT_CHANGE
    assert primary._last_emitted_alerts == [main]
    assert branch.alerts == [] and branch.accepted == set()
    assert len(primary._alert_grader._recent_spatial_alerts) == 1
    assert not peer._alert_grader._recent_spatial_alerts
    # Step 2 legitimately escalates primary from MEDIUM (0.89) -> HIGH (0.99)
    # within the same event group; peer still holds via GlassConfirmation.
    escalated = _static_event(primary, item, 2)
    assert escalated is not None
    assert escalated.event_group_id == main.event_group_id
    assert escalated.severity.value == "high"
    assert not branch.alerts
    assert _static_event(primary, item, 3) is None
    assert not branch.alerts
    assert _static_event(primary, item, 4) is None
    (shadow,) = branch.alerts
    assert shadow.frame_number == 24
    assert shadow.detection_type == DetectionType.PERSISTENT_CHANGE
    assert shadow.detected_objects[0]["bbox"] == main.detected_objects[0]["bbox"]
    assert primary._last_emitted_alerts == []
    assert _static_event(primary, item, 5) is None
    assert not branch.alerts
    assert branch.failures == 0
    assert primary.stats.alerts_emitted == 2
    assert peer.stats.alerts_emitted == 0


@pytest.mark.parametrize(
    "changed",
    [
        {"stream_id": "other-stream"},
        {"source_session_id": "reconnected"},
        {"source_runtime": "other-source.mp4"},
        {"source_epoch": 2},
    ],
)
def test_new_stream_cannot_reuse_shadow_history_or_suppression(changed):
    primary, peer = _pair(fast=False)
    branch = primary.attach_glass_alert_shadow(peer)
    empty = np.full((480, 640, 3), 80, np.uint8)
    primary._persistent_change.set_reference(empty)
    item = empty.copy()
    item[90:150, 140:220] = 210
    identity = {
        "source_runtime": "fixture.mp4",
        "stream_id": "stream",
        "source_session_id": "first",
        "source_epoch": 1,
    }
    for step in range(1, 5):
        _static_event(primary, item, step, **identity)
    assert len(branch.alerts) == 1
    assert peer._alert_grader._recent_spatial_alerts
    # Frame numbers and timestamps keep increasing across the discontinuity.
    identity.update(changed)
    for step in range(5, 8):
        _static_event(primary, item, step, **identity)
        assert branch.accepted == set()
        assert not branch.alerts
        assert not peer._alert_grader._recent_spatial_alerts
    _static_event(primary, item, 8, **identity)
    assert len(branch.alerts) == 1
    assert branch.alerts[0].frame_number == 48
    assert branch.failures == 0


def test_peer_grader_failure_preserves_real_projectile_and_original_payload():
    primary, peer = _pair()
    branch = primary.attach_glass_alert_shadow(peer)

    def fail(*args, **kwargs):
        kwargs["detected_objects"][0]["bbox"][0] = -999
        raise RuntimeError("broken peer")

    with patch.object(peer, "_evaluate_zones", side_effect=fail):
        main = _fast_event(primary)
    assert main is not None and main.detection_type == DetectionType.PROJECTILE
    assert main.detected_objects[0]["bbox"][0] > 0
    assert branch.state == "error:RuntimeError"
    assert branch.alerts == [] and branch.failures == 1
    assert primary._last_emitted_alerts == [main]
    assert primary.stats.alerts_emitted == 1


def test_camera_side_effects_shared_grader_and_nested_shadows_are_rejected():
    primary, peer = _pair()
    with pytest.raises(ValueError):
        primary.attach_glass_alert_shadow(primary)
    with patch.object(peer, "_alert_grader", primary._alert_grader), pytest.raises(ValueError):
        primary.attach_glass_alert_shadow(peer)
    for attr in ("_alert_ring_buffer", "_on_alert"):
        with patch.object(peer, attr, MagicMock()), pytest.raises(ValueError):
            primary.attach_glass_alert_shadow(peer)
    with patch.object(peer, "_glass_alert_shadow", MagicMock()), pytest.raises(ValueError):
        primary.attach_glass_alert_shadow(peer)
    assert primary._glass_alert_shadow is None


def test_static_proposal_only_grades_on_the_peer_when_primary_skips_for_no_change():
    primary, peer = _pair(fast=False, wait_static=True)
    branch = primary.attach_glass_alert_shadow(peer)
    branch.guard = GlassConfirmation(alternate_seconds=0.6)
    background = np.full((480, 640, 3), 65, np.uint8)
    primary._persistent_change.set_reference(background)
    primary._on_alert = MagicMock()
    placed = background.copy()
    placed[120:154, 140:180] = 225
    for step in range(15):
        frame = background if step < 11 else placed
        assert primary.process_frame(_frame(frame.copy(), 6 * step)) is None
        assert primary._last_emitted_alerts == []
        if step < 14:
            assert branch.alerts == []
    assert branch.failures == 0
    (alert,) = branch.alerts
    assert alert.frame_number == 84
    assert alert.detection_type == DetectionType.PERSISTENT_CHANGE
    assert alert.detected_objects[0]["bbox"] == [140, 120, 180, 154]
    assert alert.detected_objects[0]["shadow_origin"] == "stable_onset"
    assert primary.stats.alerts_emitted == 0
    primary._on_alert.assert_not_called()


@pytest.mark.parametrize("invalid", ["gray", "nir"])
def test_invalid_frame_does_not_reuse_previous_projectile_alert(invalid):
    primary, peer = _pair()
    branch = primary.attach_glass_alert_shadow(peer)
    assert _fast_event(primary)
    assert len(branch.alerts) == 1
    data = _frame(np.zeros((480, 640) if invalid == "gray" else (480, 640, 3), np.uint8), 3)
    data.is_nir = invalid == "nir"
    assert primary.process_frame(data) is None
    assert primary._last_emitted_alerts == []
    assert branch.alerts == []
