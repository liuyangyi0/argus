"""Regression tests for Detection Pipeline, Prefilter, and SceneGuard audit fixes."""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from argus.alerts.grader import Alert, AlertGrader, AlertSeverity, DetectionType
from argus.anomaly.detector import AnomalyResult
from argus.anomaly.persistent_change import (
    PersistentChangeCandidate,
    PersistentChangeResult,
)
from argus.anomaly.plume import PlumeCandidate, PlumeResult
from argus.anomaly.water_leak import WaterLeakCandidate, WaterLeakResult
from argus.capture.camera import FrameData
from argus.config.schema import (
    AlertConfig,
    AnomalyConfig,
    CameraConfig,
    DriftConfig,
    FastMotionConfig,
    LowLightConfig,
    MOG2Config,
    PersonFilterConfig,
    RingBufferConfig,
    SceneGuardConfig,
    SeverityThresholds,
    SimplexConfig,
    SuppressionConfig,
    TemporalConfirmation,
    ZoneConfig,
)
from argus.core.alert_ring_buffer import AlertFrameBuffer
from argus.core.anomaly_postprocess import AnomalyRegion
from argus.core.event_bus import AlertRaised
from argus.core.frame_quality import FrameQualityAssessor
from argus.core.pipeline import DetectionPipeline, PipelineMode
from argus.core.pipeline_mode_guard import GlobalPipelineModeGuard
from argus.core.temporal_tracker import TemporalAnomalyTracker
from argus.core.zone_mask import ZoneMaskEngine
from argus.person.detector import ObjectDetection, ObjectDetectionResult
from argus.prefilter.fast_motion import FastMotionCandidate, FastMotionDetector, FastMotionResult
from argus.prefilter.material_glint import MaterialGlint
from argus.prefilter.material_mask import MaterialGlassMask
from argus.prefilter.mog2 import MOG2PreFilter, PreFilterResult
from argus.prefilter.pane_detection import _extend_partial, consensus
from argus.prefilter.simple_detector import SimplexDetector, SimplexResult, StaticRegion
from argus.preprocessing.scene_guard import SceneGuard, SceneState


def _make_configs(**cam_overrides):
    defaults = dict(
        camera_id="audit_cam",
        name="Audit Camera",
        source="test.mp4",
        protocol="file",
        fps_target=10,
        resolution=(640, 480),
        scene_guard=SceneGuardConfig(enabled=False),
        mog2=MOG2Config(history=500, heartbeat_frames=100),
        person_filter=PersonFilterConfig(
            model_name="yolo11n.pt",
            skip_frame_on_person=True,
        ),
        anomaly=AnomalyConfig(threshold=0.7),
        simplex=SimplexConfig(enabled=False),
        fast_motion=FastMotionConfig(enabled=False),
        drift=DriftConfig(enabled=False),
        ring_buffer=RingBufferConfig(enabled=False),
        low_light=LowLightConfig(enabled=False),
    )
    defaults.update(cam_overrides)
    cam = CameraConfig(**defaults)
    alert = AlertConfig(
        severity_thresholds=SeverityThresholds(info=0.3, low=0.5, medium=0.7, high=0.9),
        temporal=TemporalConfirmation(max_gap_seconds=10.0),
        suppression=SuppressionConfig(),
    )
    return cam, alert


def _build_pipeline(cam=None, alert=None, **kwargs):
    if cam is None or alert is None:
        cam, alert = _make_configs()
    with (
        patch("argus.core.pipeline.MOG2PreFilter"),
        patch("argus.core.pipeline.YOLOObjectDetector"),
        patch("argus.core.pipeline.AnomalibDetector"),
        patch("argus.core.pipeline.AlertGrader"),
        patch("argus.core.pipeline.CameraCapture"),
        patch("argus.core.pipeline.ZoneMaskEngine") as mock_zone,
        patch("argus.core.pipeline.METRICS"),
    ):
        zone_inst = MagicMock()
        zone_inst.apply.side_effect = lambda f: f
        zone_inst.get_include_zones.return_value = []
        mock_zone.return_value = zone_inst
        pipeline = DetectionPipeline(
            camera_config=cam,
            alert_config=alert,
            **kwargs,
        )
    pipeline._prefilter = MagicMock()
    pipeline._prefilter.process.return_value = PreFilterResult(
        has_change=True, change_ratio=0.1,
    )
    pipeline._object_detector = MagicMock()
    pipeline._anomaly_detector = MagicMock()
    pipeline._anomaly_detector.is_calibrated = False
    pipeline._alert_grader = MagicMock()
    pipeline._alert_grader.evaluate.return_value = None
    pipeline._alert_grader.get_cusum_state.return_value = None
    pipeline._camera = MagicMock()
    pipeline._zone_mask = MagicMock()
    pipeline._zone_mask.apply.side_effect = lambda f: f
    pipeline._zone_mask.get_include_zones.return_value = []
    pipeline._mode = PipelineMode.ACTIVE
    pipeline._learning_start_time = None
    pipeline._last_heartbeat_time = 0.0
    return pipeline


def _make_frame_data(frame=None, frame_number=1, timestamp=100.0):
    if frame is None:
        frame = np.random.default_rng(42).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    return FrameData(
        frame=frame,
        camera_id="audit_cam",
        timestamp=timestamp,
        frame_number=frame_number,
        resolution=(frame.shape[1], frame.shape[0]),
    )


def _inline_futures(*results):
    futures = []
    for res in results:
        fut: Future = Future()
        fut.set_result(res)
        futures.append(fut)
    return futures


# ---------------------------------------------------------------------------
# Bug 1: Simplex localized ROI boost + attribution ordering
# ---------------------------------------------------------------------------


def test_simplex_does_not_broadcast_distant_hotspot_score():
    pipeline = _build_pipeline()
    pipeline._simplex = MagicMock()
    pipeline._simplex_reference_set = True
    # Region A overlaps the appearance hotspot; Region B is far away.
    region_overlap = StaticRegion(
        centroid=(45, 45),
        area_px=1600,
        first_seen=1.0,
        last_seen=35.0,
        bbox=(25, 25, 40, 40),
        track_id=1,
        observed_seconds=34.0,
    )
    region_distant = StaticRegion(
        centroid=(325, 325),
        area_px=1600,
        first_seen=1.0,
        last_seen=35.0,
        bbox=(305, 305, 40, 40),
        track_id=2,
        observed_seconds=34.0,
    )
    pipeline._simplex.detect.return_value = SimplexResult(
        has_detection=True,
        static_regions=[region_overlap, region_distant],
        max_static_seconds=34.0,
    )

    amap = np.zeros((480, 640), dtype=np.float32)
    amap[20:70, 20:70] = 0.90  # hotspot overlaps region_overlap only
    anomaly_res = AnomalyResult(
        anomaly_score=0.99,
        anomaly_map=amap,
        is_anomalous=True,
        threshold=0.70,
    )
    captured_objects: list[dict] = []

    def capture_eval(**kwargs):
        if kwargs.get("detection_type") == DetectionType.PERSISTENT_CHANGE:
            captured_objects.extend(kwargs.get("detected_objects") or [])
        return None

    pipeline._alert_grader.evaluate.side_effect = capture_eval

    with patch.object(pipeline, "_inference_executor") as executor:
        executor.submit.side_effect = _inline_futures(
            ObjectDetectionResult(has_persons=False),
            anomaly_res,
        )
        pipeline.process_frame(_make_frame_data())

    by_track = {item["track_id"]: item for item in captured_objects}
    assert set(by_track) == {"simplex-1", "simplex-2"}
    assert by_track["simplex-1"]["independent_visual_score"] == pytest.approx(0.99)
    assert by_track["simplex-2"]["independent_visual_score"] == pytest.approx(0.60)


def test_simplex_runs_after_rejected_candidate_attribution():
    pipeline = _build_pipeline()
    pipeline._simplex = MagicMock()
    pipeline._simplex_reference_set = True
    region = StaticRegion(
        centroid=(130, 130),
        area_px=2500,
        first_seen=1.0,
        last_seen=35.0,
        bbox=(105, 105, 50, 50),
        track_id=9,
        observed_seconds=34.0,
    )
    pipeline._simplex.detect.return_value = SimplexResult(
        has_detection=True,
        static_regions=[region],
        max_static_seconds=34.0,
    )

    # Simulate _apply_candidate_anomaly_attribution suppressing the appearance hotspot
    call_order: list[str] = []

    def fake_attribution(result, **kwargs):
        call_order.append("attribution")
        return AnomalyResult(
            anomaly_score=0.0,
            anomaly_map=np.zeros((480, 640), dtype=np.float32),
            is_anomalous=False,
            threshold=result.threshold,
        )

    orig_simplex_detect = pipeline._simplex.detect.return_value

    def track_simplex(frame, *, timestamp=None):
        call_order.append("simplex")
        return orig_simplex_detect

    pipeline._apply_candidate_anomaly_attribution = fake_attribution
    pipeline._simplex.detect.side_effect = track_simplex

    amap = np.zeros((480, 640), dtype=np.float32)
    amap[100:160, 100:160] = 0.95
    anomaly_res = AnomalyResult(
        anomaly_score=0.95,
        anomaly_map=amap,
        is_anomalous=True,
        threshold=0.70,
    )
    simplex_scores: list[float] = []

    def capture_eval(**kwargs):
        if kwargs.get("detection_type") == DetectionType.PERSISTENT_CHANGE:
            simplex_scores.append(float(kwargs["anomaly_score"]))
        return None

    pipeline._alert_grader.evaluate.side_effect = capture_eval

    with patch.object(pipeline, "_inference_executor") as executor:
        executor.submit.side_effect = _inline_futures(
            ObjectDetectionResult(has_persons=False),
            anomaly_res,
        )
        pipeline.process_frame(_make_frame_data())

    assert call_order == ["attribution", "simplex"]
    assert simplex_scores == [pytest.approx(0.60)]


# ---------------------------------------------------------------------------
# Bug 2: Simplex sparse-gap inflation + resolution change
# ---------------------------------------------------------------------------


def test_simplex_sparse_gaps_cannot_manufacture_30s_duration():
    detector = SimplexDetector(min_static_seconds=30.0, max_gap_seconds=10.0)
    ref = np.full((100, 100), 128, dtype=np.uint8)
    detector.set_reference(ref)
    frame = ref.copy()
    frame[20:60, 20:60] = 0

    for t in (10.0, 18.0, 26.0, 34.0, 40.5):
        res = detector.detect(frame, timestamp=t)
        assert res.has_detection is False
    # 4 steps capped at 5.0s each => 20.0s observed, not 30.5s wall span
    assert res.max_static_seconds == pytest.approx(20.0)


def test_simplex_resolution_change_resets_without_crashing():
    detector = SimplexDetector(min_area_px=100, min_static_seconds=0.0)
    detector.set_reference(np.full((100, 120), 128, dtype=np.uint8))

    resized = np.full((200, 240), 128, dtype=np.uint8)
    resized[40:100, 40:100] = 0
    res = detector.detect(resized, timestamp=1.0)
    assert res.has_detection is False
    assert res.static_regions == []
    assert detector._reference.shape == (200, 240)

    # Next frame at the new resolution with a changed region detects cleanly.
    changed = resized.copy()
    changed[120:180, 120:180] = 255
    res2 = detector.detect(changed, timestamp=2.0)
    assert res2.has_detection is True


# ---------------------------------------------------------------------------
# Bug 3: Source timestamp consistency
# ---------------------------------------------------------------------------


def test_auxiliary_heads_and_physics_tracker_receive_source_timestamp():
    pipeline = _build_pipeline()
    pipeline._fast_motion = MagicMock()
    pipeline._fast_motion.process.return_value = FastMotionResult(has_detection=False)
    pipeline._persistent_change = MagicMock()
    pipeline._persistent_change.process.return_value = PersistentChangeResult(
        ready=True, has_detection=False,
    )
    pipeline._water_leak = MagicMock()
    pipeline._water_leak.process.return_value = WaterLeakResult(
        ready=True, has_detection=False,
    )
    pipeline._plume = MagicMock()
    pipeline._plume.process.return_value = PlumeResult(
        ready=True, has_detection=False,
    )
    pipeline._physics_tracker = MagicMock()
    pipeline._physics_tracker.update.return_value = SimpleNamespace(active_tracks=[])
    pipeline._physics_tracker.get_trajectory_histories.return_value = []

    amap = np.zeros((160, 160), dtype=np.float32)
    amap[60:90, 60:90] = 0.9
    anomaly_res = AnomalyResult(
        anomaly_score=0.9, anomaly_map=amap, is_anomalous=True, threshold=0.7,
    )

    with (
        patch.object(pipeline, "_inference_executor") as executor,
        patch("argus.core.pipeline.time.time", return_value=9_999_999.0),
    ):
        executor.submit.side_effect = _inline_futures(
            ObjectDetectionResult(has_persons=False),
            anomaly_res,
        )
        pipeline.process_frame(_make_frame_data(timestamp=1234.5))

    assert pipeline._fast_motion.process.call_args.kwargs["timestamp"] == 1234.5
    assert pipeline._persistent_change.process.call_args.kwargs["timestamp"] == 1234.5
    assert pipeline._water_leak.process.call_args.kwargs["timestamp"] == 1234.5
    assert pipeline._plume.process.call_args.kwargs["timestamp"] == 1234.5
    assert pipeline._physics_tracker.update.call_args.kwargs["timestamp"] == 1234.5


def test_source_timestamp_falls_back_to_monotonic_for_nonpositive_or_nan():
    with (
        patch("argus.core.pipeline.time.monotonic", return_value=4242.25),
        patch("argus.core.pipeline.time.time", return_value=9_999_999.0),
    ):
        assert DetectionPipeline._source_timestamp(_make_frame_data(timestamp=0.0)) == 4242.25
        assert DetectionPipeline._source_timestamp(_make_frame_data(timestamp=-5.0)) == 4242.25
        assert DetectionPipeline._source_timestamp(_make_frame_data(timestamp=float("nan"))) == 4242.25
        assert DetectionPipeline._source_timestamp(_make_frame_data(timestamp=77.5)) == 77.5


# ---------------------------------------------------------------------------
# Bug 4: Delivery failure isolation + cross-camera suppression hook
# ---------------------------------------------------------------------------


def _make_alert(
    alert_id: str,
    zone_id: str,
    severity=AlertSeverity.HIGH,
    *,
    frame_number: int = 1,
) -> Alert:
    return Alert(
        alert_id=alert_id,
        camera_id="audit_cam",
        zone_id=zone_id,
        severity=severity,
        anomaly_score=0.95,
        timestamp=time.time(),
        frame_number=frame_number,
        detection_type=DetectionType.ANOMALY,
    )


def test_delivery_callback_exception_isolates_sibling_persists_and_finishes_evidence():
    pipeline = _build_pipeline()
    pipeline.enable_event_evidence()

    a1 = _make_alert("ALT-1", "zone_a", frame_number=5)
    a2 = _make_alert("ALT-2", "zone_b", frame_number=5)
    a1._secondary_zone_alerts = [a2]

    delivered: list[str] = []

    def flaky_callback(alert: Alert):
        if alert.alert_id == "ALT-1":
            raise RuntimeError("webhook exploded")
        delivered.append(alert.alert_id)

    pipeline._on_alert = flaky_callback
    pipeline._persist_alert_recording = MagicMock()
    bus = MagicMock()
    bus.has_subscribers.side_effect = lambda evt: evt is AlertRaised
    pipeline._event_bus = bus
    pipeline._evaluate_zones = MagicMock(return_value=a1)

    with (
        patch.object(pipeline, "_inference_executor") as executor,
        patch("argus.core.pipeline.METRICS") as mock_metrics,
    ):
        executor.submit.side_effect = _inline_futures(
            ObjectDetectionResult(has_persons=False),
            AnomalyResult(anomaly_score=0.95, anomaly_map=None, is_anomalous=True, threshold=0.7),
        )
        returned = pipeline.process_frame(_make_frame_data(frame_number=5))

    assert delivered == ["ALT-2"]
    assert returned is a2
    assert pipeline._last_emitted_alerts == [a2]
    assert pipeline.stats.alerts_emitted == 1
    assert pipeline._persist_alert_recording.call_count == 2
    assert [c.args[0].alert_id for c in pipeline._persist_alert_recording.call_args_list] == [
        "ALT-1",
        "ALT-2",
    ]
    assert mock_metrics.alerts_total.labels.call_count == 1
    assert bus.publish.call_count == 1
    assert bus.publish.call_args.args[0].alert_id == "ALT-2"
    # _finish_event_evidence must NOT have been aborted
    evidence = pipeline.event_evidence(5)
    assert evidence["i"] == 5


def test_delivery_false_return_suppresses_alert_completely():
    pipeline = _build_pipeline()
    pipeline._alert_ring_buffer = AlertFrameBuffer(fps=10, pre_seconds=2, post_seconds=5)
    pipeline._ring_buffer_jpeg_quality = 85

    a1 = _make_alert("ALT-suppressed", "zone_a")
    a2 = _make_alert("ALT-accepted", "zone_b")
    a1._secondary_zone_alerts = [a2]

    def selective_callback(alert: Alert):
        if alert.alert_id == "ALT-suppressed":
            return False  # Explicit cross-camera suppression
        return None  # Legacy accepted return

    pipeline._on_alert = selective_callback
    recording_store = MagicMock()
    recording_store.save.side_effect = lambda rec: (f"/tmp/{rec.alert_id}", 128)
    database = MagicMock()
    pipeline._recording_store = recording_store
    pipeline._database = database
    bus = MagicMock()
    bus.has_subscribers.side_effect = lambda evt: evt is AlertRaised
    pipeline._event_bus = bus
    pipeline._evaluate_zones = MagicMock(return_value=a1)

    with (
        patch.object(pipeline, "_inference_executor") as executor,
        patch("argus.core.pipeline.METRICS") as mock_metrics,
    ):
        executor.submit.side_effect = _inline_futures(
            ObjectDetectionResult(has_persons=False),
            AnomalyResult(anomaly_score=0.95, anomaly_map=None, is_anomalous=True, threshold=0.7),
        )
        returned = pipeline.process_frame(_make_frame_data(frame_number=7))

    assert returned is a2
    assert pipeline._last_emitted_alerts == [a2]
    assert pipeline.stats.alerts_emitted == 1
    # Suppressed alert's pre-recording must be cleaned up (no orphaned files/DB rows).
    recording_store.delete_recording.assert_called_once_with("ALT-suppressed")
    database.delete_alert_recording_metadata.assert_called_once_with("ALT-suppressed")
    assert "ALT-suppressed" not in pipeline._alert_ring_buffer.get_pending_captures()
    assert a1._solidified_recording is None
    assert a1._has_recording is False
    assert a2._has_recording is True
    assert mock_metrics.alerts_total.labels.call_count == 1
    assert bus.publish.call_count == 1
    assert bus.publish.call_args.args[0].alert_id == "ALT-accepted"


def test_fast_motion_delivery_suppression_and_isolation():
    cam, alert_cfg = _make_configs(
        fast_motion=FastMotionConfig(enabled=True, required_resolution=(640, 480)),
    )
    pipeline = _build_pipeline(cam, alert_cfg)
    pipeline.enable_event_evidence()

    a1 = _make_alert("ALT-fm-1", "zone_a", frame_number=9)
    a1.detection_type = DetectionType.PROJECTILE
    a1.detected_objects = [{"class_name": "fast_projectile", "track_id": 1}]
    a2 = _make_alert("ALT-fm-2", "zone_b", frame_number=9)
    a2.detection_type = DetectionType.PROJECTILE
    a2.detected_objects = [{"class_name": "fast_projectile", "track_id": 2}]
    a1._secondary_zone_alerts = [a2]

    pipeline._fast_motion = MagicMock()
    pipeline._fast_motion.process.return_value = FastMotionResult(
        has_detection=True,
        candidates=[
            FastMotionCandidate(
                bbox=(10, 10, 30, 30), centroid=(20.0, 20.0), area_px=400,
                streak_length_px=20.0, confidence=0.92, track_id=1,
            ),
            FastMotionCandidate(
                bbox=(100, 100, 120, 120), centroid=(110.0, 110.0), area_px=400,
                streak_length_px=20.0, confidence=0.91, track_id=2,
            ),
        ],
        max_confidence=0.92,
    )
    pipeline._evaluate_zones = MagicMock(return_value=a1)
    pipeline._on_alert = lambda a: False if a.alert_id == "ALT-fm-1" else True

    returned = pipeline.process_frame(_make_frame_data(frame_number=9))
    assert returned is a2
    assert pipeline.stats.alerts_emitted == 1
    assert a1._solidified_recording is None
    assert a1._has_recording is False
    assert pipeline.event_evidence(9)["i"] == 9


# ---------------------------------------------------------------------------
# Bug 5: Provenance tagging + single-point score hygiene
# ---------------------------------------------------------------------------


def test_provenance_tags_on_synthetic_and_yolo_payloads():
    cam, alert_cfg = _make_configs(
        fast_motion=FastMotionConfig(enabled=True, instant_alert_score=0.96),
    )
    pipeline = _build_pipeline(cam, alert_cfg)

    yolo_payload = pipeline._object_detection_payload(
        ObjectDetection(x1=10, y1=10, x2=50, y2=50, confidence=0.92, class_id=39, class_name="bottle")
    )
    assert yolo_payload["corroborator_source"] == "yolo"

    simplex_payload = pipeline._simplex_visual_payload(
        StaticRegion(centroid=(30, 30), area_px=400, first_seen=1.0, last_seen=35.0, bbox=(20, 20, 20, 20)),
        0.60,
        0,
    )
    assert simplex_payload["corroborator_source"] == "synthetic"

    pc_candidate = PersistentChangeCandidate(
        track_id=1, bbox=(10, 10, 20, 20), centroid=(20.0, 20.0), area_px=400,
        mean_diff=60.0, max_diff=120.0, first_seen_ts=1.0, last_seen_ts=4.0,
        seen_frames=10, persistence_seconds=3.0, score=0.88,
    )
    assert pipeline._independent_visual_payload(pc_candidate)["corroborator_source"] == "synthetic"

    wl_candidate = WaterLeakCandidate(
        track_id=2, leak_type="pooling", bbox=(10, 10, 20, 20), centroid=(20.0, 20.0),
        area_px=400, growth_area_px=100, mean_absdiff=40.0, mean_signed_delta=-30.0,
        first_seen_ts=1.0, last_seen_ts=3.0, seen_frames=6, persistence_seconds=2.0,
        vertical_extent_px=20.0, vertical_aspect=1.0, score=0.85,
    )
    assert pipeline._independent_visual_payload(wl_candidate)["corroborator_source"] == "synthetic"

    pl_candidate = PlumeCandidate(
        track_id=3, plume_type="smoke_or_dust", bbox=(10, 10, 20, 20), centroid=(20.0, 20.0),
        area_px=400, growth_area_px=100, mean_absdiff=40.0, mean_signed_delta=-30.0,
        mean_saturation=15.0, mean_value=90.0, edge_density=0.02, fill_fraction=0.6,
        first_seen_ts=1.0, last_seen_ts=3.0, seen_frames=6, persistence_seconds=2.0, score=0.86,
    )
    assert pipeline._independent_visual_payload(pl_candidate)["corroborator_source"] == "synthetic"


def test_projectile_objects_preserves_raw_confidence_and_guards_weak_single_point():
    cam, alert_cfg = _make_configs(
        fast_motion=FastMotionConfig(enabled=True, instant_alert_score=0.96),
    )
    pipeline = _build_pipeline(cam, alert_cfg)

    weak_single = FastMotionCandidate(
        bbox=(10, 10, 20, 20), centroid=(15.0, 15.0), area_px=100,
        streak_length_px=10.0, confidence=0.65, track_id=1,
        trajectory=[(1.0, 15.0, 15.0)],
    )
    strong_single = FastMotionCandidate(
        bbox=(50, 50, 70, 70), centroid=(60.0, 60.0), area_px=400,
        streak_length_px=20.0, confidence=0.90, track_id=2,
        trajectory=[(1.0, 60.0, 60.0)],
    )
    multi_point = FastMotionCandidate(
        bbox=(100, 100, 110, 110), centroid=(105.0, 105.0), area_px=100,
        streak_length_px=10.0, confidence=0.62, track_id=3,
        trajectory=[(1.0, 80.0, 105.0), (1.033, 105.0, 105.0)],
    )
    payloads = pipeline._projectile_objects(
        FastMotionResult(has_detection=True, candidates=[weak_single, strong_single, multi_point])
    )
    by_track = {p["track_id"]: p for p in payloads}
    assert all(p["corroborator_source"] == "synthetic" for p in payloads)
    assert by_track[1]["raw_confidence"] == pytest.approx(0.65)
    assert by_track[1]["projectile_alert_score"] == pytest.approx(0.65)
    assert by_track[2]["raw_confidence"] == pytest.approx(0.90)
    assert by_track[2]["projectile_alert_score"] == pytest.approx(0.96)
    assert by_track[3]["raw_confidence"] == pytest.approx(0.62)
    assert by_track[3]["projectile_alert_score"] == pytest.approx(0.96)


# ---------------------------------------------------------------------------
# Bug 6: AlertGrader node_id, ShadowRunner input alignment, Ensemble backend
# ---------------------------------------------------------------------------


def test_pipeline_passes_node_id_to_alert_grader():
    cam, alert_cfg = _make_configs()
    with (
        patch("argus.core.pipeline.MOG2PreFilter"),
        patch("argus.core.pipeline.YOLOObjectDetector"),
        patch("argus.core.pipeline.AnomalibDetector"),
        patch("argus.core.pipeline.AlertGrader") as mock_grader,
        patch("argus.core.pipeline.CameraCapture"),
        patch("argus.core.pipeline.ZoneMaskEngine"),
        patch("argus.core.pipeline.METRICS"),
    ):
        DetectionPipeline(camera_config=cam, alert_config=alert_cfg, node_id="edge-gpu-07")
    assert mock_grader.call_args.kwargs["node_id"] == "edge-gpu-07"


def test_shadow_runner_receives_preprocessed_appearance_frame_and_decision():
    cam, alert_cfg = _make_configs(
        person_filter=PersonFilterConfig(skip_frame_on_person=False),
    )
    pipeline = _build_pipeline(cam, alert_cfg)
    pipeline._frame_quality_assessor = MagicMock()
    pipeline._frame_quality_assessor.confidence_multiplier.return_value = 1.0
    shadow = MagicMock()
    pipeline._shadow_runner = shadow

    rng = np.random.default_rng(7)
    raw_frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    zone_frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    masked_frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    pipeline._zone_mask.apply.side_effect = lambda _f: zone_frame

    # Independent water leak triggers an alert while masked appearance is normal (0.12).
    wl = WaterLeakCandidate(
        track_id=5, leak_type="pooling", bbox=(80, 90, 40, 30), centroid=(100.0, 105.0),
        area_px=1200, growth_area_px=300, mean_absdiff=45.0, mean_signed_delta=-35.0,
        first_seen_ts=1.0, last_seen_ts=3.0, seen_frames=6, persistence_seconds=2.0,
        vertical_extent_px=30.0, vertical_aspect=0.75, score=0.88,
    )
    pipeline._water_leak = MagicMock()
    pipeline._water_leak.process.return_value = WaterLeakResult(
        ready=True, has_detection=True, score=0.88,
        anomaly_map=np.ones((480, 640), dtype=np.float32) * 0.88,
        candidates=[wl], active_tracks=[wl], changed_fraction=0.01,
    )
    pipeline._evaluate_zones = MagicMock(return_value=_make_alert("ALT-wl", "default"))

    detection = ObjectDetectionResult(has_persons=True, masked_frame=masked_frame)
    initial_anom = AnomalyResult(anomaly_score=0.92, anomaly_map=None, is_anomalous=True, threshold=0.7)
    masked_anom = AnomalyResult(anomaly_score=0.12, anomaly_map=None, is_anomalous=False, threshold=0.7)

    with patch.object(pipeline, "_inference_executor") as executor:
        executor.submit.side_effect = _inline_futures(detection, initial_anom, masked_anom)
        pipeline.process_frame(_make_frame_data(frame=raw_frame))

    shadow.run_shadow.assert_called_once()
    kwargs = shadow.run_shadow.call_args.kwargs
    np.testing.assert_array_equal(kwargs["frame"], masked_frame)
    assert kwargs["production_score"] == pytest.approx(0.12)
    assert kwargs["production_alerted"] is False


def test_try_create_ensemble_safely_forwards_inference_backend_when_supported(tmp_path):
    cam, alert_cfg = _make_configs(
        anomaly=AnomalyConfig(threshold=0.7, inference_backend="torch-cuda"),
    )
    pipeline = _build_pipeline(cam, alert_cfg)
    p1 = tmp_path / "m1.pt"
    p2 = tmp_path / "m2.pt"
    p1.write_bytes(b"1")
    p2.write_bytes(b"2")
    pipeline._database = MagicMock()

    @dataclass
    class _CfgWithBackend:
        model_paths: list[str]
        method: str = "mean"
        weights: list[float] | None = None
        image_size: tuple[int, int] = (256, 256)
        threshold: float = 0.7
        bayesian_prior: float = 0.01
        dynamic_fpr_weighting: bool = False
        inference_backend: str = "auto"

    captured_cfg = {}

    class _FakeEnsemble:
        def __init__(self, cfg):
            captured_cfg["cfg"] = cfg
            self.model_count = 2

        def load(self):
            return True

    fake_registry = MagicMock()
    fake_registry.get_runtime_approved_production.return_value = [
        SimpleNamespace(model_path=str(p1)),
        SimpleNamespace(model_path=str(p2)),
    ]

    with (
        patch("argus.core.pipeline.find_all_models", return_value=[p1, p2]),
        patch("argus.storage.model_registry.ModelRegistry", return_value=fake_registry),
        patch("argus.anomaly.ensemble.EnsembleConfig", _CfgWithBackend),
        patch("argus.anomaly.ensemble.DetectorEnsemble", _FakeEnsemble),
    ):
        ens = pipeline._try_create_ensemble(cam, p1)
    assert ens is not None
    assert captured_cfg["cfg"].inference_backend == "torch-cuda"


# ---------------------------------------------------------------------------
# Bug 7: update_thresholds(temporal_changed=True) heartbeat cap + sync
# ---------------------------------------------------------------------------


def test_update_thresholds_temporal_caps_heartbeat_and_syncs_trackers():
    cam, alert_cfg = _make_configs(
        mog2=MOG2Config(history=500, heartbeat_frames=100),  # 100 / 10 fps = 10.0s raw
        simplex=SimplexConfig(enabled=True),
    )
    pipeline = _build_pipeline(cam, alert_cfg)
    pipeline._alert_grader = AlertGrader(alert_cfg)
    pipeline._simplex = SimplexDetector(max_gap_seconds=10.0)
    pipeline._physics_tracker = TemporalAnomalyTracker(
        stationary_suppress_enabled=True,
        stationary_suppress_after_s=10.0,
    )

    alert_cfg.temporal.max_gap_seconds = 6.0
    alert_cfg.temporal.stationary_suppress_enabled = False
    alert_cfg.temporal.stationary_suppress_after_s = 25.0

    applied = pipeline.update_thresholds(temporal_changed=True)

    assert applied["temporal"] is True
    # min(raw=10.0, 6.0 * 0.8=4.8) == 4.8
    assert pipeline._heartbeat_seconds == pytest.approx(4.8)
    assert pipeline._low_light_heartbeat_seconds == pytest.approx(3.0)
    assert pipeline._incident_association_max_gap_seconds == pytest.approx(6.0)
    assert pipeline._simplex._max_gap_seconds == pytest.approx(6.0)
    assert pipeline._physics_tracker._stationary_suppress_enabled is False
    assert pipeline._physics_tracker._stationary_suppress_after_s == pytest.approx(25.0)


# ---------------------------------------------------------------------------
# Bug 8: SceneGuard NaN / singular / reflected / horizon homography fail-closed
# ---------------------------------------------------------------------------


def _scene_frame() -> np.ndarray:
    rng = np.random.default_rng(11)
    frame = np.full((240, 320, 3), 40, dtype=np.uint8)
    for _ in range(120):
        x = int(rng.integers(10, 310))
        y = int(rng.integers(10, 230))
        c = tuple(int(v) for v in rng.integers(80, 250, 3))
        cv2.circle(frame, (x, y), int(rng.integers(2, 7)), c, -1)
    return frame


@pytest.mark.parametrize(
    "bad_h",
    [
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]),  # H[2,2] == 0
        np.array([[1.0, 0.0, np.nan], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),  # NaN entry
        np.array([[-1.0, 0.0, 320.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),  # reflection det < 0
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.01, 0.0, 1.0]]),  # corner behind horizon
    ],
)
def test_scene_guard_rejects_degenerate_and_nan_homographies(bad_h, monkeypatch):
    ref = _scene_frame()
    guard = SceneGuard(ref, consecutive_matches=1)
    monkeypatch.setattr(
        guard,
        "_find_homography",
        lambda src, _dst: (bad_h.copy(), np.ones((len(src), 1), dtype=np.uint8), "test"),
    )
    result = guard.evaluate(ref)
    assert result.state is SceneState.UNKNOWN
    assert result.usable is False


def test_scene_guard_nan_transform_metric_never_passes_unreasonable_check():
    ref = _scene_frame()
    guard = SceneGuard(ref, consecutive_matches=1)
    reason = guard._unreasonable_transform_reason(
        shift_px=float("nan"),
        rotation_deg=0.0,
        scale_delta=0.0,
        anisotropy=1.0,
        perspective=0.0,
        overlap_ratio=1.0,
    )
    assert reason is not None

    with patch.object(
        SceneGuard,
        "_reprojection_error",
        return_value=float("nan"),
    ):
        result = guard.evaluate(ref)
    assert result.state is SceneState.UNKNOWN
    assert result.usable is False


# ---------------------------------------------------------------------------
# Bug 9: Recovered fast projectiles survive appearance suppression & ML failure
# ---------------------------------------------------------------------------


def _recovered_projectile_result() -> FastMotionResult:
    cand = FastMotionCandidate(
        bbox=(40, 40, 60, 60),
        centroid=(50.0, 50.0),
        area_px=400,
        streak_length_px=20.0,
        confidence=0.60,
        track_id=-1,
        trajectory=[(100.0, 10.0, 50.0), (100.033, 30.0, 50.0), (100.066, 50.0, 50.0)],
        recovery_origin="three_points",
    )
    return FastMotionResult(
        has_detection=True,
        candidates=[cand],
        anomaly_map=np.ones((480, 640), dtype=np.float32),
        max_confidence=0.60,
    )


def test_recovered_fast_projectile_survives_classifier_suppression():
    cam, alert_cfg = _make_configs(
        fast_motion=FastMotionConfig(enabled=True, required_resolution=(640, 480)),
    )
    pipeline = _build_pipeline(cam, alert_cfg)
    pipeline._fast_motion = MagicMock()
    pipeline._fast_motion.process.return_value = FastMotionResult(has_detection=False)
    recovered_res = _recovered_projectile_result()
    recovery = MagicMock()
    recovery.observe.return_value = [{"id": 1}]
    recovery.as_result.return_value = recovered_res
    pipeline._fast_recovery = recovery

    # Suppress appearance anomaly via classifier ("shadow")
    amap = np.zeros((160, 160), dtype=np.float32)
    amap[88:113, 88:113] = 0.9
    pipeline._classifier = MagicMock()
    pipeline._classifier.vocabulary = ["shadow"]
    pipeline._classifier.classify_with_evidence.return_value = {
        "label": "shadow", "confidence": 0.99, "bbox": [352, 264, 452, 339],
    }
    pipeline._classifier_min_score = 0.0
    pipeline._classifier_suppress = {"shadow"}
    pipeline._classifier_high_risk = set()
    pipeline._classifier_low_risk = set()

    proj_alert = _make_alert("ALT-rec-proj", "default")
    proj_alert.detection_type = DetectionType.PROJECTILE
    pipeline._evaluate_zones = MagicMock(return_value=proj_alert)

    with patch.object(pipeline, "_inference_executor") as executor:
        executor.submit.side_effect = _inline_futures(
            ObjectDetectionResult(has_persons=False),
            AnomalyResult(anomaly_score=0.95, anomaly_map=amap, is_anomalous=True, threshold=0.7),
        )
        result = pipeline.process_frame(_make_frame_data())

    assert result is proj_alert
    pipeline._evaluate_zones.assert_called_once()
    assert pipeline._evaluate_zones.call_args.kwargs["recovered_projectiles"] is not None


def test_recovered_fast_projectile_survives_appearance_detection_failure():
    cam, alert_cfg = _make_configs(
        fast_motion=FastMotionConfig(enabled=True, required_resolution=(640, 480)),
    )
    pipeline = _build_pipeline(cam, alert_cfg)
    pipeline._fast_motion = MagicMock()
    pipeline._fast_motion.process.return_value = FastMotionResult(has_detection=False)
    recovered_res = _recovered_projectile_result()
    recovery = MagicMock()
    recovery.observe.return_value = [{"id": 1}]
    recovery.as_result.return_value = recovered_res
    pipeline._fast_recovery = recovery

    proj_alert = _make_alert("ALT-rec-ml-fail", "default")
    proj_alert.detection_type = DetectionType.PROJECTILE
    pipeline._evaluate_zones = MagicMock(return_value=proj_alert)

    with patch.object(pipeline, "_inference_executor") as executor:
        executor.submit.side_effect = _inline_futures(
            ObjectDetectionResult(has_persons=False),
            AnomalyResult(
                anomaly_score=0.0,
                anomaly_map=None,
                is_anomalous=False,
                threshold=0.7,
                detection_failed=True,
            ),
        )
        result = pipeline.process_frame(_make_frame_data())

    assert result is proj_alert


# ---------------------------------------------------------------------------
# Bug 10: Resolution-change crash guards (MOG2, FastMotion, ZoneMask)
# ---------------------------------------------------------------------------


def test_mog2_resolution_change_and_reset_clears_stabilization_state():
    pf = MOG2PreFilter(enable_stabilization=True)
    f1 = np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    f2 = np.random.default_rng(2).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    pf.process(f1)
    assert pf._prev_gray is not None and pf._hanning is not None
    # Changing aspect/resolution must not crash phaseCorrelate
    f3 = np.random.default_rng(3).integers(0, 255, (240, 160, 3), dtype=np.uint8)
    pf.process(f3)
    pf.process(f2)
    pf.reset()
    assert pf._prev_gray is None
    assert pf._hanning is None


def test_fast_motion_resolution_change_without_scale_normalization():
    det = FastMotionDetector(process_width=960)
    assert det._normalize_scale is False
    f1 = np.zeros((480, 640, 3), dtype=np.uint8)
    f2 = np.zeros((240, 320, 3), dtype=np.uint8)
    assert det.process(f1, timestamp=1.0).has_detection is False
    assert det.process(f2, timestamp=1.1).has_detection is False
    f2_moved = f2.copy()
    f2_moved[100:110, 120:130] = 255
    assert det.process(f2_moved, timestamp=1.2).has_detection is True


def test_zone_mask_resolution_mismatch_resizes_cleanly():
    zone = ZoneConfig(
        zone_id="exc",
        name="Exclude",
        zone_type="exclude",
        polygon=[(0, 0), (320, 0), (320, 240), (0, 240)],
    )
    engine = ZoneMaskEngine(zones=[zone], frame_height=480, frame_width=640)
    small = np.full((240, 320, 3), 200, dtype=np.uint8)
    masked = engine.apply(small)
    assert masked.shape == small.shape
    assert masked[50, 50, 0] == 0
    assert masked[200, 250, 0] == 200


# ---------------------------------------------------------------------------
# Bug 11: P2 Fixes
# ---------------------------------------------------------------------------


def test_temporal_tracker_reads_area_and_does_not_suppress_unmatched_track():
    tracker = TemporalAnomalyTracker(
        max_gap_frames=5,
        stationary_suppress_enabled=True,
        stationary_suppress_after_s=5.0,
    )
    region = AnomalyRegion(
        x=90, y=190, width=20, height=30, area=600,
        centroid_x=100.0, centroid_y=200.0, max_score=0.9, mean_score=0.8,
    )
    r1 = tracker.update([region], frame_number=1, timestamp=100.0)
    assert r1.active_tracks[0].area_px == 600
    assert r1.active_tracks[0].suppressed is False

    # Track is NOT matched on frames 2 and 3 even after 20s elapsed:
    # stationary suppression must NOT advance on missed observations.
    r2 = tracker.update([], frame_number=2, timestamp=110.0)
    r3 = tracker.update([], frame_number=3, timestamp=120.0)
    assert r2.active_tracks[0].suppressed is False
    assert r3.active_tracks[0].suppressed is False


def test_zone_mask_cache_thread_safety():
    pipeline = _build_pipeline()
    polygon = [(0, 0), (100, 0), (100, 100), (0, 100)]
    zone = ZoneConfig(zone_id="z1", name="Z1", polygon=polygon)
    errors: list[Exception] = []

    def reader():
        try:
            for i in range(100):
                pipeline._get_zone_polygon_mask(
                    f"z{i % 5}",
                    polygon,
                    (120, 160),
                    source_shape=(480, 640),
                )
        except Exception as exc:
            errors.append(exc)

    def writer():
        try:
            for _ in range(100):
                pipeline.update_zones([zone])
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=reader), threading.Thread(target=writer)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_material_glint_guards_missing_and_mismatched_reference_or_mask():
    mask = np.ones((480, 640), dtype=bool)
    regions = MaterialGlassMask("cam", mask, coarse_mask=mask)
    mg = MaterialGlint(regions)

    wrong_frame = np.zeros((200, 240, 3), dtype=np.uint8)
    assert mg.observations(wrong_frame, [{"bbox": [10, 10, 20, 20], "centroid": [15, 15]}]) == {}

    frame = np.full((480, 640, 3), 100, dtype=np.uint8)
    box = [40, 40, 48, 48]
    cand = {"bbox": box, "centroid": [44, 44], "selected": True}
    obs = mg.observations(frame, [cand])
    route = regions.route(box, frame.shape)
    alert = {
        "boxes": [box],
        "objects": [{
            "class_name": "fast_projectile",
            "track_id": 1,
            "bbox": box,
            "object_safety_alert_contributed": False,
            "speed_px_per_sec": 100.0,
            "trajectory_points": [{"t": 1.0, "x": 44.0, "y": 44.0}],
        }],
    }
    res_none = mg.review(alert, [route], 1, 1.0, frame, None, obs, [])
    assert res_none["keep"] is True and res_none["reason"] == "missing_reference"

    res_shape = mg.review(alert, [route], 1, 1.0, frame, wrong_frame, obs, [])
    assert res_shape["keep"] is True and res_shape["reason"] == "missing_reference"


def test_pane_detection_guards_zero_denom_clips_and_skips_invalid_panes():
    # Degenerate quad where current and opposite share y-coordinates
    degenerate_quad = np.array(
        [[10.0, 50.0], [50.0, 50.0], [50.0, 50.0], [10.0, 50.0]],
        dtype=np.float32,
    )
    lines = np.array([[10.0, 10.0, 50.0, 10.0]], dtype=np.float32)
    out = _extend_partial(degenerate_quad, lines, row_height=100.0)
    assert np.all(np.isfinite(out))

    # consensus: one valid slightly-out-of-bounds quad + one degenerate zero-area quad
    slightly_oob = np.array(
        [[-0.001, 0.1], [0.4, 0.1], [0.4, 0.6], [-0.001, 0.6]],
        dtype=np.float32,
    )
    degenerate = np.array(
        [[0.7, 0.7], [0.7, 0.7], [0.7, 0.7], [0.7, 0.7]],
        dtype=np.float32,
    )
    regions = consensus("cam-1", (1920, 1080), [[slightly_oob, degenerate]] * 3)
    assert regions is not None
    assert len(regions.regions) == 1
    for x, y in regions.regions[0].polygon:
        assert 0.0 <= x <= 1.0
        assert 0.0 <= y <= 1.0


def test_global_pipeline_mode_guard_rolls_back_on_partial_enter_failure():
    class _PartialFailManager:
        def __init__(self):
            self.modes = {
                "cam_a": PipelineMode.ACTIVE,
                "cam_b": PipelineMode.LEARNING,
                "cam_c": PipelineMode.MAINTENANCE,
            }

        def list_camera_ids(self):
            return ["cam_a", "cam_b", "cam_c"]

        def get_pipeline_mode(self, cid):
            return self.modes[cid].value

        def set_pipeline_mode(self, cid, mode):
            if cid == "cam_b" and mode == PipelineMode.TRAINING:
                raise RuntimeError("cam_b switch failed")
            self.modes[cid] = mode
            return True

    mgr = _PartialFailManager()
    with pytest.raises(RuntimeError, match="cam_b switch failed"):
        with GlobalPipelineModeGuard(mgr, PipelineMode.TRAINING):
            pass
    # cam_a was switched before cam_b failed; it MUST be rolled back to ACTIVE!
    assert mgr.modes["cam_a"] == PipelineMode.ACTIVE
    assert mgr.modes["cam_b"] == PipelineMode.LEARNING
    assert mgr.modes["cam_c"] == PipelineMode.MAINTENANCE


def test_frame_quality_clamps_exp_and_guards_nonpositive_blur_threshold():
    checkerboard = np.zeros((100, 100), dtype=np.uint8)
    checkerboard[::2, ::2] = 255
    checkerboard[1::2, 1::2] = 255

    for threshold in (0.0, -5.0, 50.0, 1e6):
        assessor = FrameQualityAssessor(blur_threshold=threshold)
        score = assessor.assess(checkerboard)
        assert math.isfinite(score.blur_score)
        assert math.isfinite(score.noise_score)
        assert 0.0 <= score.overall_score <= 1.0


def test_drift_alert_fires_immediately_after_boot_before_cooldown():
    cam, alert_cfg = _make_configs(
        drift=DriftConfig(enabled=True, cooldown_minutes=30),
    )
    on_drift = MagicMock()
    pipeline = _build_pipeline(cam, alert_cfg, on_drift=on_drift)
    pipeline._drift_reference_ready = True
    pipeline._drift_detector = MagicMock()
    pipeline._drift_detector.get_status.return_value = SimpleNamespace(
        is_drifted=True,
        p_value=0.001,
        ks_statistic=0.5,
        reference_mean=0.1,
        current_mean=0.6,
        samples_collected=500,
    )

    # Only 10 seconds after OS boot (< 1800s cooldown) -> first alert MUST still fire!
    with patch("argus.core.pipeline.time.monotonic", side_effect=[10.0, 15.0, 1820.0]):
        pipeline._feed_drift_score(0.6, "audit_cam")
        assert on_drift.call_count == 1

        # 5 seconds later -> suppressed by 30-min cooldown
        pipeline._feed_drift_score(0.6, "audit_cam")
        assert on_drift.call_count == 1

        # After cooldown elapses -> fires again
        pipeline._feed_drift_score(0.6, "audit_cam")
        assert on_drift.call_count == 2
