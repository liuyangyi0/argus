"""Phase 3 swarm regression tests for core-pipeline P2 fixes."""

from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from argus.anomaly.detector import AnomalyResult, DetectorStatus
from argus.capture.camera import FrameData
from argus.config.schema import (
    AlertConfig,
    CameraConfig,
    MOG2Config,
    PersonFilterConfig,
    RingBufferConfig,
    SceneGuardConfig,
)
from argus.core.degradation import (
    DegradationState,
    DegradationStateMachine,
    GlobalDegradationManager,
)
from argus.core.diagnostics import DiagnosticsBuffer, FrameScoreRecord
from argus.core.health import HealthMonitor
from argus.core.inference_queue import InferenceQueue
from argus.core.pipeline import (
    DetectionPipeline,
    PipelineMode,
    PreparedAnomalyModelRelease,
)
from argus.core.pipeline_mode_guard import GlobalPipelineModeGuard, PipelineModeGuard
from argus.person.detector import ObjectDetectionResult
from argus.prefilter.mog2 import PreFilterResult


def _make_frame(val: int = 128, h: int = 120, w: int = 160) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


def _make_frame_data(frame_number: int = 1, frame: np.ndarray | None = None) -> FrameData:
    arr = frame if frame is not None else _make_frame()
    return FrameData(
        frame=arr,
        timestamp=time.time(),
        frame_number=frame_number,
        camera_id="cam_test",
        resolution=(arr.shape[1], arr.shape[0]),
    )


def _make_pipeline(**cam_overrides) -> DetectionPipeline:
    defaults = dict(
        camera_id="cam_test",
        name="cam_test",
        source="0",
        protocol="file",
        fps_target=10,
        resolution=(160, 120),
        scene_guard=SceneGuardConfig(enabled=False),
        mog2=MOG2Config(history=100, heartbeat_frames=10),
        ring_buffer=RingBufferConfig(enabled=False),
        person_filter=PersonFilterConfig(skip_frame_on_person=True),
    )
    defaults.update(cam_overrides)
    cam_cfg = CameraConfig(**defaults)
    pipeline = DetectionPipeline(
        cam_cfg,
        AlertConfig(),
        auto_discover_model=False,
    )
    pipeline._mode = PipelineMode.ACTIVE
    pipeline._learning_start_time = None
    pipeline._prefilter.process = MagicMock(
        return_value=PreFilterResult(has_change=True, change_ratio=0.1)
    )
    pipeline._object_detector.detect = MagicMock(
        return_value=ObjectDetectionResult(filter_available=True)
    )
    pipeline._anomaly_detector.get_status = MagicMock(
        return_value=DetectorStatus(
            mode="anomalib",
            model_path=None,
            model_loaded=True,
            threshold=0.5,
            ssim_calibration_progress=1.0,
            ssim_calibrated=True,
            ssim_noise_floor=0.05,
        )
    )
    return pipeline


# ---------------------------------------------------------------------------
# P2 #1: GlobalDegradationManager & DegradationStateMachine
# ---------------------------------------------------------------------------


def test_degradation_report_missing_kwargs_does_not_raise_key_error():
    mgr = GlobalDegradationManager()
    event_id = mgr.report("rtsp_broken", camera_id="cam-1")
    active = mgr.get_active()
    assert len(active) == 1
    assert active[0]["event_id"] == event_id
    assert "cam-1" in active[0]["title"]
    assert "{n}" in active[0]["action"]
    assert "{max}" in active[0]["action"]
    assert "{t}" in active[0]["action"]


def test_degradation_report_replacement_resolves_and_broadcasts_order():
    events_sent: list[dict] = []
    ws = MagicMock()
    ws.broadcast.side_effect = lambda *, topic, data: events_sent.append(data)
    mgr = GlobalDegradationManager(ws_manager=ws)

    ev1 = mgr.report("rtsp_broken", camera_id="cam-1", camera="cam-1", n=1, max=10, t=5)
    ev2 = mgr.report("rtsp_broken", camera_id="cam-1", camera="cam-1", n=2, max=10, t=10)

    assert ev1 != ev2
    assert len(mgr.get_active()) == 1
    assert mgr.get_active()[0]["event_id"] == ev2

    history = {e["event_id"]: e for e in mgr.get_history()}
    assert history[ev1]["resolved_at"] is not None
    assert history[ev2]["resolved_at"] is None

    assert [m["type"] for m in events_sent] == [
        "degradation.new",
        "degradation.resolved",
        "degradation.new",
    ]
    assert events_sent[1]["event_id"] == ev1
    assert events_sent[2]["event"]["event_id"] == ev2


def test_degradation_state_machine_reset_is_safe():
    sm = DegradationStateMachine("cam-1")
    sm.transition(DegradationState.DEGRADED_DETECTOR, "detector_down")
    assert sm.state == DegradationState.DEGRADED_DETECTOR
    sm.reset()
    assert sm.state == DegradationState.NOMINAL
    assert sm.get_recent_events()[-1].reason == "manual_reset"
    # Second reset when already NOMINAL is a no-op
    count_before = len(sm.get_recent_events())
    sm.reset()
    assert len(sm.get_recent_events()) == count_before


# ---------------------------------------------------------------------------
# P2 #2: HealthMonitor thread safety & removed camera degradation cleanup
# ---------------------------------------------------------------------------


def test_health_monitor_concurrent_updates_and_retain():
    degradation_mgr = GlobalDegradationManager()
    monitor = HealthMonitor(degradation_manager=degradation_mgr)
    errors: list[BaseException] = []

    def writer(worker_idx: int) -> None:
        try:
            for i in range(60):
                cam_id = f"cam-{worker_idx}-{i % 3}"
                monitor.update_camera(cam_id, connected=(i % 2 == 0))
                monitor.record_alert()
                if i % 10 == 0:
                    monitor.retain_cameras([f"cam-{worker_idx}-0", f"cam-{worker_idx}-1"])
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(120):
                snap = monitor.get_health()
                assert snap.total_alerts >= 0
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [
        threading.Thread(target=writer, args=(0,)),
        threading.Thread(target=writer, args=(1,)),
        threading.Thread(target=reader),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert errors == []


def test_health_monitor_retain_cameras_resolves_removed_offline_degradation():
    degradation_mgr = GlobalDegradationManager()
    monitor = HealthMonitor(degradation_manager=degradation_mgr)

    monitor.update_camera("cam_keep", connected=True)
    monitor.update_camera("cam_del", connected=True)
    monitor.update_camera("cam_del", connected=False, reconnect_count=1, error="eof")

    active_before = degradation_mgr.get_active()
    assert any(
        e["category"] == "rtsp_broken" and e["camera_id"] == "cam_del"
        for e in active_before
    )

    monitor.retain_cameras(["cam_keep"])

    active_after = degradation_mgr.get_active()
    assert not any(e["camera_id"] == "cam_del" for e in active_after)
    assert [c.camera_id for c in monitor.get_health().cameras] == ["cam_keep"]


# ---------------------------------------------------------------------------
# P2 #3: DiagnosticsBuffer.evaluate_threshold non-finite & negative scores
# ---------------------------------------------------------------------------


def test_diagnostics_evaluate_threshold_sanitizes_nonfinite_and_negative_scores():
    buf = DiagnosticsBuffer()
    scores = [float("nan"), float("inf"), float("-inf"), -2.5, -0.5, 0.25, 0.85, 1.5]
    for idx, score in enumerate(scores, start=1):
        buf.append_score(
            FrameScoreRecord(
                frame_number=idx,
                timestamp=float(idx),
                anomaly_score=score,
                was_alert=False,
            )
        )

    result = buf.evaluate_threshold(0.5)
    assert result["total_frames"] == len(scores)
    assert result["would_alert_count"] == 2  # 0.85 and 1.5 only
    buckets = result["score_distribution"]
    assert len(buckets) == 10
    assert sum(buckets) == 5  # only finite values bucketed
    assert buckets[0] == 2  # -2.5 and -0.5 clamped into bucket 0
    assert buckets[2] == 1  # 0.25
    assert buckets[8] == 1  # 0.85
    assert buckets[9] == 1  # 1.5 clamped into bucket 9 (no negatives leaked here)


# ---------------------------------------------------------------------------
# P2 #4: InferenceQueue stop timeout prevents zombie worker double-loop
# ---------------------------------------------------------------------------


def test_inference_queue_stop_timeout_prevents_zombie_restart():
    entered = threading.Event()
    release = threading.Event()
    active_calls = 0
    max_concurrent = 0
    lock = threading.Lock()

    def slow_predict(frame: np.ndarray) -> float:
        nonlocal active_calls, max_concurrent
        with lock:
            active_calls += 1
            max_concurrent = max(max_concurrent, active_calls)
        entered.set()
        release.wait(timeout=5.0)
        with lock:
            active_calls -= 1
        return float(frame.mean())

    queue = InferenceQueue(predict_fn=slow_predict, max_batch_size=2, max_wait_ms=5.0)
    queue.start()
    try:
        fut = queue.submit("cam-1", _make_frame(10))
        assert entered.wait(timeout=2.0)

        # Stop times out while slow_predict is still blocked
        queue.stop(timeout=0.05)

        # Restarting while the old worker is still alive must be rejected
        with pytest.raises(RuntimeError, match="still running"):
            queue.start()

        # Unblock the old worker; it must terminate on its own private stop_event
        release.set()
        assert fut.result(timeout=2.0) == pytest.approx(10.0)
        assert queue._thread is not None
        queue._thread.join(timeout=2.0)
        assert not queue._thread.is_alive()
        assert max_concurrent == 1

        # Once the old worker has terminated, start() succeeds cleanly again
        queue.start()
        fut2 = queue.submit("cam-1", _make_frame(20))
        assert fut2.result(timeout=2.0) == pytest.approx(20.0)
    finally:
        release.set()
        queue.stop(timeout=2.0)


# ---------------------------------------------------------------------------
# P2 #5: pipeline.py segmenter t_seg, managed scene state rollback, NaN zone score
# ---------------------------------------------------------------------------


def test_pipeline_segmenter_import_error_does_not_raise_unbound_t_seg(monkeypatch):
    pipeline = _make_pipeline()
    pipeline._segmenter = MagicMock()
    pipeline._segmenter_min_score = 0.5
    pipeline._anomaly_detector.predict = MagicMock(
        return_value=AnomalyResult(
            anomaly_score=0.95,
            is_anomalous=True,
            anomaly_map=np.full((16, 16), 0.95, dtype=np.float32),
            threshold=0.5,
        )
    )
    # Break `from argus.anomaly.segmenter import extract_peak_points`
    monkeypatch.setitem(sys.modules, "argus.anomaly.segmenter", SimpleNamespace())

    result = None
    for frame_num in range(1, 6):
        result = pipeline.process_frame(_make_frame_data(frame_number=frame_num))
        if result is not None:
            break
    assert result is not None
    assert pipeline._segmenter_consecutive_failures >= 1
    assert "segmenter" in pipeline._auxiliary_errors


def test_pipeline_model_release_snapshot_restores_managed_scene_state(tmp_path, monkeypatch):
    old_path = tmp_path / "old.pt"
    new_path = tmp_path / "new.pt"
    old_path.write_bytes(b"old")
    new_path.write_bytes(b"new")
    old_det, new_det = object(), object()

    pipeline = DetectionPipeline.__new__(DetectionPipeline)
    pipeline.camera_config = SimpleNamespace(camera_id="cam-1")
    pipeline._scene_processing_lock = threading.RLock()
    pipeline._anomaly_detector = old_det
    pipeline._anomaly_model_path = old_path
    pipeline._model_version_id = "v1"
    pipeline._model_artifact_sha256 = "a" * 64
    pipeline._scene_guard = SimpleNamespace(require_reconfirmation=MagicMock())
    pipeline._scene_guard_reference_frame = None
    pipeline._scene_guard_reference_error = None
    pipeline._scene_guard_runtime_error = None
    pipeline._scene_guard_last_usable = True
    pipeline._scene_guard_profile_id = "prof-v1"
    pipeline._scene_sensitive_rois = []
    pipeline._candidate_model_temporal = None
    pipeline._managed_scene_reference_metadata = {"profile": "v1", "author": "ops"}
    pipeline._managed_scene_evidence = {"profile_id": "prof-v1", "observed_monotonic": 12.5}
    pipeline._reset_scene_sensitive_state = MagicMock()

    monkeypatch.setattr("argus.core.pipeline.runtime_artifact_sha256", lambda _p: "b" * 64)
    swap = PreparedAnomalyModelRelease(
        owner_id=id(pipeline),
        target_detector=new_det,
        target_path=new_path,
        target_version="v2",
        target_artifact_sha256="b" * 64,
        target_scene_profile_id="prof-v2",
        previous_detector=old_det,
        previous_path=old_path,
        previous_version="v1",
        previous_artifact_sha256="a" * 64,
    )

    # Case 1: commit fails during revalidation -> snapshot restores metadata & evidence
    def fail_on_v2():
        if pipeline._model_version_id == "v2":
            pipeline._managed_scene_reference_metadata = {"profile": "v2"}
            pipeline._managed_scene_evidence = {"profile_id": "prof-v2"}
            raise RuntimeError("v2 revalidation failed")

    pipeline._revalidate_scene_guard_reference = fail_on_v2
    with pytest.raises(RuntimeError, match="v2 revalidation failed"):
        pipeline.commit_anomaly_model_release(swap)

    assert pipeline._managed_scene_reference_metadata == {"profile": "v1", "author": "ops"}
    assert pipeline._managed_scene_evidence == {"profile_id": "prof-v1", "observed_monotonic": 12.5}

    # Case 2: rollback revalidation fails -> stale managed evidence must be cleared
    swap2 = PreparedAnomalyModelRelease(
        owner_id=id(pipeline),
        target_detector=new_det,
        target_path=new_path,
        target_version="v2",
        target_artifact_sha256="b" * 64,
        target_scene_profile_id="prof-v2",
        previous_detector=old_det,
        previous_path=old_path,
        previous_version="v1",
        previous_artifact_sha256="a" * 64,
    )
    pipeline._revalidate_scene_guard_reference = MagicMock(
        side_effect=OSError("disk unavailable")
    )
    with pytest.raises(OSError, match="disk unavailable"):
        pipeline.commit_anomaly_model_release(swap2)

    assert pipeline._managed_scene_evidence is None
    assert pipeline._scene_guard_last_usable is False


def test_pipeline_compute_zone_score_ignores_nan_and_inf():
    pipeline = _make_pipeline()
    polygon = [(0, 0), (100, 0), (100, 100), (0, 100)]

    amap = np.full((100, 100), 0.2, dtype=np.float32)
    amap[10, 10] = float("nan")
    amap[20, 20] = float("inf")
    amap[30, 30] = float("-inf")
    amap[40, 40] = 0.72
    assert pipeline._compute_zone_score(amap, "z1", polygon, (100, 100, 3)) == pytest.approx(0.72)

    all_nonfinite = np.full((100, 100), float("nan"), dtype=np.float32)
    all_nonfinite[0, 0] = float("inf")
    assert pipeline._compute_zone_score(all_nonfinite, "z1", polygon, (100, 100, 3)) == 0.0


# ---------------------------------------------------------------------------
# P2 #6: PipelineModeGuard & GlobalPipelineModeGuard overlapping refcount
# ---------------------------------------------------------------------------


class _FakeModeManager:
    def __init__(self, modes: dict[str, PipelineMode]) -> None:
        self._modes = dict(modes)

    def get_pipeline_mode(self, camera_id: str) -> str | None:
        m = self._modes.get(camera_id)
        return m.value if m is not None else None

    def set_pipeline_mode(self, camera_id: str, mode: PipelineMode) -> bool:
        if camera_id not in self._modes:
            return False
        self._modes[camera_id] = mode
        return True

    def list_camera_ids(self) -> list[str]:
        return list(self._modes.keys())


def test_pipeline_mode_guard_overlapping_refcounting():
    mgr = _FakeModeManager({"cam1": PipelineMode.ACTIVE, "cam2": PipelineMode.ACTIVE})

    # Out-of-order overlap on the same camera
    g1 = PipelineModeGuard(mgr, "cam1", PipelineMode.COLLECTION)
    g2 = PipelineModeGuard(mgr, "cam1", PipelineMode.TRAINING)
    g1.__enter__()
    assert mgr.get_pipeline_mode("cam1") == PipelineMode.COLLECTION.value
    g2.__enter__()
    assert mgr.get_pipeline_mode("cam1") == PipelineMode.TRAINING.value

    # Exiting g1 first must keep cam1 in TRAINING (g2 still active)
    g1.__exit__(None, None, None)
    assert mgr.get_pipeline_mode("cam1") == PipelineMode.TRAINING.value

    # Exiting g2 finally restores base mode ACTIVE
    g2.__exit__(None, None, None)
    assert mgr.get_pipeline_mode("cam1") == PipelineMode.ACTIVE.value

    # Overlap between GlobalPipelineModeGuard and per-camera PipelineModeGuard
    gg = GlobalPipelineModeGuard(mgr, PipelineMode.TRAINING)
    pc = PipelineModeGuard(mgr, "cam1", PipelineMode.COLLECTION)
    gg.__enter__()
    assert mgr.get_pipeline_mode("cam1") == PipelineMode.TRAINING.value
    assert mgr.get_pipeline_mode("cam2") == PipelineMode.TRAINING.value
    pc.__enter__()
    assert mgr.get_pipeline_mode("cam1") == PipelineMode.COLLECTION.value

    # Global guard exits while cam1 guard is still active: cam2 -> ACTIVE, cam1 stays COLLECTION
    gg.__exit__(None, None, None)
    assert mgr.get_pipeline_mode("cam2") == PipelineMode.ACTIVE.value
    assert mgr.get_pipeline_mode("cam1") == PipelineMode.COLLECTION.value

    pc.__exit__(None, None, None)
    assert mgr.get_pipeline_mode("cam1") == PipelineMode.ACTIVE.value


# ---------------------------------------------------------------------------
# P2 #13: prefilter/fast_motion.py & prefilter/background_review.py
# ---------------------------------------------------------------------------


def test_fast_motion_topk_mask_and_thick_streak_and_nonmonotonic_ts():
    from argus.prefilter.fast_motion import FastMotionDetector

    # 1. Thick streak (area > max_area_px AND score_streak > max_scene_streak)
    # must trigger scene_streak / track break instead of being skipped and
    # allowing smaller candidates through.
    det = FastMotionDetector(
        process_width=200,
        diff_threshold=15,
        min_area_px=4,
        max_area_px=200,
        min_streak_length_px=4,
        min_confidence=0.2,
        max_motion_fraction=0.5,
        max_streak_frame_fraction=0.25,
        max_candidates_per_frame=1,
    )
    det.enable_candidate_review(0.1)
    bg = np.full((120, 200, 3), 20, dtype=np.uint8)
    det.process(bg, timestamp=1.0)

    # Create BOTH a valid small candidate AND a thick horizontal bar 80x10=800px
    # (> max_area_px=200 and > 0.25 * 200 = 50px streak).
    streak_frame = bg.copy()
    streak_frame[10:16, 10:18] = 240
    streak_frame[50:60, 40:120] = 240
    res_streak = det.process(streak_frame, timestamp=1.1)
    assert res_streak.scene_streak is True
    assert res_streak.candidates == []

    # 2. Top-K mask must exclude rejected components whose bbox overlaps/neighbors,
    # and non-monotonic / duplicate timestamps must not spike speed_px_per_sec.
    det2 = FastMotionDetector(
        process_width=200,
        diff_threshold=15,
        min_area_px=4,
        max_area_px=500,
        min_streak_length_px=4,
        min_confidence=0.2,
        max_motion_fraction=0.5,
        max_streak_frame_fraction=0.5,
        max_candidates_per_frame=1,
        fps_hint=30.0,
    )
    det2.process(bg, timestamp=10.0)
    f1 = bg.copy()
    # Two separate components: one brighter/larger (top-1), one dimmer/smaller (rejected by top-1)
    f1[20:28, 20:32] = 240
    f1[80:86, 140:148] = 80
    res1 = det2.process(f1, timestamp=10.1)
    assert len(res1.candidates) == 1
    assert res1.anomaly_map is not None
    # The rejected bottom-right component region must remain 0 in the accepted mask
    assert float(res1.anomaly_map[80:86, 140:148].max()) == 0.0
    prev_track_id = res1.candidates[0].track_id

    # Duplicate / backward timestamp must NOT divide by 1e-6 or link non-monotonic track
    f2 = bg.copy()
    f2[20:28, 35:47] = 240
    res2 = det2.process(f2, timestamp=10.1)  # duplicate timestamp
    assert len(res2.candidates) == 1
    assert res2.candidates[0].speed_px_per_sec < 1e4
    assert res2.candidates[0].track_id != prev_track_id


def test_background_review_shape_change_resets_cleanly():
    from argus.prefilter.background_review import BackgroundReview

    ref = np.full((80, 120, 3), 100, dtype=np.uint8)
    regions = MagicMock()
    review = BackgroundReview(regions=regions, reference=ref)

    # First valid observation populates previous
    review.observe(ref.copy(), [], index=1, timestamp=1.0, global_motion=False, protected=set())
    assert review.previous is not None

    # Frame with mismatched resolution resets cleanly instead of broadcasting ValueError
    resized = np.full((60, 100, 3), 100, dtype=np.uint8)
    review.observe(resized, [], index=2, timestamp=2.0, global_motion=False, protected=set())
    assert review.previous is None
    assert review.decisions == {}


# ---------------------------------------------------------------------------
# P2 #14: lightglue_matcher, person/detector, physics/calibration & trajectory,
#         imaging/fusion, sensors/fusion
# ---------------------------------------------------------------------------


def test_lightglue_restore_points_clamps_border_subpixel_and_rejects_oob():
    from argus.preprocessing.lightglue_matcher import LightGlueError, LightGlueMatcher

    original = np.zeros((1080, 1920, 3), dtype=np.uint8)
    processed = np.zeros((540, 960, 3), dtype=np.uint8)

    # Valid subpixel keypoint near the right/bottom border of processed image
    border_pts = np.array([[959.9, 539.9], [0.0, 0.0]], dtype=np.float64)
    restored = LightGlueMatcher._restore_points(border_pts, original, processed)
    assert restored.shape == (2, 2)
    assert 0.0 <= restored[0, 0] < 1920.0
    assert 0.0 <= restored[0, 1] < 1080.0
    assert restored[1, 0] == pytest.approx(0.5)
    assert restored[1, 1] == pytest.approx(0.5)

    # Truly out-of-bounds in processed space must still be rejected
    with pytest.raises(LightGlueError):
        LightGlueMatcher._restore_points(
            np.array([[960.0, 100.0]], dtype=np.float64),
            original,
            processed,
        )


def test_yolo_detect_batch_distinct_results_python_int_and_marks_success():
    from argus.person.detector import YOLOObjectDetector

    # 1. Unavailable detector must return distinct instances per frame
    det_unavail = YOLOObjectDetector(model_name="yolov8n.pt")
    det_unavail._ensure_model = MagicMock()
    det_unavail._available = False
    frames = [_make_frame(10), _make_frame(20)]
    res_unavail = det_unavail.detect_batch(frames)
    assert len(res_unavail) == 2
    assert res_unavail[0] is not res_unavail[1]
    assert res_unavail[0].filter_available is False

    # 2. Available detector marks inference success and produces Python ints
    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    fake_box = SimpleNamespace(
        xyxy=[_FakeTensor(np.array([10.2, 20.4, 50.8, 60.9], dtype=np.float32))],
        conf=[0.91],
        cls=[0],
        id=None,
    )
    fake_model = MagicMock()
    fake_model.predict.return_value = [SimpleNamespace(boxes=[fake_box])]

    det = YOLOObjectDetector(model_name="yolov8n.pt")
    det._ensure_model = MagicMock()
    det._available = True
    det._model = fake_model

    before_inferences = det.status.total_inferences
    batch_res = det.detect_batch([_make_frame(50)])
    assert len(batch_res) == 1
    assert det.status.total_inferences == before_inferences + 1
    obj = batch_res[0].objects[0]
    assert type(obj.x1) is int
    assert type(obj.y1) is int
    assert type(obj.x2) is int
    assert type(obj.y2) is int


def test_calibration_tool_add_frame_preserves_image_size_on_reject(monkeypatch):
    import cv2

    from argus.physics.calibration import CalibrationTool

    tool = CalibrationTool(camera_id="cam-cal", board_size=(3, 3), square_size_mm=50.0)

    # Rejected first frame must NOT lock _image_size
    monkeypatch.setattr(cv2, "findChessboardCorners", lambda *_a, **_k: (False, None))
    assert tool.add_frame(np.zeros((100, 120, 3), dtype=np.uint8)) is False
    assert tool._image_size is None
    assert tool.frame_count == 0

    # Accepted frame locks _image_size
    fake_corners = np.zeros((9, 1, 2), dtype=np.float32)
    monkeypatch.setattr(cv2, "findChessboardCorners", lambda *_a, **_k: (True, fake_corners))
    monkeypatch.setattr(cv2, "cornerSubPix", lambda _g, c, *_a, **_k: c)
    assert tool.add_frame(np.zeros((150, 200, 3), dtype=np.uint8)) is True
    assert tool._image_size == (200, 150)
    assert tool.frame_count == 1

    # Subsequent frame with different resolution is rejected cleanly
    assert tool.add_frame(np.zeros((240, 320, 3), dtype=np.uint8)) is False
    assert tool._image_size == (200, 150)
    assert tool.frame_count == 1


def test_trajectory_analyzer_preserves_t0_and_picks_downward_root():
    from argus.physics.trajectory import TrajectoryAnalyzer, TrajectoryPoint

    analyzer = TrajectoryAnalyzer(
        gravity_ms2=9.81,
        pool_surface_z_mm=0.0,
        min_points=5,
        use_drag_model=False,
    )
    t0 = 1_700_000_000.0
    # Launched from below pool_z (z0 = -100 mm) upward at vz = 9810 mm/s:
    # z(t) = -100 + 9810*t - 4905*t^2 -> roots at t1 ~= 0.0102s (upward) & t2 ~= 1.9898s (downward)
    rel_ts = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    points = [
        TrajectoryPoint(
            timestamp=t0 + dt,
            x_mm=100.0 + 500.0 * dt,
            y_mm=200.0 + 200.0 * dt,
            z_mm=-100.0 + 9810.0 * dt - 0.5 * 9810.0 * (dt**2),
        )
        for dt in rel_ts
    ]
    fit = analyzer.fit_trajectory(points)
    assert fit is not None
    assert fit.origin.timestamp == pytest.approx(t0, abs=1e-4)
    # Must select the downward impact crossing (~1.9898s), NOT upward exit (~0.0102s)
    assert fit.landing.timestamp == pytest.approx(t0 + 1.9898, abs=0.02)


def test_modality_fusion_dolp_none_when_omitted():
    from argus.imaging.fusion import ModalityFusion

    fusion = ModalityFusion(fusion_channels=3)
    vis = np.full((32, 32, 3), 120, dtype=np.uint8)
    fused = fusion.fuse(vis, dolp=None, nir=None)
    assert fused.dolp is None
    assert fused.nir is None


def test_sensor_fusion_active_signals_protects_authoritative_fields():
    from argus.sensors.fusion import SensorFusion

    fusion = SensorFusion(enabled=True)
    fusion.set_signal(
        "cam-1",
        "zone-a",
        multiplier=2.5,
        valid_for_s=60.0,
        sensor_type="pressure",
        metadata={
            "camera_id": "spoofed",
            "zone_id": "spoofed",
            "multiplier": 999.0,
            "remaining_s": -99.0,
            "sensor_type": "spoofed",
            "custom_tag": "preserved",
        },
    )
    signals = fusion.active_signals()
    assert len(signals) == 1
    sig = signals[0]
    assert sig["camera_id"] == "cam-1"
    assert sig["zone_id"] == "zone-a"
    assert sig["multiplier"] == 2.5
    assert sig["remaining_s"] > 0
    assert sig["sensor_type"] == "pressure"
    assert sig["custom_tag"] == "preserved"


# ---------------------------------------------------------------------------
# P2 #7: core/task_execution.py IsolatedTaskWorker locking & cancellation
# ---------------------------------------------------------------------------


def test_isolated_task_worker_fail_and_infer_cancellation_locking():
    from argus.core.task_execution import IsolatedTaskWorker, TaskExecutionError

    # 1. _fail() under lock preserves state == "stopped" when _cancelled is set
    w1 = IsolatedTaskWorker.__new__(IsolatedTaskWorker)
    w1._lock = threading.RLock()
    w1._operation_lock = threading.Lock()
    w1._cancelled = threading.Event()
    w1._state = "running"
    w1._reason = None
    w1._provider = "classical-cpu"
    w1._process = None
    w1._connection = None
    w1._child_connection = None
    w1._memory = None
    w1._process_started = False
    w1.stop = MagicMock(return_value=True)

    w1._cancelled.set()
    with pytest.raises(TaskExecutionError):
        w1._fail(RuntimeError("pipe closed during cancel"))
    assert w1._state == "stopped"
    assert w1._reason is None

    # 2. infer() holds _lock when checking cancellation/provider after _receive
    w2 = IsolatedTaskWorker.__new__(IsolatedTaskWorker)
    w2._lock = threading.RLock()
    w2._operation_lock = threading.Lock()
    w2._cancelled = threading.Event()
    w2._state = "running"
    w2._reason = None
    w2._provider = "classical-cpu"
    w2._request_id = 0
    w2._capacity = 1024 * 1024
    w2.execution_id = "exec-1"
    w2.manifest = {
        "camera_id": "cam_test",
        "task_id": "task-1",
        "task_revision": 1,
        "task_config_sha256": "0" * 64,
        "manifest_sha256": "1" * 64,
        "bundle_id": "bundle-1",
        "template_id": "fast_motion.v1",
        "config": {"resources": {"timeout_seconds": 1.0}},
        "models": {},
    }
    w2._memory = SimpleNamespace(buf=bytearray(w2._capacity))
    w2._connection = MagicMock()
    w2._process = None
    w2._child_connection = None
    w2._process_started = False
    w2.stop = MagicMock(return_value=True)

    def racing_receive(_conn, _timeout, _code):
        # Simulate concurrent stop/cancel while waiting on IPC receive
        with w2._lock:
            w2._cancelled.set()
            w2._provider = None
            w2._state = "stopped"
        return {
            "kind": "result",
            "request_id": 1,
            "source": {"camera_id": "cam_test"},
            "data": {"state": "observed"},
        }

    w2._receive = racing_receive
    ident = SimpleNamespace(
        camera_id="cam_test",
        source_session_id="sess-1",
        source_epoch=1,
        runtime_source_hash="h" * 64,
        frame_index=1,
        source_frame_index=1,
        pts=100,
        time_base_num=1,
        time_base_den=30,
        frame_index_provenance="decoder",
        timestamp_provenance="monotonic",
        capture_monotonic_ts=100.0,
        capture_wall_ts=1700000000.0,
        stream_id="stream-1",
    )
    frame_with_id = FrameData(
        frame=_make_frame(50, h=16, w=16),
        timestamp=100.0,
        frame_number=1,
        camera_id="cam_test",
        resolution=(16, 16),
        identity=ident,
    )
    with pytest.raises(TaskExecutionError) as exc_info:
        w2.infer(frame_with_id)
    assert exc_info.value.code == "CANCELLED"
    assert w2._state == "stopped"


# ---------------------------------------------------------------------------
# P2 #8: alerts/feedback.py unique tmp, non-negative unreviewed, UTF-8 CJK meta
# ---------------------------------------------------------------------------


def test_feedback_manager_unique_tmp_unreviewed_and_utf8_cjk(tmp_path):
    import json

    from argus.alerts.feedback import FeedbackManager

    fake_alerts = [
        SimpleNamespace(acknowledged=True, false_positive=True),   # both flags set
        SimpleNamespace(acknowledged=True, false_positive=False),
        SimpleNamespace(acknowledged=False, false_positive=True),
        SimpleNamespace(acknowledged=False, false_positive=False), # unreviewed
    ]
    fake_db = MagicMock()
    fake_db.get_alerts.return_value = fake_alerts
    fake_db.get_feedback_summary.return_value = {"pending": 0}

    mgr = FeedbackManager(
        database=fake_db,
        baselines_dir=tmp_path / "baselines",
        alerts_dir=tmp_path / "alerts",
    )

    stats = mgr.get_feedback_stats(camera_id="cam-1")
    assert stats["total_alerts"] == 4
    assert stats["acknowledged"] == 2
    assert stats["false_positives"] == 2
    assert stats["unreviewed"] == 1  # never negative when ack+fp overlap

    # Concurrent _copy_snapshot_with_meta calls with CJK metadata
    src = tmp_path / "src.jpg"
    src.write_bytes(b"\xff\xd8\xff\xd9")
    dst = tmp_path / "out" / "fp_same.jpg"
    dst.parent.mkdir(parents=True, exist_ok=True)

    errors: list[BaseException] = []

    def copy_worker() -> None:
        try:
            mgr._copy_snapshot_with_meta(
                src,
                dst,
                meta={"notes": "误报：镜头反光干扰", "operator": "测试员"},
                log_event="feedback.test",
                feedback_id="fb-1",
            )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=copy_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert errors == []
    assert dst.exists()
    meta_path = dst.with_suffix(".meta.json")
    meta_loaded = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta_loaded["notes"] == "误报：镜头反光干扰"
    assert list(dst.parent.glob("*.tmp")) == []


# ---------------------------------------------------------------------------
# P2 #9: core/anomaly_postprocess.py & alerts/dispatcher.py NaN/Inf sanitization
# ---------------------------------------------------------------------------


def test_anomaly_postprocess_and_dispatcher_annotate_sanitize_nan_inf():
    from argus.alerts.dispatcher import AlertDispatcher
    from argus.core.anomaly_postprocess import AnomalyMapProcessor

    proc = AnomalyMapProcessor(min_contour_area=10)
    amap = np.zeros((64, 64), dtype=np.float32)
    amap[10:30, 10:30] = 0.85
    amap[15, 15] = float("nan")
    amap[20, 20] = float("inf")
    amap[0, 0] = float("inf")
    amap[1, 1] = float("-inf")

    cleaned = proc.process(amap)
    assert np.isfinite(cleaned).all()

    regions = proc.extract_regions(amap, threshold=0.5)
    assert len(regions) >= 1
    for reg in regions:
        assert np.isfinite(reg.max_score)
        assert np.isfinite(reg.mean_score)

    frame = _make_frame(120, h=64, w=64)
    annotated = AlertDispatcher._annotate_snapshot(frame, amap, 0.85)
    assert annotated.shape == frame.shape
    assert annotated.dtype == np.uint8


# ---------------------------------------------------------------------------
# P2 #10: core/zone_mask.py degenerate polygon guard
# ---------------------------------------------------------------------------


def test_zone_mask_skips_degenerate_polygons_without_crash():
    from argus.config.schema import ZoneConfig
    from argus.core.zone_mask import ZoneMaskEngine

    empty_zone = ZoneConfig.model_construct(
        zone_id="z_empty", name="empty", polygon=[], zone_type="include",
    )
    two_pt_zone = ZoneConfig.model_construct(
        zone_id="z_two", name="two", polygon=[(0, 0), (10, 10)], zone_type="exclude",
    )
    valid_zone = ZoneConfig(
        zone_id="z_ok",
        name="ok",
        polygon=[(10, 10), (50, 10), (50, 50), (10, 50)],
        zone_type="include",
    )

    frame = _make_frame(100, h=64, w=64)

    # All-degenerate zones must not crash cv2.fillPoly
    engine_bad = ZoneMaskEngine([empty_zone, two_pt_zone], frame_height=64, frame_width=64)
    out_bad = engine_bad.apply(frame)
    assert out_bad.shape == frame.shape

    # Degenerate zones mixed with valid zone must mask cleanly to the valid polygon
    engine_mixed = ZoneMaskEngine(
        [empty_zone, two_pt_zone, valid_zone], frame_height=64, frame_width=64
    )
    out_mixed = engine_mixed.apply(frame)
    assert int(out_mixed[30, 30, 0]) == 100
    assert int(out_mixed[0, 0, 0]) == 0


# ---------------------------------------------------------------------------
# P2 #11: core/video_encoder.py empty video stream, start_time, libx264 probe
# ---------------------------------------------------------------------------


def test_video_encoder_extract_frame_and_libx264_probe(tmp_path, monkeypatch):
    from fractions import Fraction

    from argus.core import video_encoder as ve

    # 1. Negative index returns None immediately
    assert ve.extract_frame_jpeg(tmp_path / "any.mp4", -1) is None

    # 2. Audio-only / empty video stream returns None without IndexError
    empty_container = MagicMock()
    empty_container.streams.video = []
    monkeypatch.setattr(ve.av, "open", lambda _p: empty_container)
    assert ve.extract_frame_jpeg(tmp_path / "audio_only.mp4", 0) is None
    empty_container.close.assert_called_once()

    # 3. Non-zero stream.start_time is accounted for when seeking and numbering frames
    seek_calls: list[int] = []
    fake_stream = SimpleNamespace(
        thread_type="",
        start_time=90000,
        time_base=Fraction(1, 90000),
        average_rate=Fraction(30, 1),
    )

    class _FakeFrame:
        def __init__(self, pts: int, fill: int) -> None:
            self.pts = pts
            self._fill = fill

        def to_ndarray(self, format: str = "bgr24") -> np.ndarray:  # noqa: A002
            return np.full((32, 32, 3), self._fill, dtype=np.uint8)

    fake_container = MagicMock()
    fake_container.streams.video = [fake_stream]
    fake_container.seek.side_effect = lambda target_pts, stream=None: seek_calls.append(target_pts)
    fake_container.decode.return_value = [
        _FakeFrame(90000 + i * 3000, 40 + i * 20) for i in range(4)
    ]
    monkeypatch.setattr(ve.av, "open", lambda _p: fake_container)

    jpeg_bytes = ve.extract_frame_jpeg(tmp_path / "offset.mp4", index=2)
    assert jpeg_bytes is not None and jpeg_bytes.startswith(b"\xff\xd8")
    assert seek_calls == [90000 + 6000]

    # 4. _ffmpeg_supports_libx264 returns False when encoder list lacks libx264
    monkeypatch.setattr(
        ve.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=b" V..... mpeg4\n"),
    )
    assert ve._ffmpeg_supports_libx264("ffmpeg") is False
    monkeypatch.setattr(
        ve.subprocess,
        "run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=b" V..... libx264  H.264\n"),
    )
    assert ve._ffmpeg_supports_libx264("ffmpeg") is True


# ---------------------------------------------------------------------------
# P2 #12: alerts/dispatcher.py disk check + shutdown drain & temporal_tracker
# ---------------------------------------------------------------------------


def test_dispatcher_low_monotonic_disk_check_and_shutdown_backoff_drain(
    tmp_path, monkeypatch
):
    import shutil
    from queue import Queue

    from argus.alerts import dispatcher as dispatcher_mod
    from argus.alerts.dispatcher import AlertDispatcher

    disp = AlertDispatcher(
        config=AlertConfig(),
        alerts_dir=tmp_path / "alerts",
        database=None,
    )
    try:
        # 1. Host with time.monotonic() < 30.0 must still perform initial disk check
        assert disp._disk_space_checked_at is None
        monkeypatch.setattr(dispatcher_mod.time, "monotonic", lambda: 5.0)
        monkeypatch.setattr(
            shutil,
            "disk_usage",
            lambda _p: SimpleNamespace(total=10**9, used=999 * 10**6, free=10 * 1024 * 1024),
        )
        assert disp._check_disk_space(min_free_mb=500) is False
        assert disp._disk_space_checked_at == 5.0

        # 2. Shutdown firing during retry backoff attempts final drain & logs drop on failure
        q: Queue = Queue()
        q.put({"alert_id": "al-shutdown-1"})
        attempts = 0
        logged_errors: list[str] = []

        def flaky_send(_payload: dict) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                # Signal shutdown as soon as attempt 1 fails and enters backoff wait
                threading.Timer(0.05, disp._shutdown.set).start()
            raise RuntimeError("webhook unreachable")

        orig_error = dispatcher_mod.logger.error
        monkeypatch.setattr(
            dispatcher_mod.logger,
            "error",
            lambda event, **kw: (logged_errors.append(event), orig_error(event, **kw)),
        )
        disp._dispatch_with_retry(q, flaky_send, "webhook", max_retries=3)
        # Attempt 1 failed -> shutdown during backoff -> final drain attempt 2 -> logged drop
        assert attempts == 2
        assert "dispatch.webhook_dropped_on_shutdown" in logged_errors
    finally:
        disp.close()


def test_temporal_tracker_handles_frame_counter_reset_cleanly():
    from argus.core.anomaly_postprocess import AnomalyRegion
    from argus.core.temporal_tracker import TemporalAnomalyTracker

    tracker = TemporalAnomalyTracker(fps=10.0, max_gap_frames=5)
    reg_a = AnomalyRegion(
        x=10, y=10, width=20, height=20, area=400,
        centroid_x=20.0, centroid_y=20.0, max_score=0.9, mean_score=0.8,
    )
    reg_b = AnomalyRegion(
        x=100, y=100, width=20, height=20, area=400,
        centroid_x=110.0, centroid_y=110.0, max_score=0.85, mean_score=0.75,
    )

    for fnum in (100, 101, 102):
        res = tracker.update([reg_a], frame_number=fnum, timestamp=float(fnum))
    assert len(res.active_tracks) == 1
    assert res.active_tracks[0].consecutive_frames == 3

    # Frame counter wraps/resets back to 1 without reset()
    res_wrap = tracker.update([reg_b], frame_number=1, timestamp=103.0)
    assert res_wrap.lost_tracks >= 1
    assert len(res_wrap.active_tracks) == 1
    assert res_wrap.active_tracks[0].first_seen_frame == 1
    assert res_wrap.active_tracks[0].persistence_seconds > 0.0
    assert len(tracker._tracks) == 1
