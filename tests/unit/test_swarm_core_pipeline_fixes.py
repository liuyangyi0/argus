"""Phase 2 swarm regression tests for core-pipeline P0 and P1 fixes."""

from __future__ import annotations

import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from argus.alerts.grader import Alert, AlertSeverity
from argus.anomaly.detector import AnomalyResult, DetectorStatus
from argus.capture.camera import FrameData
from argus.config.schema import (
    AlertConfig,
    CameraConfig,
    CameraGroupConfig,
    MOG2Config,
    PersonFilterConfig,
    RetrainingConfig,
    RingBufferConfig,
    SceneGuardConfig,
    SimplexConfig,
)
from argus.core.circuit_breaker import CircuitBreaker, CircuitBreakerConfig, CircuitState
from argus.core.degradation import DegradationState
from argus.core.error_channel import SEVERITY_WARNING, ErrorChannel
from argus.core.event_bus import AnomalyDegraded, EventBus, SceneGuardChanged
from argus.core.model_discovery import (
    find_all_models,
    find_runtime_model_in_dir,
    resolve_runtime_model_path,
)
from argus.core.pipeline import DetectionPipeline, PipelineMode
from argus.core.runner import CameraInferenceRunner
from argus.core.runtime import FrameOutcomeKind
from argus.core.scheduler import (
    TaskScheduler,
    create_maintenance_tasks,
    create_retraining_task,
)
from argus.person.detector import ObjectDetectionResult
from argus.prefilter.mog2 import PreFilterResult
from argus.prefilter.simple_detector import SimplexResult, StaticRegion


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
            threshold=0.7,
            ssim_calibration_progress=1.0,
            ssim_calibrated=True,
            ssim_noise_floor=0.0,
        )
    )
    return pipeline


# ── P0-1: _anomaly_degraded recovery after reload / commit ─────────────────


class TestP0AnomalyDegradedRecovery:
    def test_reload_anomaly_model_clears_degraded_and_emits_recovery(self, tmp_path):
        model_file = tmp_path / "model.pt"
        model_file.write_bytes(b"fake-pt-artifact")

        bus = EventBus()
        events: list[AnomalyDegraded] = []
        bus.subscribe(AnomalyDegraded, events.append)
        pub = MagicMock()

        pipeline = _make_pipeline()
        pipeline._event_bus = bus
        pipeline._degradation_publisher = pub
        pipeline._anomaly_detector.threshold = 0.7
        pipeline._anomaly_detector.predict = MagicMock(side_effect=RuntimeError("gpu boom"))
        pipeline._anomaly_detector.hot_reload = MagicMock(return_value=True)

        frame = _make_frame()
        for _ in range(DetectionPipeline._ANOMALY_DEGRADE_THRESHOLD):
            pipeline._predict_anomaly(frame)
        assert pipeline.is_anomaly_degraded() is True
        assert len(events) == 1
        assert events[0].degraded is True

        # Reload succeeds: must clear degradation and resume calling predict()
        assert pipeline.reload_anomaly_model(model_file, version_tag="v2") is True
        assert pipeline.is_anomaly_degraded() is False
        assert pipeline.get_anomaly_degradation_reason() is None
        assert len(events) == 2
        assert events[1].degraded is False
        assert any(
            call.args[0] == "system_degradation" and call.args[1].get("type") == "recovered"
            for call in pub.call_args_list
        )

        recovered_result = AnomalyResult(
            anomaly_score=0.91, anomaly_map=None, is_anomalous=True, threshold=0.7,
        )
        pipeline._anomaly_detector.predict = MagicMock(return_value=recovered_result)
        res = pipeline._predict_anomaly(frame)
        assert res.anomaly_score == pytest.approx(0.91)
        assert res.is_anomalous is True
        pipeline._anomaly_detector.predict.assert_called_once()

    def test_runner_reload_after_5_failures_resumes_inference(self, tmp_path):
        model_file = tmp_path / "model.pt"
        model_file.write_bytes(b"fake-pt-artifact")

        pipeline = _make_pipeline()
        pipeline._anomaly_detector.threshold = 0.7
        pipeline._anomaly_detector.hot_reload = MagicMock(return_value=True)
        pipeline._anomaly_detector.predict = MagicMock(
            return_value=AnomalyResult(
                anomaly_score=0.0,
                anomaly_map=None,
                is_anomalous=False,
                threshold=0.7,
                detection_failed=True,
            )
        )
        frame_num = 0

        def _next_frame():
            nonlocal frame_num
            frame_num += 1
            return _make_frame_data(frame_num)

        pipeline._camera.read_latest = _next_frame
        runner = CameraInferenceRunner(
            pipeline=pipeline,
            max_consecutive_failures=5,
            initial_model_path=model_file,
        )

        for _ in range(5):
            runner.run_once_outcome()

        # Runner reloaded on the 5th failure and returned to NOMINAL;
        # pipeline MUST NOT remain latched in _anomaly_degraded.
        assert runner.degradation_state == DegradationState.NOMINAL
        assert pipeline.is_anomaly_degraded() is False
        pipeline._anomaly_detector.hot_reload.assert_called_once()

        # Frame 6 must execute the reloaded detector rather than short-circuiting.
        pipeline._anomaly_detector.predict = MagicMock(
            return_value=AnomalyResult(
                anomaly_score=0.2,
                anomaly_map=None,
                is_anomalous=False,
                threshold=0.7,
                detection_failed=False,
            )
        )
        outcome = runner.run_once_outcome()
        assert outcome.kind == FrameOutcomeKind.NORMAL
        pipeline._anomaly_detector.predict.assert_called_once()


# ── P0-2: Offline YOLO must NOT trigger anomaly-model reload loop ──────────


class TestP0OfflineYoloNoReloadLoop:
    def test_offline_yolo_blocks_appearance_without_reloading_anomaly_model(self, tmp_path):
        model_file = tmp_path / "model.pt"
        model_file.write_bytes(b"fake-pt-artifact")

        pipeline = _make_pipeline(simplex=SimplexConfig(enabled=True))
        pipeline._anomaly_detector.hot_reload = MagicMock(return_value=True)
        pipeline._anomaly_detector.predict = MagicMock(
            return_value=AnomalyResult(
                anomaly_score=0.1,
                anomaly_map=None,
                is_anomalous=False,
                threshold=0.7,
            )
        )
        pipeline._object_detector.detect = MagicMock(
            return_value=ObjectDetectionResult(filter_available=False)
        )
        frame_num = 0

        def _next_frame():
            nonlocal frame_num
            frame_num += 1
            return _make_frame_data(frame_num)

        pipeline._camera.read_latest = _next_frame
        runner = CameraInferenceRunner(
            pipeline=pipeline,
            max_consecutive_failures=5,
            initial_model_path=model_file,
        )

        for _ in range(12):
            outcome = runner.run_once_outcome()
            assert outcome.kind == FrameOutcomeKind.BLOCKED

        assert runner.consecutive_failures == 0
        assert runner.degradation_state == DegradationState.NOMINAL
        pipeline._anomaly_detector.hot_reload.assert_not_called()


# ── P1 #3: EventBus.publish typed SceneGuardChanged / AnomalyDegraded ──────


def test_event_bus_receives_typed_scene_guard_and_degradation_events():
    bus = EventBus()
    sg_events: list[SceneGuardChanged] = []
    deg_events: list[AnomalyDegraded] = []
    bus.subscribe(SceneGuardChanged, sg_events.append)
    bus.subscribe(AnomalyDegraded, deg_events.append)

    pipeline = _make_pipeline()
    pipeline._event_bus = bus
    pipeline._publish_scene_guard_availability(
        usable=False, state="blocked", reason="moved",
    )
    pipeline._publish_scene_guard_availability(
        usable=True, state="stable", reason="matched",
    )
    pipeline._enter_anomaly_degraded("test_reason")
    pipeline._exit_anomaly_degraded("reloaded")

    assert [(e.usable, e.state) for e in sg_events] == [
        (False, "blocked"),
        (True, "stable"),
    ]
    assert [(e.degraded, e.reason) for e in deg_events] == [
        (True, "test_reason"),
        (False, "reloaded"),
    ]


# ── P1 #8: CircuitBreaker HALF_OPEN concurrency limit ──────────────────────


def test_circuit_breaker_half_open_blocks_concurrent_thundering_herd(tmp_path):
    cb = CircuitBreaker(
        CircuitBreakerConfig(
            failure_threshold=2,
            recovery_timeout_seconds=0.05,
            half_open_max_attempts=1,
            fallback_file=tmp_path / "cb.json",
        )
    )
    cb.record_failure()
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    time.sleep(0.08)

    barrier = threading.Barrier(8)
    admitted: list[bool] = []
    lock = threading.Lock()

    def _probe():
        barrier.wait()
        ok = cb.allow_request()
        with lock:
            admitted.append(ok)

    threads = [threading.Thread(target=_probe) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert sum(admitted) == 1
    assert cb.state == CircuitState.HALF_OPEN
    # Subsequent call while probe is still in flight is also rejected
    assert cb.allow_request() is False


# ── P1 #9: _mode_lock TOCTOU and get_learning_progress thread safety ───────


def test_get_learning_progress_thread_safe_during_mode_switches():
    pipeline = _make_pipeline()
    errors: list[Exception] = []
    stop = threading.Event()

    def _toggler():
        for _ in range(200):
            pipeline.set_mode(PipelineMode.LEARNING)
            pipeline.set_mode(PipelineMode.ACTIVE)
        stop.set()

    def _reader():
        while not stop.is_set():
            try:
                progress = pipeline.get_learning_progress()
                assert "active" in progress
            except Exception as exc:
                errors.append(exc)
                break

    t1 = threading.Thread(target=_toggler)
    t2 = threading.Thread(target=_reader)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert errors == []


# ── P1 #10: Ring buffer ordering, drain before solidify, dedup, simplex ────


def test_ring_buffer_drains_pre_trigger_dedups_multi_alert_and_records_simplex():
    executor = ThreadPoolExecutor(max_workers=3)
    try:
        pipeline = _make_pipeline(
            ring_buffer=RingBufferConfig(
                enabled=True, pre_trigger_seconds=10, post_trigger_seconds=10,
            ),
            simplex=SimplexConfig(enabled=True),
        )
        pipeline._encode_executor = executor

        orig_compress = __import__(
            "argus.core.pipeline", fromlist=["compress_frame"]
        ).compress_frame

        def _slow_first_compress(frame, quality=85):
            # Make frame 1 slower than frame 2 to exercise ordering lock
            if int(frame[0, 0, 0]) == 1:
                time.sleep(0.06)
            return orig_compress(frame, quality=quality)

        det = ObjectDetectionResult(filter_available=True)
        res = AnomalyResult(anomaly_score=0.2, anomaly_map=None, is_anomalous=False, threshold=0.7)
        simplex_res = SimplexResult(
            has_detection=True,
            static_regions=[StaticRegion(centroid=(20, 20), area_px=100, first_seen=1.0, last_seen=5.0, bbox=(10, 10, 20, 20))],
            max_static_seconds=4.0,
        )

        with patch("argus.core.pipeline.compress_frame", side_effect=_slow_first_compress):
            for idx in (1, 2, 3):
                pipeline._handle_ring_buffer(
                    _make_frame_data(idx, _make_frame(val=idx)),
                    _make_frame(val=idx),
                    res,
                    det,
                    simplex_res,
                    True,
                    None,
                    simplex_score=0.65,
                )

            now = time.time()
            alert1 = Alert(
                alert_id="a1",
                camera_id="cam_test",
                zone_id="z1",
                severity=AlertSeverity.HIGH,
                anomaly_score=0.9,
                timestamp=now,
                frame_number=4,
            )
            alert2 = Alert(
                alert_id="a2",
                camera_id="cam_test",
                zone_id="z2",
                severity=AlertSeverity.MEDIUM,
                anomaly_score=0.8,
                timestamp=now,
                frame_number=4,
            )
            pipeline._handle_ring_buffer(
                _make_frame_data(4, _make_frame(val=4)),
                _make_frame(val=4),
                res,
                det,
                simplex_res,
                True,
                alert1,
                simplex_score=0.77,
                append_frame=True,
            )
            pipeline._handle_ring_buffer(
                _make_frame_data(4, _make_frame(val=4)),
                _make_frame(val=4),
                res,
                det,
                simplex_res,
                True,
                alert2,
                simplex_score=0.77,
                append_frame=False,
            )

        rec1 = getattr(alert1, "_solidified_recording", None)
        assert rec1 is not None
        frame_nums = [f.frame_number for f in rec1.frames]
        assert frame_nums == [1, 2, 3, 4]
        assert rec1.frames[-1].simplex_score == pytest.approx(0.77)
        assert rec1.frames[0].simplex_score == pytest.approx(0.65)
        # Multi-alert second call must not duplicate frame 4 in the ring buffer
        rec2 = getattr(alert2, "_solidified_recording", None)
        assert rec2 is not None
        assert [f.frame_number for f in rec2.frames] == [1, 2, 3, 4]
    finally:
        executor.shutdown(wait=True)


# ── P1 #11: ErrorChannel concurrent emit + set_publisher flush ─────────────


def test_error_channel_concurrent_emit_and_set_publisher_loses_no_events():
    chan = ErrorChannel()
    received: list[tuple[str, dict]] = []
    rec_lock = threading.Lock()

    def _pub(topic: str, evt: dict) -> None:
        with rec_lock:
            received.append((topic, evt))

    start_barrier = threading.Barrier(5)

    def _worker(tid: int) -> None:
        start_barrier.wait()
        for i in range(40):
            chan.emit(SEVERITY_WARNING, "test", f"t{tid}_{i}", "msg")

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(4)]
    for t in threads:
        t.start()
    start_barrier.wait()
    time.sleep(0.001)
    chan.set_publisher(_pub)
    for t in threads:
        t.join()

    assert len(received) == 160
    assert chan._buffer == []


# ── P1 #12: model_discovery directory precedence & backend filtering ───────


def test_model_discovery_explicit_dir_precedes_exports_and_filters_backend(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    exports_pt = tmp_path / "data" / "exports" / "cam1" / "old" / "model.pt"
    exports_xml = tmp_path / "data" / "exports" / "cam1" / "old" / "model.xml"
    stray_pt = tmp_path / "data" / "models" / "cam1" / "weights.pt"
    explicit_dir = tmp_path / "custom_models" / "v005"
    explicit_pt = explicit_dir / "model.pt"
    for p in (exports_pt, exports_xml, stray_pt, explicit_pt):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"data")

    assert resolve_runtime_model_path(explicit_dir, "cam1", backend="torch-cuda") == explicit_pt.resolve()
    assert find_runtime_model_in_dir(explicit_dir, "cam1", backend="torch-cuda") == explicit_pt.resolve()

    all_torch = find_all_models("cam1", backend="torch-cuda")
    assert all_torch == [exports_pt.resolve()]
    all_ov = find_all_models("cam1", backend="openvino")
    assert all_ov == [exports_xml.resolve()]


# ── P1 #24: scheduler cleanup regex, missing alerts_path, group retrain ────


def test_scheduler_cleanup_regex_disk_check_and_group_retrain_delta(tmp_path):
    class _FakeScheduler(TaskScheduler):
        def __init__(self):
            super().__init__()
            self.jobs: dict[str, object] = {}

        def add_interval_task(self, task_id, func, hours=0, minutes=0, seconds=0):
            self.jobs[task_id] = func

    sched = _FakeScheduler()
    inf_dir = tmp_path / "inference_records"
    (inf_dir / "2020-01-01").mkdir(parents=True)
    (inf_dir / "2020-01-01_keep").mkdir(parents=True)
    (inf_dir / "12345").mkdir(parents=True)
    nonexistent_alerts = tmp_path / "does_not_exist" / "alerts"

    db = MagicMock()
    db.delete_old_inference_records.return_value = 0
    create_maintenance_tasks(
        sched,
        database=db,
        alerts_dir=nonexistent_alerts,
        inference_records_dir=inf_dir,
        inference_retention_days=7,
    )

    sched.jobs["cleanup_inference"]()
    assert not (inf_dir / "2020-01-01").exists()
    assert (inf_dir / "2020-01-01_keep").exists()
    assert (inf_dir / "12345").exists()

    # Disk space check must not fail when alerts_dir does not exist yet
    with patch("argus.core.scheduler.logger") as mock_log:
        sched.jobs["check_disk_space"]()
        mock_log.error.assert_not_called()

    # Camera group retraining must track new_images delta (not retrain infinitely)
    group_dir = tmp_path / "group_baselines"
    group_dir.mkdir()
    for i in range(10):
        (group_dir / f"img_{i}.png").write_bytes(b"png")

    cam_cfg = CameraConfig(
        camera_id="cam_a",
        name="cam_a",
        source="0",
        protocol="file",
        scene_guard=SceneGuardConfig(enabled=False),
    )
    cfg = SimpleNamespace(
        retraining=RetrainingConfig(enabled=True, min_new_baselines=5, interval_hours=1),
        camera_groups=[CameraGroupConfig(group_id="grp1", name="grp1", camera_ids=["cam_a"], zone_id="default")],
    )
    baseline_mgr = MagicMock()
    baseline_mgr.count_images.return_value = 0
    baseline_mgr.get_group_baseline_dir.return_value = group_dir

    registry = MagicMock()
    registry.list_models.side_effect = [
        [],  # first group check: no prior model -> train
        [SimpleNamespace(training_params=json.dumps({"image_count": 10}))],  # second check: 0 new -> skip
    ]
    trainer = MagicMock()
    trainer.train.return_value = SimpleNamespace(status="complete", quality_grade="A")

    create_retraining_task(sched, cfg, [cam_cfg], trainer, registry, baseline_mgr)
    retrain_fn = sched.jobs["scheduled_retraining"]
    retrain_fn()
    assert trainer.train.call_count == 1
    retrain_fn()
    assert trainer.train.call_count == 1  # skipped because no new images were added


# ── P1 #14-#15: person/detector.py shared lock, tracking isolation, SAHI ───


def test_person_detector_sahi_failure_marks_filter_unavailable():
    from argus.person.detector import YOLOObjectDetector

    det = YOLOObjectDetector(sahi_enabled=True, camera_id="cam_sahi")
    det._available = True
    det._model = MagicMock()
    det._sahi_model = MagicMock()

    with patch("sahi.predict.get_sliced_prediction", side_effect=RuntimeError("sahi boom")):
        res = det.detect(_make_frame())

    assert res.filter_available is False
    assert det.status.consecutive_failures >= 1


def test_person_detector_tracking_does_not_share_yolo_instance():
    from argus.person.detector import YOLOObjectDetector, get_shared_yolo_lock

    shared_model = MagicMock()
    dedicated_model = MagicMock()
    det = YOLOObjectDetector(
        model_name="yolo11n.pt",
        shared_model=shared_model,
        enable_tracking=True,
        camera_id="cam_track",
    )
    with patch("argus.person.detector.get_shared_yolo", return_value=dedicated_model) as mock_get:
        det._ensure_model()
        mock_get.assert_called_once_with("yolo11n.pt", shared=False)
    assert det._model is dedicated_model
    assert det._model is not shared_model
    # Lock accessor returns consistent Lock per shared model
    assert get_shared_yolo_lock("yolo11n.pt") is get_shared_yolo_lock("yolo11n.pt")


# ── P1 #16: prefilter/mog2.py reference-based vibration stabilization ──────


def test_mog2_stabilization_return_to_rest_does_not_double_shift():
    from argus.prefilter.mog2 import MOG2PreFilter

    rng = np.random.default_rng(42)
    base = np.zeros((180, 240, 3), dtype=np.uint8)
    for _ in range(40):
        x, y = int(rng.integers(20, 200)), int(rng.integers(20, 150))
        base[y : y + 16, x : x + 16] = int(rng.integers(60, 240))

    shifted = np.roll(base, 2, axis=1)
    pf = MOG2PreFilter(enable_stabilization=True)
    pf._align_frame(base)
    pf._align_frame(shifted)
    rest_aligned = pf._align_frame(base)
    # Interior MAD vs reference must remain tiny on return to rest
    mad = float(np.abs(rest_aligned[10:-10, 10:-10].astype(np.float32) - base[10:-10, 10:-10].astype(np.float32)).mean())
    assert mad < 2.0


# ── P1 #17: sensors/fusion.py multi-sensor isolation & NaN/Inf guards ──────


def test_sensor_fusion_slot_isolation_and_nonfinite_guards():
    from argus.sensors.fusion import SensorFusion

    sf = SensorFusion(enabled=True, default_valid_for_s=60.0)
    sf.set_reading("cam1", "z1", "gas", 100.0)
    gas_mult = sf.get_multiplier("cam1", "z1")
    assert gas_mult > 1.0

    # Normal temperature reading must NOT erase active gas DANGER; NaN must raise without clearing
    sf.set_reading("cam1", "z1", "temperature", 25.0)
    assert sf.get_multiplier("cam1", "z1") == pytest.approx(gas_mult)
    with pytest.raises(ValueError):
        sf.set_reading("cam1", "z1", "gas", float("nan"))
    assert sf.get_multiplier("cam1", "z1") == pytest.approx(gas_mult)

    # Non-finite TTLs must be rejected
    with pytest.raises(ValueError):
        sf.set_signal("cam1", "z1", multiplier=1.5, valid_for_s=float("nan"))
    with pytest.raises(ValueError):
        sf.set_signal("cam1", "z1", multiplier=1.5, valid_for_s=float("inf"))
    with pytest.raises(ValueError):
        SensorFusion(default_valid_for_s=float("nan"))


# ── P1 #18-#19: imaging/polarization.py & imaging/fusion.py ────────────────


def test_polarization_no_uint8_wraparound_and_modality_fusion_float64():
    from argus.imaging.fusion import ModalityFusion
    from argus.imaging.polarization import PolarizationProcessor

    # Uniform gray 200 across all 4 polarization channels must stay ~200 (not wrap to 144)
    quad = np.full((32, 32, 4), 200, dtype=np.uint8)
    for method in ("stokes", "min_intensity"):
        proc = PolarizationProcessor(deglare_method=method)
        out = proc.process(quad)
        assert out.deglared.dtype == np.uint8
        assert int(out.deglared.mean()) == 200

    zero_quad = np.zeros((16, 16, 4), dtype=np.uint8)
    assert PolarizationProcessor().process(zero_quad).deglared.dtype == np.uint8

    # ModalityFusion must accept 3-channel float64, uint16, and NaN without cv2.error
    fusion = ModalityFusion(fusion_channels=4)
    f64 = np.full((16, 16, 3), 0.5, dtype=np.float64)
    f64[0, 0, 0] = float("nan")
    dolp_u16 = np.full((16, 16), 32768, dtype=np.uint16)
    fused = fusion.fuse(visible=f64, dolp=dolp_u16)
    assert fused.tensor.shape == (16, 16, 4)
    assert fused.tensor.dtype == np.uint8


# ── P1 #20: imaging/acquisition.py Arena 32bpp & scoped device cleanup ─────


def test_arena_grab_reads_32bpp_and_requeues_on_error():
    import ctypes

    from argus.imaging.acquisition import IndustrialCameraCapture

    cap = IndustrialCameraCapture(source="0", backend="arena", is_polarization=True)
    raw = (ctypes.c_ubyte * (4 * 4 * 4))(*range(64))

    fake_buf = SimpleNamespace(
        pdata=raw,
        height=4,
        width=4,
        bits_per_pixel=32,
        size_filled=64,
    )
    fake_device = MagicMock()
    fake_device.get_buffer.return_value = fake_buf
    cap._arena_device = fake_device
    fake_sys = MagicMock()

    frame, _meta = cap._grab_arena()
    assert frame is not None
    assert frame.shape == (4, 4, 4)
    fake_device.requeue_buffer.assert_called_once_with(fake_buf)

    # _close_arena must destroy ONLY this device, never call destroy_device() with no args
    with patch("argus.imaging.acquisition._arena_system", fake_sys, create=True):
        cap._close_arena()
    fake_sys.destroy_device.assert_called_once_with(fake_device)


# ── P1 #21-#23: physics calibration, multi_cam, trajectory, speed ──────────


def test_physics_distortion_cheirality_snell_constant_z_and_calibrated_speed():
    from argus.core.temporal_tracker import TrackedAnomaly
    from argus.physics.calibration import CalibrationData, CameraCalibration, WorldPoint
    from argus.physics.multi_cam import CameraObservation, MultiCameraTriangulator
    from argus.physics.speed import PixelSpeedEstimator
    from argus.physics.trajectory import (
        TrajectoryAnalyzer,
        trajectory_points_from_pixel_history,
    )

    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    dist = np.array([-0.3, 0.05, 0.0, 0.0, 0.0])
    # Camera at (0, 0, -2000) looking along +Z toward z=0 plane
    tvec = np.array([[0.0], [0.0], [2000.0]])
    cal = CameraCalibration(
        CalibrationData(
            camera_id="c1",
            camera_matrix=K,
            dist_coeffs=dist,
            rotation_matrix=np.eye(3, dtype=np.float64),
            translation_vector=tvec,
            image_size=(640, 480),
        ),
        pool_surface_z_mm=0.0,
    )

    # Round-trip pixel -> world -> pixel must honor lens distortion
    wp = cal.pixel_to_world(450.0, 320.0)
    px, py = cal.world_to_pixel(wp.x_mm, wp.y_mm, wp.z_mm)
    assert math.isclose(px, 450.0, abs_tol=1e-2)
    assert math.isclose(py, 320.0, abs_tol=1e-2)

    # Behind-camera projection must raise ValueError
    with pytest.raises(ValueError):
        cal.world_to_pixel(0.0, 0.0, -3000.0)

    # Multi-cam duplicate camera_id & stale time delta rejected; Snell formula fixed
    tri = MultiCameraTriangulator({"c1": cal, "c2": cal}, max_time_delta=0.1)
    assert tri.triangulate([
        CameraObservation("c1", 320.0, 240.0, 1.0),
        CameraObservation("c1", 320.0, 240.0, 1.0),
    ]) is None
    assert tri.triangulate([
        CameraObservation("c1", 320.0, 240.0, 1.0),
        CameraObservation("c2", 320.0, 240.0, 5.0),
    ]) is None
    corrected = tri.refraction_correct(WorldPoint(0.0, 0.0, -100.0), entry_z_mm=0.0, n_water=1.33)
    assert corrected.z_mm == pytest.approx(-133.0)
    with pytest.raises(ValueError):
        tri.refraction_correct(WorldPoint(0.0, 0.0, -100.0), entry_z_mm=0.0, n_water=0.0)

    # Constant-Z planar history from pixel_to_world must return None (no phantom z0)
    pixel_hist = [(float(i) * 0.1, 300.0 + i * 5.0, 220.0 + i * 3.0) for i in range(6)]
    planar_pts = trajectory_points_from_pixel_history(pixel_hist, cal)
    assert TrajectoryAnalyzer(min_points=5).fit_trajectory(planar_pts) is None

    # Calibrated PixelSpeedEstimator uses smoothed velocity and supports calibration freefall
    est = PixelSpeedEstimator(fps=10.0, smoothing_window=4, calibration=cal)
    track = TrackedAnomaly(
        track_id=1,
        first_seen_frame=1,
        last_seen_frame=5,
        consecutive_frames=5,
        centroid_x=360.0,
        centroid_y=280.0,
        max_score=0.9,
        avg_score=0.85,
        velocity=(0.0, 0.0),  # stale single-frame velocity differs from smoothed history
        is_stationary=False,
        persistence_seconds=0.4,
        trajectory_history=[(float(i) * 0.1, 320.0 + i * 10.0, 240.0 + i * 10.0) for i in range(5)],
        area_px=400,
    )
    speed_est = est.estimate(track)
    assert speed_est.speed_ms is not None and speed_est.speed_ms > 0.0


# ── P0-5 (feedback.py): FeedbackManager accepts lifecycle & blocks ACTIVE ──


def test_feedback_manager_accepts_lifecycle_and_blocks_active_merge(tmp_path):
    from argus.alerts.feedback import FeedbackManager
    from argus.anomaly.baseline_lifecycle import BaselineState

    db = MagicMock()
    fp_dir = tmp_path / "baselines" / "cam1" / "default" / "false_positives"
    fp_dir.mkdir(parents=True)
    (fp_dir / "fp1.jpg").write_bytes(b"jpg-bytes")
    cur_dir = tmp_path / "baselines" / "cam1" / "default" / "v001"
    cur_dir.mkdir(parents=True)

    lifecycle = MagicMock()
    lifecycle.get_version.return_value = SimpleNamespace(state=BaselineState.ACTIVE)
    fm = FeedbackManager(
        database=db,
        baselines_dir=tmp_path / "baselines",
        alerts_dir=tmp_path / "alerts",
        lifecycle=lifecycle,
    )
    assert fm._lifecycle is lifecycle

    bm = MagicMock()
    bm._lifecycle = None
    bm.get_baseline_dir.return_value = cur_dir
    bm.create_new_version.return_value = cur_dir

    res = fm.merge_fp_into_baseline("cam1", "default", baseline_manager=bm)
    assert res.get("fp_count", 0) == 0
    assert res.get("error") and "Active" in res["error"]


# ── P1 #4: AlertDispatcher _db_worker survives outbox DB OperationalError ──


def test_dispatcher_db_worker_survives_outbox_operational_error(tmp_path):
    from argus.alerts.dispatcher import AlertDispatcher

    db = MagicMock()
    calls = {"outbox": 0, "saved": 0}

    def _flaky_outbox(limit=50):
        calls["outbox"] += 1
        if calls["outbox"] <= 2:
            raise RuntimeError("sqlite3.OperationalError: database is locked")
        return []

    def _save_alert_with_outbox(*args, **kwargs):
        calls["saved"] += 1
        return True

    db.get_pending_outbox_events.side_effect = _flaky_outbox
    db.save_alert_with_outbox.side_effect = _save_alert_with_outbox
    db.save_alert.side_effect = _save_alert_with_outbox

    disp = AlertDispatcher(
        config=AlertConfig(),
        database=db,
        alerts_dir=tmp_path / "alerts",
        on_alert=lambda topic, data, **kw: True,
    )
    try:
        # Startup outbox failure must NOT kill argus-db worker thread
        time.sleep(0.05)
        assert disp._db_thread is not None and disp._db_thread.is_alive()
        alert = Alert(
            alert_id="a-survive",
            camera_id="cam1",
            zone_id="default",
            severity=AlertSeverity.HIGH,
            anomaly_score=0.9,
            timestamp=time.time(),
            frame_number=1,
        )
        disp.dispatch(alert)
        disp.flush_db_queue(timeout=5.0)
        assert disp._db_thread.is_alive()
        assert calls["saved"] >= 1
    finally:
        disp.close()


# ── P1 #5-#6: compress_frame even width & repair_video_timestamps guard ────


def test_compress_frame_even_width_and_repair_preserves_original_on_ffmpeg_fail(tmp_path):
    import cv2

    from argus.core.alert_ring_buffer import compress_frame
    from argus.core.video_encoder import repair_video_timestamps

    # 4MP 2688x1520 must scale to even width 1272x720 (not odd 1273x720)
    big = np.zeros((1520, 2688, 3), dtype=np.uint8)
    jpg = compress_frame(big, quality=80, max_height=720)
    decoded = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None
    assert decoded.shape[1] % 2 == 0 and decoded.shape[0] % 2 == 0
    assert decoded.shape[:2] == (720, 1272)

    # repair_video_timestamps must NOT overwrite original MP4 when writer fails
    mp4 = tmp_path / "orig.mp4"
    mp4.write_bytes(b"VALID_ORIGINAL_MP4_BYTES")

    class _FailWriter:
        returncode = 1

        def write(self, frame):
            pass

        def release(self):
            pass

    fake_frame = MagicMock()
    fake_frame.to_ndarray.return_value = np.zeros((16, 16, 3), dtype=np.uint8)
    fake_stream = SimpleNamespace(average_rate=1.0, width=16, height=16)
    fake_container = MagicMock()
    fake_container.streams.video = [fake_stream]
    fake_container.decode.return_value = [fake_frame]

    with (
        patch("av.open", return_value=fake_container),
        patch("argus.core.video_encoder._create_video_writer", return_value=_FailWriter()),
    ):
        ok = repair_video_timestamps(mp4, fps=10.0)

    assert ok is False
    assert mp4.read_bytes() == b"VALID_ORIGINAL_MP4_BYTES"


# ── P1 #7: AlertGrader spatial continuity allows sub-0.5 CRITICAL maps ─────


def test_alert_grader_spatial_continuity_does_not_reset_sub_half_critical_maps():
    from argus.alerts.grader import AlertGrader
    from argus.config.schema import SeverityThresholds, TemporalConfirmation, ZonePriority

    cfg = AlertConfig(
        severity_thresholds=SeverityThresholds(info=0.50, low=0.55, medium=0.70, high=0.85),
        temporal=TemporalConfirmation(
            evidence_threshold=0.9,
            decay_rate=0.05,
            min_confirm_frames=2,
            spatial_continuity_enabled=True,
            spatial_continuity_iou_threshold=0.7,
            spatial_continuity_mode="reset",
        ),
    )
    grader = AlertGrader(cfg)
    # Raw map max is 0.48 (<= 0.5), boosted by CRITICAL zone (1.2x) to 0.576 >= low (0.55)
    amap = np.zeros((32, 32), dtype=np.float32)
    amap[8:24, 8:24] = 0.48
    frame = _make_frame()

    emitted = None
    for i in range(1, 6):
        emitted = grader.evaluate(
            camera_id="cam1",
            zone_id="crit_zone",
            zone_priority=ZonePriority.CRITICAL,
            anomaly_score=0.48,
            frame_number=i,
            frame=frame,
            anomaly_map=amap,
        )
        if emitted is not None:
            break

    assert emitted is not None


# ── P1 #13: ActiveLearningSampler rejects NaN & stays thread-safe ──────────


def test_active_learning_sampler_rejects_nan_and_is_thread_safe(tmp_path):
    from argus.core.active_learning import ActiveLearningConfig, ActiveLearningSampler
    from argus.core.event_bus import FrameAnalyzed, UncertainFrameDetected

    bus = EventBus()
    uncertain: list[UncertainFrameDetected] = []
    bus.subscribe(UncertainFrameDetected, uncertain.append)
    sampler = ActiveLearningSampler(
        event_bus=bus,
        config=ActiveLearningConfig(
            enabled=True,
            uncertain_low=0.3,
            uncertain_high=0.8,
            entropy_threshold=0.5,
            min_push_interval=0.0,
            output_dir=str(tmp_path / "al"),
        ),
    )
    assert sampler.binary_entropy(float("nan")) == 0.0
    bus.publish(FrameAnalyzed(camera_id="cam1", frame_number=1, anomaly_score=float("nan")))
    assert uncertain == []
    assert "cam1" not in sampler._score_buffers

    errors: list[Exception] = []

    def _worker(cid: str) -> None:
        try:
            frame = _make_frame()
            for i in range(25):
                sampler.buffer_frame(cid, i, frame)
                bus.publish(FrameAnalyzed(camera_id=cid, frame_number=i, anomaly_score=0.55))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(f"cam_{t}",)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
