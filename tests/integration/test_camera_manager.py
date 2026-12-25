"""Camera manager integration tests.

Tests multi-camera startup/shutdown, reconnection, and watchdog
using mock camera sources (no real hardware needed).
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from argus.camera import CameraRuntimePlanner
from argus.capture.camera import CameraState, FrameData
from argus.capture.factory import CaptureFactory
from argus.capture.manager import CameraManager
from argus.capture.source_runtime import CameraSourceRuntime
from argus.config.schema import (
    AlertConfig,
    AnomalyConfig,
    CameraConfig,
    MOG2Config,
    PersonFilterConfig,
    SceneGuardConfig,
    SeverityThresholds,
    SimplexConfig,
    SuppressionConfig,
    TemporalConfirmation,
)
from argus.core.pipeline import DetectionPipeline, PipelineMode


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _SyntheticCapture:
    """Keep the real runtime, hub and observer threads, replacing only device I/O."""

    def __init__(self, config):
        self.camera_id = config.camera_id
        self.source = config.source
        self.protocol = config.protocol
        self.state = CameraState()
        self.image = None
        self.stopped = threading.Event()

    def connect(self):
        self.state.connected = True
        return True

    def read(self):
        if self.stopped.wait(0.05) or self.image is None:
            return None
        self.state.total_frames += 1
        self.state.last_frame_time = time.monotonic()
        return FrameData(
            self.image, self.camera_id, self.state.last_frame_time,
            self.state.total_frames, self.image.shape[1::-1],
        )

    def request_stop(self):
        self.stopped.set()

    def stop(self):
        self.request_stop()
        self.state.connected = False


@pytest.fixture(autouse=True)
def synthetic_captures(monkeypatch):
    captures = {}

    def create(config, *, source_declared, stream_id=None):
        capture = _SyntheticCapture(config)
        captures[config.camera_id] = capture
        return capture

    monkeypatch.setattr("argus.capture.manager.create_source_capture", create)
    yield captures
    assert all(not capture.state.connected for capture in captures.values())


def _cam_config(camera_id: str, name: str = "Test") -> CameraConfig:
    return CameraConfig(
        camera_id=camera_id,
        name=name,
        source="synthetic",
        protocol="file",
        fps_target=5,
        resolution=(640, 480),
        scene_guard=SceneGuardConfig(enabled=False),
        mog2=MOG2Config(
            history=50,
            heartbeat_frames=10,
            enable_stabilization=False,
        ),
        person_filter=PersonFilterConfig(model_name="yolo11n.pt"),
        anomaly=AnomalyConfig(threshold=0.5),
        simplex=SimplexConfig(enabled=False),
        watchdog_timeout=5.0,  # Short but valid timeout for testing
    )


def _alert_config() -> AlertConfig:
    return AlertConfig(
        severity_thresholds=SeverityThresholds(info=0.3, low=0.5, medium=0.7, high=0.9),
        temporal=TemporalConfirmation(
            evidence_lambda=0.8,
            evidence_threshold=1.0,
            min_spatial_overlap=0.0,
        ),
        suppression=SuppressionConfig(
            same_zone_window_seconds=10.0,
            same_camera_window_seconds=5.0,
        ),
    )


class TestCameraManagerIntegration:
    """Integration tests for the CameraManager multi-camera orchestrator."""

    def test_preview_source_frames_reach_surface_tracker(self, synthetic_captures):
        """Two textured panes traverse capture, frame hub, observer and real detector."""
        manager = CameraManager([_cam_config("cam_a")], _alert_config())
        try:
            assert manager.start_source("cam_a")
            source = manager.get_camera_source("cam_a")
            assert isinstance(source, CameraSourceRuntime)
            assert manager.get_surface_status("cam_a")["state"] == "collecting"

            image = np.full((480, 640, 3), 222, np.uint8)
            stripes = np.where(np.arange(340)[:, None, None] // 10 % 2, 90, 50)
            for left in (80, 350):
                image[65:405, left:left + 200] = stripes
            synthetic_captures["cam_a"].image = image

            deadline = time.monotonic() + 8
            while True:
                status = manager.get_surface_status("cam_a")
                if status["state"] != "collecting" or time.monotonic() >= deadline:
                    break
                time.sleep(0.05)

            assert status["state"] == "candidate", status
            assert status["reference_size"] == [640, 480]
            assert [r["material"] for r in status["regions"]] == ["glass", "glass"]
            frame = source.latest_frame
            assert frame.identity.camera_id == "cam_a"
            identity = frame.identity
            assert (identity.source_session_id, identity.source_epoch) == source.source_token
            assert not frame.frame.flags.writeable
            assert manager.alert_count == 0
        finally:
            manager.stop_all()
        assert manager.get_surface_status("cam_a") is None
        assert not synthetic_captures["cam_a"].state.connected

    @patch("argus.capture.manager.DetectionPipeline")
    @patch("argus.person.detector.get_shared_yolo", return_value=MagicMock())
    def test_multi_camera_startup_shutdown(self, mock_yolo, MockPipeline):
        """Start 2 cameras, verify independent operation, graceful shutdown."""
        # Setup mock pipeline that simulates running
        mock_instance = MagicMock()
        mock_instance.initialize.return_value = True
        mock_instance.reconcile_auxiliary_desired.return_value = True
        mock_instance.stats = MagicMock(frames_captured=0)
        mock_instance._camera.state.connected = True
        mock_instance.run_once.return_value = None
        mock_instance.get_latest_anomaly_map.return_value = None
        MockPipeline.return_value = mock_instance

        cams = [
            _cam_config("cam_a", "Camera A"),
            _cam_config("cam_b", "Camera B"),
        ]
        manager = CameraManager(cams, _alert_config())

        started = manager.start_all()
        assert len(started) == 2
        assert "cam_a" in started
        assert "cam_b" in started
        assert manager.is_running

        # Give threads a moment to start
        time.sleep(0.1)

        # Verify both cameras are tracked
        statuses = manager.get_status()
        assert len(statuses) == 2
        cam_ids = {s.camera_id for s in statuses}
        assert cam_ids == {"cam_a", "cam_b"}

        # Graceful shutdown
        manager.stop_all()
        assert not manager.is_running

    @patch("argus.capture.manager.DetectionPipeline")
    @patch("argus.person.detector.get_shared_yolo", return_value=MagicMock())
    def test_start_stop_single_camera(self, mock_yolo, MockPipeline):
        """Start all cameras, stop one, verify the other continues."""
        mock_instance = MagicMock()
        mock_instance.initialize.return_value = True
        mock_instance.reconcile_auxiliary_desired.return_value = True
        mock_instance.stats = MagicMock(frames_captured=0)
        mock_instance._camera.state.connected = True
        mock_instance.run_once.return_value = None
        mock_instance.get_latest_anomaly_map.return_value = None
        MockPipeline.return_value = mock_instance

        cams = [
            _cam_config("cam_a"),
            _cam_config("cam_b"),
        ]
        manager = CameraManager(cams, _alert_config())
        manager.start_all()

        time.sleep(0.1)

        # Stop one camera
        manager.stop_camera("cam_a")

        # cam_b should still be tracked
        assert manager.is_running
        statuses = manager.get_status()
        running_ids = {s.camera_id for s in statuses if s.running}
        assert "cam_b" in running_ids

        manager.stop_all()

    @patch("argus.capture.manager.DetectionPipeline")
    @patch("argus.person.detector.get_shared_yolo", return_value=MagicMock())
    def test_start_stop_broadcasts_matching_camera_and_wall_state(
        self, mock_yolo, MockPipeline,
    ):
        """Every lifecycle transition refreshes both camera subscribers."""
        stats = SimpleNamespace(
            frames_captured=0,
            frames_analyzed=0,
            anomalies_detected=0,
            alerts_emitted=0,
            avg_latency_ms=0.0,
            current_fps=0.0,
            frames_dropped_backpressure=0,
        )
        pipeline = MagicMock()
        pipeline.initialize.return_value = True
        pipeline.reconcile_auxiliary_desired.return_value = True
        pipeline.get_detector_status.return_value = SimpleNamespace(mode="loaded")
        pipeline.stats = stats
        pipeline._camera.state.connected = True
        pipeline.run_once.return_value = None
        pipeline.last_detection_failed = False
        pipeline.segmenter_consecutive_failures = 0
        pipeline.last_inference_record = None
        pipeline.get_latest_anomaly_map.return_value = None
        pipeline.get_capture_status.return_value = {"degraded": False}
        pipeline.get_wall_status.return_value = {
            "current_score": 0.0,
            "score_sparkline": [],
        }
        MockPipeline.return_value = pipeline

        events: list[tuple[str, dict]] = []
        manager = CameraManager(
            [_cam_config("cam_a", "Camera A")],
            _alert_config(),
            on_status_change=lambda topic, payload: events.append((topic, payload)),
        )

        assert manager.start_camera("cam_a") is True
        assert [topic for topic, _ in events[-2:]] == ["cameras", "wall"]
        start_camera_payload = events[-2][1]
        start_wall_payload = events[-1][1]["cameras"][0]
        assert start_camera_payload == manager.get_camera_status_payload("cam_a")
        assert start_camera_payload["running"] is True
        assert start_camera_payload["connected"] is True
        assert start_wall_payload["status"] == "online"
        camera_thread = manager._threads["cam_a"]

        manager.stop_camera("cam_a")

        assert [topic for topic, _ in events[-2:]] == ["cameras", "wall"]
        stop_camera_payload = events[-2][1]
        stop_wall_payload = events[-1][1]["cameras"][0]
        assert stop_camera_payload == manager.get_camera_status_payload("cam_a")
        assert stop_camera_payload["running"] is False
        assert stop_camera_payload["connected"] is False
        assert stop_wall_payload["status"] == "offline"
        assert camera_thread.is_alive() is False

        manager.stop_all()

    def test_disconnect_and_reconnect_publish_camera_and_wall_refreshes(self):
        """Capture connection transitions are visible without waiting for polling."""
        events: list[tuple[str, dict]] = []
        manager = CameraManager(
            [_cam_config("cam_a", "Camera A")],
            _alert_config(),
            on_status_change=lambda topic, payload: events.append((topic, payload)),
        )

        stats = SimpleNamespace(
            frames_captured=0,
            frames_analyzed=0,
            anomalies_detected=0,
            alerts_emitted=0,
            avg_latency_ms=0.0,
            current_fps=0.0,
            frames_dropped_backpressure=0,
        )
        camera = SimpleNamespace(
            state=SimpleNamespace(connected=True),
            reconnect=MagicMock(return_value=True),
        )
        pipeline = SimpleNamespace(
            _camera=camera,
            stats=stats,
            mode=PipelineMode.ACTIVE,
            get_capture_status=lambda: {"degraded": False},
            get_wall_status=lambda: {
                "current_score": 0.0,
                "score_sparkline": [],
            },
            shutdown=lambda: None,
        )
        runner = SimpleNamespace(pipeline=pipeline)
        iterations = 0

        def run_once():
            nonlocal iterations
            iterations += 1
            if iterations == 1:
                camera.state.connected = False
            elif iterations == 2:
                camera.state.connected = True
            else:
                manager._runners.pop("cam_a", None)
            return None

        runner.run_once = run_once
        manager._pipelines["cam_a"] = pipeline
        manager._runners["cam_a"] = runner
        camera_thread = threading.Thread(target=manager._camera_loop, args=("cam_a", runner))
        manager._threads["cam_a"] = camera_thread
        try:
            camera_thread.start()
            camera_thread.join(timeout=5)
            assert not camera_thread.is_alive()

            camera_events = [payload for topic, payload in events if topic == "cameras"]
            wall_events = [payload for topic, payload in events if topic == "wall"]
            assert [payload["connected"] for payload in camera_events] == [False, True]
            assert len(wall_events) == 2
            assert iterations == 3
        finally:
            manager.stop_all()

    @patch("argus.capture.manager.DetectionPipeline")
    @patch("argus.person.detector.get_shared_yolo", return_value=MagicMock())
    def test_concurrent_start_same_camera_is_idempotent(self, mock_yolo, MockPipeline):
        """Startup and manual start must not create duplicate pipelines."""
        init_entered = threading.Event()
        release_init = threading.Event()
        mock_instance = MagicMock()
        mock_instance.stats = MagicMock(frames_captured=0)
        mock_instance._camera.state.connected = True
        mock_instance.run_once.return_value = None
        mock_instance.get_latest_anomaly_map.return_value = None
        mock_instance.get_detector_status.return_value = SimpleNamespace(mode="ssim_fallback")

        def _initialize():
            init_entered.set()
            assert release_init.wait(timeout=5)
            return True

        mock_instance.initialize.side_effect = _initialize
        mock_instance.reconcile_auxiliary_desired.return_value = True
        MockPipeline.return_value = mock_instance

        manager = CameraManager([_cam_config("cam_a")], _alert_config())
        first_result: list[bool] = []
        first = threading.Thread(target=lambda: first_result.append(manager.start_camera("cam_a")))
        first.start()
        assert init_entered.wait(timeout=5)

        second_result = manager.start_camera("cam_a")
        release_init.set()
        first.join(timeout=5)

        assert first_result == [True]
        assert second_result is True
        assert MockPipeline.call_count == 1
        assert list(manager._threads) == ["cam_a"]
        manager.stop_all()

    @patch("argus.capture.manager.DetectionPipeline")
    @patch("argus.person.detector.get_shared_yolo", return_value=MagicMock())
    def test_pipeline_mode_switching_via_manager(self, mock_yolo, MockPipeline):
        """Mode switching through CameraManager reaches the pipeline."""
        mock_instance = MagicMock()
        mock_instance.initialize.return_value = True
        mock_instance.reconcile_auxiliary_desired.return_value = True
        mock_instance.stats = MagicMock(frames_captured=0)
        mock_instance._camera.state.connected = True
        mock_instance.run_once.return_value = None
        mock_instance.get_latest_anomaly_map.return_value = None
        mock_instance.mode = PipelineMode.ACTIVE
        MockPipeline.return_value = mock_instance

        cams = [_cam_config("cam_a")]
        manager = CameraManager(cams, _alert_config())
        manager.start_all()

        time.sleep(0.1)

        # Switch mode
        result = manager.set_pipeline_mode("cam_a", PipelineMode.MAINTENANCE)
        assert result is True
        mock_instance.set_mode.assert_called_with(PipelineMode.MAINTENANCE)

        # Non-existent camera
        result = manager.set_pipeline_mode("nonexistent", PipelineMode.ACTIVE)
        assert result is False

        manager.stop_all()

    @patch("argus.capture.manager.DetectionPipeline")
    @patch("argus.person.detector.get_shared_yolo", return_value=MagicMock())
    def test_runtime_source_identity_is_passed_to_pipeline(self, mock_yolo, MockPipeline):
        """Runtime source rewrites keep declared and runtime source visible."""
        cam = CameraConfig(
            camera_id="usb_cam",
            name="USB",
            source="0",
            protocol="usb",
            fps_target=5,
            resolution=(640, 480),
            scene_guard=SceneGuardConfig(enabled=False),
            mog2=MOG2Config(history=50, heartbeat_frames=10, enable_stabilization=False),
            person_filter=PersonFilterConfig(model_name="yolo11n.pt"),
            anomaly=AnomalyConfig(threshold=0.5),
            simplex=SimplexConfig(enabled=False),
            watchdog_timeout=5.0,
        )
        mock_instance = MagicMock()
        mock_instance.camera_config = cam.model_copy(
            update={
                "source": "rtsp://127.0.0.1:8554/usb_cam",
                "protocol": "rtsp",
            },
        )
        mock_instance.initialize.return_value = True
        mock_instance.reconcile_auxiliary_desired.return_value = True
        mock_instance.stats = MagicMock(frames_captured=0)
        mock_instance._camera.state.connected = True
        mock_instance.run_once.return_value = None
        mock_instance.get_latest_anomaly_map.return_value = None
        MockPipeline.return_value = mock_instance

        def resolver(config):
            return config.model_copy(
                update={
                    "source": "rtsp://127.0.0.1:8554/usb_cam",
                    "protocol": "rtsp",
                },
            )

        manager = CameraManager([cam], _alert_config(), source_resolver=resolver)
        assert manager.start_camera("usb_cam") is True

        _, kwargs = MockPipeline.call_args
        assert kwargs["camera_config"].source == "rtsp://127.0.0.1:8554/usb_cam"
        assert kwargs["frame_identity_declared_source"] == "0"
        assert kwargs["frame_identity_runtime_source"] == "rtsp://127.0.0.1:8554/usb_cam"
        assert kwargs["frame_identity_stream_id"] == "usb_cam"

        manager.stop_all()

    @patch("argus.capture.manager.DetectionPipeline")
    @patch("argus.person.detector.get_shared_yolo", return_value=MagicMock())
    def test_alert_callback_routing(self, mock_yolo, MockPipeline):
        """Alerts from pipelines are routed through the manager's callback."""
        alerts_received = []

        mock_instance = MagicMock()
        mock_instance.initialize.return_value = True
        mock_instance.reconcile_auxiliary_desired.return_value = True
        mock_instance.stats = MagicMock(frames_captured=0)
        mock_instance._camera.state.connected = True
        mock_instance.run_once.return_value = None
        mock_instance.get_latest_anomaly_map.return_value = None
        MockPipeline.return_value = mock_instance

        cams = [_cam_config("cam_a")]
        manager = CameraManager(
            cams, _alert_config(), on_alert=alerts_received.append
        )
        manager.start_all()

        # The on_alert passed to CameraManager wraps before calling user callback.
        # Verify the manager tracks alert count internally.
        assert manager.alert_count == 0

        manager.stop_all()

    @patch("argus.capture.manager.DetectionPipeline")
    @patch("argus.person.detector.get_shared_yolo", return_value=MagicMock())
    def test_init_failure_handled(self, mock_yolo, MockPipeline):
        """A failed pipeline must not be reported as a running detection task."""
        mock_instance = MagicMock()
        mock_instance.initialize.return_value = False  # Simulate failure
        MockPipeline.return_value = mock_instance

        cams = [_cam_config("cam_a")]
        manager = CameraManager(cams, _alert_config())

        try:
            started = manager.start_all()
            mock_instance.initialize.assert_called_once_with()
            assert len(started) == 0
        finally:
            # Preview acquisition is independent of inference initialization.
            manager.stop_all()

    def test_get_status_empty(self):
        """Get status with no cameras configured returns empty list."""
        manager = CameraManager([], _alert_config())
        statuses = manager.get_status()
        assert statuses == []

    def test_severity_downgrade(self):
        """Test the static severity downgrade utility."""
        from argus.config.schema import AlertSeverity

        result = CameraManager._downgrade_severity(AlertSeverity.HIGH, 1)
        assert result == AlertSeverity.MEDIUM

        result = CameraManager._downgrade_severity(AlertSeverity.HIGH, 3)
        assert result == AlertSeverity.INFO

        result = CameraManager._downgrade_severity(AlertSeverity.INFO, 1)
        assert result == AlertSeverity.INFO

    @patch("argus.capture.manager.DetectionPipeline")
    @patch("argus.person.detector.get_shared_yolo", return_value=MagicMock())
    def test_source_resolver_feeds_runtime_copy_but_config_stays_original(
        self, mock_yolo, MockPipeline
    ):
        """Runtime source resolution should not mutate persisted camera config."""
        original = _cam_config("usb_cam", "USB Camera").model_copy(
            update={"source": "0", "protocol": "usb"}
        )
        runtime_source = "rtsp://127.0.0.1:8554/usb_cam"
        pipeline_instances = []

        def make_pipeline(**kwargs):
            instance = MagicMock()
            instance.camera_config = kwargs["camera_config"]
            instance.initialize.return_value = True
            instance.reconcile_auxiliary_desired.return_value = True
            instance.get_detector_status.return_value = MagicMock(mode="loaded")
            instance.stats = MagicMock(frames_captured=0)
            instance._camera.state.connected = True
            instance.run_once.return_value = None
            instance.get_latest_anomaly_map.return_value = None
            pipeline_instances.append(instance)
            return instance

        MockPipeline.side_effect = make_pipeline

        def source_resolver(config: CameraConfig) -> CameraConfig:
            assert config is original
            return config.model_copy(
                update={"source": runtime_source, "protocol": "rtsp"}
            )

        manager = CameraManager(
            [original],
            _alert_config(),
            source_resolver=source_resolver,
        )

        try:
            assert manager.start_all() == ["usb_cam"]

            pipeline_config = MockPipeline.call_args.kwargs["camera_config"]
            assert pipeline_config is not original
            assert pipeline_config.source == runtime_source
            assert pipeline_config.protocol == "rtsp"

            persisted = manager.get_camera_config("usb_cam")
            assert persisted is original
            assert persisted.source == "0"
            assert persisted.protocol == "usb"
            assert original.source == "0"
            assert original.protocol == "usb"
        finally:
            manager.stop_all()

        assert pipeline_instances

    def test_capture_factory_uses_runtime_detection_input(self):
        """Factory should open the detection source, not the persisted USB source."""
        config = _cam_config("usb_cam", "USB Camera").model_copy(
            update={"source": "0", "protocol": "usb"}
        )
        plan = CameraRuntimePlanner.build(config)

        with patch("argus.capture.factory.CameraCapture") as MockCameraCapture:
            capture = CaptureFactory.create(plan.detection, config)

        assert capture is MockCameraCapture.return_value
        MockCameraCapture.assert_called_once_with(
            camera_id="usb_cam",
            source="rtsp://127.0.0.1:8554/usb_cam",
            protocol="rtsp",
            fps_target=config.fps_target,
            resolution=config.resolution,
            reconnect_delay=config.reconnect_delay,
            max_reconnect_attempts=config.max_reconnect_attempts,
        )

    def test_detection_pipeline_uses_injected_capture(self):
        """Injected capture adapters should bypass the legacy capture branch."""
        cam_config = _cam_config("cam_a")
        alert_config = _alert_config()
        capture = MagicMock()
        capture.protocol = "file"

        with (
            patch("argus.core.pipeline.CameraCapture") as MockCameraCapture,
            patch("argus.core.pipeline.MOG2PreFilter"),
            patch("argus.core.pipeline.YOLOObjectDetector"),
            patch("argus.core.pipeline.AnomalibDetector"),
            patch("argus.core.pipeline.AlertGrader"),
            patch("argus.core.pipeline.ZoneMaskEngine"),
            patch("argus.core.pipeline.METRICS"),
        ):
            pipeline = DetectionPipeline(
                camera_config=cam_config,
                alert_config=alert_config,
                capture=capture,
            )

        assert pipeline._camera is capture
        MockCameraCapture.assert_not_called()
