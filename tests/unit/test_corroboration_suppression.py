"""Tests for F4: force-corroboration zone mode in CameraManager.

When a zone has ``require_corroboration=True`` and the cross-camera correlator
reports the alert as uncorroborated, the manager MUST drop the alert entirely
(no dispatch) rather than downgrading severity.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from argus.alerts.grader import Alert
from argus.capture.camera import CameraState
from argus.capture.manager import CameraManager
from argus.config.schema import (
    AlertConfig,
    AlertSeverity,
    AnomalyConfig,
    CameraConfig,
    CameraOverlapConfig,
    CrossCameraConfig,
    MOG2Config,
    PersonFilterConfig,
    SeverityThresholds,
    SimplexConfig,
    SuppressionConfig,
    TemporalConfirmation,
    ZoneConfig,
    ZonePriority,
)


class _FakeConnectedCapture:
    """Controllable connected capture adapter for CameraSourceRuntime in unit tests."""

    def __init__(self, config: CameraConfig) -> None:
        self.camera_id = config.camera_id
        self.source = config.source
        self.protocol = config.protocol
        self.state = CameraState()
        self._stopped = threading.Event()

    def connect(self) -> bool:
        self.state.connected = True
        return True

    def read(self):
        self._stopped.wait(0.05)
        return None

    def request_stop(self) -> None:
        self._stopped.set()

    def stop(self) -> None:
        self.request_stop()
        self.state.connected = False


@pytest.fixture(autouse=True)
def _fake_source_capture(monkeypatch):
    monkeypatch.setattr(
        "argus.capture.manager.create_source_capture",
        lambda config, *, source_declared, stream_id=None: _FakeConnectedCapture(config),
    )


def _cam_config(
    camera_id: str,
    zones: list[ZoneConfig],
) -> CameraConfig:
    """Build a minimal camera config with the given zones."""
    return CameraConfig(
        camera_id=camera_id,
        name=camera_id,
        source="synthetic",
        protocol="file",
        fps_target=5,
        resolution=(640, 480),
        zones=zones,
        mog2=MOG2Config(
            history=50,
            heartbeat_frames=10,
            enable_stabilization=False,
        ),
        person_filter=PersonFilterConfig(model_name="yolo11n.pt"),
        anomaly=AnomalyConfig(threshold=0.5),
        simplex=SimplexConfig(enabled=False),
        watchdog_timeout=5.0,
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


def _cross_config() -> CrossCameraConfig:
    return CrossCameraConfig(
        enabled=True,
        overlap_pairs=[
            CameraOverlapConfig(
                camera_a="cam_a",
                camera_b="cam_b",
                homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            ),
        ],
        corroboration_threshold=0.3,
        max_age_seconds=5.0,
        uncorroborated_severity_downgrade=1,
    )


def _make_alert(zone_id: str, severity: AlertSeverity = AlertSeverity.HIGH) -> Alert:
    return Alert(
        alert_id=f"ALT-test-{zone_id}",
        camera_id="cam_a",
        zone_id=zone_id,
        severity=severity,
        anomaly_score=0.95,
        timestamp=0.0,
        frame_number=1,
    )


def _captured_alert_handler(mock_pipeline_cls, camera_id: str = "cam_a"):
    """Extract the ``on_alert`` callback captured for ``camera_id``."""
    assert mock_pipeline_cls.called
    for _args, kwargs in mock_pipeline_cls.call_args_list:
        cam_cfg = kwargs.get("camera_config")
        if cam_cfg is not None and cam_cfg.camera_id == camera_id:
            handler = kwargs.get("on_alert")
            assert handler is not None, "DetectionPipeline was not constructed with on_alert"
            return handler
    raise AssertionError(f"DetectionPipeline was not constructed for {camera_id}")


class TestForceCorroboration:
    """F4: uncorroborated alerts from zones with require_corroboration=True are dropped."""

    def _patched_manager(
        self,
        MockPipeline,
        zones: list[ZoneConfig],
        correlator_result_corroborated: bool,
    ) -> tuple[CameraManager, list[Alert]]:
        """Build a manager whose correlator deterministically returns the given result."""
        alerts_received: list[Alert] = []
        manager = CameraManager(
            [_cam_config("cam_a", zones), _cam_config("cam_b", [])],
            _alert_config(),
            on_alert=alerts_received.append,
            cross_camera_config=_cross_config(),
        )

        def _build_mock_pipeline(*_args, **kwargs):
            cam_cfg = kwargs["camera_config"]
            cam_id = cam_cfg.camera_id
            inst = MagicMock()
            inst.camera_config = cam_cfg
            inst.initialize.return_value = True
            inst.reconcile_auxiliary_desired.return_value = True
            inst.stats = MagicMock(frames_captured=0)
            inst._camera.state.connected = True
            inst.run_once.return_value = None
            inst.get_latest_anomaly_map.return_value = None

            def _latest_identity():
                src = manager.get_camera_source(cam_id)
                token = src.source_token if src is not None else None
                if token is None:
                    return None
                return SimpleNamespace(
                    source_session_id=token[0],
                    source_epoch=token[1],
                )

            inst.get_latest_frame_identity.side_effect = _latest_identity
            return inst

        MockPipeline.side_effect = _build_mock_pipeline

        # Replace the correlator with a deterministic mock.
        correlator_mock = MagicMock()
        correlator_mock.check.return_value = MagicMock(
            corroborated=correlator_result_corroborated,
            partner_camera="cam_b",
            partner_score_at_location=0.2 if not correlator_result_corroborated else 0.8,
            status="corroborated" if correlator_result_corroborated else "partner_observed_normal",
        )
        manager._correlator = correlator_mock

        return manager, alerts_received

    @patch("argus.capture.manager.DetectionPipeline")
    @patch("argus.person.detector.get_shared_yolo", return_value=MagicMock())
    def test_require_corroboration_suppresses_uncorroborated_alert(
        self, _yolo, MockPipeline,
    ):
        """Zone with require_corroboration=True → uncorroborated alert dropped entirely."""
        strict_zone = ZoneConfig(
            zone_id="critical_zone",
            name="Critical",
            polygon=[(0, 0), (10, 0), (10, 10), (0, 10)],
            priority=ZonePriority.CRITICAL,
            require_corroboration=True,
        )
        manager, alerts_received = self._patched_manager(
            MockPipeline, [strict_zone], correlator_result_corroborated=False,
        )

        # Start the camera so _alert_handler is constructed and passed to pipeline.
        started = manager.start_all()
        assert "cam_a" in started
        try:
            handler = _captured_alert_handler(MockPipeline, "cam_a")
            alert = _make_alert("critical_zone", severity=AlertSeverity.HIGH)

            accepted = handler(alert)

            assert accepted is False
            manager._correlator.check.assert_called_once()
            # Alert should have been dropped — dispatcher never called.
            assert alerts_received == []
            # Internal counter also should not advance for suppressed alerts.
            assert manager.alert_count == 0
        finally:
            manager.stop_all()

    @patch("argus.capture.manager.DetectionPipeline")
    @patch("argus.person.detector.get_shared_yolo", return_value=MagicMock())
    def test_require_corroboration_off_falls_back_to_severity_downgrade(
        self, _yolo, MockPipeline,
    ):
        """Zone with require_corroboration=False → existing downgrade behavior preserved."""
        relaxed_zone = ZoneConfig(
            zone_id="relaxed_zone",
            name="Relaxed",
            polygon=[(0, 0), (10, 0), (10, 10), (0, 10)],
            priority=ZonePriority.STANDARD,
            require_corroboration=False,
        )
        manager, alerts_received = self._patched_manager(
            MockPipeline, [relaxed_zone], correlator_result_corroborated=False,
        )
        started = manager.start_all()
        assert "cam_a" in started
        try:
            handler = _captured_alert_handler(MockPipeline, "cam_a")
            alert = _make_alert("relaxed_zone", severity=AlertSeverity.HIGH)

            accepted = handler(alert)

            assert accepted is True
            manager._correlator.check.assert_called_once()
            # Alert still dispatched — with severity downgraded by 1 level.
            assert len(alerts_received) == 1
            dispatched = alerts_received[0]
            assert dispatched.corroborated is False
            # HIGH (3) -> MEDIUM (2) after downgrade of 1 level.
            assert dispatched.severity == AlertSeverity.MEDIUM
        finally:
            manager.stop_all()

    @patch("argus.capture.manager.DetectionPipeline")
    @patch("argus.person.detector.get_shared_yolo", return_value=MagicMock())
    def test_require_corroboration_true_but_corroborated_passes_through(
        self, _yolo, MockPipeline,
    ):
        """Zone with require_corroboration=True but alert IS corroborated → dispatch normally."""
        strict_zone = ZoneConfig(
            zone_id="critical_zone",
            name="Critical",
            polygon=[(0, 0), (10, 0), (10, 10), (0, 10)],
            priority=ZonePriority.CRITICAL,
            require_corroboration=True,
        )
        manager, alerts_received = self._patched_manager(
            MockPipeline, [strict_zone], correlator_result_corroborated=True,
        )
        started = manager.start_all()
        assert "cam_a" in started
        try:
            handler = _captured_alert_handler(MockPipeline, "cam_a")
            alert = _make_alert("critical_zone", severity=AlertSeverity.HIGH)

            accepted = handler(alert)

            assert accepted is True
            manager._correlator.check.assert_called_once()
            assert len(alerts_received) == 1
            assert alerts_received[0].corroborated is True
            # No downgrade because corroborated.
            assert alerts_received[0].severity == AlertSeverity.HIGH
        finally:
            manager.stop_all()

    def test_zone_requires_corroboration_helper_handles_missing_zone(self):
        """The helper safely returns False for unknown zone IDs (default zone, etc)."""
        relaxed_zone = ZoneConfig(
            zone_id="z1",
            name="Z1",
            polygon=[(0, 0), (10, 0), (10, 10), (0, 10)],
            priority=ZonePriority.STANDARD,
            require_corroboration=False,
        )
        manager = CameraManager(
            [_cam_config("cam_a", [relaxed_zone])],
            _alert_config(),
        )
        # Unknown camera
        assert manager._zone_requires_corroboration("cam_unknown", "z1") is False
        # Unknown zone
        assert manager._zone_requires_corroboration("cam_a", "nonexistent") is False
        # Existing relaxed zone
        assert manager._zone_requires_corroboration("cam_a", "z1") is False

    def test_zone_requires_corroboration_helper_detects_strict_zone(self):
        """The helper returns True for zones where require_corroboration is set."""
        strict_zone = ZoneConfig(
            zone_id="critical",
            name="Critical",
            polygon=[(0, 0), (10, 0), (10, 10), (0, 10)],
            priority=ZonePriority.CRITICAL,
            require_corroboration=True,
        )
        manager = CameraManager(
            [_cam_config("cam_a", [strict_zone])],
            _alert_config(),
        )
        assert manager._zone_requires_corroboration("cam_a", "critical") is True

    def test_zone_requires_corroboration_reads_hot_updated_live_pipeline_zones(self):
        """Hot-updated zones on a live pipeline take precedence over static config."""
        relaxed_zone = ZoneConfig(
            zone_id="z1",
            name="Z1",
            polygon=[(0, 0), (10, 0), (10, 10), (0, 10)],
            priority=ZonePriority.STANDARD,
            require_corroboration=False,
        )
        strict_zone = relaxed_zone.model_copy(update={"require_corroboration": True})
        manager = CameraManager(
            [_cam_config("cam_a", [relaxed_zone])],
            _alert_config(),
        )
        manager._pipelines["cam_a"] = SimpleNamespace(
            camera_config=SimpleNamespace(zones=[strict_zone]),
        )
        assert manager._zone_requires_corroboration("cam_a", "z1") is True
