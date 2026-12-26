"""Regression tests for Phase 2 func-detect-alert backend functional fixes."""

from __future__ import annotations

import io
import json
import time
import zipfile
from concurrent.futures import Future
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from argus.alerts.dispatcher import AlertDispatcher
from argus.alerts.grader import Alert, AlertSeverity, DetectionType
from argus.anomaly.detector import AnomalyResult
from argus.capture.camera import FrameData
from argus.config.schema import (
    AlertConfig,
    AnomalyConfig,
    ArgusConfig,
    AudioAlertConfig,
    AudioAlertSeverityConfig,
    AuthConfig,
    CalibrationConfig,
    CameraConfig,
    DriftConfig,
    FastMotionConfig,
    LowLightConfig,
    MOG2Config,
    PersonFilterConfig,
    RingBufferConfig,
    SceneGuardConfig,
    SensorFusionConfig,
    SeverityThresholds,
    SimplexConfig,
    SuppressionConfig,
    TemporalConfirmation,
    WebhookConfig,
    ZoneConfig,
)
from argus.core.alert_ring_buffer import (
    AlertFrameBuffer,
    FrameSnapshot,
    RecordingStatus,
    SolidifiedRecording,
)
from argus.core.pipeline import DetectionPipeline, PipelineMode
from argus.dashboard.app import create_app
from argus.dashboard.auth import create_session_token, hash_password
from argus.person.detector import ObjectDetectionResult
from argus.prefilter.mog2 import PreFilterResult
from argus.storage.alert_recording import AlertRecordingStore
from argus.storage.audit import AuditLogger
from argus.storage.database import Database
from argus.storage.models import AlertRecord, LabelingQueueRecord


def _inline_futures(*results):
    futures = []
    for res in results:
        fut: Future = Future()
        fut.set_result(res)
        futures.append(fut)
    return futures


def _make_configs(**cam_overrides):
    defaults = dict(
        camera_id="fix_cam",
        name="Fix Camera",
        source="test.mp4",
        protocol="file",
        fps_target=10,
        resolution=(320, 240),
        scene_guard=SceneGuardConfig(enabled=False),
        mog2=MOG2Config(history=500, heartbeat_frames=100),
        person_filter=PersonFilterConfig(model_name="yolo11n.pt", skip_frame_on_person=True),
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
        calibration=CalibrationConfig(enabled=True),
    )
    return cam, alert


def _make_alert(alert_id: str = "ALT-FIX-001", severity: AlertSeverity = AlertSeverity.HIGH) -> Alert:
    return Alert(
        alert_id=alert_id,
        camera_id="fix_cam",
        zone_id="zone_a",
        severity=severity,
        anomaly_score=0.95,
        timestamp=time.time(),
        frame_number=10,
        detection_type=DetectionType.ANOMALY,
    )


def _jpeg(w: int = 160, h: int = 120, val: int = 120) -> bytes:
    img = np.full((h, w, 3), val, dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes()


# ---------------------------------------------------------------------------
# Fix 1 (#10): Alert dispatch vs recording persistence race
# ---------------------------------------------------------------------------


def test_recording_persisted_before_on_alert_ws_and_webhook_dispatch(tmp_path):
    """Accepted alerts must have has_recording=True & replay_ready=True in WS/webhook."""
    cam, alert_cfg = _make_configs(ring_buffer=RingBufferConfig(enabled=True))
    db = Database(database_url=f"sqlite:///{tmp_path / 'race.db'}")
    db.initialize()
    ws_events: list[tuple[str, dict]] = []
    dispatcher = AlertDispatcher(
        config=alert_cfg,
        database=db,
        alerts_dir=tmp_path / "alerts",
        on_alert=lambda topic, payload: ws_events.append((topic, payload)),
    )
    store = MagicMock()
    store.save.side_effect = lambda rec: (str(tmp_path / "recordings" / rec.alert_id), 2048)

    try:
        with (
            patch("argus.core.pipeline.MOG2PreFilter"),
            patch("argus.core.pipeline.YOLOObjectDetector"),
            patch("argus.core.pipeline.AnomalibDetector"),
            patch("argus.core.pipeline.AlertGrader"),
            patch("argus.core.pipeline.CameraCapture"),
            patch("argus.core.pipeline.ZoneMaskEngine") as mock_zone,
            patch("argus.core.pipeline.METRICS"),
        ):
            mock_zone.return_value.apply.side_effect = lambda f: f
            mock_zone.return_value.get_include_zones.return_value = []
            pipeline = DetectionPipeline(
                camera_config=cam,
                alert_config=alert_cfg,
                on_alert=dispatcher.dispatch,
                recording_store=store,
                database=db,
            )

        pipeline._prefilter = MagicMock()
        pipeline._prefilter.process.return_value = PreFilterResult(has_change=True, change_ratio=0.1)
        pipeline._anomaly_detector = MagicMock()
        pipeline._anomaly_detector.is_calibrated = False
        pipeline._anomaly_detector.threshold = 0.7
        pipeline._alert_grader = MagicMock()
        pipeline._alert_grader.get_cusum_state.return_value = None
        pipeline._mode = PipelineMode.ACTIVE
        pipeline._learning_start_time = None

        emitted = _make_alert("ALT-RACE-001")
        pipeline._evaluate_zones = MagicMock(return_value=emitted)

        frame = np.random.default_rng(42).integers(0, 255, (240, 320, 3), dtype=np.uint8)
        fd = FrameData(frame=frame, camera_id="fix_cam", timestamp=100.0, frame_number=1, resolution=(320, 240))

        with patch.object(pipeline, "_inference_executor") as executor:
            executor.submit.side_effect = _inline_futures(
                ObjectDetectionResult(has_persons=False),
                AnomalyResult(anomaly_score=0.95, anomaly_map=None, is_anomalous=True, threshold=0.7),
            )
            result = pipeline.process_frame(fd)

        dispatcher.flush_db_queue()

        assert result is emitted
        store.save.assert_called_once()
        alert_ws = next(p for t, p in ws_events if t == "alerts")
        assert alert_ws["alert_id"] == "ALT-RACE-001"
        assert alert_ws["has_recording"] is True
        assert alert_ws["replay_ready"] is True
        assert alert_ws["recording_status"] == "recording"
        assert db.get_alert_recording("ALT-RACE-001") is not None
    finally:
        dispatcher.close()
        db.close()


def test_suppressed_alert_cleans_up_persisted_recording_and_db_row(tmp_path):
    """When _on_alert returns False, pre-persisted recording & DB row are cleaned up."""
    cam, alert_cfg = _make_configs(ring_buffer=RingBufferConfig(enabled=True))
    db = Database(database_url=f"sqlite:///{tmp_path / 'suppress.db'}")
    db.initialize()
    store = MagicMock()
    store.save.side_effect = lambda rec: (str(tmp_path / "recordings" / rec.alert_id), 1024)

    try:
        with (
            patch("argus.core.pipeline.MOG2PreFilter"),
            patch("argus.core.pipeline.YOLOObjectDetector"),
            patch("argus.core.pipeline.AnomalibDetector"),
            patch("argus.core.pipeline.AlertGrader"),
            patch("argus.core.pipeline.CameraCapture"),
            patch("argus.core.pipeline.ZoneMaskEngine") as mock_zone,
            patch("argus.core.pipeline.METRICS"),
        ):
            mock_zone.return_value.apply.side_effect = lambda f: f
            mock_zone.return_value.get_include_zones.return_value = []
            pipeline = DetectionPipeline(
                camera_config=cam,
                alert_config=alert_cfg,
                on_alert=lambda _a: False,
                recording_store=store,
                database=db,
            )

        pipeline._alert_ring_buffer = AlertFrameBuffer(fps=10, pre_seconds=2, post_seconds=5)
        emitted = _make_alert("ALT-SUP-001")
        snap = FrameSnapshot(
            timestamp=time.time(),
            frame_jpeg=_jpeg(),
            anomaly_score=0.95,
            simplex_score=None,
            cusum_evidence={},
            yolo_persons=[],
            frame_number=1,
        )
        emitted._solidified_recording = SolidifiedRecording(
            alert_id="ALT-SUP-001",
            camera_id="fix_cam",
            severity="high",
            trigger_timestamp=emitted.timestamp,
            trigger_frame_index=0,
            frames=[snap],
            fps=10,
            status=RecordingStatus.RECORDING,
        )
        pipeline._alert_ring_buffer.start_post_capture("ALT-SUP-001", "high", emitted.timestamp)

        delivered, suppressed = pipeline._deliver_frame_alerts([emitted], cam_id="fix_cam")

        assert delivered == []
        assert suppressed == [emitted]
        store.delete_recording.assert_called_once_with("ALT-SUP-001")
        assert db.get_alert_recording("ALT-SUP-001") is None
        assert "ALT-SUP-001" not in pipeline._alert_ring_buffer.get_pending_captures()
        assert emitted._has_recording is False
        assert emitted._replay_ready is False
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Fix 2 (#9) & Fix 3 (#11): Runtime Webhook enablement + Audio Alerts
# ---------------------------------------------------------------------------


def test_dispatcher_runtime_webhook_enable_starts_worker_and_refreshes_timeout(tmp_path):
    db = Database(database_url=f"sqlite:///{tmp_path / 'wh.db'}")
    db.initialize()
    initial_cfg = AlertConfig(webhook=WebhookConfig(enabled=False, url="", timeout=5.0))
    dispatcher = AlertDispatcher(config=initial_cfg, database=db, alerts_dir=tmp_path / "alerts")
    try:
        assert dispatcher._webhook_thread is None

        # Enable webhook at runtime via update_config()
        created_timeouts: list[float] = []
        posted_urls: list[str] = []

        class FakeClient:
            def __init__(self, timeout: float):
                self.timeout = timeout
                self.closed = False
                created_timeouts.append(timeout)

            def post(self, url, json=None, headers=None):
                posted_urls.append(url)
                resp = MagicMock()
                resp.raise_for_status = MagicMock()
                return resp

            def close(self):
                self.closed = True

        with patch("httpx.Client", side_effect=lambda timeout: FakeClient(timeout)):
            enabled_cfg = AlertConfig(
                webhook=WebhookConfig(enabled=True, url="http://example.invalid/hook", timeout=12.0),
            )
            dispatcher.update_config(enabled_cfg)
            assert dispatcher._webhook_thread is not None
            assert dispatcher._webhook_thread.is_alive()

            dispatcher.dispatch(_make_alert("ALT-WH-1"))
            deadline = time.monotonic() + 3.0
            while not posted_urls and time.monotonic() < deadline:
                time.sleep(0.05)
            assert posted_urls == ["http://example.invalid/hook"]
            assert created_timeouts == [12.0]
            first_client = dispatcher._http_client

            # Update timeout -> old client closed & recreated with new timeout
            updated_cfg = AlertConfig(
                webhook=WebhookConfig(enabled=True, url="http://example.invalid/hook2", timeout=25.0),
            )
            dispatcher.update_config(updated_cfg)
            assert first_client.closed is True
            assert dispatcher._http_client is None

            dispatcher.dispatch(_make_alert("ALT-WH-2"))
            deadline = time.monotonic() + 3.0
            while len(posted_urls) < 2 and time.monotonic() < deadline:
                time.sleep(0.05)
            assert posted_urls == ["http://example.invalid/hook", "http://example.invalid/hook2"]
            assert created_timeouts == [12.0, 25.0]
    finally:
        dispatcher.close()
        db.close()


def test_dispatcher_audio_alerts_respects_enabled_and_hot_updates(tmp_path):
    db = Database(database_url=f"sqlite:///{tmp_path / 'audio.db'}")
    db.initialize()
    captured: list[tuple[str, dict]] = []
    audio_cfg = AudioAlertConfig(
        low=AudioAlertSeverityConfig(enabled=False, sound="beep_single"),
        medium=AudioAlertSeverityConfig(enabled=True, sound="beep_single"),
        high=AudioAlertSeverityConfig(enabled=True, sound="beep_double_voice", voice_template="{camera} high"),
    )
    dispatcher = AlertDispatcher(
        config=AlertConfig(),
        database=db,
        alerts_dir=tmp_path / "alerts",
        on_alert=lambda topic, payload: captured.append((topic, payload)),
        audio_config=audio_cfg,
    )
    try:
        # Low audio disabled -> no audio_alert broadcast
        dispatcher.dispatch(_make_alert("ALT-AUD-LOW", severity=AlertSeverity.LOW))
        dispatcher.flush_db_queue()
        assert [p for t, p in captured if t == "audio_alert"] == []

        # High audio enabled -> audio_alert broadcast
        dispatcher.dispatch(_make_alert("ALT-AUD-HIGH", severity=AlertSeverity.HIGH))
        dispatcher.flush_db_queue()
        audio_events = [p for t, p in captured if t == "audio_alert"]
        assert len(audio_events) == 1
        assert audio_events[0]["alert_id"] == "ALT-AUD-HIGH"

        # Hot-update audio config: disable high, enable low
        captured.clear()
        dispatcher.update_audio_config(
            AudioAlertConfig(
                low=AudioAlertSeverityConfig(enabled=True, sound="beep_single"),
                high=AudioAlertSeverityConfig(enabled=False),
            )
        )
        dispatcher.dispatch(_make_alert("ALT-AUD-HIGH-2", severity=AlertSeverity.HIGH))
        dispatcher.dispatch(_make_alert("ALT-AUD-LOW-2", severity=AlertSeverity.LOW))
        dispatcher.flush_db_queue()
        audio_events = [p for t, p in captured if t == "audio_alert"]
        assert [e["alert_id"] for e in audio_events] == ["ALT-AUD-LOW-2"]
    finally:
        dispatcher.close()
        db.close()


# ---------------------------------------------------------------------------
# Fix 4 (#12) & Fix 5 (#13): Workflow audit/flags + Annotations CRUD/ZIP/delete
# ---------------------------------------------------------------------------


def test_workflow_sets_acknowledged_by_clears_opposite_flags_and_writes_audit(tmp_path):
    db = Database(database_url=f"sqlite:///{tmp_path / 'wf.db'}")
    db.initialize()
    audit = AuditLogger(db)
    config = ArgusConfig(auth=AuthConfig(enabled=True, api_token="wf-token"))
    app = create_app(database=db, alerts_dir=str(tmp_path / "alerts"), config=config)
    app.state.audit_logger = audit
    client = TestClient(app)

    db.create_user("alice_op", hash_password("secret123"), "operator", "Alice")
    token = create_session_token("alice_op", "operator", app.state.session_secret)
    client.cookies.set("argus_session", token)

    db.save_alert(
        alert_id="ALT-WF-1",
        timestamp=datetime(2026, 4, 15, 8, 0, 0, tzinfo=timezone.utc),
        camera_id="cam_01",
        zone_id="z1",
        severity="high",
        anomaly_score=0.95,
    )

    try:
        # 1. Mark acknowledged from detail view
        r1 = client.post(
            "/api/alerts/ALT-WF-1/workflow",
            json={"status": "acknowledged", "from_detail_view": True, "notes": "checked"},
        )
        assert r1.status_code == 200
        rec = db.get_alert("ALT-WF-1")
        assert rec.acknowledged is True
        assert rec.false_positive is False
        assert rec.acknowledged_by == "alice_op"

        # 2. Flip to false_positive -> acknowledged MUST be cleared to False
        r2 = client.post(
            "/api/alerts/ALT-WF-1/workflow",
            json={
                "status": "false_positive",
                "from_detail_view": True,
                "category": "shadow",
                "notes": "sun glare",
            },
        )
        assert r2.status_code == 200
        rec = db.get_alert("ALT-WF-1")
        assert rec.false_positive is True
        assert rec.acknowledged is False
        assert rec.acknowledged_by == "alice_op"

        # 3. Flip to confirmed_anomaly -> false_positive MUST be cleared to False
        r3 = client.post(
            "/api/alerts/ALT-WF-1/workflow",
            json={"status": "confirmed_anomaly", "from_detail_view": True},
        )
        assert r3.status_code == 200
        rec = db.get_alert("ALT-WF-1")
        assert rec.acknowledged is True
        assert rec.false_positive is False
        assert rec.acknowledged_by == "alice_op"

        # 4. Verify audit logs recorded with real actor username
        entries = audit.get_logs(limit=20)
        wf_entries = [e for e in entries if e.action == "alert_workflow_transition"]
        assert len(wf_entries) == 3
        assert all(e.user == "alice_op" for e in wf_entries)
        assert all(e.target_id == "ALT-WF-1" for e in wf_entries)
    finally:
        db.close()


def test_annotations_get_detail_evidence_zip_and_delete_cleanup(tmp_path):
    db = Database(database_url=f"sqlite:///{tmp_path / 'anno.db'}")
    db.initialize()
    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir()
    app = create_app(database=db, alerts_dir=str(alerts_dir))
    client = TestClient(app)

    db.save_alert(
        alert_id="ALT-ANNO-1",
        timestamp=datetime(2026, 4, 15, 9, 0, 0, tzinfo=timezone.utc),
        camera_id="cam_01",
        zone_id="z1",
        severity="medium",
        anomaly_score=0.88,
    )

    try:
        # Initially empty
        r0 = client.get("/api/alerts/ALT-ANNO-1/annotations")
        assert r0.status_code == 200
        assert r0.json()["data"] == {"alert_id": "ALT-ANNO-1", "annotations": [], "count": 0}

        boxes = [{"x": 10, "y": 20, "width": 50, "height": 40, "label": "debris"}]
        r_save = client.post("/api/alerts/ALT-ANNO-1/annotations", json={"annotations": boxes})
        assert r_save.status_code == 200

        # GET returns saved annotations
        r_get = client.get("/api/alerts/ALT-ANNO-1/annotations")
        assert r_get.status_code == 200
        assert r_get.json()["data"]["annotations"] == boxes
        assert r_get.json()["data"]["count"] == 1

        # Detail includes annotations & count
        r_det = client.get("/api/alerts/ALT-ANNO-1/detail")
        assert r_det.status_code == 200
        assert r_det.json()["data"]["annotations"] == boxes
        assert r_det.json()["data"]["annotation_count"] == 1

        # evidence.zip includes annotations.json
        r_zip = client.get("/api/alerts/ALT-ANNO-1/evidence.zip")
        assert r_zip.status_code == 200
        with zipfile.ZipFile(io.BytesIO(r_zip.content)) as zf:
            assert "annotations.json" in zf.namelist()
            anno_doc = json.loads(zf.read("annotations.json"))
            assert anno_doc["annotations"] == boxes
            manifest = json.loads(zf.read("manifest.json"))
            assert "annotations.json" in manifest["files"]

        # DELETE removes annotations.json and empty alert subdir
        anno_file = alerts_dir / "ALT-ANNO-1" / "annotations.json"
        assert anno_file.exists()
        r_del = client.delete("/api/alerts/ALT-ANNO-1")
        assert r_del.status_code == 200
        assert not anno_file.exists()
        assert not (alerts_dir / "ALT-ANNO-1").exists()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Fix 6 (#14): Conformal calibration wiring + anti-double-calibration
# ---------------------------------------------------------------------------


def test_pipeline_wires_grader_calibration_without_double_calibrating(tmp_path):
    # Case A: threshold-only calibration.json (no sorted_scores) -> Grader loads quantiles
    model_dir_a = tmp_path / "model_a"
    model_dir_a.mkdir()
    model_a = model_dir_a / "model.pt"
    model_a.write_bytes(b"fake-model-a")
    (model_dir_a / "calibration.json").write_text(
        json.dumps({
            "info": 0.22,
            "low": 0.44,
            "medium": 0.66,
            "high": 0.88,
            "n_samples": 100,
            "target_fprs": {"info": 0.1, "low": 0.01, "medium": 0.001, "high": 0.0001},
        }),
        encoding="utf-8",
    )

    cam, alert_cfg = _make_configs()
    with (
        patch("argus.core.pipeline.MOG2PreFilter"),
        patch("argus.core.pipeline.YOLOObjectDetector"),
        patch("argus.core.pipeline.AnomalibDetector") as mock_det_cls,
        patch("argus.core.pipeline.CameraCapture"),
        patch("argus.core.pipeline.ZoneMaskEngine"),
        patch("argus.core.pipeline.METRICS"),
    ):
        det_inst = MagicMock()
        det_inst.is_calibrated = False
        det_inst.is_loaded = False
        det_inst.hot_reload.return_value = True
        mock_det_cls.return_value = det_inst
        pipeline = DetectionPipeline(
            camera_config=cam,
            alert_config=alert_cfg,
            model_path=model_a,
        )

    assert pipeline._alert_grader.effective_thresholds.high == pytest.approx(0.88)
    assert pipeline._alert_grader.effective_thresholds.medium == pytest.approx(0.66)

    # Case B: hot-reload to model with sorted_scores (detector calibrated -> NO double calibration!)
    model_dir_b = tmp_path / "model_b"
    model_dir_b.mkdir()
    model_b = model_dir_b / "model.pt"
    model_b.write_bytes(b"fake-model-b")
    (model_dir_b / "calibration.json").write_text(
        json.dumps({
            "info": 0.25,
            "low": 0.35,
            "medium": 0.45,
            "high": 0.55,
            "n_samples": 60,
            "target_fprs": {},
            "sorted_scores": [round(i / 100.0, 4) for i in range(60)],
        }),
        encoding="utf-8",
    )
    det_inst.is_calibrated = True
    det_inst.is_loaded = True
    assert pipeline.reload_anomaly_model(model_b) is True
    # Must reset back to AlertConfig.severity_thresholds (high=0.9) instead of 0.55!
    assert pipeline._alert_grader.effective_thresholds.high == pytest.approx(0.90)

    # Case C: hot-reload back to threshold-only model refreshes grader quantiles again
    det_inst.is_calibrated = False
    assert pipeline.reload_anomaly_model(model_a) is True
    assert pipeline._alert_grader.effective_thresholds.high == pytest.approx(0.88)


# ---------------------------------------------------------------------------
# Fix 7 (#15): Replay pinned frames persistence + operator actions timestamps
# ---------------------------------------------------------------------------


def test_replay_signals_merges_pinned_frames_and_normalizes_operator_action_ts(tmp_path, monkeypatch):
    db = Database(database_url=f"sqlite:///{tmp_path / 'replay.db'}")
    db.initialize()
    store = AlertRecordingStore(archive_dir=str(tmp_path / "recordings"))

    class FakeEncoder:
        def __init__(self, path, **_opts):
            self.path = Path(path)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def write_jpeg_frame(self, _jpeg):
            pass

        def finalize(self):
            self.path.write_bytes(b"mp4")
            return 3

    monkeypatch.setattr("argus.storage.alert_recording.Mp4Encoder", FakeEncoder)

    trigger_dt = datetime(2026, 4, 15, 10, 0, 0)  # naive UTC as stored by SQLite
    trigger_ts = trigger_dt.replace(tzinfo=timezone.utc).timestamp()
    frames = [
        FrameSnapshot(
            timestamp=trigger_ts - 4 + i,
            frame_jpeg=_jpeg(),
            anomaly_score=0.2 + i * 0.1,
            simplex_score=None,
            cusum_evidence={"cam_01:default": 0.5 + i * 0.1},
            yolo_persons=[],
            frame_number=i,
        )
        for i in range(5)
    ]
    store.save(
        SolidifiedRecording(
            alert_id="ALT-RPL-1",
            camera_id="cam_01",
            severity="high",
            trigger_timestamp=trigger_ts,
            trigger_frame_index=4,
            frames=frames,
            fps=10,
            status=RecordingStatus.COMPLETE,
        )
    )
    with db.get_session() as session:
        session.add(
            AlertRecord(
                alert_id="ALT-RPL-1",
                camera_id="cam_01",
                timestamp=trigger_dt,
                zone_id="z1",
                severity="high",
                anomaly_score=0.95,
                acknowledged=True,
                acknowledged_by="alice_op",
                workflow_status="acknowledged",
                resolved_at=None,  # acknowledged but not resolved yet
            )
        )
        session.commit()

    app = create_app(database=db, alerts_dir=str(tmp_path / "alerts"))
    app.state.recording_store = store
    client = TestClient(app)

    try:
        # Out-of-bounds pin index rejected with 400
        r_bad = client.post("/api/replay/ALT-RPL-1/pin-frame", json={"index": 99, "label": "oob"})
        assert r_bad.status_code == 400

        # Valid pin persisted and merged into /signals key_frames
        r_pin = client.post("/api/replay/ALT-RPL-1/pin-frame", json={"index": 2, "label": "smoke start"})
        assert r_pin.status_code == 200

        r_sig = client.get("/api/replay/ALT-RPL-1/signals")
        assert r_sig.status_code == 200
        data = r_sig.json()["data"]
        pinned = [kf for kf in data["key_frames"] if kf["type"] == "user"]
        assert pinned == [{"index": 2, "type": "user", "label": "smoke start"}]

        # Operator action timestamp falls back to UTC trigger_ts (never 0 / 1970)
        assert len(data["operator_actions"]) == 1
        assert data["operator_actions"][0]["user"] == "alice_op"
        assert data["operator_actions"][0]["timestamp"] == pytest.approx(trigger_ts)

        # When resolved_at IS set (naive UTC), UTC conversion matches exact UTC epoch
        resolved_dt = datetime(2026, 4, 15, 10, 5, 0)
        with db.get_session() as session:
            rec = session.query(AlertRecord).filter_by(alert_id="ALT-RPL-1").one()
            rec.resolved_at = resolved_dt
            rec.workflow_status = "resolved"
            session.commit()

        r_sig2 = client.get("/api/replay/ALT-RPL-1/signals")
        expected_resolved_ts = resolved_dt.replace(tzinfo=timezone.utc).timestamp()
        assert r_sig2.json()["data"]["operator_actions"][0]["timestamp"] == pytest.approx(expected_resolved_ts)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Fix 8 (#22): Unmasked raw snapshot helper
# ---------------------------------------------------------------------------


def test_pipeline_get_latest_raw_frame_is_unmasked():
    zone = ZoneConfig(
        zone_id="z_inc",
        name="small include",
        zone_type="include",
        polygon=[(0, 0), (64, 0), (64, 48), (0, 48)],
    )
    cam, alert_cfg = _make_configs(zones=[zone])
    with (
        patch("argus.core.pipeline.MOG2PreFilter"),
        patch("argus.core.pipeline.YOLOObjectDetector"),
        patch("argus.core.pipeline.AnomalibDetector"),
        patch("argus.core.pipeline.AlertGrader"),
        patch("argus.core.pipeline.CameraCapture"),
        patch("argus.core.pipeline.METRICS"),
    ):
        pipeline = DetectionPipeline(camera_config=cam, alert_config=alert_cfg)

    pipeline._prefilter = MagicMock()
    pipeline._prefilter.process.return_value = PreFilterResult(has_change=False, change_ratio=0.0)
    pipeline._mode = PipelineMode.ACTIVE
    pipeline._learning_start_time = None

    raw_frame = np.full((240, 320, 3), 200, dtype=np.uint8)
    fd = FrameData(frame=raw_frame, camera_id="fix_cam", timestamp=10.0, frame_number=1, resolution=(320, 240))
    pipeline.process_frame(fd)

    masked_latest = pipeline.get_latest_frame()
    unmasked_raw = pipeline.get_latest_raw_frame()
    assert masked_latest is not None and unmasked_raw is not None
    # Bottom-right corner is outside the 20% include zone: black in masked, 200 in raw!
    assert int(masked_latest[200, 280, 0]) == 0
    assert int(unmasked_raw[200, 280, 0]) == 200


# ---------------------------------------------------------------------------
# Fix 9: Live E2E fixes (sensors disabled, physics stopped camera, labeling untrained_labeled)
# ---------------------------------------------------------------------------


def test_sensors_disabled_returns_applied_false_with_reason(tmp_path):
    config = ArgusConfig(sensor_fusion=SensorFusionConfig(enabled=False))
    app = create_app(alerts_dir=str(tmp_path / "alerts"), config=config)
    client = TestClient(app)

    r_sig = client.post(
        "/api/sensors/signal",
        json={"camera_id": "cam1", "zone_id": "z1", "multiplier": 2.0},
    )
    assert r_sig.status_code == 200
    assert r_sig.json()["data"] == {"applied": False, "reason": "sensors_disabled"}

    r_read = client.post(
        "/api/sensors/reading",
        json={"camera_id": "cam1", "zone_id": "z1", "sensor_type": "gas_ppm", "value": 80.0},
    )
    assert r_read.status_code == 200
    assert r_read.json()["data"]["applied"] is False
    assert r_read.json()["data"]["reason"] == "sensors_disabled"

    # Must not have stored any active signal while disabled
    r_list = client.get("/api/sensors/signals")
    assert r_list.json()["data"]["signals"] == []


def test_physics_active_tracks_returns_200_empty_for_configured_stopped_camera(tmp_path):
    cam = CameraConfig(camera_id="cam_stopped", name="Stopped Cam", source="test.mp4", protocol="file")
    config = ArgusConfig(cameras=[cam])
    manager = MagicMock(spec=["get_active_tracks_snapshot", "get_camera_config"])
    manager.get_active_tracks_snapshot.return_value = None
    manager.get_camera_config.side_effect = lambda cid: cam if cid == "cam_stopped" else None

    app = create_app(camera_manager=manager, alerts_dir=str(tmp_path / "alerts"), config=config)
    client = TestClient(app)

    r_stopped = client.get("/api/physics/cam_stopped/active-tracks")
    assert r_stopped.status_code == 200
    assert r_stopped.json()["data"] == {
        "camera_id": "cam_stopped",
        "tracks": [],
        "running": False,
    }

    r_unknown = client.get("/api/physics/cam_unknown/active-tracks")
    assert r_unknown.status_code == 404


def test_database_get_labeling_stats_includes_untrained_labeled(tmp_path):
    db = Database(database_url=f"sqlite:///{tmp_path / 'label.db'}")
    db.initialize()
    try:
        entries = []
        for idx in range(3):
            e = db.save_labeling_entry(
                LabelingQueueRecord(
                    camera_id="cam_01",
                    zone_id="default",
                    frame_number=idx,
                    frame_path=f"f{idx}.jpg",
                    anomaly_score=0.55,
                    entropy=0.9,
                )
            )
            entries.append(e)
        db.label_entry(entries[0].id, label="normal", labeled_by="op1")
        db.label_entry(entries[1].id, label="anomaly", labeled_by="op1")

        stats_before = db.get_labeling_stats("cam_01")
        assert stats_before["labeled"] == 2
        assert stats_before["untrained_labeled"] == 2
        assert stats_before["pending"] == 1

        db.mark_labeling_trained([entries[0].id], trained_into="v002")
        stats_after = db.get_labeling_stats("cam_01")
        assert stats_after["labeled"] == 2
        assert stats_after["untrained_labeled"] == 1
    finally:
        db.close()
