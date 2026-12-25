"""Regression tests for Phase 2 api-infra P0/P1 & cross-module contract fixes."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from argus.anomaly.baseline import BaselineManager
from argus.anomaly.baseline_lifecycle import BaselineLifecycle
from argus.capture.manager import CameraManager
from argus.config.loader import load_config
from argus.config.schema import (
    AlertConfig,
    ArgusConfig,
    AuthConfig,
    CameraConfig,
    ZoneConfig,
)
from argus.core.health import HealthMonitor
from argus.dashboard._security import get_config_lock
from argus.dashboard.app import create_app
from argus.dashboard.auth import create_session_token, hash_password
from argus.sensors.fusion import SensorFusion
from argus.storage.database import Database
from argus.storage.models import (
    AlertRecord,
    LabelingQueueRecord,
    TrainingJobRecord,
    TrainingJobStatus,
    TrainingJobType,
    TrainingTriggerType,
)


@pytest.fixture
def db(tmp_path: Path):
    database = Database(database_url=f"sqlite:///{(tmp_path / 'swarm_api.db').as_posix()}")
    database.initialize()
    yield database
    database.close()


def _make_app(
    tmp_path: Path,
    db: Database,
    *,
    auth_enabled: bool = True,
    cameras: list[CameraConfig] | None = None,
    camera_manager: object | None = None,
    health_monitor: HealthMonitor | None = None,
    baseline_manager: BaselineManager | None = None,
    sensor_fusion: SensorFusion | None = None,
):
    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir(exist_ok=True)
    baselines_dir = tmp_path / "baselines"
    baselines_dir.mkdir(exist_ok=True)
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)

    cam_list = cameras if cameras is not None else [
        CameraConfig(
            camera_id="cam_01",
            name="Cam 1",
            source="rtsp://admin:RealPass99@10.0.0.10:554/stream1",
            protocol="rtsp",
        )
    ]
    config = ArgusConfig(
        node_id="custom-node-42",
        cameras=cam_list,
        auth=AuthConfig(enabled=auth_enabled, api_token="test-api-token-123456"),
    )
    config.storage.alerts_dir = alerts_dir
    config.storage.baselines_dir = baselines_dir
    config.storage.models_dir = models_dir

    app = create_app(
        database=db,
        camera_manager=camera_manager,
        health_monitor=health_monitor or HealthMonitor(),
        alerts_dir=str(alerts_dir),
        config=config,
        baseline_manager=baseline_manager,
    )
    if sensor_fusion is not None:
        app.state.sensor_fusion = sensor_fusion
    return app, config


def _client_as(app, db: Database, username: str, role: str) -> TestClient:
    if db.get_user(username) is None:
        db.create_user(username, hash_password("TestPass123!"), role, username)
    client = TestClient(app)
    client.cookies.set(
        "argus_session",
        create_session_token(username, role, app.state.session_secret),
    )
    return client


# ── P0-3: Camera source validation + redacted RTSP credential round-trip ──


class TestCameraSourceSecurityAndCredentialRoundTrip:
    @pytest.mark.parametrize(
        "protocol,bad_source",
        [
            ("rtsp", "exec:whoami"),
            ("rtsp", "ffmpeg:rtsp://10.0.0.1/s#raw=-y /tmp/pwn"),
            ("rtsp", "http://169.254.169.254/latest/meta-data/"),
            ("rtsp", "file:///etc/passwd"),
            ("rtsp", "pipe:0"),
            ("rtsp", "rtsp://10.0.0.1:554/live#raw=-i /etc/passwd"),
            ("file", "file:///etc/passwd"),
            ("file", "../../etc/passwd"),
            ("usb", "ffmpeg:device"),
        ],
    )
    def test_add_and_update_camera_block_dangerous_sources(
        self, tmp_path: Path, db: Database, protocol: str, bad_source: str,
    ):
        mgr = MagicMock()
        mgr._cameras = []
        mgr.get_camera_config.return_value = None
        app, config = _make_app(tmp_path, db, camera_manager=mgr)
        eng = _client_as(app, db, "eng_cam", "engineer")

        add_resp = eng.post(
            "/api/cameras",
            data={
                "camera_id": "cam_bad",
                "name": "Bad Cam",
                "source": bad_source,
                "protocol": protocol,
            },
        )
        assert add_resp.status_code == 400

        upd_resp = eng.put(
            "/api/cameras/cam_01",
            data={"source": bad_source, "protocol": protocol},
        )
        assert upd_resp.status_code == 400
        assert config.cameras[0].source == "rtsp://admin:RealPass99@10.0.0.10:554/stream1"

    def test_update_camera_substitutes_stored_credentials_on_same_host_and_blocks_host_or_scheme_swap(
        self, tmp_path: Path, db: Database,
    ):
        mgr = MagicMock()
        app, config = _make_app(tmp_path, db, camera_manager=mgr)
        eng = _client_as(app, db, "eng_rtsp", "engineer")

        # Same host + scheme: port/path/query edits preserve stored credentials
        resp = eng.put(
            "/api/cameras/cam_01",
            data={"source": "rtsp://***:***@10.0.0.10:8554/ch2?sub=1"},
        )
        assert resp.status_code == 200
        assert config.cameras[0].source == "rtsp://admin:RealPass99@10.0.0.10:8554/ch2?sub=1"

        # Different host with ***:***@ must fail closed (blocks credential transplant)
        exfil_host = eng.put(
            "/api/cameras/cam_01",
            data={"source": "rtsp://***:***@attacker.example:554/steal"},
        )
        assert exfil_host.status_code == 400
        assert config.cameras[0].source == "rtsp://admin:RealPass99@10.0.0.10:8554/ch2?sub=1"

        # Scheme change (e.g. rtsps -> rtsp) with ***:***@ must also fail closed
        config.cameras[0].source = "rtsps://admin:RealPass99@10.0.0.10:554/secure"
        downgrade = eng.put(
            "/api/cameras/cam_01",
            data={"source": "rtsp://***:***@10.0.0.10:554/secure"},
        )
        assert downgrade.status_code == 400
        assert config.cameras[0].source == "rtsps://admin:RealPass99@10.0.0.10:554/secure"

    def test_update_camera_rejects_unresolvable_redacted_placeholder(
        self, tmp_path: Path, db: Database,
    ):
        cam = CameraConfig(
            camera_id="cam_nocred",
            name="No Cred",
            source="rtsp://10.0.0.10:554/stream",
            protocol="rtsp",
        )
        mgr = MagicMock()
        app, config = _make_app(tmp_path, db, cameras=[cam], camera_manager=mgr)
        eng = _client_as(app, db, "eng_nocred", "engineer")

        resp = eng.put(
            "/api/cameras/cam_nocred",
            data={"source": "rtsp://***:***@10.0.0.10:554/stream"},
        )
        assert resp.status_code == 400
        assert config.cameras[0].source == "rtsp://10.0.0.10:554/stream"

    def test_draft_probe_resolves_same_host_redacted_credentials_and_blocks_exfil(
        self, tmp_path: Path, db: Database, monkeypatch,
    ):
        seen: list[tuple[object, float, str | None]] = []

        def fake_probe(source, timeout, protocol=None):
            seen.append((source, timeout, protocol))
            return {
                "ok": False,
                "source": str(source),
                "error": f"connect failed for {source}",
            }

        monkeypatch.setattr(
            "argus.dashboard.routes.cameras._probe_source_blocking",
            fake_probe,
        )
        app, _ = _make_app(tmp_path, db, camera_manager=MagicMock())
        eng = _client_as(app, db, "eng_probe", "engineer")

        # Same host + scheme: probe receives real credentials, output stays redacted
        resp = eng.post(
            "/api/cameras/test-connection-draft",
            json={
                "camera_id": "cam_01",
                "source": "rtsp://***:***@10.0.0.10:8554/newpath",
                "protocol": "rtsp",
            },
        )
        assert resp.status_code == 200
        assert seen == [("rtsp://admin:RealPass99@10.0.0.10:8554/newpath", 5.0, "rtsp")]
        body_text = resp.text
        assert "RealPass99" not in body_text
        assert "***:***@" in resp.json()["data"]["source"]
        assert "***:***@" in resp.json()["data"]["error"]

        # Different host with ***:***@: rejected before probe (no credential exfiltration)
        seen.clear()
        exfil = eng.post(
            "/api/cameras/test-connection-draft",
            json={
                "camera_id": "cam_01",
                "source": "rtsp://***:***@attacker.example:554/steal",
                "protocol": "rtsp",
            },
        )
        assert exfil.status_code == 400
        assert seen == []


# ── Cross-Module Contract #1 + P1 #7: Config read DTOs & non-blocking webhook DNS ──


class TestConfigReadEndpointsAndWebhookLocking:
    def test_get_detection_params_and_notifications_rbac_and_shape(
        self, tmp_path: Path, db: Database,
    ):
        mgr = MagicMock()
        mgr.update_pipeline_thresholds.return_value = (1, {"anomaly_threshold": True})
        app, config = _make_app(tmp_path, db, camera_manager=mgr)
        config.cameras[0].anomaly.threshold = 0.63
        config.alerts.webhook.enabled = True
        config.alerts.webhook.url = "https://hookuser:SecretHook@hooks.example.test/v1"
        config.alerts.webhook.timeout = 9.5

        viewer = _client_as(app, db, "v_cfg", "viewer")
        operator = _client_as(app, db, "op_cfg", "operator")
        eng = _client_as(app, db, "eng_cfg", "engineer")

        assert viewer.get("/api/config/detection-params").status_code == 403
        assert operator.get("/api/config/detection-params").status_code == 403
        assert viewer.get("/api/config/notifications").status_code == 403

        det = eng.get("/api/config/detection-params")
        assert det.status_code == 200
        det_data = det.json()["data"]
        assert set(det_data.keys()) == {
            "anomaly_threshold",
            "sev_info",
            "sev_low",
            "sev_medium",
            "sev_high",
            "temp_gap",
            "temp_overlap",
            "supp_zone",
            "supp_cam",
        }
        assert det_data["anomaly_threshold"] == pytest.approx(0.63)

        # Updating anomaly_threshold persists back into GET response
        upd = eng.post("/api/config/detection-params", json={"anomaly_threshold": 0.77})
        assert upd.status_code == 200
        assert eng.get("/api/config/detection-params").json()["data"]["anomaly_threshold"] == pytest.approx(0.77)

        notif = eng.get("/api/config/notifications")
        assert notif.status_code == 200
        notif_data = notif.json()["data"]
        assert notif_data == {
            "webhook_enabled": True,
            "webhook_url": "https://***:***@hooks.example.test/v1",
            "webhook_timeout": 9.5,
        }
        assert "SecretHook" not in notif.text

        # Submitting back the redacted webhook URL on the same host & scheme preserves real credentials
        save_resp = eng.post(
            "/api/config/notifications",
            json={
                "webhook_enabled": True,
                "webhook_url": "https://***:***@hooks.example.test/v2",
                "webhook_timeout": 12.0,
            },
        )
        assert save_resp.status_code == 200
        assert config.alerts.webhook.url == "https://hookuser:SecretHook@hooks.example.test/v2"
        assert config.alerts.webhook.timeout == 12.0

        # Changing host or downgrading scheme with ***:***@ fails closed (never transplants or stores ***)
        for bad_webhook in (
            "https://***:***@attacker.example/hook",
            "http://***:***@hooks.example.test/v2",
        ):
            exfil_resp = eng.post(
                "/api/config/notifications",
                json={"webhook_enabled": True, "webhook_url": bad_webhook},
            )
            assert exfil_resp.status_code == 400
            assert config.alerts.webhook.url == "https://hookuser:SecretHook@hooks.example.test/v2"

    def test_update_notifications_validates_dns_outside_config_lock(
        self, tmp_path: Path, db: Database, monkeypatch,
    ):
        app, config = _make_app(tmp_path, db)
        config.alerts.webhook.url = "https://hooks.example.test/alert"
        eng = _client_as(app, db, "eng_lock", "engineer")
        lock = get_config_lock(app.state)

        lock_held_during_validation: list[bool] = []

        def spy_validate(url: str, *, resolve_dns: bool = False):
            # Try acquiring lock from another thread? Even simpler: RLock._is_owned
            # or non-blocking acquire from a helper thread proves whether lock is held.
            import threading

            acquired = []

            def probe():
                got = lock.acquire(blocking=False)
                acquired.append(got)
                if got:
                    lock.release()

            t = threading.Thread(target=probe)
            t.start()
            t.join()
            lock_held_during_validation.append(not acquired[0])
            return url, None

        monkeypatch.setattr("argus.dashboard.routes.config.validate_webhook_url", spy_validate)
        resp = eng.post("/api/config/notifications", json={"webhook_enabled": True})
        assert resp.status_code == 200
        assert lock_held_during_validation == [False]


# ── Cross-Module Contract #3 + P1 #2: Compliance report RBAC, redaction, CSV neutralization ──


class TestComplianceReportHardening:
    def test_compliance_report_strips_audit_for_non_admin_and_redacts_errors(
        self, tmp_path: Path, db: Database,
    ):
        health = HealthMonitor()
        health.update_camera(
            "cam_01",
            connected=False,
            error="rtsp://admin:TopSecret123@10.0.0.10:554/stream failed",
        )
        audit = MagicMock()
        audit.count_logs.return_value = 3
        audit.get_logs.return_value = [
            MagicMock(action="delete_user", user="secret_admin_actor"),
        ]
        app, _ = _make_app(tmp_path, db, health_monitor=health)
        app.state.audit_logger = audit

        viewer = _client_as(app, db, "v_rep", "viewer")
        admin = _client_as(app, db, "adm_rep", "admin")

        v_resp = viewer.get("/api/reports/compliance?days=30&format=csv")
        assert v_resp.status_code == 200
        v_text = v_resp.content.decode("utf-8-sig")
        assert "custom-node-42" in v_text
        assert "## 审计摘要" not in v_text
        assert "secret_admin_actor" not in v_text
        assert "TopSecret123" not in v_text
        assert "***:***@" in v_text

        a_resp = admin.get("/api/reports/compliance?days=30&format=csv")
        assert a_resp.status_code == 200
        a_text = a_resp.content.decode("utf-8-sig")
        assert "## 审计摘要" in a_text
        assert "secret_admin_actor" in a_text
        assert "TopSecret123" not in a_text

    def test_csv_exports_neutralize_formula_injection(self, tmp_path: Path, db: Database):
        from datetime import datetime, timezone

        db.save_alert(
            alert_id="ALT-FORMULA",
            timestamp=datetime.now(timezone.utc),
            camera_id="=cam",
            zone_id="+zone",
            severity="low",
            anomaly_score=0.55,
        )
        db.update_alert_workflow("ALT-FORMULA", "acknowledged", notes="=CMD|' /C calc'!A0")

        app, _ = _make_app(tmp_path, db)
        admin = _client_as(app, db, "adm_csv", "admin")

        resp = admin.get("/api/alerts/export-csv")
        assert resp.status_code == 200
        rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8-sig"))))
        assert len(rows) == 2
        assert rows[1][2] == "'=cam"
        assert rows[1][3] == "'+zone"
        assert rows[1][8] == "'=CMD|' /C calc'!A0"


# ── P0-5: BaselineLifecycle wiring & active/retired baseline upload block ──


class TestBaselineLifecycleAndSymlinks:
    def test_create_app_wires_lifecycle_and_blocks_active_baseline_upload(
        self, tmp_path: Path, db: Database,
    ):
        bm = BaselineManager(baselines_dir=str(tmp_path / "baselines"))
        app, _ = _make_app(tmp_path, db, baseline_manager=bm)
        assert app.state.baseline_lifecycle is not None
        assert bm._lifecycle is app.state.baseline_lifecycle

        lc: BaselineLifecycle = app.state.baseline_lifecycle
        (tmp_path / "baselines" / "cam_01" / "default" / "v001").mkdir(parents=True)
        (tmp_path / "baselines" / "cam_01" / "default" / "v002").mkdir(parents=True)
        lc.register_version("cam_01", "default", "v001", image_count=1)
        lc.verify("cam_01", "default", "v001", verified_by="eng1")
        lc.activate("cam_01", "default", "v001", user="eng1")

        lc.register_version("cam_01", "default", "v002", image_count=0)

        eng = _client_as(app, db, "eng_bl", "engineer")
        ok, encoded = cv2.imencode(".png", np.zeros((16, 16, 3), dtype=np.uint8))
        assert ok
        png_bytes = encoded.tobytes()

        active_resp = eng.post(
            "/api/baseline/cam_01/v001/images",
            files={"file": ("frame.png", png_bytes, "image/png")},
        )
        assert active_resp.status_code == 400

        draft_resp = eng.post(
            "/api/baseline/cam_01/v002/images",
            files={"file": ("frame.png", png_bytes, "image/png")},
        )
        assert draft_resp.status_code == 200

    def test_baseline_models_json_survives_broken_and_external_symlinks(
        self, tmp_path: Path, db: Database,
    ):
        app, config = _make_app(tmp_path, db)
        cam_dir = Path(config.storage.models_dir) / "cam_01" / "default"
        cam_dir.mkdir(parents=True)
        valid_model = cam_dir / "model.xml"
        valid_model.write_text("<xml/>", encoding="utf-8")

        broken_dir = Path(config.storage.models_dir) / "cam_01" / "broken"
        broken_dir.mkdir(parents=True)
        broken_link = broken_dir / "model.pt"
        outside_file = tmp_path / "outside.pt"
        outside_file.write_bytes(b"weights")
        external_dir = Path(config.storage.models_dir) / "cam_01" / "ext"
        external_dir.mkdir(parents=True)
        external_link = external_dir / "model.onnx"
        try:
            broken_link.symlink_to(tmp_path / "does_not_exist.pt")
            external_link.symlink_to(outside_file)
        except OSError:
            pytest.skip("Symlink creation requires developer mode/elevation on this host")

        viewer = _client_as(app, db, "v_sym", "viewer")
        resp = viewer.get("/api/baseline/models/json")
        assert resp.status_code == 200
        models = resp.json()["data"]["models"]
        assert len(models) == 1
        assert models[0]["model_path"] == "cam_01/default/model.xml"


# ── P0-4 + Cross-Module #4: ZoneConfig, training_jobs & labeling RBAC/validation ──


class TestZoneTrainingAndLabelingHardening:
    @pytest.mark.parametrize("bad_zone_id", ["", "..", "../etc", "a/b", "a\\b", "CON"])
    def test_zone_config_rejects_unsafe_zone_id(self, bad_zone_id: str):
        with pytest.raises(ValidationError):
            ZoneConfig(
                zone_id=bad_zone_id,
                name="Bad",
                polygon=[(0, 0), (10, 0), (10, 10)],
            )

    def test_zone_config_rejects_fewer_than_three_vertices(self):
        with pytest.raises(ValidationError):
            ZoneConfig(zone_id="z1", name="Empty", polygon=[])
        with pytest.raises(ValidationError):
            ZoneConfig(zone_id="z1", name="Line", polygon=[(0, 0), (10, 10)])

    def test_training_jobs_rbac_and_path_segment_validation(
        self, tmp_path: Path, db: Database,
    ):
        app, _ = _make_app(tmp_path, db)
        db.save_training_job(
            TrainingJobRecord(
                job_id="job-1",
                job_type=TrainingJobType.ANOMALY_HEAD.value,
                camera_id="cam_01",
                zone_id="default",
                model_type="patchcore",
                trigger_type=TrainingTriggerType.MANUAL.value,
                triggered_by="eng",
                confirmation_required=True,
                status=TrainingJobStatus.PENDING_CONFIRMATION.value,
            )
        )

        viewer = _client_as(app, db, "v_tj", "viewer")
        operator = _client_as(app, db, "op_tj", "operator")
        eng = _client_as(app, db, "eng_tj", "engineer")

        for client in (viewer, operator):
            assert client.get("/api/training-jobs/json").status_code == 403
            assert client.get("/api/training-jobs/job-1").status_code == 403
            assert client.get("/api/training-jobs/job-1/source-alerts").status_code == 403
            assert client.get("/api/training-jobs/backbones/json").status_code == 403

        assert eng.get("/api/training-jobs/json").status_code == 200
        assert eng.get("/api/training-jobs/job-1").status_code == 200
        assert eng.get("/api/training-jobs/job-1/source-alerts").status_code == 200
        assert eng.get("/api/training-jobs/backbones/json").status_code == 200

        # Traversal zone_id & dataset_selection rejected
        bad_zone = eng.post(
            "/api/training-jobs/",
            json={"job_type": "anomaly_head", "camera_id": "cam_01", "zone_id": "../etc"},
        )
        assert bad_zone.status_code == 400

        bad_sel = eng.post(
            "/api/training-jobs/",
            json={
                "job_type": "anomaly_head",
                "camera_id": "cam_01",
                "dataset_selection": {
                    "items": [{"camera_id": "cam_01", "zone_id": "..", "version": "../../etc"}],
                },
            },
        )
        assert bad_sel.status_code == 400

    def test_labeling_rbac_and_trigger_retrain_validation(
        self, tmp_path: Path, db: Database,
    ):
        app, _ = _make_app(tmp_path, db)
        for i in range(5):
            img = tmp_path / "baselines" / f"lbl_{i}.jpg"
            img.write_bytes(b"\xff\xd8\xff\xd9")
            rec = db.save_labeling_entry(
                LabelingQueueRecord(
                    camera_id="cam_01",
                    zone_id="default",
                    frame_number=i,
                    frame_path=str(img),
                    anomaly_score=0.5,
                    entropy=0.8,
                )
            )
            db.label_entry(rec.id, label="anomaly", labeled_by="op_lbl")

        viewer = _client_as(app, db, "v_lbl", "viewer")
        operator = _client_as(app, db, "op_lbl", "operator")
        eng = _client_as(app, db, "eng_lbl", "engineer")

        assert viewer.get("/api/labeling/queue").status_code == 403
        assert viewer.get("/api/labeling/stats").status_code == 403
        assert viewer.get("/api/labeling/1/image").status_code == 403

        assert operator.get("/api/labeling/queue").status_code == 200
        assert operator.get("/api/labeling/stats").status_code == 200
        assert operator.get("/api/labeling/1/image").status_code == 200

        # trigger-retrain rejects forged scene_workflow lineage, invalid model_type, bad hyperparams, bad camera_id
        for payload in (
            {"camera_id": "cam_01", "hyperparameters": {"scene_workflow": {"run_id": "forged"}}},
            {"camera_id": "cam_01", "model_type": "arbitrary_evil_model"},
            {"camera_id": "cam_01", "hyperparameters": {"epochs": -5}},
            {"camera_id": "nonexistent_cam"},
            {"camera_id": "cam_01", "zone_id": "../escape"},
        ):
            r = eng.post("/api/labeling/trigger-retrain", json=payload)
            assert r.status_code == 400, f"Expected 400 for {payload}, got {r.status_code}"


# ── P1 #6, P1 #10, P1 #11, P1 #12: Metrics path, unhandled 500s, Dockerfile.jetson, smoke scripts ──


class TestMetricsPath500sDockerAndSmokeScripts:
    def test_public_metrics_path_aligned_with_actual_route(
        self, tmp_path: Path, db: Database,
    ):
        app, _ = _make_app(tmp_path, db, auth_enabled=True)
        anon = TestClient(app)

        metrics_resp = anon.get("/api/system/metrics")
        assert metrics_resp.status_code == 200
        assert "text/plain" in metrics_resp.headers.get("content-type", "")

        dead_resp = anon.get("/metrics", follow_redirects=False)
        assert dead_resp.status_code in {302, 401}

    def test_unhandled_500_guards_across_baseline_physics_alerts_users_sensors(
        self, tmp_path: Path, db: Database,
    ):
        from datetime import datetime, timezone

        fusion = SensorFusion()
        mgr = CameraManager([], AlertConfig())
        mgr.is_training_maintenance = lambda: False
        mgr.authorize_legacy_compute = lambda: True
        app, _ = _make_app(
            tmp_path, db, camera_manager=mgr, sensor_fusion=fusion,
        )
        app.state.task_manager = MagicMock()
        app.state.feedback_manager = MagicMock()
        eng = _client_as(app, db, "eng_500", "engineer")
        admin = _client_as(app, db, "adm_500", "admin")

        # Baseline malformed numeric & NaN/Inf inputs -> 400
        assert eng.post("/api/baseline/job", data={"camera_id": "cam_01", "count": "not-an-int"}).status_code == 400
        assert eng.post("/api/baseline/job", data={"camera_id": "cam_01", "interval": "nan"}).status_code == 400
        assert eng.get("/api/baseline/optimize/preview?camera_id=cam_01&target_ratio=nan").status_code == 400
        assert eng.post(
            "/api/baseline/optimize/json",
            json={"camera_id": "cam_01", "target_ratio": "inf"},
        ).status_code == 400
        assert eng.post(
            "/api/baseline/groups/merge",
            json={"group_id": "g1", "target_count": "abc"},
        ).status_code == 400
        assert eng.post(
            "/api/baseline/merge-fp",
            json={"camera_id": "cam_01", "max_fp_images": "abc"},
        ).status_code == 400

        # Physics partial localization columns -> 200 with origin=None (no TypeError 500)
        with db.get_session() as session:
            session.add(
                AlertRecord(
                    alert_id="ALT-PARTIAL-LOC",
                    timestamp=datetime.now(timezone.utc),
                    camera_id="cam_01",
                    zone_id="default",
                    severity="legacy_unknown_sev",
                    anomaly_score=0.8,
                    origin_x_mm=12.5,
                    origin_y_mm=None,
                    origin_z_mm=None,
                )
            )
            session.commit()
        loc_resp = eng.get("/api/physics/ALT-PARTIAL-LOC/localization")
        assert loc_resp.status_code == 200
        assert loc_resp.json()["data"]["origin"] is None

        # Alerts non-enum severity in DB -> 200 (no ValueError 500 after commit)
        wf_resp = eng.post(
            "/api/alerts/ALT-PARTIAL-LOC/workflow",
            json={"status": "acknowledged"},
        )
        assert wf_resp.status_code == 200
        assert wf_resp.json()["data"]["handling_policy"] == "quick"

        # Users: sole active admin cannot demote self
        demote = admin.put("/api/users/adm_500/json", json={"role": "viewer"})
        assert demote.status_code == 400

        # Sensors: NaN/Inf rejected at request schema boundary (422)
        nan_sig = eng.post(
            "/api/sensors/signal",
            content=json.dumps({"camera_id": "cam_01", "zone_id": "default", "multiplier": float("nan")}),
            headers={"content-type": "application/json"},
        )
        assert nan_sig.status_code == 422

        inf_read = eng.post(
            "/api/sensors/reading",
            content=json.dumps({
                "camera_id": "cam_01",
                "zone_id": "default",
                "sensor_type": "gas_ppm",
                "value": float("inf"),
            }),
            headers={"content-type": "application/json"},
        )
        assert inf_read.status_code == 422

    def test_dockerfile_jetson_hardening_invariants(self):
        text = Path("Dockerfile.jetson").read_text(encoding="utf-8")
        assert "ffmpeg" in text
        assert "torch-constraints.txt" in text
        assert "USER argus" in text
        assert "ARGUS__DASHBOARD__HOST=0.0.0.0" in text
        assert "ARGUS__AUTH__ENABLED=true" in text
        assert "HEALTHCHECK" in text
        assert "EXPOSE 8080\n" in text
        assert "1984" not in text
        assert "8554" not in text

    def test_smoke_scripts_enable_auth_for_human_approval_endpoints(self, tmp_path: Path):
        from scripts.smoke_core_loop import _prepare_config
        from scripts.smoke_dashboard_business_flow import _prepare_runtime_config

        core_cfg = _prepare_config(
            Path("configs/default.yaml"),
            tmp_path / "core",
            tmp_path / "core" / "dev.avi",
            use_yolo=False,
        )
        assert core_cfg.auth.enabled is True
        assert len(core_cfg.auth.api_token) >= 32

        biz_dir = tmp_path / "biz"
        biz_dir.mkdir()
        runtime_path, _ = _prepare_runtime_config(
            config_path=Path("configs/default.yaml"),
            work_dir=biz_dir,
            port=18999,
            use_yolo=False,
        )
        biz_cfg = load_config(runtime_path)
        assert biz_cfg.auth.enabled is True
        assert len(biz_cfg.auth.api_token) >= 32
