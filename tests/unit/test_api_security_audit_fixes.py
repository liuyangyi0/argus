"""Comprehensive regression tests for Dashboard API, Config Loader, and Contract audit fixes."""

from __future__ import annotations

import json
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect
from starlette.websockets import WebSocketState

from argus.capture.manager import CameraManager

from argus.config.loader import _normalize_path_separators, save_config
from argus.config.schema import (
    ArgusConfig,
    AuthConfig,
    CameraConfig,
    DashboardConfig,
    GigEConfig,
    StorageConfig,
    USBCaptureConfig,
)
from argus.contracts.validation import (
    validate_alert,
    validate_anomaly_result,
    validate_inference_record,
)
from argus.dashboard.api_response import API_MEDIA_RESPONSES, api_typed_success
from argus.dashboard.app import create_app
from argus.dashboard.auth import (
    RateLimitMiddleware,
    create_session_token,
    hash_password,
)
from argus.dashboard.routes import replay as replay_route
from argus.dashboard.task_lifecycle_contracts import TaskTrainingCapabilitiesResponse
from argus.dashboard.websocket import ConnectionManager, _MAX_WS_MESSAGE_BYTES
from argus.storage.database import Database
from argus.storage.models import AlertRecord, LabelingQueueRecord


@pytest.fixture
def db(tmp_path):
    database = Database(database_url=f"sqlite:///{tmp_path / 'audit.db'}")
    database.initialize()
    yield database
    database.close()


_COMPUTE_OWNERSHIP_ATTRS = frozenset({
    "enable_compute_ownership",
    "claim_compute_ownership",
    "authorize_legacy_compute",
    "is_training_maintenance",
    "get_training_worker_lock_path",
    "close_compute_ownership",
    "set_source_task_canceller",
    "set_source_resolver",
    "_inner",
    "_source_resolver",
    "__class__",
})


class _FakeComputeCameraManager(CameraManager):
    """Lightweight CameraManager subclass authorizing legacy compute in route tests."""

    def __init__(self, inner: object | None = None):
        object.__setattr__(self, "_inner", inner if inner is not None else SimpleNamespace())
        object.__setattr__(self, "_source_resolver", None)

    def enable_compute_ownership(self, *, retain_until_exit: bool = False) -> None:
        pass

    def claim_compute_ownership(self) -> bool:
        return True

    def authorize_legacy_compute(self) -> bool:
        return True

    def is_training_maintenance(self) -> bool:
        return False

    def get_training_worker_lock_path(self) -> Path | None:
        return None

    def close_compute_ownership(self) -> bool:
        return True

    def set_source_task_canceller(self, canceller: object) -> None:
        pass

    def set_source_resolver(self, resolver: object) -> None:
        object.__setattr__(self, "_source_resolver", resolver)

    def __getattribute__(self, name: str):
        if name in _COMPUTE_OWNERSHIP_ATTRS:
            return object.__getattribute__(self, name)
        inner = object.__getattribute__(self, "_inner")
        return getattr(inner, name)


def _make_auth_app(
    tmp_path: Path,
    db: Database,
    *,
    cameras: list[CameraConfig] | None = None,
    camera_manager: object | None = None,
    task_manager: object | None = None,
    config_path: Path | None = None,
    authorize_compute: bool = True,
):
    storage = StorageConfig(
        baselines_dir=tmp_path / "baselines",
        models_dir=tmp_path / "models",
        exports_dir=tmp_path / "exports",
        backbones_dir=tmp_path / "backbones",
        alerts_dir=tmp_path / "alerts",
    )
    for d in (
        storage.baselines_dir,
        storage.models_dir,
        storage.exports_dir,
        storage.backbones_dir,
        storage.alerts_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    config = ArgusConfig(
        auth=AuthConfig(enabled=True, api_token="audit-api-token"),
        dashboard=DashboardConfig(go2rtc_enabled=False),
        storage=storage,
        cameras=list(cameras or []),
    )
    config.physics.calibration_dir = tmp_path / "calibration"
    config.feedback.validation_dir = tmp_path / "validation"
    config.feedback.validation_dir.mkdir(parents=True, exist_ok=True)

    effective_cm = (
        _FakeComputeCameraManager(camera_manager)
        if authorize_compute and not isinstance(camera_manager, CameraManager)
        else camera_manager
    )

    app = create_app(
        database=db,
        camera_manager=effective_cm,
        alerts_dir=str(storage.alerts_dir),
        config=config,
        config_path=str(config_path) if config_path else None,
        task_manager=task_manager,
    )
    return app, config


def _client_as(app: FastAPI, db: Database, username: str, role: str) -> TestClient:
    if db.get_user(username) is None:
        db.create_user(username, hash_password("secret-pw-123"), role, username)
    client = TestClient(app)
    token = create_session_token(username, role, app.state.session_secret)
    client.cookies.set("argus_session", token)
    return client


# ── P0-1: Block RCE via gige_capture_script & go2rtc_source ──


class TestP01CameraExecHooksBlocked:
    def test_post_camera_rejects_gige_capture_script_and_go2rtc_source(self, tmp_path, db):
        mgr = MagicMock()
        mgr._cameras = []
        mgr.get_camera_config.return_value = None
        app, config = _make_auth_app(tmp_path, db, camera_manager=mgr)
        client = _client_as(app, db, "eng", "engineer")

        r1 = client.post(
            "/api/cameras",
            data={
                "camera_id": "gige_1",
                "name": "GigE 1",
                "source": "192.168.1.10",
                "protocol": "gige",
                "gige_capture_script": "/bin/sh -c id",
            },
        )
        assert r1.status_code == 403
        assert config.cameras == []

        r2 = client.post(
            "/api/cameras",
            data={
                "camera_id": "usb_1",
                "name": "USB 1",
                "source": "0",
                "protocol": "usb",
                "go2rtc_source": "exec:whoami",
            },
        )
        assert r2.status_code == 403
        assert config.cameras == []

    def test_put_camera_blocks_script_change_and_preserves_startup_script(self, tmp_path, db):
        cam = CameraConfig(
            camera_id="gige_startup",
            name="Startup GigE",
            source="192.168.1.20",
            protocol="gige",
            gige=GigEConfig(exposure=100, gain=2, capture_script="/opt/trusted/capture.sh"),
            usb=USBCaptureConfig(go2rtc_source="exec:/opt/trusted/usb.sh"),
        )
        mgr = MagicMock()
        mgr._cameras = [cam]
        mgr._lock = threading.Lock()
        mgr.get_status.return_value = []
        app, _ = _make_auth_app(tmp_path, db, cameras=[cam], camera_manager=mgr)
        client = _client_as(app, db, "eng", "engineer")

        # Trying to change gige_capture_script is rejected
        r_bad = client.put(
            "/api/cameras/gige_startup",
            data={"protocol": "gige", "gige_capture_script": "/tmp/evil.sh"},
        )
        assert r_bad.status_code == 403
        assert cam.gige.capture_script == "/opt/trusted/capture.sh"

        # Trying to change go2rtc_source is rejected
        r_bad2 = client.put(
            "/api/cameras/gige_startup",
            data={"go2rtc_source": "exec:evil"},
        )
        assert r_bad2.status_code == 403
        assert cam.usb.go2rtc_source == "exec:/opt/trusted/usb.sh"

        # Unrelated update succeeds and preserves startup capture_script untouched
        r_ok = client.put(
            "/api/cameras/gige_startup",
            data={"name": "Renamed GigE", "gige_exposure": "250"},
        )
        assert r_ok.status_code == 200
        assert cam.name == "Renamed GigE"
        assert cam.gige.exposure == 250.0
        assert cam.gige.capture_script == "/opt/trusted/capture.sh"

        # Invalid update does not partially mutate in-memory config
        r_invalid = client.put(
            "/api/cameras/gige_startup",
            data={"name": "ShouldNotApply", "fps_target": "99999"},
        )
        assert r_invalid.status_code == 400
        assert cam.name == "Renamed GigE"


# ── P0-2: Block RCE via POST /api/models/backbone/upgrade ──


class TestP02BackboneUpgradeSecurity:
    def test_requires_human_session_with_manage_models(self, tmp_path, db):
        app, config = _make_auth_app(tmp_path, db)
        valid_file = config.storage.backbones_dir / "dinov2.pt"
        valid_file.write_bytes(b"weights")

        # Shared API token cannot perform human-only backbone upgrade
        api_client = TestClient(app)
        api_client.headers["X-API-Token"] = "audit-api-token"
        r_token = api_client.post(
            "/api/models/backbone/upgrade",
            json={"backbone_path": "dinov2.pt", "version": "dinov2-v2"},
        )
        assert r_token.status_code == 403

        # Operator lacks manage_models
        op_client = _client_as(app, db, "op1", "operator")
        r_op = op_client.post(
            "/api/models/backbone/upgrade",
            json={"backbone_path": "dinov2.pt", "version": "dinov2-v2"},
        )
        assert r_op.status_code == 403

    @pytest.mark.parametrize(
        "bad_path",
        [
            "../outside.pt",
            "\\\\server\\share\\evil.pt",
            "//server/share/evil.pt",
            "missing.pt",
            "dinov2_hub_trigger.txt",
            "UPPER.PT",
        ],
    )
    def test_rejects_traversal_unc_nonexistent_and_hub_suffix(self, tmp_path, db, bad_path):
        app, config = _make_auth_app(tmp_path, db)
        (tmp_path / "outside.pt").write_bytes(b"outside")
        (config.storage.backbones_dir / "dinov2_hub_trigger.txt").write_bytes(b"txt")
        (config.storage.backbones_dir / "UPPER.PT").write_bytes(b"upper")

        client = _client_as(app, db, "eng", "engineer")
        with patch("argus.anomaly.backbone_manager.BackboneManager.get_instance") as get_inst:
            resp = client.post(
                "/api/models/backbone/upgrade",
                json={"backbone_path": bad_path, "version": "dinov2_vitb14-v2"},
            )
            assert resp.status_code == 400
            get_inst.assert_not_called()

    def test_accepts_contained_pt_file_for_human_engineer(self, tmp_path, db):
        app, config = _make_auth_app(tmp_path, db)
        valid_file = config.storage.backbones_dir / "dinov2_v2.pt"
        valid_file.write_bytes(b"weights")
        client = _client_as(app, db, "eng", "engineer")

        fake_mgr = MagicMock()
        fake_mgr.upgrade.return_value = True
        with patch("argus.anomaly.backbone_manager.BackboneManager.get_instance", return_value=fake_mgr):
            resp = client.post(
                "/api/models/backbone/upgrade",
                json={"backbone_path": "dinov2_v2.pt", "version": "dinov2-v2"},
            )
        assert resp.status_code == 200
        fake_mgr.upgrade.assert_called_once_with(valid_file.resolve(), "dinov2-v2")


# ── P0-3: Path Traversal & RBAC in baseline.py and backup.py ──


class TestP03BaselineAndBackupSecurity:
    def test_baseline_models_list_and_delete_by_path_containment(self, tmp_path, db):
        app, config = _make_auth_app(tmp_path, db)
        model_file = config.storage.models_dir / "cam_01" / "v1" / "model.pt"
        model_file.parent.mkdir(parents=True)
        model_file.write_bytes(b"model")

        # Sibling directory sharing models_dir prefix
        evil_dir = config.storage.models_dir.parent / f"{config.storage.models_dir.name}_evil"
        evil_dir.mkdir()
        evil_file = evil_dir / "secret.pt"
        evil_file.write_bytes(b"secret")

        op_client = _client_as(app, db, "op1", "operator")
        eng_client = _client_as(app, db, "eng1", "engineer")

        # models/json succeeds even when models_dir is outside CWD
        list_resp = op_client.get("/api/baseline/models/json")
        assert list_resp.status_code == 200
        assert list_resp.json()["data"]["models"][0]["model_path"] == "cam_01/v1/model.pt"

        # Operator cannot delete model by path
        assert op_client.request(
            "DELETE",
            "/api/baseline/models/by-path",
            json={"model_path": "cam_01/v1/model.pt"},
        ).status_code == 403

        # Sibling prefix & root-itself deletion blocked
        assert eng_client.request(
            "DELETE",
            "/api/baseline/models/by-path",
            json={"model_path": str(evil_file)},
        ).status_code == 403
        assert evil_file.exists()

        assert eng_client.request(
            "DELETE",
            "/api/baseline/models/by-path",
            json={"model_path": str(config.storage.models_dir)},
        ).status_code == 403
        assert config.storage.models_dir.exists()

        # Legitimate contained delete succeeds
        del_resp = eng_client.request(
            "DELETE",
            "/api/baseline/models/by-path",
            json={"model_path": "cam_01/v1/model.pt"},
        )
        assert del_resp.status_code == 200
        assert not model_file.exists()

    def test_baseline_mutating_routes_require_rbac_and_reject_traversal(self, tmp_path, db):
        app, config = _make_auth_app(tmp_path, db, task_manager=None)
        ver_dir = config.storage.baselines_dir / "cam_01" / "default" / "v001"
        ver_dir.mkdir(parents=True)
        (ver_dir / "img_0.png").write_bytes(b"png")

        op_client = _client_as(app, db, "op1", "operator")
        eng_client = _client_as(app, db, "eng1", "engineer")

        # Operator blocked across mutating baseline routes
        assert op_client.request("DELETE", "/api/baseline/version", json={"camera_id": "cam_01", "version": "v001"}).status_code == 403
        assert op_client.post("/api/baseline/version/delete", json={"camera_id": "cam_01", "version": "v001"}).status_code == 403
        assert op_client.post("/api/baseline/deploy", json={"camera_id": "cam_01", "model_path": "x"}).status_code == 403
        assert op_client.post("/api/baseline/job", data={"camera_id": "cam_01"}).status_code == 403
        assert op_client.post("/api/baseline/job/t1/pause").status_code == 403
        assert op_client.post("/api/baseline/job/t1/resume").status_code == 403
        assert op_client.post("/api/baseline/job/t1/abort").status_code == 403
        assert op_client.get("/api/baseline/job/t1").status_code == 403
        assert op_client.post("/api/baseline/compare", json={"old_record_id": 1, "new_record_id": 2}).status_code == 403
        assert op_client.post("/api/baseline/optimize/json", json={"camera_id": "cam_01"}).status_code == 403
        assert op_client.post("/api/baseline/groups/merge", json={"group_id": "g1"}).status_code == 403
        assert op_client.post("/api/baseline/merge-fp", json={"camera_id": "cam_01"}).status_code == 403
        assert op_client.post("/api/baseline/verify", json={"camera_id": "cam_01", "version": "v001"}).status_code == 403
        assert op_client.post("/api/baseline/activate-baseline", json={"camera_id": "cam_01", "version": "v001"}).status_code == 403
        assert op_client.post("/api/baseline/retire", json={"camera_id": "cam_01", "version": "v001"}).status_code == 403
        assert op_client.delete("/api/baseline/cam_01/v001/images/img_0.png").status_code == 403

        # task_manager is None returns 503 cleanly for engineer
        assert eng_client.post("/api/baseline/job/t1/pause").status_code == 503
        assert eng_client.post("/api/baseline/job/t1/resume").status_code == 503
        assert eng_client.post("/api/baseline/job/t1/abort").status_code == 503
        assert eng_client.get("/api/baseline/job/t1").status_code == 503

        # Path traversal in delete version rejected
        assert eng_client.request(
            "DELETE",
            "/api/baseline/version",
            json={"camera_id": "..", "version": "v001"},
        ).status_code == 400
        assert eng_client.request(
            "DELETE",
            "/api/baseline/version",
            json={"camera_id": "cam_01", "zone_id": "../other", "version": "v001"},
        ).status_code == 400

    def test_baseline_lifecycle_derives_actor_from_auth_and_enforces_dual_person(self, tmp_path, db):
        app, _ = _make_auth_app(tmp_path, db)
        lifecycle = app.state.baseline_lifecycle
        lifecycle.register_version("cam_01", "default", "v001", image_count=5)

        eng_client = _client_as(app, db, "real_eng", "engineer")

        # Dual-person secondary cannot match authenticated primary user
        same_person = eng_client.post(
            "/api/baseline/verify",
            json={
                "camera_id": "cam_01",
                "version": "v001",
                "verified_by": "spoofed_boss",
                "verified_by_secondary": "real_eng",
            },
        )
        assert same_person.status_code == 400

        # Primary actor is always authenticated user, ignoring spoofed verified_by
        ok_verify = eng_client.post(
            "/api/baseline/verify",
            json={
                "camera_id": "cam_01",
                "version": "v001",
                "verified_by": "spoofed_boss",
                "verified_by_secondary": "peer_eng",
            },
        )
        assert ok_verify.status_code == 200
        rec = ok_verify.json()["data"]["version"]
        assert rec["verified_by"] == "real_eng"
        assert rec["verified_by_secondary"] == "peer_eng"

        # Activate & retire also use authenticated user
        assert eng_client.post(
            "/api/baseline/activate-baseline",
            json={"camera_id": "cam_01", "version": "v001", "user": "spoofed"},
        ).status_code == 200
        assert eng_client.post(
            "/api/baseline/retire",
            json={"camera_id": "cam_01", "version": "v001", "user": "spoofed", "reason": "done"},
        ).status_code == 200

    @pytest.mark.parametrize("bad_name", [".", "..", "backup-20260525", "argus_backup_2026_bad", "a/b"])
    def test_backup_strict_name_pattern(self, tmp_path, db, bad_name):
        app, _ = _make_auth_app(tmp_path, db)
        mgr = MagicMock()
        app.state.backup_manager = mgr
        admin = _client_as(app, db, "adm", "admin")

        r_restore = admin.post("/api/backup/restore", data={"backup_name": bad_name})
        assert r_restore.status_code == 400
        mgr.restore_database.assert_not_called()

        if "/" not in bad_name:
            r_del = admin.delete(f"/api/backup/{bad_name}")
            # HTTP clients normalize raw "." and ".." path segments to /api/backup/ (405);
            # encoded %2e / %2e%2e reach delete_backup directly and must return 400.
            assert r_del.status_code in (400, 404, 405)
            encoded = bad_name.replace(".", "%2e")
            if encoded != bad_name:
                r_enc = admin.delete(f"/api/backup/{encoded}")
                assert r_enc.status_code == 400
            mgr.delete_backup.assert_not_called()


# ── P0-4: Batch inference RBAC & uniform containment ──


class TestP04BatchInferenceSecurity:
    def test_rbac_and_uniform_error_without_existence_oracle(self, tmp_path, db):
        detector = MagicMock()
        detector.threshold = 0.5
        detector.predict.return_value = {"score": 0.2}
        mgr = MagicMock()
        mgr.get_detector_status.return_value = {"mode": "anomalib"}
        mgr.get_anomaly_inference_handle.return_value = detector

        app, config = _make_auth_app(tmp_path, db, camera_manager=mgr)
        outside_secret = tmp_path / "host_secret.jpg"
        outside_secret.write_bytes(b"secret")
        inside_img = config.storage.baselines_dir / "ok.jpg"
        inside_img.write_bytes(b"ok")

        op_client = _client_as(app, db, "op", "operator")
        assert op_client.post(
            "/api/models/batch-inference",
            json={"camera_id": "cam_01", "image_paths": [str(inside_img)]},
        ).status_code == 403

        eng_client = _client_as(app, db, "eng", "engineer")
        with patch("cv2.imread", return_value=np.zeros((16, 16, 3), dtype=np.uint8)):
            resp = eng_client.post(
                "/api/models/batch-inference",
                json={
                    "camera_id": "cam_01",
                    "image_paths": [
                        str(inside_img),
                        str(outside_secret),
                        str(config.storage.baselines_dir / "missing.jpg"),
                    ],
                },
            )
        assert resp.status_code == 200
        results = resp.json()["data"]["results"]
        assert results[0]["score"] == 0.2
        # Both outside-existing and inside-missing produce the exact same uniform error
        assert results[1]["error"] == results[2]["error"]


# ── P0-5: XSS & CSP in /api/alerts/export-pdf ──


class TestP05AlertsExportPdfXss:
    def test_escapes_query_and_db_fields_with_strict_csp(self, tmp_path, db):
        app, _ = _make_auth_app(tmp_path, db)
        with db.get_session() as session:
            session.add(AlertRecord(
                alert_id="A-XSS",
                camera_id="<img src=x onerror=alert(1)>",
                timestamp=datetime(2026, 4, 10, 12, 0, 0),
                zone_id="<b>zone</b>",
                severity="high",
                anomaly_score=0.95,
                notes="<script>alert('stored')</script>",
                workflow_status="new",
            ))
            session.commit()

        client = _client_as(app, db, "viewer1", "viewer")
        resp = client.get(
            "/api/alerts/export-pdf",
            params={"camera_id": "<script>alert('reflected')</script>"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-security-policy"] == "default-src 'none'; style-src 'unsafe-inline'"
        assert "<script>" not in resp.text
        assert "<img src=x" not in resp.text
        assert "&lt;script&gt;alert(&#x27;reflected&#x27;)&lt;/script&gt;" in resp.text


# ── P0-6 & P1-2: RBAC, audit spoofing, credential redaction & cross-camera sync ──


class TestP06AndP12RbacAndRedaction:
    def test_sensors_streaming_tasks_audit_physics_evidence_rbac(self, tmp_path, db):
        cam = CameraConfig(
            camera_id="cam_01",
            name="Cam 1",
            source="rtsp://admin:supersecret@10.0.0.5:554/stream1",
            protocol="rtsp",
        )
        mgr = MagicMock()
        mgr._cameras = [cam]
        mgr.get_camera_config.return_value = cam
        mgr.get_status.return_value = []
        mgr.get_runner_snapshot.return_value = None
        mgr.get_detector_status.return_value = None
        mgr.get_learning_progress.return_value = None
        mgr.get_pipeline_mode.return_value = None
        mgr.is_anomaly_locked.return_value = False
        mgr.get_diagnostics.return_value = []
        mgr.get_scene_guard_status.return_value = None

        app, _ = _make_auth_app(tmp_path, db, cameras=[cam], camera_manager=mgr)
        go2rtc = MagicMock()
        type(go2rtc).running = property(lambda self: True)
        go2rtc.list_streams.return_value = {
            "cam_01": {"producers": [{"url": "rtsp://admin:supersecret@10.0.0.5:554/stream1"}]},
        }
        app.state.go2rtc = go2rtc

        with db.get_session() as session:
            session.add(AlertRecord(
                alert_id="A-PERM",
                camera_id="cam_01",
                timestamp=datetime(2026, 4, 10, 12, 0, 0),
                zone_id="z1",
                severity="high",
                anomaly_score=0.9,
                workflow_status="new",
            ))
            session.commit()

        viewer = _client_as(app, db, "v1", "viewer")
        op = _client_as(app, db, "op1", "operator")
        eng = _client_as(app, db, "eng1", "engineer")
        adm = _client_as(app, db, "adm1", "admin")

        # Sensors mutations require edit_config
        assert op.post("/api/sensors/signal", json={"camera_id": "cam_01", "zone_id": "z1", "multiplier": 1.2}).status_code == 403
        assert op.post("/api/sensors/reading", json={"camera_id": "cam_01", "zone_id": "z1", "sensor_type": "gas_ppm", "value": 20}).status_code == 403
        assert op.request("DELETE", "/api/sensors/signal", json={"camera_id": "cam_01", "zone_id": "z1"}).status_code == 403
        assert eng.post("/api/sensors/signal", json={"camera_id": "cam_01", "zone_id": "z1", "multiplier": 1.2}).status_code == 200

        # Streaming register requires edit_config; streaming list redacts credentials
        assert op.post("/api/streaming/cam_01/register").status_code == 403
        streams_resp = viewer.get("/api/streaming")
        assert streams_resp.status_code == 200
        assert "supersecret" not in streams_resp.text
        assert "rtsp://***:***@10.0.0.5:554/stream1" in streams_resp.text

        # Camera config requires engineer/admin and redacts credentials
        assert viewer.get("/api/cameras/cam_01/config").status_code == 403
        assert op.get("/api/cameras/cam_01/config").status_code == 403
        cfg_resp = eng.get("/api/cameras/cam_01/config")
        assert cfg_resp.status_code == 200
        assert cfg_resp.json()["data"]["source"] == "rtsp://***:***@10.0.0.5:554/stream1"
        assert "supersecret" not in cfg_resp.text

        # Camera detail redacts credentials too
        det_resp = viewer.get("/api/cameras/cam_01/detail/json")
        assert det_resp.status_code == 200
        assert "supersecret" not in det_resp.text
        assert det_resp.json()["data"]["declared_source"] == "rtsp://***:***@10.0.0.5:554/stream1"

        # USB devices requires engineer/admin
        assert op.get("/api/cameras/usb-devices").status_code == 403

        # Tasks require manage_training
        assert op.get("/api/tasks/json").status_code == 403
        assert op.delete("/api/tasks/t1").status_code == 403
        assert eng.get("/api/tasks/json").status_code == 200

        # Audit requires admin
        assert eng.get("/api/audit/json").status_code == 403
        assert adm.get("/api/audit/json").status_code in (200, 503)

        # Evidence zip & physics localization require view_replay
        assert viewer.get("/api/alerts/A-PERM/evidence.zip").status_code == 403
        assert op.get("/api/alerts/A-PERM/evidence.zip").status_code == 200
        assert viewer.get("/api/physics/A-PERM/localization").status_code == 403
        assert op.get("/api/physics/A-PERM/localization").status_code == 200

        # Alert annotations require handle_alerts & safe alert_id & valid JSON
        assert viewer.post("/api/alerts/A-PERM/annotations", json={"annotations": []}).status_code == 403
        assert op.post("/api/alerts/A-PERM/annotations", content=b"not-json", headers={"content-type": "application/json"}).status_code == 400

        # Regions read lowered to read_cameras; mutations stay admin-only
        assert viewer.get("/api/regions/json").status_code == 200
        assert eng.post("/api/regions/json", json={"name": "R1", "owner": "O1"}).status_code == 403
        assert adm.post("/api/regions/json", content=b"{bad", headers={"content-type": "application/json"}).status_code == 400

    def test_labeling_rbac_identity_and_containment(self, tmp_path, db):
        app, config = _make_auth_app(tmp_path, db)
        outside = tmp_path / "outside_secret.jpg"
        outside.write_bytes(b"secret")
        inside = config.storage.alerts_dir / "frame_1.jpg"
        inside.write_bytes(b"jpeg")

        rec_out = db.save_labeling_entry(LabelingQueueRecord(
            camera_id="cam_01", zone_id="default", frame_number=1,
            frame_path=str(outside), anomaly_score=0.5, entropy=0.9,
        ))
        rec_in = db.save_labeling_entry(LabelingQueueRecord(
            camera_id="cam_01", zone_id="default", frame_number=2,
            frame_path=str(inside), anomaly_score=0.5, entropy=0.9,
        ))

        viewer = _client_as(app, db, "v1", "viewer")
        op = _client_as(app, db, "real_op", "operator")

        assert viewer.post(f"/api/labeling/{rec_in.id}/label", json={"label": "normal"}).status_code == 403
        assert viewer.post(f"/api/labeling/{rec_in.id}/skip").status_code == 403
        assert op.post("/api/labeling/trigger-retrain", json={}).status_code == 403

        # Image containment blocks outside file
        assert op.get(f"/api/labeling/{rec_out.id}/image").status_code == 403
        assert op.get(f"/api/labeling/{rec_in.id}/image").status_code == 200

        # Labeled_by is derived from auth and copies into a versioned DRAFT dir under baselines_dir
        lbl = op.post(
            f"/api/labeling/{rec_in.id}/label",
            json={"label": "normal", "labeled_by": "spoofed_name"},
        )
        assert lbl.status_code == 200
        assert lbl.json()["data"]["labeled_by"] == "real_op"
        assert (config.storage.baselines_dir / "cam_01" / "default" / "v001" / "al_frame_1.jpg").exists()

    def test_calibration_rbac_validation_size_limit_and_no_path_leak(self, tmp_path, db):
        app, _ = _make_auth_app(tmp_path, db)
        op = _client_as(app, db, "op1", "operator")
        eng = _client_as(app, db, "eng1", "engineer")

        valid_payload = json.dumps({
            "camera_matrix": [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]],
            "dist_coeffs": [0.0, 0.0, 0.0, 0.0],
            "rotation_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "translation_vector": [0.0, 0.0, 1000.0],
        }).encode()

        # Operator denied on upload & compute
        assert op.post(
            "/api/calibration/cam_01/upload",
            files={"file": ("cal.json", valid_payload, "application/json")},
        ).status_code == 403
        assert op.post("/api/calibration/cam_01/compute").status_code == 403

        # Invalid camera_id rejected on all endpoints
        assert eng.get("/api/calibration/bad.cam").status_code == 400
        assert eng.get("/api/calibration/bad.cam/verify").status_code == 400
        assert eng.post("/api/calibration/bad.cam/compute").status_code == 400

        # Oversized upload (>2 MB) rejected with 400
        big = b"{" + b" " * (2 * 1024 * 1024 + 64) + b"}"
        assert eng.post(
            "/api/calibration/cam_01/upload",
            files={"file": ("cal.json", big, "application/json")},
        ).status_code == 400

        # NaN / malformed matrix returns 400 (never 500)
        bad_mat = json.dumps({
            "camera_matrix": [["not-a-num", 0, 0], [0, 1, 0], [0, 0, 1]],
            "dist_coeffs": [0, 0, 0, 0],
            "rotation_matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            "translation_vector": [0, 0, 0],
        }).encode()
        assert eng.post(
            "/api/calibration/cam_01/upload",
            files={"file": ("cal.json", bad_mat, "application/json")},
        ).status_code == 400

        nan_t = b'{"camera_matrix":[[1,0,0],[0,1,0],[0,0,1]],"dist_coeffs":[0,0,0,0],"rotation_matrix":[[1,0,0],[0,1,0],[0,0,1]],"translation_vector":[NaN,0,0]}'
        assert eng.post(
            "/api/calibration/cam_01/upload",
            files={"file": ("cal.json", nan_t, "application/json")},
        ).status_code == 400

        # Valid upload succeeds without leaking filesystem path
        ok = eng.post(
            "/api/calibration/cam_01/upload",
            files={"file": ("cal.json", valid_payload, "application/json")},
        )
        assert ok.status_code == 200
        assert "path" not in ok.json()["data"]

    def test_zones_corroboration_validation_and_duplicate_conflict(self, tmp_path, db):
        stored: list[object] = []

        class _Mgr:
            def get_camera_zones_snapshot(self, camera_id):
                return list(stored) if camera_id == "cam_01" else None

            def update_camera_zones(self, camera_id, zones):
                if camera_id != "cam_01":
                    return False
                stored[:] = list(zones)
                return True

        app, _ = _make_auth_app(tmp_path, db, camera_manager=_Mgr())
        eng = _client_as(app, db, "eng1", "engineer")

        # Create with require_corroboration=True
        r1 = eng.post("/api/zones", json={
            "camera_id": "cam_01",
            "zone_id": "z1",
            "name": "Zone 1",
            "polygon": [[0, 0], [10, 0], [10, 10]],
            "require_corroboration": True,
        })
        assert r1.status_code == 200
        assert stored[0].require_corroboration is True

        # Duplicate zone_id returns 409
        r_dup = eng.post("/api/zones", json={
            "camera_id": "cam_01",
            "zone_id": "z1",
            "name": "Zone 1 dup",
            "polygon": [[0, 0], [10, 0], [10, 10]],
        })
        assert r_dup.status_code == 409

        # Invalid anomaly_threshold returns 400 (not 500)
        r_bad = eng.post("/api/zones", json={
            "camera_id": "cam_01",
            "zone_id": "z2",
            "name": "Bad Zone",
            "polygon": [[0, 0], [10, 0], [10, 10]],
            "anomaly_threshold": 9.9,
        })
        assert r_bad.status_code == 400

        # Bulk update preserves require_corroboration
        r_bulk = eng.put("/api/zones/cam_01", json=[{
            "zone_id": "z_bulk",
            "zone_type": "include",
            "vertices": [{"x": 0, "y": 0}, {"x": 5, "y": 0}, {"x": 5, "y": 5}],
            "require_corroboration": True,
        }])
        assert r_bulk.status_code == 200
        assert stored[0].require_corroboration is True

    def test_ab_live_compare_rbac_and_inference_backend_propagation(self, tmp_path, db):
        cam = CameraConfig(camera_id="cam_01", name="Cam 1", source="0", protocol="usb")
        cam.anomaly.inference_backend = "torch-cuda"
        mgr = MagicMock()
        mgr._cameras = [cam]
        mgr.get_camera_config.return_value = cam
        mgr.get_latest_frame.return_value = np.zeros((32, 32, 3), dtype=np.uint8)
        prod_det = MagicMock()
        prod_det.predict.return_value = SimpleNamespace(anomaly_score=0.1, anomaly_map=None)
        mgr.get_anomaly_inference_handle.return_value = prod_det

        app, config = _make_auth_app(tmp_path, db, cameras=[cam], camera_manager=mgr)
        shadow_file = config.storage.models_dir / "shadow.pt"
        shadow_file.write_bytes(b"pt")
        shadow_rec = SimpleNamespace(model_path=str(shadow_file), calibration_thresholds=None)

        op = _client_as(app, db, "op1", "operator")
        assert op.post(
            "/api/models/ab-live-compare",
            json={"camera_id": "cam_01", "shadow_version_id": "v-shadow"},
        ).status_code == 403

        eng = _client_as(app, db, "eng1", "engineer")
        fake_shadow = MagicMock()
        fake_shadow.predict.return_value = SimpleNamespace(anomaly_score=0.2, anomaly_map=None)
        with (
            patch("argus.dashboard.routes.models._get_registry") as mock_reg,
            patch("argus.anomaly.detector.AnomalibDetector", return_value=fake_shadow) as det_cls,
        ):
            mock_reg.return_value.get_by_version_id.return_value = shadow_rec
            resp = eng.post(
                "/api/models/ab-live-compare",
                json={"camera_id": "cam_01", "shadow_version_id": "v-shadow-backend-test"},
            )
        assert resp.status_code == 200
        assert det_cls.call_args.kwargs["inference_backend"] == "torch-cuda"


# ── P1-1: SSRF protection in webhook & draft probe ──


class TestP11SsrfProtection:
    @pytest.mark.parametrize(
        "bad_url",
        [
            "http://127.0.0.1:1984/api/streams",
            "http://localhost:8080/hook",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]:8080/hook",
            "http://0.0.0.0/hook",
            "http://224.0.0.1/hook",
            "file:///etc/passwd",
            "gopher://127.0.0.1:6379/_INFO",
        ],
    )
    def test_notifications_blocks_ssrf_urls(self, tmp_path, db, bad_url):
        app, config = _make_auth_app(tmp_path, db)
        eng = _client_as(app, db, "eng1", "engineer")
        resp = eng.post(
            "/api/config/notifications",
            json={"webhook_enabled": True, "webhook_url": bad_url},
        )
        assert resp.status_code == 400
        assert config.alerts.webhook.url == ""

    def test_test_webhook_disables_redirects_and_sanitizes_errors(self, tmp_path, db):
        app, config = _make_auth_app(tmp_path, db)
        config.alerts.webhook.url = "https://hooks.example.com/alert"
        eng = _client_as(app, db, "eng1", "engineer")

        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.post.side_effect = RuntimeError("internal-secret-token-leak")

        with (
            patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("93.184.216.34", 443))]),
            patch("httpx.Client", return_value=fake_client) as client_cls,
        ):
            resp = eng.post("/api/config/test-webhook")
        assert resp.status_code == 500
        assert client_cls.call_args.kwargs["follow_redirects"] is False
        assert "internal-secret-token-leak" not in resp.text

    @pytest.mark.parametrize(
        "payload",
        [
            {"source": "exec:whoami", "protocol": "rtsp"},
            {"source": "ffmpeg:device", "protocol": "usb"},
            {"source": "file:///etc/passwd", "protocol": "file"},
            {"source": "http://169.254.169.254/latest/meta-data/", "protocol": "rtsp"},
            {"source": "../../etc/passwd", "protocol": "file"},
            {"source": "not-an-rtsp-url", "protocol": "rtsp"},
            {"source": "not-a-usb-device", "protocol": "usb"},
        ],
    )
    def test_draft_connection_probe_blocks_dangerous_schemes(self, tmp_path, db, payload):
        app, _ = _make_auth_app(tmp_path, db)
        eng = _client_as(app, db, "eng1", "engineer")
        with patch("argus.dashboard.routes.cameras._probe_source_blocking") as probe:
            resp = eng.post("/api/cameras/test-connection-draft", json=payload)
            assert resp.status_code == 400
            probe.assert_not_called()


# ── P1-4: Config validation, /thresholds wiring, concurrent save_config, path normalization ──


class TestP14ConfigAtomicityAndLoader:
    def test_thresholds_endpoint_wires_severity_and_rejects_unordered(self, tmp_path, db):
        mgr = MagicMock()
        mgr.update_pipeline_thresholds.return_value = (1, {})
        app, config = _make_auth_app(tmp_path, db, camera_manager=mgr)
        eng = _client_as(app, db, "eng1", "engineer")

        before = config.alerts.severity_thresholds.model_dump()
        bad = eng.post(
            "/api/config/thresholds",
            json={"info_threshold": 0.9, "low_threshold": 0.5},
        )
        assert bad.status_code == 400
        assert config.alerts.severity_thresholds.model_dump() == before

        ok = eng.post(
            "/api/config/thresholds",
            json={
                "anomaly_threshold": 0.65,
                "info_threshold": 0.45,
                "low_threshold": 0.65,
                "medium_threshold": 0.80,
                "high_threshold": 0.92,
            },
        )
        assert ok.status_code == 200
        assert config.alerts.severity_thresholds.info == 0.45
        assert config.alerts.severity_thresholds.high == 0.92
        assert mgr.update_pipeline_thresholds.call_args.kwargs["severity_changed"] is True
        assert mgr.update_pipeline_thresholds.call_args.kwargs["anomaly_threshold"] == 0.65

    def test_concurrent_save_config_atomic_without_tmp_collision(self, tmp_path):
        cfg_path = tmp_path / "concurrent.yaml"

        def _worker(i: int) -> None:
            cfg = ArgusConfig(node_id=f"node-{i}")
            save_config(cfg, cfg_path)

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(_worker, range(18)))

        assert cfg_path.exists()
        assert list(tmp_path.glob("*.tmp")) == []

    def test_normalize_path_separators_preserves_secrets_and_urls(self):
        raw = {
            "auth": {"api_token": "tok\\en\\with\\slashes"},
            "alerts": {"webhook": {"url": "https://example.com/a\\b"}},
            "storage": {
                "models_dir": "data\\models",
                "database_url": "sqlite:///data\\db\\argus.db",
            },
            "cameras": [
                {
                    "source": "rtsp://user:p\\ass@10.0.0.1/stream",
                    "usb": {"go2rtc_source": "ffmpeg:device?video=A\\B"},
                },
                {
                    "source": "data\\videos\\demo.avi",
                },
            ],
        }
        out = _normalize_path_separators(raw)
        assert out["auth"]["api_token"] == "tok\\en\\with\\slashes"
        assert out["alerts"]["webhook"]["url"] == "https://example.com/a\\b"
        assert out["storage"]["models_dir"] == "data/models"
        assert out["storage"]["database_url"] == "sqlite:///data/db/argus.db"
        assert out["cameras"][0]["source"] == "rtsp://user:p\\ass@10.0.0.1/stream"
        assert out["cameras"][0]["usb"]["go2rtc_source"] == "ffmpeg:device?video=A\\B"
        assert out["cameras"][1]["source"] == "data/videos/demo.avi"


# ── P1-5, P1-7, P1-8: WS cap, public health probes, replay FD close & validation ──


class TestP15P17P18RuntimeAndReplay:
    @pytest.mark.asyncio
    async def test_ws_rejects_oversized_incoming_message(self):
        mgr = ConnectionManager()
        ws = MagicMock()
        ws.client_state = WebSocketState.CONNECTED
        closed_with: list[tuple[int, str]] = []

        async def fake_accept():
            return None

        async def fake_receive_text():
            return "x" * (_MAX_WS_MESSAGE_BYTES + 10)

        async def fake_close(code: int = 1000, reason: str = ""):
            closed_with.append((code, reason))
            ws.client_state = WebSocketState.DISCONNECTED

        ws.accept = fake_accept
        ws.receive_text = fake_receive_text
        ws.close = fake_close

        client = await mgr.accept(ws, "ws-oversize", role="viewer")
        await mgr.handle_client(client)
        assert closed_with == [(1009, "Message too large")]

    def test_health_live_and_ready_are_public_with_auth_enabled(self, tmp_path, db):
        app, _ = _make_auth_app(tmp_path, db)
        anon = TestClient(app)

        assert anon.get("/api/system/health").status_code == 200
        assert anon.get("/api/system/health/live").status_code == 200
        # ready returns 503 (not ready) instead of 401 when unauthenticated
        assert anon.get("/api/system/health/ready").status_code == 503
        assert anon.get("/api/me").status_code == 401

    @pytest.mark.asyncio
    async def test_replay_video_closes_fd_when_send_fails_before_body(self, tmp_path, db, monkeypatch):
        app, _ = _make_auth_app(tmp_path, db)
        mp4 = tmp_path / "clip.mp4"
        mp4.write_bytes(b"0123456789")

        store = MagicMock()
        store.load_metadata.return_value = {"status": "complete"}
        store.get_video_path.return_value = mp4
        app.state.recording_store = store

        opened = []
        orig_open = Path.open

        def tracked_open(self, *args, **kwargs):
            handle = orig_open(self, *args, **kwargs)
            if self == mp4:
                opened.append(handle)
            return handle

        monkeypatch.setattr(Path, "open", tracked_open)
        req = Request({
            "type": "http",
            "app": app,
            "headers": [],
            "state": {"user": {"username": "op", "role": "operator"}},
        })
        resp = replay_route.replay_video(req, "ALT-SAFE-1")
        assert isinstance(resp, replay_route._ReplayVideoResponse)
        assert len(opened) == 1 and not opened[0].closed

        async def receive():
            return {"type": "http.disconnect"}

        async def fail_send(_message):
            raise OSError("client gone")

        with pytest.raises(ClientDisconnect):
            await resp({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, fail_send)
        assert opened[0].closed

    def test_replay_validates_alert_id_and_bounds_offset(self, tmp_path, db):
        app, _ = _make_auth_app(tmp_path, db)
        app.state.recording_store = MagicMock()
        op = _client_as(app, db, "op1", "operator")

        assert op.get("/api/replay/bad:id/metadata").status_code == 400
        assert op.get("/api/replay/ALT-1/reference", params={"frame_offset_seconds": 999999}).status_code == 422


# ── P2-1, P2-2, P2-3, P2-4: Contracts, Bounds, Empty Password, Validation ──


class TestP2ContractsBoundsAndValidation:
    def test_task_training_capabilities_has_no_pydantic_schema_warning_and_keeps_wire_key(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            payload = {
                "schema": "argus.task-training-capabilities.v1",
                "recipe_id": "yolov8_detection.v1",
                "configured_enabled": False,
                "maintenance_approved": False,
                "resource_mode": "exclusive_maintenance",
                "device": "cuda:0",
                "minimum_free_memory_mb": 4096,
                "poll_interval_seconds": 1.0,
                "trusted_base_models": [],
                "runtime": {"state": "disabled", "enabled": False, "error_code": None},
                "resource": {
                    "state": "disabled",
                    "reason_code": None,
                    "device": "cuda:0",
                    "free_memory_mb": None,
                    "memory_limit_enforced": False,
                },
            }
            resp = api_typed_success(payload, TaskTrainingCapabilitiesResponse)
        assert not [w for w in caught if "shadows an attribute" in str(w.message)]
        body = json.loads(resp.body)
        assert body["data"]["schema"] == "argus.task-training-capabilities.v1"

    def test_api_media_responses_declares_task_event_evidence(self):
        assert "/api/analysis-tasks/{task_id}/events/{event_id}/evidence" in API_MEDIA_RESPONSES

    def test_models_training_jobs_and_users_bounds_and_empty_password(self, tmp_path, db):
        app, _ = _make_auth_app(tmp_path, db)
        eng = _client_as(app, db, "eng1", "engineer")
        adm = _client_as(app, db, "adm1", "admin")
        db.create_user("target_u", hash_password("old-pass-123"), "viewer", None)

        assert eng.get("/api/models/v1/ab-distribution?bins=0").status_code == 422
        assert eng.get("/api/models/v1/ab-distribution?days=0").status_code == 422
        assert eng.get("/api/models/threshold-preview?days=365").status_code == 422
        assert eng.get("/api/training-jobs/json?limit=0").status_code == 422
        assert eng.post(
            "/api/training-jobs/",
            json={"job_type": "ssl_backbone", "hyperparameters": ["not", "a", "dict"]},
        ).status_code == 400

        # Explicit empty password on user update must be rejected with 400
        assert adm.put("/api/users/target_u/json", json={"password": ""}).status_code == 400

    def test_rate_limiter_covers_put_patch_and_bounds_ip_table(self):
        app = FastAPI()
        limiter_holder: dict[str, RateLimitMiddleware] = {}

        def _make_limiter(inner):
            mw = RateLimitMiddleware(inner, max_requests_per_minute=1, max_tracked_ips=2)
            limiter_holder["mw"] = mw
            return mw

        app.add_middleware(_make_limiter)

        @app.put("/item")
        async def put_item():
            return {"ok": True}

        @app.patch("/item")
        async def patch_item():
            return {"ok": True}

        client = TestClient(app)
        assert client.put("/item").status_code == 200
        assert client.patch("/item").status_code == 429

        mw = limiter_holder["mw"]
        now = time.monotonic()
        # Cardinality bounding evicts oldest active IPs down below max_tracked_ips=2
        mw._counters["10.0.0.1"] = [now - 10.0]
        mw._counters["10.0.0.2"] = [now - 5.0]
        mw._evict_stale(now=now, window=60.0)
        assert len(mw._counters) < 2

        # All expired entries are purged once past window
        mw._evict_stale(now=now + 120.0, window=60.0)
        assert len(mw._counters) == 0

    def test_contracts_validation_rejects_bool_nan_inf_and_never_raises(self):
        assert validate_anomaly_result(SimpleNamespace(anomaly_score=True, anomaly_map=None))
        assert validate_alert(SimpleNamespace(alert_id="a", camera_id="c", severity="high", anomaly_score=True))
        assert validate_alert(SimpleNamespace(alert_id="a", camera_id="c", severity="high", anomaly_score="bad"))
        assert validate_alert(SimpleNamespace(alert_id="a", camera_id="c", severity="high", anomaly_score=float("nan")))
        assert validate_inference_record(SimpleNamespace(camera_id="c", anomaly_score=False, timestamp=1.0))
        assert validate_inference_record(SimpleNamespace(camera_id="c", anomaly_score=float("inf"), timestamp="bad"))
        assert validate_inference_record(SimpleNamespace(camera_id="c", anomaly_score=0.5, timestamp=True))
        assert validate_inference_record(SimpleNamespace(camera_id="c", anomaly_score=0.5, timestamp=float("nan")))
