"""Regression tests for Phase 3 api-infra P2 fixes."""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from argus.anomaly.baseline import BaselineManager
from argus.anomaly.baseline_lifecycle import BaselineLifecycle
from argus.config.schema import (
    ArgusConfig,
    AuthConfig,
    CameraConfig,
    ClassifierConfig,
    SceneGuardConfig,
    TaskTrainingConfig,
    ZoneConfig,
)
from argus.core.health import HealthMonitor
from argus.dashboard.app import create_app
from argus.dashboard.auth import create_session_token, hash_password
from argus.dashboard.routes import alerts as alerts_route
from argus.dashboard.training_maintenance import TrainingMaintenanceMiddleware
from argus.preprocessing.scene_profile import runtime_artifact_sha256
from argus.sensors.fusion import SensorFusion
from argus.storage.database import Database
from argus.storage.model_registry import ModelRegistry
from argus.storage.models import AlertRecord


@pytest.fixture
def db(tmp_path: Path):
    database = Database(database_url=f"sqlite:///{(tmp_path / 'p2_api.db').as_posix()}")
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
    sensor_fusion: SensorFusion | None = None,
    training_maintenance: bool = False,
):
    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir(exist_ok=True)
    baselines_dir = tmp_path / "baselines"
    baselines_dir.mkdir(exist_ok=True)
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)
    cal_dir = tmp_path / "calibration"
    cal_dir.mkdir(exist_ok=True)

    cam_list = cameras if cameras is not None else [
        CameraConfig(
            camera_id="cam_01",
            name="Cam 1",
            source="rtsp://admin:Pass123@10.0.0.10:554/stream",
            protocol="rtsp",
        )
    ]
    config = ArgusConfig(
        node_id="p2-node-01",
        cameras=cam_list,
        auth=AuthConfig(enabled=auth_enabled, api_token="p2-api-token-987654"),
        classifier=ClassifierConfig(
            enabled=False,
            custom_vocabulary_path="/srv/secret/vocab.yaml",
        ),
        task_training=TaskTrainingConfig(
            enabled=training_maintenance,
            maintenance_approved=training_maintenance,
        ),
    )
    config.storage.alerts_dir = alerts_dir
    config.storage.baselines_dir = baselines_dir
    config.storage.models_dir = models_dir
    config.physics.calibration_dir = cal_dir

    app = create_app(
        database=db,
        camera_manager=camera_manager,
        health_monitor=health_monitor or HealthMonitor(),
        alerts_dir=str(alerts_dir),
        config=config,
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


# ── P2 #1 & #2: Alert CSV neutralization + Zone name preservation & snapshot executor ──


class TestCsvAndZonesP2:
    def test_alert_csv_neutralizes_all_formula_prefixes(self, tmp_path: Path, db: Database):
        for idx, note in enumerate(["=SUM(A1)", "+1+1", "-2+3", "@cmd", "\t=1", "\r=1", "-"]):
            aid = f"ALT-P2-{idx}"
            db.save_alert(
                alert_id=aid,
                timestamp=datetime.now(timezone.utc),
                camera_id="cam_01",
                zone_id="z1",
                severity="low",
                anomaly_score=0.5,
            )
            db.update_alert_workflow(aid, "acknowledged", notes=note)

        app, _ = _make_app(tmp_path, db)
        admin = _client_as(app, db, "adm_p2_csv", "admin")
        resp = admin.get("/api/alerts/export-csv")
        assert resp.status_code == 200
        rows = list(csv.reader(io.StringIO(resp.content.decode("utf-8-sig"))))
        notes_by_id = {row[0]: row[8] for row in rows[1:]}
        assert notes_by_id["ALT-P2-0"] == "'=SUM(A1)"
        assert notes_by_id["ALT-P2-1"] == "'+1+1"
        assert notes_by_id["ALT-P2-2"] == "'-2+3"
        assert notes_by_id["ALT-P2-3"] == "'@cmd"
        assert notes_by_id["ALT-P2-4"] == "'\t=1"
        assert notes_by_id["ALT-P2-5"] == "'\r=1"
        assert notes_by_id["ALT-P2-6"] == "-"

    def test_zone_update_preserves_existing_name_and_snapshot_uses_stream_executor(
        self, tmp_path: Path, db: Database, monkeypatch,
    ):
        existing_zone = ZoneConfig(
            zone_id="zone_a",
            name="Primary Furnace Deck",
            polygon=[(0, 0), (10, 0), (10, 10)],
        )
        saved_zones: list[ZoneConfig] = [existing_zone]

        class _Mgr:
            def get_camera_zones_snapshot(self, camera_id: str):
                return list(saved_zones) if camera_id == "cam_01" else None

            def update_camera_zones(self, camera_id: str, zones: list[ZoneConfig]) -> bool:
                if camera_id != "cam_01":
                    return False
                saved_zones.clear()
                saved_zones.extend(zones)
                return True

            def get_latest_frame(self, camera_id: str):
                return np.full((16, 16, 3), 99, dtype=np.uint8) if camera_id == "cam_01" else None

        app, _ = _make_app(tmp_path, db, camera_manager=_Mgr())
        eng = _client_as(app, db, "eng_zone_p2", "engineer")

        # Omitting `name` preserves existing human-readable zone name
        resp = eng.put(
            "/api/zones/cam_01",
            json=[{
                "zone_id": "zone_a",
                "vertices": [{"x": 0, "y": 0}, {"x": 20, "y": 0}, {"x": 20, "y": 20}],
            }],
        )
        assert resp.status_code == 200
        assert saved_zones[0].name == "Primary Furnace Deck"

        # Supplying explicit `name` updates it cleanly
        resp2 = eng.put(
            "/api/zones/cam_01",
            json=[{
                "zone_id": "zone_a",
                "name": "Renamed Deck",
                "vertices": [{"x": 0, "y": 0}, {"x": 20, "y": 0}, {"x": 20, "y": 20}],
            }],
        )
        assert resp2.status_code == 200
        assert saved_zones[0].name == "Renamed Deck"

        # Snapshot encodes via _STREAM_EXECUTOR
        from argus.dashboard.routes.cameras import _STREAM_EXECUTOR

        used_executors: list[object] = []
        orig_submit = _STREAM_EXECUTOR.submit

        def spy_submit(*args, **kwargs):
            used_executors.append(_STREAM_EXECUTOR)
            return orig_submit(*args, **kwargs)

        monkeypatch.setattr(_STREAM_EXECUTOR, "submit", spy_submit)
        snap = eng.get("/api/zones/snapshot/cam_01")
        assert snap.status_code == 200
        assert snap.content.startswith(b"\xff\xd8")
        assert used_executors == [_STREAM_EXECUTOR]


# ── P2 #3: Public health sanitization ──


class TestPublicHealthSanitization:
    def test_unauthenticated_health_and_readiness_hide_secrets_paths_and_metadata(
        self, tmp_path: Path, db: Database,
    ):
        monitor = HealthMonitor()
        monitor.update_camera(
            "cam_01",
            connected=False,
            frames_captured=10,
            error="rtsp://admin:VerySecret@10.0.0.10/s failed at C:\\secret\\camera.py",
            model_ready=False,
            model_error="OSError: /opt/argus/models/private.pt missing",
            scene_guard_usable=False,
            scene_guard_state="error",
            scene_guard_reason="FileNotFoundError: /var/lib/argus/profile.json",
        )
        app, _ = _make_app(tmp_path, db, auth_enabled=True, health_monitor=monitor)
        anon = TestClient(app)
        viewer = _client_as(app, db, "v_health", "viewer")

        # Unauthenticated /api/system/health: coarse status only
        anon_h = anon.get("/api/system/health")
        assert anon_h.status_code == 200
        anon_data = anon_h.json()["data"]
        assert set(anon_data.keys()) == {"status", "uptime_seconds"}

        # Authenticated /api/system/health: full metadata preserved
        auth_h = viewer.get("/api/system/health")
        assert auth_h.status_code == 200
        auth_data = auth_h.json()["data"]
        assert "cameras" in auth_data and "total_alerts" in auth_data

        # Unauthenticated /api/system/health/ready: no raw errors/paths/credentials
        anon_r = anon.get("/api/system/health/ready")
        assert anon_r.status_code == 503
        assert "VerySecret" not in anon_r.text
        assert "C:\\secret" not in anon_r.text
        assert "/opt/argus" not in anon_r.text
        assert "/var/lib/argus" not in anon_r.text
        cam = anon_r.json()["data"]["cameras"][0]
        assert cam["error"] is None
        assert cam["model_error"] is None
        assert cam["scene_guard_reason"] == "redacted"

        # Authenticated /api/system/health/ready: still redacts credentials & absolute paths
        auth_r = viewer.get("/api/system/health/ready")
        assert auth_r.status_code == 503
        assert "VerySecret" not in auth_r.text
        assert "C:\\secret" not in auth_r.text
        assert "/opt/argus" not in auth_r.text


# ── P2 #4, #5, #6: Sole-admin lockout, scene_artifact_binding, training_maintenance ──


class TestUsersReadinessAndMaintenanceP2:
    def test_sole_admin_cannot_demote_or_toggle_inactive(self, tmp_path: Path, db: Database):
        app, _ = _make_app(tmp_path, db)
        admin = _client_as(app, db, "sole_admin", "admin")

        assert admin.put("/api/users/sole_admin/json", json={"role": "engineer"}).status_code == 400
        assert admin.post("/api/users/sole_admin/toggle-active/json").status_code == 400
        assert db.get_user("sole_admin").role == "admin"
        assert db.get_user("sole_admin").active is True

    def test_release_readiness_fails_scene_artifact_binding_when_bound_hash_empty(
        self, tmp_path: Path, db: Database,
    ):
        model_dir = tmp_path / "models" / "cam_01" / "default" / "m1"
        model_dir.mkdir(parents=True)
        (model_dir / "model.xml").write_text("<xml/>", encoding="utf-8")
        (model_dir / "model.bin").write_bytes(b"weights")
        baseline_dir = tmp_path / "baselines" / "cam_01" / "default"
        baseline_dir.mkdir(parents=True)
        (baseline_dir / "b.png").write_bytes(b"png")

        registry = ModelRegistry(db.get_session)
        version_id = registry.register(model_dir, baseline_dir, "cam_01", "patchcore")
        real_sha = runtime_artifact_sha256(model_dir)
        bound_sha = {"value": ""}

        class _Mgr:
            def get_scene_guard_status(self, camera_id: str):
                return {
                    "enabled": True,
                    "usable": True,
                    "profile_id": "prof-1",
                    "bound_model_version": version_id,
                    "bound_model_artifact_sha256": bound_sha["value"],
                }

        cam_strict = CameraConfig(
            camera_id="cam_01",
            name="Cam 1",
            source="rtsp://10.0.0.10/s",
            scene_guard=SceneGuardConfig(require_profile_model_binding=True),
        )
        app, config = _make_app(tmp_path, db, cameras=[cam_strict], camera_manager=_Mgr())
        eng = _client_as(app, db, "eng_ready", "engineer")

        strict_resp = eng.get(f"/api/models/{version_id}/release-readiness")
        assert strict_resp.status_code == 200
        gates = {g["key"]: g for g in strict_resp.json()["data"]["gates"]}
        assert gates["artifact_sha256"]["passed"] is True
        assert gates["scene_artifact_binding"]["passed"] is False

        # Matching bound hash passes in strict mode
        bound_sha["value"] = real_sha
        matched_resp = eng.get(f"/api/models/{version_id}/release-readiness")
        assert matched_resp.status_code == 200
        matched_gates = {g["key"]: g for g in matched_resp.json()["data"]["gates"]}
        assert matched_gates["scene_artifact_binding"]["passed"] is True

        # When require_profile_model_binding is explicitly False, empty bound hash is permitted
        bound_sha["value"] = ""
        config.cameras[0].scene_guard.require_profile_model_binding = False
        relaxed_resp = eng.get(f"/api/models/{version_id}/release-readiness")
        assert relaxed_resp.status_code == 200
        relaxed_gates = {g["key"]: g for g in relaxed_resp.json()["data"]["gates"]}
        assert relaxed_gates["scene_artifact_binding"]["passed"] is True

    def test_training_maintenance_blocks_training_jobs_labeling_and_scene_workflow_mutations(
        self, tmp_path: Path, db: Database,
    ):
        assert TrainingMaintenanceMiddleware._is_maintenance_only_blocked_path("/api/training-jobs/")
        assert TrainingMaintenanceMiddleware._is_maintenance_only_blocked_path("/api/training-jobs/j1/confirm")
        assert TrainingMaintenanceMiddleware._is_maintenance_only_blocked_path("/api/labeling/trigger-retrain")
        assert TrainingMaintenanceMiddleware._is_maintenance_only_blocked_path(
            "/api/scene-workflow/cam_01/workflows/wf1/baseline-jobs"
        )
        assert TrainingMaintenanceMiddleware._is_maintenance_only_blocked_path(
            "/api/scene-workflow/cam_01/workflows/wf1/training-jobs"
        )
        assert not TrainingMaintenanceMiddleware._is_maintenance_only_blocked_path(
            "/api/scene-workflow/cam_01/workflows/wf1/approve-profile"
        )

        app, _ = _make_app(tmp_path, db, training_maintenance=True)
        eng = _client_as(app, db, "eng_maint", "engineer")

        for path in (
            "/api/training-jobs/",
            "/api/training-jobs/job-1/confirm",
            "/api/labeling/trigger-retrain",
            "/api/scene-workflow/cam_01/workflows/wf1/baseline-jobs",
            "/api/scene-workflow/cam_01/workflows/wf1/training-jobs",
        ):
            r = eng.post(path, json={})
            assert r.status_code == 409, f"Expected 409 for {path}, got {r.status_code}"

        # Read-only GET stays available during training maintenance
        assert eng.get("/api/training-jobs/json").status_code == 200


# ── P2 #7 & #8: Containment, symlinks, annotation caps, feedback, authz, finite homography, jetson script ──


class TestContainmentSymlinksCapsAuthzAndJetsonP2:
    def test_alert_delete_and_config_cleanup_never_unlink_files_outside_alerts_dir(
        self, tmp_path: Path, db: Database,
    ):
        outside_file_1 = tmp_path / "important_outside_1.txt"
        outside_file_1.write_text("keep-me-1", encoding="utf-8")
        outside_file_2 = tmp_path / "important_outside_2.txt"
        outside_file_2.write_text("keep-me-2", encoding="utf-8")

        app, _ = _make_app(tmp_path, db)
        alerts_dir = tmp_path / "alerts"
        inside_file = alerts_dir / "safe_snap.jpg"
        inside_file.write_bytes(b"jpg")

        db.save_alert(
            alert_id="ALT-DEL-SAFE",
            timestamp=datetime.now(timezone.utc),
            camera_id="cam_01",
            zone_id="default",
            severity="low",
            anomaly_score=0.5,
            snapshot_path=str(outside_file_1),
            heatmap_path=str(inside_file),
        )
        with db.get_session() as session:
            session.add(
                AlertRecord(
                    alert_id="ALT-OLD-OUTSIDE",
                    timestamp=datetime.now(timezone.utc) - timedelta(days=200),
                    camera_id="cam_01",
                    zone_id="default",
                    severity="low",
                    anomaly_score=0.5,
                    snapshot_path=str(outside_file_2),
                )
            )
            session.commit()

        admin = _client_as(app, db, "adm_clean", "admin")
        del_resp = admin.delete("/api/alerts/ALT-DEL-SAFE")
        assert del_resp.status_code == 200
        assert outside_file_1.exists()
        assert not inside_file.exists()

        cleanup_resp = admin.post("/api/config/cleanup")
        assert cleanup_resp.status_code == 200
        assert outside_file_2.exists()

    def test_add_fp_snapshot_to_baseline_enforces_containment_segment_and_lifecycle(
        self, tmp_path: Path, db: Database,
    ):
        app, config = _make_app(tmp_path, db)
        bm = BaselineManager(
            baselines_dir=str(config.storage.baselines_dir),
            lifecycle=app.state.baseline_lifecycle,
        )
        app.state.baseline_manager = bm
        outside_snap = tmp_path / "outside.jpg"
        outside_snap.write_bytes(b"secret")

        # 1. Outside alerts_dir snapshot is rejected
        db.save_alert(
            alert_id="ALT-FP-OUT",
            timestamp=datetime.now(timezone.utc),
            camera_id="cam_01",
            zone_id="default",
            severity="low",
            anomaly_score=0.5,
            snapshot_path=str(outside_snap),
        )
        req = SimpleNamespace(
            app=app,
            state=SimpleNamespace(user={"username": "op1", "role": "operator"}),
            client=SimpleNamespace(host="127.0.0.1"),
        )
        alerts_route._add_fp_snapshot_to_baseline(req, "ALT-FP-OUT")
        assert list((config.storage.baselines_dir / "cam_01").rglob("fp_*")) == []

        # 2. Active baseline version is not mutated
        inside_snap = tmp_path / "alerts" / "inside.jpg"
        inside_snap.write_bytes(b"jpg")
        v1_dir = config.storage.baselines_dir / "cam_01" / "default" / "v001"
        v1_dir.mkdir(parents=True)
        (config.storage.baselines_dir / "cam_01" / "default" / "current.txt").write_text("v001", encoding="utf-8")
        lc: BaselineLifecycle = app.state.baseline_lifecycle
        lc.register_version("cam_01", "default", "v001", image_count=1)
        lc.verify("cam_01", "default", "v001", verified_by="eng")
        lc.activate("cam_01", "default", "v001", user="eng")

        db.save_alert(
            alert_id="ALT-FP-ACTIVE",
            timestamp=datetime.now(timezone.utc),
            camera_id="cam_01",
            zone_id="default",
            severity="low",
            anomaly_score=0.5,
            snapshot_path=str(inside_snap),
        )
        alerts_route._add_fp_snapshot_to_baseline(req, "ALT-FP-ACTIVE")
        assert list(v1_dir.glob("fp_*")) == []

    def test_save_annotations_caps_count_and_bytes_and_bulk_fp_submits_feedback(
        self, tmp_path: Path, db: Database,
    ):
        app, _ = _make_app(tmp_path, db)
        fb = MagicMock()
        app.state.feedback_manager = fb
        db.save_alert(
            alert_id="ALT-ANNO",
            timestamp=datetime.now(timezone.utc),
            camera_id="cam_01",
            zone_id="default",
            severity="low",
            anomaly_score=0.5,
        )
        op = _client_as(app, db, "op_anno", "operator")

        too_many = op.post(
            "/api/alerts/ALT-ANNO/annotations",
            json={"annotations": [{"x": i} for i in range(201)]},
        )
        assert too_many.status_code == 400

        too_big = op.post(
            "/api/alerts/ALT-ANNO/annotations",
            json={"annotations": [{"label": "x" * (300 * 1024)}]},
        )
        assert too_big.status_code == 400

        bulk_fp = op.post(
            "/api/alerts/bulk-false-positive",
            json={"alert_ids": ["ALT-ANNO"]},
        )
        assert bulk_fp.status_code == 200
        assert bulk_fp.json()["data"]["count"] == 1
        fb.submit_feedback.assert_called_once()
        assert fb.submit_feedback.call_args.kwargs["alert_id"] == "ALT-ANNO"
        assert fb.submit_feedback.call_args.kwargs["feedback_type"] == "false_positive"

    def test_calibration_leaf_symlinks_and_sensors_classifier_homography_hardening(
        self, tmp_path: Path, db: Database,
    ):
        fusion = SensorFusion()
        app, _ = _make_app(tmp_path, db, sensor_fusion=fusion)
        viewer = _client_as(app, db, "v_p2", "viewer")
        eng = _client_as(app, db, "eng_p2", "engineer")

        # Classifier path redaction for viewer vs engineer
        v_cls = viewer.get("/api/config/classifier")
        assert v_cls.status_code == 200
        assert v_cls.json()["data"]["custom_vocabulary_path"] is None

        e_cls = eng.get("/api/config/classifier")
        assert e_cls.status_code == 200
        assert e_cls.json()["data"]["custom_vocabulary_path"] == "/srv/secret/vocab.yaml"

        # Cross-camera NaN/Inf homography rejected (400 or 422)
        nan_h = eng.put(
            "/api/config/cross-camera/pairs",
            content=json.dumps({
                "overlap_pairs": [{
                    "camera_a": "cam_01",
                    "camera_b": "cam_02",
                    "homography": [[1.0, 0.0, float("nan")], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                }],
            }),
            headers={"content-type": "application/json"},
        )
        assert nan_h.status_code in {400, 422}

        # Sensors signals requires read_cameras (authenticated viewer allowed, unauthenticated rejected)
        assert TestClient(app).get("/api/sensors/signals").status_code == 401
        assert viewer.get("/api/sensors/signals").status_code == 200

        # Calibration leaf symlink check on calibration.json
        cal_cam_dir = tmp_path / "calibration" / "cam_01"
        cal_cam_dir.mkdir(parents=True)
        outside_cal = tmp_path / "outside_cal.json"
        outside_cal.write_text("{}", encoding="utf-8")
        cal_link = cal_cam_dir / "calibration.json"
        try:
            cal_link.symlink_to(outside_cal)
        except OSError:
            pytest.skip("Symlink creation requires developer mode/elevation on this host")
        assert viewer.get("/api/calibration/cam_01").status_code == 400
        assert viewer.get("/api/calibration/cam_01/verify").status_code == 400

    def test_jetson_setup_script_uses_signed_by_keyring_and_quoted_distribution(self):
        text = Path("scripts/jetson_setup_nvidia_docker.sh").read_text(encoding="utf-8")
        non_comment = "\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith("#")
        )
        assert "apt-key" not in non_comment
        assert "signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg" in non_comment
        assert '"https://nvidia.github.io/libnvidia-container/${distribution}/libnvidia-container.list"' in non_comment
