"""Targeted unit tests for Phase 2 func-tasks-ops functional fixes."""

from __future__ import annotations

import builtins
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from argus.config.loader import load_config, save_config
from argus.config.schema import ArgusConfig, AudioAlertConfig, AuthConfig, CameraConfig
from argus.core.degradation import GlobalDegradationManager
from argus.core.health import HealthMonitor
from argus.dashboard.app import create_app
from argus.dashboard.auth import create_session_token, hash_password
from argus.dashboard.degradation_bridge import publish_pipeline_degradation
from argus.dashboard.routes.reports import (
    _compute_daily_trend,
    _compute_fp_trend,
    _generate_compliance_data,
)
from argus.dashboard.tasks import TaskManager, TaskStatus
from argus.storage.audit import AuditLogger
from argus.storage.database import Database
from argus.storage.models import AuditLog
from scripts.smoke_core_loop import _prepare_config as _prepare_core_smoke_config
from scripts.smoke_dashboard_business_flow import _prepare_runtime_config


@pytest.fixture
def db(tmp_path):
    database = Database(database_url=f"sqlite:///{tmp_path / 'fixes.db'}")
    database.initialize()
    yield database
    database.close()


# ── 1. Smoke scripts disable SceneGuard in isolated temp config ──


def test_smoke_configs_disable_scene_guard_without_mutating_default_yaml(tmp_path):
    default_path = Path("configs/default.yaml")
    default_before = load_config(default_path)
    assert default_before.cameras[0].scene_guard.enabled is True

    core_cfg = _prepare_core_smoke_config(
        default_path,
        tmp_path / "core",
        tmp_path / "core" / "dev_camera.avi",
        use_yolo=False,
    )
    assert core_cfg.cameras[0].scene_guard.enabled is False

    biz_dir = tmp_path / "biz"
    biz_dir.mkdir()
    biz_cfg_path, _camera_id = _prepare_runtime_config(
        config_path=default_path,
        work_dir=biz_dir,
        port=18189,
        use_yolo=False,
    )
    biz_cfg = load_config(biz_cfg_path)
    assert biz_cfg.cameras[0].scene_guard.enabled is False

    # Original default.yaml remains untouched.
    assert load_config(default_path).cameras[0].scene_guard.enabled is True


# ── 2. Hot-reload AlertDispatcher sync + supp_cam ──


def test_config_routes_sync_alert_dispatcher_and_audio_config(db, tmp_path):
    config = ArgusConfig()
    config.cameras = [CameraConfig(camera_id="cam_01", name="Cam 1", source="0")]
    cfg_path = tmp_path / "runtime.yaml"
    save_config(config, cfg_path)

    dispatcher = MagicMock()
    camera_manager = MagicMock()
    camera_manager.apply_runtime_camera_config.return_value = True

    app = create_app(
        database=db,
        camera_manager=camera_manager,
        health_monitor=HealthMonitor(),
        alerts_dir=str(tmp_path / "alerts"),
        config=config,
        config_path=str(cfg_path),
        alert_dispatcher=dispatcher,
    )
    assert app.state.alert_dispatcher is dispatcher
    client = TestClient(app)

    # POST /api/config/notifications -> dispatcher.update_config(config.alerts)
    resp = client.post(
        "/api/config/notifications",
        json={
            "webhook_enabled": True,
            "webhook_url": "https://example.test/webhook",
            "webhook_timeout": 9.0,
        },
    )
    assert resp.status_code == 200
    dispatcher.update_config.assert_called_once()
    updated_alerts = dispatcher.update_config.call_args[0][0]
    assert updated_alerts.webhook.enabled is True
    assert updated_alerts.webhook.url == "https://example.test/webhook"
    assert updated_alerts.webhook.timeout == 9.0

    # PUT /api/config/audio-alerts -> dispatcher.update_audio_config(config.dashboard.audio_alerts)
    resp = client.put(
        "/api/config/audio-alerts",
        json={
            "high": {"enabled": False, "sound": "alarm", "voice_template": "custom"},
        },
    )
    assert resp.status_code == 200
    dispatcher.update_audio_config.assert_called_once()
    updated_audio = dispatcher.update_audio_config.call_args[0][0]
    assert isinstance(updated_audio, AudioAlertConfig)
    assert updated_audio.high.enabled is False
    assert updated_audio.high.voice_template == "custom"

    # POST /api/config/reload -> syncs both alerts and dashboard.audio_alerts
    dispatcher.reset_mock()
    resp = client.post("/api/config/reload")
    assert resp.status_code == 200
    dispatcher.update_config.assert_called_once()
    dispatcher.update_audio_config.assert_called_once()


def test_detection_params_updates_and_round_trips_supp_cam(db, tmp_path):
    config = ArgusConfig()
    config.cameras = [CameraConfig(camera_id="cam_01", name="Cam 1", source="0")]
    camera_manager = MagicMock()
    camera_manager.update_pipeline_thresholds.return_value = (
        1,
        {
            "anomaly_threshold": False,
            "severity": False,
            "temporal": False,
            "suppression": True,
        },
    )
    app = create_app(
        database=db,
        camera_manager=camera_manager,
        health_monitor=HealthMonitor(),
        alerts_dir=str(tmp_path / "alerts"),
        config=config,
    )
    client = TestClient(app)

    post_resp = client.post(
        "/api/config/detection-params",
        json={"supp_cam": 42.5},
    )
    assert post_resp.status_code == 200
    assert post_resp.json()["data"]["suppression"]["changed"] is True
    assert post_resp.json()["data"]["suppression"]["hot_reloaded"] is True
    assert config.alerts.suppression.same_camera_window_seconds == pytest.approx(42.5)
    camera_manager.update_pipeline_thresholds.assert_called_once_with(
        camera_ids=["cam_01"],
        anomaly_threshold=None,
        severity_changed=False,
        temporal_changed=False,
        suppression_changed=True,
    )

    get_resp = client.get("/api/config/detection-params")
    assert get_resp.status_code == 200
    assert get_resp.json()["data"]["supp_cam"] == pytest.approx(42.5)


# ── 3. SceneGuard degradation mirror & uncapped degradation summary ──


def test_scene_guard_degradation_mirrored_and_resolved():
    ws_manager = MagicMock()
    degradation_manager = GlobalDegradationManager(ws_manager=ws_manager)

    entered_payload = {
        "type": "entered",
        "component": "scene_guard",
        "camera_id": "cam_01",
        "state": "unapproved",
        "reason": "profile_required",
    }
    publish_pipeline_degradation(
        ws_manager,
        degradation_manager,
        "system_degradation",
        entered_payload,
    )

    active = degradation_manager.get_active()
    assert len(active) == 1
    assert active[0]["category"] == "scene_guard_blocked"
    assert active[0]["camera_id"] == "cam_01"
    assert "未知降级" not in active[0]["title"]
    assert "场景校验" in active[0]["title"]

    recovered_payload = {
        "type": "recovered",
        "component": "scene_guard",
        "camera_id": "cam_01",
        "state": "aligned",
        "reason": "ok",
    }
    publish_pipeline_degradation(
        ws_manager,
        degradation_manager,
        "system_degradation",
        recovered_payload,
    )
    assert degradation_manager.active_count == 0


def test_degradation_summary_returns_all_active_events_without_truncating(tmp_path):
    app = create_app(alerts_dir=str(tmp_path / "alerts"))
    mgr: GlobalDegradationManager = app.state.degradation_manager
    mgr.report("storage_low", free=1)
    mgr.report("circuit_breaker")
    mgr.report("yolo_down", camera_id="cam_01")
    mgr.report("yolo_down", camera_id="cam_02")
    mgr.report("scene_guard_blocked", camera_id="cam_03")

    client = TestClient(app)
    resp = client.get("/api/degradation/summary")
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["active_count"] == 5
    assert data["max_level"] == "severe"
    assert len(data["events"]) == 5


# ── 4. Backup regex, failure status & audit logs ──


class _FakeBackupManager:
    def __init__(self, *, create_result: dict | None = None) -> None:
        self.create_result = create_result or {
            "ok": True,
            "name": "argus_backup_20260525_120000_001",
            "size_mb": 1.5,
        }
        self.restored: list[str] = []
        self.deleted: list[str] = []

    def list_backups(self) -> list[dict]:
        return [{"name": "argus_backup_20260525_120000_001", "size_mb": 1.5}]

    def create_backup(self, *, include_models: bool = False) -> dict:
        return dict(self.create_result)

    def restore_database(self, backup_name: str) -> bool:
        self.restored.append(backup_name)
        return True

    def delete_backup(self, backup_name: str) -> bool:
        self.deleted.append(backup_name)
        return True


def _admin_backup_client(
    db: Database,
    tmp_path: Path,
    backup_mgr: _FakeBackupManager,
    *,
    task_manager: TaskManager | None = None,
):
    config = ArgusConfig(auth=AuthConfig(enabled=True, api_token="backup-tok"))
    if db.get_user("ops_admin") is None:
        db.create_user("ops_admin", hash_password("StrongPass123!"), "admin", "Ops Admin")
    app = create_app(
        database=db,
        config=config,
        alerts_dir=str(tmp_path / "alerts"),
        task_manager=task_manager,
    )
    audit = AuditLogger(database=db)
    app.state.backup_manager = backup_mgr
    app.state.audit_logger = audit
    client = TestClient(app)
    token = create_session_token("ops_admin", "admin", app.state.session_secret)
    client.cookies.set("argus_session", token)
    return client, audit


def test_backup_collision_suffix_allowed_and_audited(db, tmp_path):
    mgr = _FakeBackupManager()
    client, audit = _admin_backup_client(db, tmp_path, mgr)

    create_resp = client.post("/api/backup/create")
    assert create_resp.status_code == 200

    collision_name = "argus_backup_20260525_120000_001"
    restore_resp = client.post("/api/backup/restore", data={"backup_name": collision_name})
    assert restore_resp.status_code == 200
    assert mgr.restored == [collision_name]

    delete_resp = client.delete(f"/api/backup/{collision_name}")
    assert delete_resp.status_code == 200
    assert mgr.deleted == [collision_name]

    # Traversal / malformed suffix still rejected.
    assert client.post(
        "/api/backup/restore",
        data={"backup_name": "argus_backup_20260525_120000_bad"},
    ).status_code == 400
    assert client.delete("/api/backup/argus_backup_20260525_120000_bad").status_code == 400

    logs = audit.get_logs(limit=20)
    actions = {entry.action: entry for entry in logs}
    assert {"backup_create", "backup_restore", "backup_delete"}.issubset(actions.keys())
    for act in ("backup_create", "backup_restore", "backup_delete"):
        assert actions[act].user == "ops_admin"
        assert actions[act].target_id == collision_name


def test_backup_create_failure_propagates_in_sync_and_async_modes(db, tmp_path):
    fail_result = {
        "ok": False,
        "name": "argus_backup_20260525_120001",
        "db_error": "sqlite backup failed: disk full",
    }

    # Sync fallback returns HTTP 500 + audit failure entry.
    sync_mgr = _FakeBackupManager(create_result=fail_result)
    sync_client, audit = _admin_backup_client(db, tmp_path / "sync", sync_mgr)
    sync_resp = sync_client.post("/api/backup/create")
    assert sync_resp.status_code == 500
    assert any(
        log.action == "backup_create_failed" and log.user == "ops_admin"
        for log in audit.get_logs(limit=10)
    )

    # Async TaskManager path marks task FAILED instead of 100% completed.
    task_mgr = TaskManager(max_concurrent=1)
    async_mgr = _FakeBackupManager(create_result=fail_result)
    async_client, _ = _admin_backup_client(
        db, tmp_path / "async", async_mgr, task_manager=task_mgr,
    )
    async_resp = async_client.post("/api/backup/create")
    assert async_resp.status_code == 200
    task_id = async_resp.json()["data"]["task_id"]

    deadline = time.monotonic() + 5.0
    task = task_mgr.get_task(task_id)
    while task is not None and task.status in (TaskStatus.PENDING, TaskStatus.RUNNING):
        assert time.monotonic() < deadline, "backup task timed out"
        time.sleep(0.02)
        task = task_mgr.get_task(task_id)

    assert task is not None
    assert task.status == TaskStatus.FAILED
    assert "disk full" in (task.error or "")


# ── 5. /api/me auth metadata & bootstrap admin/admin flag ──


def test_me_reports_auth_metadata_and_bootstrap_password_state(db, tmp_path):
    # Auth disabled without any admin user -> requires_password_change=False
    disabled_app = create_app(
        database=db,
        config=ArgusConfig(auth=AuthConfig(enabled=False)),
        alerts_dir=str(tmp_path / "alerts"),
    )
    disabled_client = TestClient(disabled_app)
    data = disabled_client.get("/api/me").json()["data"]
    assert data == {
        "username": "system",
        "role": "admin",
        "auth_enabled": False,
        "auth_method": "disabled",
        "requires_password_change": False,
    }

    # Seed bootstrap admin/admin -> auth disabled reports requires_password_change=True
    db.create_user("admin", hash_password("admin"), "admin", "Administrator")
    data = disabled_client.get("/api/me").json()["data"]
    assert data["requires_password_change"] is True
    assert data["auth_enabled"] is False
    assert data["auth_method"] == "disabled"

    # Auth enabled with bootstrap admin/admin -> admin sees True, non-admin sees False
    db.create_user("viewer1", hash_password("viewer-pass"), "viewer", None)
    auth_app = create_app(
        database=db,
        config=ArgusConfig(auth=AuthConfig(enabled=True, api_token="tok-me-123")),
        alerts_dir=str(tmp_path / "alerts"),
    )
    auth_client = TestClient(auth_app)
    secret = auth_app.state.session_secret

    auth_client.cookies.set("argus_session", create_session_token("admin", "admin", secret))
    admin_me = auth_client.get("/api/me").json()["data"]
    assert admin_me == {
        "username": "admin",
        "role": "admin",
        "display_name": "Administrator",
        "auth_enabled": True,
        "auth_method": "session",
        "requires_password_change": True,
    }

    auth_client.cookies.set("argus_session", create_session_token("viewer1", "viewer", secret))
    viewer_me = auth_client.get("/api/me").json()["data"]
    assert viewer_me == {
        "username": "viewer1",
        "role": "viewer",
        "auth_enabled": True,
        "auth_method": "session",
        "requires_password_change": False,
    }

    # X-API-Token reports auth_method="api_token"
    token_client = TestClient(auth_app)
    token_client.headers["X-API-Token"] = "tok-me-123"
    token_me = token_client.get("/api/me").json()["data"]
    assert token_me == {
        "username": "api",
        "role": "admin",
        "auth_enabled": True,
        "auth_method": "api_token",
        "requires_password_change": True,
    }

    # After rotating admin password -> requires_password_change becomes False everywhere
    db.update_user("admin", password_hash=hash_password("RotatedStrongPass!2026"))
    auth_client.cookies.set("argus_session", create_session_token("admin", "admin", secret))
    assert auth_client.get("/api/me").json()["data"]["requires_password_change"] is False
    assert token_client.get("/api/me").json()["data"]["requires_password_change"] is False
    assert disabled_client.get("/api/me").json()["data"]["requires_password_change"] is False


# ── 6. Compliance PDF fallback, audit days filter & 365-day date keys ──


def test_compliance_pdf_fallback_without_reportlab_returns_valid_pdf(db, tmp_path, monkeypatch):
    real_import = builtins.__import__

    def _block_reportlab(name, *args, **kwargs):
        if name == "reportlab" or name.startswith("reportlab."):
            raise ImportError("Simulated missing reportlab")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_reportlab)

    db.save_alert(
        alert_id="ALT-pdf-1",
        timestamp=datetime.now(timezone.utc),
        camera_id="cam_01",
        zone_id="zone_a",
        severity="high",
        anomaly_score=0.91,
    )
    app = create_app(
        database=db,
        health_monitor=HealthMonitor(),
        alerts_dir=str(tmp_path / "alerts"),
    )
    client = TestClient(app)

    resp = client.get("/api/reports/compliance?days=365&format=pdf")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    body = resp.content
    assert body.startswith(b"%PDF-1.4")
    assert b"xref\n" in body
    assert b"trailer\n" in body
    assert body.rstrip().endswith(b"%%EOF")
    assert b"Argus Foreign Object Detection - Compliance Report" in body


def test_compliance_audit_summary_respects_days_window(db):
    audit = AuditLogger(database=db)
    now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
    with db.get_session() as session:
        session.add(
            AuditLog(
                timestamp=now_naive - timedelta(days=5),
                user="recent_admin",
                action="backup_create",
                target_type="backup",
                target_id="recent",
            )
        )
        session.add(
            AuditLog(
                timestamp=now_naive - timedelta(days=90),
                user="old_admin",
                action="old_action",
                target_type="backup",
                target_id="old",
            )
        )
        session.commit()

    data = _generate_compliance_data(
        db=db,
        audit_logger=audit,
        health_monitor=HealthMonitor(),
        camera_manager=None,
        days=30,
        include_audit=True,
    )
    summary = data["audit_summary"]
    assert summary is not None
    assert summary["total_actions"] == 1
    assert summary["by_type"] == {"backup_create": 1}
    assert summary["by_user"] == {"recent_admin": 1}


def test_long_range_trends_use_year_qualified_date_keys():
    now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
    alerts = [
        SimpleNamespace(
            timestamp=now_naive - timedelta(days=2),
            severity="high",
            false_positive=True,
        ),
        SimpleNamespace(
            timestamp=now_naive - timedelta(days=360),
            severity="medium",
            false_positive=False,
        ),
    ]

    daily_365 = _compute_daily_trend(alerts, days=365)
    assert len(daily_365["labels"]) == 365
    assert len(set(daily_365["labels"])) == 365
    assert all(len(lbl) == 10 and lbl[4] == "-" for lbl in daily_365["labels"])
    assert sum(daily_365["high"]) == 1
    assert sum(daily_365["medium"]) == 1

    fp_365 = _compute_fp_trend(alerts, days=365)
    assert len(fp_365["labels"]) == 365
    assert len(set(fp_365["labels"])) == 365
    assert all(len(lbl) == 10 and lbl[4] == "-" for lbl in fp_365["labels"])

    # Short windows (<= 31 days) retain %m-%d labels.
    daily_30 = _compute_daily_trend(alerts, days=30)
    assert len(daily_30["labels"]) == 30
    assert all(len(lbl) == 5 and lbl[2] == "-" for lbl in daily_30["labels"])


def test_core_smoke_fake_runtime_manager_supports_public_config_and_degradation_apis(db, tmp_path):
    from scripts.smoke_core_loop import _FakeRuntimeManager

    config = ArgusConfig()
    config.cameras = [CameraConfig(camera_id="dev_cam", name="Dev Cam", source="0")]
    fake_runtime = _FakeRuntimeManager("dev_cam")
    app = create_app(
        database=db,
        camera_manager=fake_runtime,
        health_monitor=HealthMonitor(),
        alerts_dir=str(tmp_path / "alerts"),
        config=config,
    )
    client = TestClient(app)

    patch_resp = client.post(
        "/api/config/detection-params",
        json={"anomaly_threshold": 0.66, "sev_low": 0.6},
    )
    assert patch_resp.status_code == 200
    patch_data = patch_resp.json()["data"]
    assert patch_data["pipelines_updated"] == 1
    assert patch_data["anomaly_threshold"]["changed"] is True
    assert patch_data["anomaly_threshold"]["hot_reloaded"] is True

    mod_resp = client.post(
        "/api/config/modules",
        json={"key": "classifier.enabled", "value": False},
    )
    assert mod_resp.status_code == 200
    assert mod_resp.json()["data"]["all_applied"] is True

    degraded = MagicMock()
    degraded.is_anomaly_degraded.return_value = True
    degraded.get_anomaly_degradation_reason.return_value = "smoke_forced"
    degraded.get_anomaly_degradation_started_at.return_value = 123.0
    fake_runtime._pipelines = {"dev_cam": degraded}
    deg_resp = client.get("/api/system/anomaly-degradation")
    assert deg_resp.status_code == 200
    assert deg_resp.json()["data"]["anomaly"]["degraded"] is True
    assert deg_resp.json()["data"]["anomaly"]["reason"] == "smoke_forced"
