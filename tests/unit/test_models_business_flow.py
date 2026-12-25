"""End-to-end business flow tests for model training and release."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fastapi.testclient import TestClient

from argus.anomaly.job_executor import TrainingJobExecutor
from argus.anomaly.trainer import TrainingResult, TrainingStatus
from argus.capture.manager import CameraManager
from argus.config.schema import AlertConfig, AuthConfig, CameraConfig, DashboardConfig
from argus.dashboard.app import create_app
from argus.dashboard.auth import create_session_token, hash_password
from argus.storage.database import Database
from argus.storage.model_registry import ModelRegistry
from argus.storage.model_release_service import (
    RuntimeReleaseCommit,
    RuntimeReleaseIdentity,
    RuntimeReleasePreparation,
)
from argus.storage.models import ModelStage
from argus.storage.release_pipeline import ReleasePipeline


@pytest.fixture
def compute_manager(tmp_path):
    from argus.runtime.compute_ownership import ComputeOwnership
    manager = CameraManager([], AlertConfig())
    ownership = ComputeOwnership(tmp_path / "mock-compute.lock")
    manager.enable_compute_ownership(ownership)
    yield manager
    # The trainer in these tests is a mock; no models or background compute
    # ran. Do not infer this cleanup from GC or disable the production gate.
    assert ownership.release(manager)
    manager._inference_executor.shutdown(wait=False)
    manager._encode_executor.shutdown(wait=False)


class _PipelineDouble:
    def __init__(self, camera_config: CameraConfig, current_version: str | None):
        self.camera_config = camera_config
        self._model_version_id = current_version
        self._shadow_runner = None
        self.reload_anomaly_model = MagicMock(return_value=True)

    def set_model_version_id(self, version: str | None) -> None:
        self._model_version_id = version

    def set_shadow_runner(self, shadow_runner: object | None) -> dict:
        old_runner = self._shadow_runner
        old_version = getattr(old_runner, "shadow_version_id", None)
        new_version = getattr(shadow_runner, "shadow_version_id", None)
        self._shadow_runner = shadow_runner
        return {
            "shadow_previous_version": old_version,
            "shadow_model_version": new_version,
            "shadow_attached": shadow_runner is not None and old_version != new_version,
            "shadow_detached": old_runner is not None and shadow_runner is None,
        }


def _model_dir(root: Path, name: str) -> Path:
    model_dir = root / name
    model_dir.mkdir(parents=True)
    (model_dir / "model.xml").write_text("model", encoding="utf-8")
    (model_dir / "model.bin").write_bytes(b"weights")
    return model_dir


def _baseline_dir(root: Path, camera_id: str = "cam_01") -> Path:
    baseline_dir = root / camera_id / "default"
    baseline_dir.mkdir(parents=True)
    (baseline_dir / "baseline.png").write_bytes(b"png")
    return baseline_dir


def _camera_manager(db: Database, current_version: str | None) -> CameraManager:
    cam_config = CameraConfig(
        camera_id="cam_01",
        name="Camera 01",
        source="0",
        protocol="file",
    )
    manager = CameraManager([cam_config], AlertConfig(), database=db)
    from argus.runtime.compute_ownership import ComputeOwnership
    lock = Path(db._database_url.removeprefix("sqlite:///")).with_suffix(".mock-compute.lock")
    manager.enable_compute_ownership(ComputeOwnership(lock))
    manager._pipelines["cam_01"] = _PipelineDouble(cam_config, current_version)
    manager._runners["cam_01"] = MagicMock()
    manager._notify_camera_status = MagicMock()

    def prepare_model_release(plan) -> RuntimeReleasePreparation:
        class Transaction:
            def commit(self) -> RuntimeReleaseCommit:
                return RuntimeReleaseCommit(
                    True,
                    state={
                        "camera_id": plan.camera_id,
                        "primary_model_version": (
                            plan.model_version_id
                            if plan.target_stage in {"canary", "production"}
                            else current_version
                        ),
                        "shadow_model_version": (
                            plan.model_version_id
                            if plan.target_stage == "shadow"
                            else None
                        ),
                        "errors": [],
                    },
                )

            def abort(self) -> RuntimeReleaseCommit:
                return RuntimeReleaseCommit(True, state={"restored": True})

            def finalize(self) -> RuntimeReleaseCommit:
                return RuntimeReleaseCommit(True, state={"released": True})

        return RuntimeReleasePreparation(
            True,
            identity=RuntimeReleaseIdentity(
                camera_id=plan.camera_id,
                model_version_id=plan.model_version_id,
                target_stage=plan.target_stage,
                runtime_artifact_sha256=plan.runtime_artifact_sha256,
            ),
            transaction=Transaction(),
        )

    manager.prepare_model_release = prepare_model_release
    return manager


def test_training_candidate_release_and_rollback_flow(
    tmp_path,
    release_evidence_factory,
    release_baseline_factory,
    release_evidence_sources_factory,
    running_release_client,
    await_release_operation,
):
    database = Database(database_url=f"sqlite:///{tmp_path / 'argus.db'}")
    database.initialize()
    registry = ModelRegistry(session_factory=database.get_session)
    fixture_pipeline = ReleasePipeline(
        database.get_session,
        min_shadow_days=0,
        min_canary_days=0,
    )

    baselines_root = tmp_path / "baselines"
    baseline_dir = _baseline_dir(baselines_root)
    baseline_dir = release_baseline_factory(root=baseline_dir)

    previous_model_dir = _model_dir(tmp_path / "models", "previous")
    previous_id = registry.register(
        previous_model_dir,
        baseline_dir,
        "cam_01",
        "patchcore",
    )
    fixture_pipeline.transition(
        model_version_id=previous_id,
        target_stage=ModelStage.SHADOW.value,
        triggered_by="test-fixture",
    )
    fixture_pipeline.transition(
        model_version_id=previous_id,
        target_stage=ModelStage.CANARY.value,
        triggered_by="test-fixture",
        canary_camera_id="cam_01",
    )
    fixture_pipeline.transition(
        model_version_id=previous_id,
        target_stage=ModelStage.PRODUCTION.value,
        triggered_by="test-fixture",
        release_evidence=release_evidence_factory(
            model_path=previous_model_dir,
            model_version_id=previous_id,
            registry_model_hash=registry.get_by_version_id(
                previous_id
            ).model_hash,
        ),
    )

    camera_manager = _camera_manager(database, current_version=previous_id)
    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir()
    database.create_user("review-engineer", hash_password("test-review-password"), "engineer")
    app = create_app(
        database=database,
        camera_manager=camera_manager,
        alerts_dir=str(alerts_dir),
        config=SimpleNamespace(
            auth=AuthConfig(enabled=True, api_token="business-flow-test-token"),
            dashboard=DashboardConfig(go2rtc_enabled=False), cameras=camera_manager._cameras,
        ),
    )
    app.state._release_pipeline = ReleasePipeline(
        database.get_session,
        min_shadow_days=0,
        min_canary_days=0,
    )
    client = running_release_client(app)
    client.cookies.set("argus_session", create_session_token(
        "review-engineer", "engineer", app.state.session_secret,
    ))

    create_response = client.post(
        "/api/training-jobs/",
        json={
            "job_type": "anomaly_head",
            "camera_id": "cam_01",
            "model_type": "patchcore",
            "hyperparameters": {"skip_baseline_validation": True},
        },
    )
    assert create_response.status_code == 201
    job_id = create_response.json()["data"]["job_id"]

    confirm_response = client.post(
        f"/api/training-jobs/{job_id}/confirm",
        json={"confirmed_by": "operator"},
    )
    assert confirm_response.status_code == 200

    trained_model_dir = _model_dir(tmp_path / "models", "trained")
    trainer = MagicMock()
    trainer.exports_dir = tmp_path / "exports"
    trainer.train.return_value = TrainingResult(
        status=TrainingStatus.COMPLETE,
        model_path=str(trained_model_dir),
        duration_seconds=1.5,
    )
    executor = TrainingJobExecutor(
        database=database,
        trainer=trainer,
        model_registry=registry,
        baselines_dir=baselines_root,
        model_packages_dir=tmp_path / "packages",
    )
    executor.execute(job_id)

    job_response = client.get(f"/api/training-jobs/{job_id}")
    assert job_response.status_code == 200
    job_data = job_response.json()["data"]
    assert job_data["status"] == "complete"
    candidate_id = job_data["model_version_id"]
    assert candidate_id

    list_response = client.get("/api/models/json", params={"camera_id": "cam_01"})
    assert list_response.status_code == 200
    models = list_response.json()["data"]["models"]
    candidate = next(m for m in models if m["model_version_id"] == candidate_id)
    assert candidate["stage"] == "candidate"
    assert candidate["is_active"] is False

    registered_candidate = registry.get_by_version_id(candidate_id)
    release_evidence_sources = release_evidence_sources_factory(
        root=tmp_path / "candidate-release-sources",
        model_path=trained_model_dir,
        model_version_id=candidate_id,
        registry_model_hash=registered_candidate.model_hash,
        baseline_path=baseline_dir,
    )
    for body in (
        {"target_stage": "shadow", "triggered_by": "tester"},
        {
            "target_stage": "canary",
            "triggered_by": "tester",
            "canary_camera_id": "cam_01",
        },
    ):
        response = client.post(f"/api/models/{candidate_id}/promote", json=body)
        assert response.status_code == 202
        data = await_release_operation(client, response)
        assert data["runtime_synced"] is True
        assert data["runtime_state"]["camera_id"] == "cam_01"

    production_response = client.post(
        f"/api/models/{candidate_id}/promote",
        json={
            "target_stage": "production",
            "release_evidence_sources": release_evidence_sources,
        },
    )
    failed = await_release_operation(client, production_response, status="failed")
    assert "decoder evidence is insufficient" in failed["operation"]["error"]

    blocked = registry.get_by_version_id(candidate_id)
    assert blocked is not None
    assert blocked.stage == ModelStage.CANARY.value
    assert blocked.is_active is False
    assert registry.get_active("cam_01").model_version_id == previous_id

    detail = client.get(f"/api/training-jobs/{job_id}").json()["data"]
    params = detail["hyperparameters"]
    if isinstance(params, str):
        params = json.loads(params)
    assert params["skip_baseline_validation"] is True


def test_training_job_actions_default_to_authenticated_user(tmp_path):
    database = Database(database_url=f"sqlite:///{tmp_path / 'training_audit.db'}")
    database.initialize()

    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir()
    database.create_user("review-engineer", hash_password("test-review-password"), "engineer")
    app = create_app(database=database, alerts_dir=str(alerts_dir), config=SimpleNamespace(
        auth=AuthConfig(enabled=True, api_token="training-audit-test-token"),
        dashboard=DashboardConfig(go2rtc_enabled=False),
    ))
    client = TestClient(app)
    client.cookies.set("argus_session", create_session_token(
        "review-engineer", "engineer", app.state.session_secret,
    ))

    create_response = client.post(
        "/api/training-jobs/",
        json={"job_type": "ssl_backbone"},
    )
    assert create_response.status_code == 201
    job_id = create_response.json()["data"]["job_id"]

    detail = client.get(f"/api/training-jobs/{job_id}").json()["data"]
    assert detail["triggered_by"] == "review-engineer"

    confirm_response = client.post(f"/api/training-jobs/{job_id}/confirm", json={})
    assert confirm_response.status_code == 200
    confirmed = client.get(f"/api/training-jobs/{job_id}").json()["data"]
    assert confirmed["confirmed_by"] == "review-engineer"

    reject_create_response = client.post(
        "/api/training-jobs/",
        json={"job_type": "ssl_backbone"},
    )
    assert reject_create_response.status_code == 201
    reject_job_id = reject_create_response.json()["data"]["job_id"]

    reject_response = client.post(f"/api/training-jobs/{reject_job_id}/reject", json={})
    assert reject_response.status_code == 200
    rejected = client.get(f"/api/training-jobs/{reject_job_id}").json()["data"]
    assert rejected["error"] == "Rejected by review-engineer"


def test_reexport_api_invokes_trainer_with_requested_format(tmp_path, monkeypatch, compute_manager):
    database = Database(database_url=f"sqlite:///{tmp_path / 'reexport.db'}")
    database.initialize()
    registry = ModelRegistry(session_factory=database.get_session)

    model_dir = _model_dir(tmp_path / "models", "reexport-source")
    baseline_dir = _baseline_dir(tmp_path / "baselines")
    version_id = registry.register(
        model_dir,
        baseline_dir,
        "cam_01",
        "patchcore",
    )

    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir()
    app = create_app(database=database, alerts_dir=str(alerts_dir), camera_manager=compute_manager)
    client = TestClient(app)

    trainer = MagicMock()
    trainer.reexport_model.return_value = {
        "status": "ok",
        "export_path": str(tmp_path / "exports" / "cam_01" / "default"),
        "format": "openvino",
        "quantization": "fp16",
    }
    trainer.recalibrate_model.return_value = {"status": "ok"}
    camera = SimpleNamespace(camera_id="cam_01", anomaly=SimpleNamespace(threshold=0.7))
    monkeypatch.setattr(compute_manager, "get_camera_config", lambda camera_id: camera)
    app.state.baseline_manager = MagicMock()
    app.state.baseline_manager.get_baseline_dir.return_value = baseline_dir
    monkeypatch.setattr(
        "argus.dashboard.routes.models._get_trainer",
        lambda _request: trainer,
    )

    response = client.post(
        f"/api/models/{version_id}/reexport",
        json={"export_format": "openvino", "quantization": "fp16"},
    )

    assert response.status_code == 200
    data = response.json()["data"]
    assert data["status"] == "ok"
    trainer.reexport_model.assert_called_once_with(
        model_dir=model_dir,
        export_format="openvino",
        quantization="fp16",
        model_type="patchcore",
        camera_id="cam_01",
        zone_id="reexport-source",
        image_size=256,
        image_threshold=0.7,
    )

    response = client.post(f"/api/models/{version_id}/recalibrate")
    assert response.status_code == 200
    assert trainer.recalibrate_model.call_args.kwargs["image_threshold"] == 0.7


def test_reexport_api_prefers_shared_app_state_trainer(tmp_path, compute_manager):
    database = Database(database_url=f"sqlite:///{tmp_path / 'shared_trainer.db'}")
    database.initialize()
    registry = ModelRegistry(session_factory=database.get_session)

    model_dir = _model_dir(tmp_path / "models", "shared-trainer-source")
    baseline_dir = _baseline_dir(tmp_path / "baselines")
    version_id = registry.register(
        model_dir,
        baseline_dir,
        "cam_01",
        "patchcore",
    )

    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir()
    trainer = MagicMock()
    trainer.reexport_model.return_value = {
        "status": "ok",
        "export_path": str(tmp_path / "exports" / "cam_01" / "default"),
        "format": "openvino",
        "quantization": "fp16",
    }
    app = create_app(
        database=database,
        alerts_dir=str(alerts_dir),
        model_trainer=trainer,
        camera_manager=compute_manager,
    )
    client = TestClient(app)

    response = client.post(
        f"/api/models/{version_id}/reexport",
        json={"export_format": "openvino", "quantization": "fp16"},
    )

    assert response.status_code == 200
    trainer.reexport_model.assert_called_once_with(
        model_dir=model_dir,
        export_format="openvino",
        quantization="fp16",
        model_type="patchcore",
        camera_id="cam_01",
        zone_id="shared-trainer-source",
        image_size=256,
    )
