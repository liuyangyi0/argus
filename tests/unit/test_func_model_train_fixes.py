"""Regression tests for Phase 2 functional fixes (func-model-train).

Covers:
  1. P0-1: Active learning normal labels -> versioned DRAFT vNNN/ (never mutating
     ACTIVE/RETIRED or writing unversioned parent dir); anomaly labels ->
     data/validation/<camera_id>/confirmed/.
  2. P0-2: TrainingJobExecutor persists TrainingRecord on success & failure.
  3. #3: DevFastModelTrainer.reexport_model accepts camera_id/zone_id/image_size/
     image_threshold kwargs and works end-to-end via POST /api/models/{id}/reexport.
  4. #5: POST /api/baseline/collections/{cam}/{zone}/{ver}/retire calls
     lifecycle.retire() cleanly (200 on ACTIVE, 400 on DRAFT).
  5. #6: activate-baseline & collections/activate keep lifecycle DB + current.txt
     consistent and enforce DRAFT->VERIFIED->ACTIVE; collections DELETE refuses
     ACTIVE and deletes lifecycle DB record alongside disk dir.
  6. #7: optimize/preview & optimize/json accept optional version, reject
     ACTIVE/RETIRED immutability violations, and sync lifecycle image_count.
  7. #8: Dual-person verify derives primary actor from auth and rejects
     case-insensitive self-approval at both HTTP route and BaselineLifecycle.
  8. #17: ab-live-compare explicitly calls det.load(), refuses to cache failed
     detectors, and returns 503 (never fake 200 0.0) on load failure or
     detection_failed.
  9. #18: training_job_wiring wires TrainingValidator + ModelPackager + inactive-only
     ModelReleaseService; POST /api/baseline/compare resolves versioned vNNN/ dir
     and returns latency_ms cleanly.
 10. #20: Batch inference rejects prediction.detection_failed=True with per-image error.
 11. #21: Labeling multi-camera trigger-retrain scopes labeling_entry_ids strictly
     to target_camera; GET /api/labeling/stats returns untrained_labeled.
"""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from argus.anomaly.baseline import BaselineManager
from argus.anomaly.baseline_lifecycle import BaselineLifecycleError
from argus.anomaly.detector import AnomalyResult
from argus.anomaly.job_executor import TrainingJobExecutor
from argus.anomaly.model_package import ModelPackager
from argus.anomaly.trainer import QualityReport, TrainingResult, TrainingStatus
from argus.capture.manager import CameraManager
from argus.config.schema import (
    AlertConfig,
    AuthConfig,
    CameraConfig,
    DashboardConfig,
    FeedbackConfig,
    StorageConfig,
)
from argus.dashboard.app import create_app
from argus.dashboard.auth import create_session_token, hash_password
from argus.runtime.compute_ownership import ComputeOwnership
from argus.runtime.dev_training import DevFastModelTrainer
from argus.storage.database import Database
from argus.storage.model_registry import ModelRegistry
from argus.storage.model_release_service import (
    ModelReleaseService,
    RuntimeReleasePreparation,
)
from argus.storage.release_pipeline import ReleasePipeline
from argus.storage.models import (
    BaselineState,
    LabelingQueueRecord,
    TrainingJobRecord,
    TrainingJobStatus,
    TrainingJobType,
    TrainingRecord,
)


def _write_png(path: Path, seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)


@contextmanager
def _make_app_and_client(
    tmp_path: Path,
    *,
    cameras: list[CameraConfig] | None = None,
    camera_manager=None,
    model_trainer=None,
    role: str = "engineer",
    username: str = "eng_user",
):
    db = Database(database_url=f"sqlite:///{(tmp_path / 'argus.db').as_posix()}")
    db.initialize()
    db.create_user(username, hash_password("test-password-123"), role)

    baselines_dir = tmp_path / "data" / "baselines"
    models_dir = tmp_path / "data" / "models"
    exports_dir = tmp_path / "data" / "exports"
    alerts_dir = tmp_path / "data" / "alerts"
    validation_dir = tmp_path / "data" / "validation"
    for d in (baselines_dir, models_dir, exports_dir, alerts_dir, validation_dir):
        d.mkdir(parents=True, exist_ok=True)

    cam_list = cameras if cameras is not None else [
        CameraConfig(camera_id="cam_01", name="Cam 1", source="0", protocol="file"),
        CameraConfig(camera_id="cam_02", name="Cam 2", source="0", protocol="file"),
    ]
    owned_manager: CameraManager | None = None
    ownership: ComputeOwnership | None = None
    if camera_manager is None:
        owned_manager = CameraManager(cam_list, AlertConfig(), database=db)
        ownership = ComputeOwnership(tmp_path / "compute.lock")
        owned_manager.enable_compute_ownership(ownership)
        assert owned_manager.claim_compute_ownership() is True
        effective_manager = owned_manager
    else:
        effective_manager = camera_manager

    config = SimpleNamespace(
        auth=AuthConfig(enabled=True),
        dashboard=DashboardConfig(go2rtc_enabled=False),
        storage=StorageConfig(
            baselines_dir=baselines_dir,
            models_dir=models_dir,
            exports_dir=exports_dir,
            alerts_dir=alerts_dir,
        ),
        feedback=FeedbackConfig(validation_dir=validation_dir),
        cameras=cam_list,
    )
    app = create_app(
        database=db,
        camera_manager=effective_manager,
        alerts_dir=str(alerts_dir),
        config=config,
        model_trainer=model_trainer,
    )
    client = TestClient(app)
    client.cookies.set(
        "argus_session",
        create_session_token(username, role, app.state.session_secret),
    )
    try:
        yield app, db, config, client
    finally:
        if owned_manager is not None and ownership is not None:
            ownership.release(owned_manager)
            owned_manager._inference_executor.shutdown(wait=False)
            owned_manager._encode_executor.shutdown(wait=False)
        db.close()


# ── 1. P0-1: Active Learning normal -> versioned DRAFT vNNN & anomaly -> validation ──


def test_labeling_normal_copies_into_versioned_draft_without_mutating_active(tmp_path):
    with _make_app_and_client(tmp_path) as (app, db, config, client):
        lifecycle = app.state.baseline_lifecycle
        bm = BaselineManager(config.storage.baselines_dir, lifecycle=lifecycle)
        v1 = bm.create_new_version("cam_01", "default")
        _write_png(v1 / "baseline_00000.png", seed=1)
        lifecycle.verify("cam_01", "default", "v001", verified_by="lead")
        lifecycle.activate("cam_01", "default", "v001", user="lead")
        bm.set_current_version("cam_01", "default", "v001")

        al_dir = config.storage.baselines_dir.parent / "active_learning" / "cam_01"
        al_dir.mkdir(parents=True, exist_ok=True)
        src1 = al_dir / "uncertain_1.jpg"
        src2 = al_dir / "uncertain_2.jpg"
        src_anom = al_dir / "uncertain_3.jpg"
        _write_png(src1, seed=2)
        _write_png(src2, seed=3)
        _write_png(src_anom, seed=4)

        rec1 = db.save_labeling_entry(LabelingQueueRecord(
            camera_id="cam_01", zone_id="default", frame_number=1,
            frame_path=str(src1), anomaly_score=0.5, entropy=0.9,
        ))
        rec2 = db.save_labeling_entry(LabelingQueueRecord(
            camera_id="cam_01", zone_id="default", frame_number=2,
            frame_path=str(src2), anomaly_score=0.5, entropy=0.9,
        ))
        rec_anom = db.save_labeling_entry(LabelingQueueRecord(
            camera_id="cam_01", zone_id="default", frame_number=3,
            frame_path=str(src_anom), anomaly_score=0.55, entropy=0.95,
        ))

        r1 = client.post(f"/api/labeling/{rec1.id}/label", json={"label": "normal"})
        assert r1.status_code == 200
        # Never written to unversioned parent dir; ACTIVE v001 untouched; new DRAFT v002 created
        assert not (config.storage.baselines_dir / "cam_01" / "default" / "al_uncertain_1.jpg").exists()
        assert not (v1 / "al_uncertain_1.jpg").exists()
        v2 = config.storage.baselines_dir / "cam_01" / "default" / "v002"
        assert (v2 / "al_uncertain_1.jpg").is_file()
        v2_rec = lifecycle.get_version("cam_01", "default", "v002")
        assert v2_rec is not None and v2_rec.state == BaselineState.DRAFT

        # Second normal label reuses existing DRAFT v002 instead of spawning v003
        r2 = client.post(f"/api/labeling/{rec2.id}/label", json={"label": "normal"})
        assert r2.status_code == 200
        assert (v2 / "al_uncertain_2.jpg").is_file()
        assert not (config.storage.baselines_dir / "cam_01" / "default" / "v003").exists()
        assert lifecycle.get_version("cam_01", "default", "v002").image_count == 2

        # Anomaly label copies into validation/<camera_id>/confirmed/
        ra = client.post(f"/api/labeling/{rec_anom.id}/label", json={"label": "anomaly"})
        assert ra.status_code == 200
        val_dst = config.feedback.validation_dir / "cam_01" / "confirmed" / "al_uncertain_3.jpg"
        assert val_dst.is_file()


# ── 2. P0-2: TrainingJobExecutor persists TrainingRecord ──


def test_job_executor_persists_training_record_on_complete_and_failure(tmp_path):
    db = Database(database_url=f"sqlite:///{(tmp_path / 'exec.db').as_posix()}")
    db.initialize()
    try:
        registry = ModelRegistry(session_factory=db.get_session)
        baselines_root = tmp_path / "baselines"
        v1 = baselines_root / "cam_01" / "default" / "v001"
        _write_png(v1 / "baseline_00000.png", seed=10)

        model_dir = tmp_path / "models" / "run-1"
        model_dir.mkdir(parents=True)
        (model_dir / "model.xml").write_text("<xml/>", encoding="utf-8")
        (model_dir / "model.bin").write_bytes(b"weights")

        vr = SimpleNamespace(
            to_dict=lambda: {"all_passed": True, "auroc": 0.96},
            real_precision=0.91,
            real_recall=0.88,
            real_f1=0.8947,
            real_auroc=0.96,
            real_pr_auc=0.94,
            real_confusion_matrix={"tp": 11, "fp": 1, "fn": 1, "tn": 12},
            real_sample_count=25,
            real_scores=[0.1, 0.9],
            real_labels=[0, 1],
        )
        trainer = MagicMock()
        trainer.exports_dir = tmp_path / "exports"
        trainer.train.return_value = TrainingResult(
            status=TrainingStatus.COMPLETE,
            model_path=str(model_dir),
            duration_seconds=3.2,
            image_count=40,
            train_count=32,
            val_count=8,
            pre_validation={"passed": True, "corruption_rate": 0.0},
            val_stats={"mean": 0.12, "std": 0.04, "max": 0.25, "p95": 0.22},
            quality_report=QualityReport(grade="A", score_stats={}, threshold_recommended=0.55),
            threshold_recommended=0.55,
            validation_report=vr,
            actual_export_format="openvino",
        )

        job_ok = TrainingJobRecord(
            job_id="job-ok",
            job_type=TrainingJobType.ANOMALY_HEAD.value,
            camera_id="cam_01",
            zone_id="default",
            model_type="patchcore",
            trigger_type="manual",
            dataset_version="v001",
            status=TrainingJobStatus.QUEUED.value,
            hyperparameters=json.dumps({"skip_baseline_validation": True}),
        )
        db.save_training_job(job_ok)

        executor = TrainingJobExecutor(
            database=db,
            trainer=trainer,
            model_registry=registry,
            baselines_dir=baselines_root,
            model_packages_dir=tmp_path / "packages",
        )
        executor.execute("job-ok")

        history = db.get_training_history(camera_id="cam_01")
        assert len(history) == 1
        rec = history[0]
        assert rec.status == "complete"
        assert rec.baseline_version == "v001"
        assert rec.quality_grade == "A"
        assert rec.val_f1 == pytest.approx(0.8947)
        assert json.loads(rec.val_scores_json) == [0.1, 0.9]
        assert json.loads(rec.val_labels_json) == [0, 1]

        # Failure path also saves a failed TrainingRecord
        trainer.train.return_value = TrainingResult(
            status=TrainingStatus.FAILED,
            error="boom-training-error",
            duration_seconds=0.8,
            image_count=10,
        )
        job_fail = TrainingJobRecord(
            job_id="job-fail",
            job_type=TrainingJobType.ANOMALY_HEAD.value,
            camera_id="cam_01",
            zone_id="default",
            model_type="patchcore",
            trigger_type="manual",
            dataset_version="v001",
            status=TrainingJobStatus.QUEUED.value,
            hyperparameters=json.dumps({"skip_baseline_validation": True}),
        )
        db.save_training_job(job_fail)
        executor.execute("job-fail")

        history_after = db.get_training_history(camera_id="cam_01")
        assert len(history_after) == 2
        failed_rec = next(r for r in history_after if r.status == "failed")
        assert "boom-training-error" in (failed_rec.error or "")
    finally:
        db.close()


# ── 3. #3: DevFastModelTrainer.reexport_model via POST /api/models/{vid}/reexport ──


def test_dev_fast_trainer_reexport_endpoint_returns_200(tmp_path):
    baselines_dir = tmp_path / "data" / "baselines"
    models_dir = tmp_path / "data" / "models"
    exports_dir = tmp_path / "data" / "exports"
    bm = BaselineManager(baselines_dir)
    dev_trainer = DevFastModelTrainer(
        baseline_manager=bm,
        models_dir=models_dir,
        exports_dir=exports_dir,
    )
    with _make_app_and_client(tmp_path, model_trainer=dev_trainer) as (_app, db, _config, client):
        train_res = dev_trainer.train(camera_id="cam_01", zone_id="default", image_size=64)
        registry = ModelRegistry(session_factory=db.get_session)
        vid = registry.register(
            model_path=train_res.model_path,
            baseline_dir=bm.get_baseline_dir("cam_01", "default"),
            camera_id="cam_01",
            model_type="patchcore",
            training_params={"zone_id": "default", "image_size": 64},
        )
        resp = client.post(
            f"/api/models/{vid}/reexport",
            json={"export_format": "openvino", "quantization": "fp16"},
        )
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["status"] == "ok"
        assert data["dev_fast_training"] is True
        assert (Path(data["export_path"]) / "model.xml").is_file()


def test_dev_fast_trainer_with_model_packager_and_executor_succeeds(tmp_path):
    db = Database(database_url=f"sqlite:///{(tmp_path / 'dev_pkg.db').as_posix()}")
    db.initialize()
    try:
        baselines_root = tmp_path / "baselines"
        bm = BaselineManager(baselines_root)
        v1 = bm.create_new_version("cam_01", "default")
        _write_png(v1 / "baseline_00000.png", seed=11)
        dev_trainer = DevFastModelTrainer(
            baseline_manager=bm,
            models_dir=tmp_path / "models",
            exports_dir=tmp_path / "exports",
        )
        registry = ModelRegistry(session_factory=db.get_session)
        release_pipeline = ReleasePipeline(session_factory=db.get_session)
        release_service = ModelReleaseService(
            db.get_session,
            release_pipeline,
            runtime_prepare=lambda _plan: RuntimeReleasePreparation(success=False, error="inactive only"),
        )
        job = TrainingJobRecord(
            job_id="job-dev-pkg",
            job_type=TrainingJobType.ANOMALY_HEAD.value,
            camera_id="cam_01",
            zone_id="default",
            model_type="patchcore",
            trigger_type="manual",
            dataset_version="v001",
            status=TrainingJobStatus.QUEUED.value,
            hyperparameters=json.dumps({"skip_baseline_validation": True, "image_size": 64}),
        )
        db.save_training_job(job)
        executor = TrainingJobExecutor(
            database=db,
            trainer=dev_trainer,
            model_packager=ModelPackager(),
            model_registry=registry,
            baselines_dir=baselines_root,
            model_packages_dir=tmp_path / "packages",
            model_release_service=release_service,
        )
        executor.execute("job-dev-pkg")
        finished = db.get_training_job("job-dev-pkg")
        assert finished.status == TrainingJobStatus.COMPLETE.value
        assert finished.artifacts_path and (Path(finished.artifacts_path) / "SHA256SUMS").is_file()
        assert len(db.get_training_history(camera_id="cam_01")) == 1
    finally:
        db.close()


# ── 4, 5, 6, 7: #5, #6, #7, #8 Baseline Collections, Lifecycle Sync, Optimize, Dual-Person ──


def test_baseline_collections_lifecycle_consistency_and_retire(tmp_path):
    with _make_app_and_client(tmp_path) as (app, _db, config, client):
        lifecycle = app.state.baseline_lifecycle
        bm = BaselineManager(config.storage.baselines_dir, lifecycle=lifecycle)
        v1 = bm.create_new_version("cam_01", "default")
        _write_png(v1 / "baseline_00000.png", seed=1)

        # DRAFT cannot be activated via collections/activate or retired via collections/retire
        assert client.post("/api/baseline/collections/cam_01/default/v001/activate").status_code == 400
        assert client.post("/api/baseline/collections/cam_01/default/v001/retire").status_code == 400
        assert not (config.storage.baselines_dir / "cam_01" / "default" / "current.txt").exists()

        # Verify (rejects case-insensitive self-approval) -> then accept distinct peer
        assert client.post(
            "/api/baseline/verify",
            json={"camera_id": "cam_01", "version": "v001", "verified_by_secondary": "ENG_USER"},
        ).status_code == 400
        with pytest.raises(BaselineLifecycleError, match="verified_by_secondary"):
            lifecycle.verify("cam_01", "default", "v001", verified_by="eng_user", verified_by_secondary="ENG_USER")

        ok_verify = client.post(
            "/api/baseline/verify",
            json={"camera_id": "cam_01", "version": "v001", "verified_by_secondary": "peer_eng"},
        )
        assert ok_verify.status_code == 200
        assert ok_verify.json()["data"]["version"]["verified_by"] == "eng_user"
        assert ok_verify.json()["data"]["version"]["verified_by_secondary"] == "peer_eng"

        # activate-baseline syncs current.txt on disk
        act = client.post("/api/baseline/activate-baseline", json={"camera_id": "cam_01", "version": "v001"})
        assert act.status_code == 200
        assert (config.storage.baselines_dir / "cam_01" / "default" / "current.txt").read_text().strip() == "v001"

        # ACTIVE version cannot be deleted via collections DELETE even with confirm=true
        del_active = client.delete("/api/baseline/collections/cam_01/default/v001?confirm=true")
        assert del_active.status_code == 400
        assert v1.is_dir()

        # Create v002 before retiring & deleting v001 so v002 keeps its distinct version name
        v2 = bm.create_new_version("cam_01", "default")
        assert v2.name == "v002"
        _write_png(v2 / "baseline_00000.png", seed=2)

        # collections/retire succeeds on ACTIVE (previously crashed with AttributeError!)
        ret = client.post("/api/baseline/collections/cam_01/default/v001/retire")
        assert ret.status_code == 200
        assert lifecycle.get_version("cam_01", "default", "v001").state == BaselineState.RETIRED

        # After retirement, collections DELETE removes both disk dir and lifecycle DB row
        del_retired = client.delete("/api/baseline/collections/cam_01/default/v001?confirm=true")
        assert del_retired.status_code == 200
        assert not v1.exists()
        assert lifecycle.get_version("cam_01", "default", "v001") is None

        # collections/activate works on a VERIFIED v002 and updates both DB + current.txt
        lifecycle.verify("cam_01", "default", "v002", verified_by="eng_user")
        act2 = client.post("/api/baseline/collections/cam_01/default/v002/activate")
        assert act2.status_code == 200
        assert lifecycle.get_version("cam_01", "default", "v002").state == BaselineState.ACTIVE
        assert (config.storage.baselines_dir / "cam_01" / "default" / "current.txt").read_text().strip() == "v002"


def test_optimize_accepts_version_blocks_active_and_retired_and_syncs_count(tmp_path):
    with _make_app_and_client(tmp_path) as (app, _db, config, client):
        lifecycle = app.state.baseline_lifecycle
        bm = BaselineManager(config.storage.baselines_dir, lifecycle=lifecycle)

        v1 = bm.create_new_version("cam_01", "default")
        for i in range(40):
            _write_png(v1 / f"baseline_{i:05d}.png", seed=i)
        lifecycle.register_version("cam_01", "default", "v001", image_count=40)
        lifecycle.verify("cam_01", "default", "v001", verified_by="eng_user")
        lifecycle.activate("cam_01", "default", "v001", user="eng_user")
        bm.set_current_version("cam_01", "default", "v001")

        # ACTIVE version rejected by both preview and optimize
        assert client.get(
            "/api/baseline/optimize/preview",
            params={"camera_id": "cam_01", "version": "v001"},
        ).status_code == 400
        assert client.post(
            "/api/baseline/optimize/json",
            json={"camera_id": "cam_01", "version": "v001", "target_ratio": 0.5},
        ).status_code == 400

        # DRAFT v002 can be targeted explicitly even while v001 is current/ACTIVE
        v2 = bm.create_new_version("cam_01", "default")
        for i in range(40):
            _write_png(v2 / f"baseline_{i:05d}.png", seed=100 + i)
        lifecycle.register_version("cam_01", "default", "v002", image_count=40)

        prev = client.get(
            "/api/baseline/optimize/preview",
            params={"camera_id": "cam_01", "version": "v002", "target_ratio": 0.5},
        )
        assert prev.status_code == 200
        assert prev.json()["data"]["total"] == 40
        assert prev.json()["data"]["keep"] == 30
        assert prev.json()["data"]["version"] == "v002"

        opt = client.post(
            "/api/baseline/optimize/json",
            json={"camera_id": "cam_01", "version": "v002", "target_ratio": 0.5},
        )
        assert opt.status_code == 200
        assert opt.json()["data"]["selected"] == 30
        assert opt.json()["data"]["moved"] == 10
        assert opt.json()["data"]["version"] == "v002"
        # Lifecycle image_count synced for v002, while ACTIVE v001 remains untouched
        assert lifecycle.get_version("cam_01", "default", "v002").image_count == 30
        assert len(list(v1.glob("*.png"))) == 40

        # RETIRED version also rejected
        lifecycle.retire("cam_01", "default", "v001", user="eng_user")
        assert client.post(
            "/api/baseline/optimize/json",
            json={"camera_id": "cam_01", "version": "v001", "target_ratio": 0.5},
        ).status_code == 400


# ── 8. #17: Live A/B heatmap compare loads shadow model and fails closed ──


def test_ab_live_compare_loads_shadow_fails_closed_without_caching_and_checks_detection_failed(tmp_path):
    from argus.dashboard.routes import models as models_routes

    cam = CameraConfig(camera_id="cam_01", name="Cam 1", source="0", protocol="file")
    cam.anomaly.inference_backend = "torch-cuda"
    mgr = CameraManager([cam], AlertConfig())
    ownership = ComputeOwnership(tmp_path / "ab-compute.lock")
    mgr.enable_compute_ownership(ownership)
    assert mgr.claim_compute_ownership() is True
    mgr.get_latest_frame = MagicMock(return_value=np.zeros((32, 32, 3), dtype=np.uint8))
    prod_det = MagicMock()
    prod_det.predict.return_value = AnomalyResult(
        anomaly_score=0.15, anomaly_map=None, is_anomalous=False, threshold=0.5,
    )
    mgr.get_anomaly_inference_handle = MagicMock(return_value=prod_det)

    try:
        with _make_app_and_client(tmp_path, cameras=[cam], camera_manager=mgr) as (_app, _db, config, client):
            shadow_file = config.storage.models_dir / "shadow_fail.pt"
            shadow_file.write_bytes(b"pt")
            shadow_rec = SimpleNamespace(model_path=str(shadow_file), calibration_thresholds=None)

            models_routes._shadow_detector_cache.clear()

            # 1) load() returns False -> 503 and NOT cached
            bad_det = MagicMock()
            bad_det.load.return_value = False
            with (
                patch("argus.dashboard.routes.models._get_registry") as mock_reg,
                patch("argus.anomaly.detector.AnomalibDetector", return_value=bad_det),
            ):
                mock_reg.return_value.get_by_version_id.return_value = shadow_rec
                r_load_fail = client.post(
                    "/api/models/ab-live-compare",
                    json={"camera_id": "cam_01", "shadow_version_id": "v-load-fail"},
                )
            assert r_load_fail.status_code == 503
            bad_det.load.assert_called_once()
            assert len(models_routes._shadow_detector_cache) == 0

            # 2) load() succeeds, predict() returns detection_failed=True -> 503 (never fake 200 0.0)
            det_failed_shadow = MagicMock()
            det_failed_shadow.load.return_value = True
            det_failed_shadow.predict.return_value = AnomalyResult(
                anomaly_score=0.0, anomaly_map=None, is_anomalous=False,
                threshold=0.5, detection_failed=True,
            )
            with (
                patch("argus.dashboard.routes.models._get_registry") as mock_reg,
                patch("argus.anomaly.detector.AnomalibDetector", return_value=det_failed_shadow),
            ):
                mock_reg.return_value.get_by_version_id.return_value = shadow_rec
                r_pred_fail = client.post(
                    "/api/models/ab-live-compare",
                    json={"camera_id": "cam_01", "shadow_version_id": "v-pred-fail"},
                )
            assert r_pred_fail.status_code == 503
            det_failed_shadow.load.assert_called_once()
            assert "shadow_score" not in (r_pred_fail.json().get("data") or {})
            assert "detection_failed" in (r_pred_fail.json()["data"]["shadow_error"])
    finally:
        models_routes._shadow_detector_cache.clear()
        ownership.release(mgr)
        mgr._inference_executor.shutdown(wait=False)
        mgr._encode_executor.shutdown(wait=False)


# ── 9. #18: training_job_wiring wires validator+packager & /baseline/compare resolves vNNN ──


def test_training_job_wiring_wires_validator_and_packager(tmp_path):
    from argus.runtime.training_job_wiring import register_training_job_processing

    camera_manager = MagicMock()
    scheduler = MagicMock()
    config = MagicMock()
    config.storage.backbones_dir = tmp_path / "backbones"
    config.storage.baselines_dir = tmp_path / "baselines"
    config.storage.model_packages_dir = tmp_path / "packages"
    database = MagicMock()
    database.get_session = MagicMock()

    captured_kwargs: dict = {}

    class _ExecutorSpy:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    with patch(
        "argus.runtime.training_job_wiring.create_job_processing_task",
        lambda *a, **k: None,
    ), patch(
        "argus.anomaly.job_executor.TrainingJobExecutor", _ExecutorSpy,
    ), patch.dict(
        sys.modules, {"argus.anomaly.backbone_trainer": SimpleNamespace(BackboneTrainer=MagicMock)},
    ), patch(
        "argus.storage.model_registry.ModelRegistry", MagicMock,
    ):
        register_training_job_processing(
            scheduler=scheduler,
            config=config,
            database=database,
            baseline_manager=MagicMock(),
            model_trainer=MagicMock(),
            camera_manager=camera_manager,
        )

    assert captured_kwargs["training_validator"] is not None
    assert captured_kwargs["model_packager"] is not None
    assert captured_kwargs["model_release_service"] is not None
    assert captured_kwargs["model_packages_dir"] == tmp_path / "packages"
    camera_manager.get_pipeline.assert_not_called()


def test_baseline_compare_resolves_versioned_dir_and_returns_latency_ms(tmp_path):
    with _make_app_and_client(tmp_path) as (_app, db, config, client):
        v1 = config.storage.baselines_dir / "cam_01" / "default" / "v001"
        _write_png(v1 / "baseline_00000.png", seed=1)
        _write_png(v1 / "baseline_00001.png", seed=2)
        (config.storage.baselines_dir / "cam_01" / "default" / "current.txt").write_text("v001")

        old_m = config.storage.models_dir / "old" / "model.xml"
        new_m = config.storage.models_dir / "new" / "model.xml"
        old_m.parent.mkdir(parents=True)
        new_m.parent.mkdir(parents=True)
        old_m.write_text("<xml/>")
        new_m.write_text("<xml/>")

        now = datetime.now(timezone.utc)
        r_old = db.save_training_record(TrainingRecord(
            camera_id="cam_01", zone_id="default", model_type="patchcore",
            baseline_version="v001", baseline_count=2, train_count=1, val_count=1,
            model_path=str(old_m), status="complete", trained_at=now,
        ))
        r_new = db.save_training_record(TrainingRecord(
            camera_id="cam_01", zone_id="default", model_type="patchcore",
            baseline_version="v001", baseline_count=2, train_count=1, val_count=1,
            model_path=str(new_m), status="complete", trained_at=now,
        ))

        captured_val_dirs: list[Path] = []

        def fake_compare(_self, _old, _new, val_dir):
            captured_val_dirs.append(Path(val_dir))
            return {
                "old": {"mean": 0.2, "std": 0.05, "max": 0.3, "p95": 0.28, "latency_ms": 12.3},
                "new": {"mean": 0.1, "std": 0.02, "max": 0.2, "p95": 0.18, "latency_ms": 9.8},
                "delta_mean": -0.1,
                "delta_max": -0.1,
                "delta_latency_ms": -2.5,
                "recommendation": "deploy",
                "reason": "better",
            }

        with patch("argus.anomaly.trainer.ModelTrainer.compare_models", fake_compare):
            resp = client.post(
                "/api/baseline/compare",
                json={"old_record_id": r_old.id, "new_record_id": r_new.id},
            )
        assert resp.status_code == 200
        assert captured_val_dirs == [v1.resolve()]
        data = resp.json()["data"]
        assert data["old"]["latency_ms"] == 12.3
        assert data["new"]["latency_ms"] == 9.8


# ── 10. #20: Batch inference rejects detection_failed=True ──


def test_batch_inference_reports_error_on_detection_failed(tmp_path):
    cam = CameraConfig(camera_id="cam_01", name="Cam 1", source="0", protocol="file")
    mgr = CameraManager([cam], AlertConfig())
    ownership = ComputeOwnership(tmp_path / "batch-compute.lock")
    mgr.enable_compute_ownership(ownership)
    assert mgr.claim_compute_ownership() is True
    det = MagicMock()
    det.threshold = 0.5
    det.predict.return_value = AnomalyResult(
        anomaly_score=0.0, anomaly_map=None, is_anomalous=False,
        threshold=0.5, detection_failed=True,
    )
    mgr.get_detector_status = MagicMock(return_value={"loaded": True})
    mgr.get_anomaly_inference_handle = MagicMock(return_value=det)

    try:
        with _make_app_and_client(tmp_path, cameras=[cam], camera_manager=mgr) as (_app, _db, config, client):
            img_path = config.storage.baselines_dir / "cam_01" / "default" / "v001" / "sample.png"
            _write_png(img_path, seed=7)

            resp = client.post(
                "/api/models/batch-inference",
                json={"camera_id": "cam_01", "image_paths": [str(img_path)]},
            )
            assert resp.status_code == 200
            data = resp.json()["data"]
            assert data["total"] == 1
            assert data["scored"] == 0
            assert "score" not in data["results"][0]
            assert "detection_failed" in data["results"][0]["error"]
    finally:
        ownership.release(mgr)
        mgr._inference_executor.shutdown(wait=False)
        mgr._encode_executor.shutdown(wait=False)


# ── 11. #21: Labeling multi-cam trigger-retrain scoping & untrained_labeled stats ──


def test_labeling_multicam_retrain_scopes_entries_and_stats_exposes_untrained_labeled(tmp_path):
    with _make_app_and_client(tmp_path) as (_app, db, config, client):
        al_root = config.storage.baselines_dir.parent / "active_learning"
        cam1_ids: list[int] = []
        cam2_ids: list[int] = []
        for cam_id, count, bucket in (("cam_01", 5, cam1_ids), ("cam_02", 3, cam2_ids)):
            for i in range(count):
                frame = al_root / cam_id / f"u_{i}.jpg"
                _write_png(frame, seed=i)
                rec = db.save_labeling_entry(LabelingQueueRecord(
                    camera_id=cam_id, zone_id="default", frame_number=i,
                    frame_path=str(frame), anomaly_score=0.5, entropy=0.9,
                ))
                db.label_entry(rec.id, label="normal", labeled_by="eng_user")
                bucket.append(rec.id)

        # Stats report both labeled and untrained_labeled accurately
        st0 = client.get("/api/labeling/stats").json()["data"]
        assert st0["labeled"] == 8
        assert st0["untrained_labeled"] == 8

        # Trigger retrain WITHOUT camera_id picks cam_01 (>=5) and ONLY attaches cam_01 entries
        resp = client.post("/api/labeling/trigger-retrain", json={"model_type": "patchcore"})
        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["camera_id"] == "cam_01"
        job = db.get_training_job(data["job_id"])
        entry_ids = json.loads(job.hyperparameters)["labeling_entry_ids"]
        assert set(entry_ids) == set(cam1_ids)
        assert set(entry_ids).isdisjoint(set(cam2_ids))

        # After cam_01 entries are consumed, untrained_labeled drops to 3 (cam_02 only)
        db.mark_labeling_trained(cam1_ids, trained_into="cam_01-model-v1")
        st1 = client.get("/api/labeling/stats").json()["data"]
        assert st1["labeled"] == 8
        assert st1["untrained_labeled"] == 3
        st1_cam1 = client.get("/api/labeling/stats", params={"camera_id": "cam_01"}).json()["data"]
        assert st1_cam1["labeled"] == 5
        assert st1_cam1["untrained_labeled"] == 0

        # Trying to trigger retrain again with only 3 untrained cam_02 entries returns 400
        resp2 = client.post("/api/labeling/trigger-retrain", json={"model_type": "patchcore"})
        assert resp2.status_code == 400
