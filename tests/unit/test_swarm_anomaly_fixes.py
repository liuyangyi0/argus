"""Regression tests for Phase 2 anomaly-validation P0 and P1 audit fixes."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from argus.anomaly.artifacts import new_artifact_run, write_artifact_manifest
from argus.anomaly.backbone_trainer import (
    BackboneTrainer,
    _collect_baseline_images,
    _compute_hash,
    _nt_xent_loss,
)
from argus.anomaly.baseline import BaselineManager
from argus.anomaly.baseline_lifecycle import BaselineLifecycle, BaselineLifecycleError
from argus.anomaly.dataset_selection import DatasetSelection, DatasetSelectionItem
from argus.anomaly.detector import AnomalyResult
from argus.anomaly.job_executor import TrainingJobExecutor, validate_hyperparameters
from argus.anomaly.metrics import (
    compute_auroc,
    compute_pr_auc,
    compute_pr_curve,
    compute_precision_recall_f1,
    evaluate_at_threshold,
    find_optimal_threshold,
)
from argus.anomaly.model_package import ModelPackager
from argus.anomaly.trainer import MODEL_INFO, ModelTrainer, TrainingStatus
from argus.anomaly.training_validator import StepResult, TrainingValidator, ValidationReport
from argus.config.schema import AnomalyConfig
from argus.storage.database import Database
from argus.storage.models import BaselineState, TrainingJobRecord, TrainingJobStatus, TrainingJobType


def _write_png(path: Path, value: int = 128, size: tuple[int, int] = (32, 32)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return path


def _make_db(tmp_path: Path, name: str = "test.db") -> Database:
    db = Database(f"sqlite:///{tmp_path / name}")
    db.initialize()
    return db


def _make_scene_manifest_baseline(
    root: Path,
    *,
    camera_id: str = "cam_01",
    train_count: int = 60,
    cal_count: int = 55,
) -> Path:
    images_dir = root / "images"
    images_dir.mkdir(parents=True)
    source_specs = [
        (0, "/rec/session-a.mp4", "a" * 64, "session-a", "train", train_count, 50),
        (1, "/rec/session-b.mp4", "b" * 64, "session-b", "calibration", cal_count, 200),
    ]
    sources = []
    samples = []
    for source_index, source_path, source_hash, session_id, role, count, brightness in source_specs:
        sources.append({
            "source_index": source_index,
            "path": source_path,
            "sha256": source_hash,
            "split_role": role,
            "annotation_review_evidence": {
                "complete": True,
                "source_video_sha256": source_hash,
                "source_video_sha256_matches": True,
                "source_session_id": session_id,
                "camera_id": camera_id,
                "camera_id_matches": True,
            },
        })
        for idx in range(count):
            name = f"{role}_{idx:04d}.png"
            img_path = _write_png(images_dir / name, value=brightness)
            sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
            samples.append({
                "sample_index": len(samples),
                "path": f"images/{name}",
                "sha256": sha,
                "source_index": source_index,
                "source_path": source_path,
                "source_sha256": source_hash,
                "split_role": role,
            })

    manifest = {
        "schema_version": "argus.scene-profile-baseline.v2",
        "camera_id": camera_id,
        "scene_profile_id": "scene-01",
        "training_ready": True,
        "release_eligible": False,
        "corpus_evidence_complete": True,
        "split_contract": {
            "policy": "complete_operator_declared_source_session_grouping",
            "assignment": (
                "lexicographically_greatest_declared_session_id_is_calibration; "
                "all_other_declared_sessions_are_train"
            ),
            "random_frame_split_allowed": False,
            "single_session_policy": "diagnostic_only",
            "declared_session_ids": ["session-a", "session-b"],
            "declared_independent_session_count": 2,
            "source_counts": {"train": 1, "calibration": 1, "diagnostic_only": 0},
            "sample_counts": {"train": train_count, "calibration": cal_count, "diagnostic_only": 0},
        },
        "selection": {"accepted_images": train_count + cal_count},
        "sources": sources,
        "samples": samples,
    }
    (root / "manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return images_dir


# ---------------------------------------------------------------------------
# P0-4: Path traversal hardening in DatasetSelectionItem & BaselineManager
# ---------------------------------------------------------------------------


class TestPathTraversalHardening:
    @pytest.mark.parametrize(
        "bad",
        ["..", ".", "../escape", "a/b", "a\\b", "C:evil", "cam\x00x", " cam_01", "cam_01 ", "a..b"],
    )
    def test_dataset_selection_item_rejects_unsafe_segments(self, bad):
        with pytest.raises(ValueError):
            DatasetSelectionItem(camera_id=bad, zone_id="default", version="v001")
        with pytest.raises(ValueError):
            DatasetSelectionItem(camera_id="cam_01", zone_id=bad, version="v001")
        with pytest.raises(ValueError):
            DatasetSelectionItem(camera_id="cam_01", zone_id="default", version=bad)

    @pytest.mark.parametrize("bad", ["../escape", "..\\escape", "a/b", "C:evil", "x\x00y"])
    def test_baseline_manager_rejects_traversal_across_methods(self, tmp_path, bad):
        bm = BaselineManager(tmp_path / "baselines")
        with pytest.raises(ValueError):
            bm._version_dir(bad, "v001")
        with pytest.raises(ValueError):
            bm._version_dir("cam_01", bad)
        with pytest.raises(ValueError):
            bm._version_dir("cam_01", "v001", zone_id=bad)
        with pytest.raises(ValueError):
            bm.get_baseline_dir(bad)
        with pytest.raises(ValueError):
            bm.create_new_version(bad)
        with pytest.raises(ValueError):
            bm.set_current_version("cam_01", "default", bad)
        with pytest.raises(ValueError):
            bm.add_image_from_bytes(bad, "v001", b"\x89PNG", "png")
        with pytest.raises(ValueError):
            bm.get_group_baseline_dir(bad)
        with pytest.raises(ValueError):
            bm.create_group_version(bad)
        assert bm.delete_image(bad, "v001", "baseline_00000.png") is False
        assert bm.delete_image("cam_01", bad, "baseline_00000.png") is False

    def test_tampered_current_txt_cannot_escape_base(self, tmp_path):
        bm = BaselineManager(tmp_path / "baselines")
        outside = tmp_path / "outside"
        outside.mkdir()
        v1 = bm.create_new_version("cam_01", "default")
        marker = bm.baselines_dir / "cam_01" / "default" / "current.txt"
        marker.write_text("../../../outside", encoding="utf-8")

        resolved = bm.get_baseline_dir("cam_01", "default")
        assert resolved == v1
        assert resolved.resolve().is_relative_to(bm.baselines_dir.resolve())


# ---------------------------------------------------------------------------
# P0-5: BaselineLifecycle enforcement in BaselineManager, Trainer, JobExecutor
# ---------------------------------------------------------------------------


class TestBaselineLifecycleEnforcement:
    def test_resolve_dataset_dirs_rejects_draft_and_retired_allows_verified_active_and_untracked(
        self, tmp_path
    ):
        db = _make_db(tmp_path)
        try:
            lc = BaselineLifecycle(db)
            bm = BaselineManager(tmp_path / "baselines", lifecycle=lc)

            for idx in range(4):
                vdir = bm.create_new_version("cam_01", "default")
                _write_png(vdir / "baseline_00000.png")
            # v001 = DRAFT, v002 = VERIFIED, v003 = ACTIVE, v004 = RETIRED
            lc.verify("cam_01", "default", "v002", verified_by="eng")
            lc.verify("cam_01", "default", "v003", verified_by="eng")
            lc.activate("cam_01", "default", "v003", user="eng")
            lc.verify("cam_01", "default", "v004", verified_by="eng")
            lc.activate("cam_01", "default", "v004", user="eng")
            lc.retire("cam_01", "default", "v004", user="eng")
            # Also make v003 active again? No, v003 was auto-retired when v004 activated;
            # create v005 and activate it so we have all 4 states cleanly.
            v5 = bm.create_new_version("cam_01", "default")
            _write_png(v5 / "baseline_00000.png")
            lc.verify("cam_01", "default", "v005", verified_by="eng")
            lc.activate("cam_01", "default", "v005", user="eng")
            # Untracked legacy version v999 on disk without DB record
            legacy_dir = bm.baselines_dir / "cam_01" / "default" / "v999"
            _write_png(legacy_dir / "baseline_00000.png")

            # DRAFT rejected
            sel_draft = DatasetSelection([DatasetSelectionItem("cam_01", "default", "v001")])
            with pytest.raises(ValueError, match="draft"):
                bm.resolve_dataset_dirs(sel_draft)

            # RETIRED rejected
            sel_retired = DatasetSelection([DatasetSelectionItem("cam_01", "default", "v004")])
            with pytest.raises(ValueError, match="retired"):
                bm.resolve_dataset_dirs(sel_retired)

            # VERIFIED + ACTIVE + untracked allowed
            sel_ok = DatasetSelection([
                DatasetSelectionItem("cam_01", "default", "v002"),
                DatasetSelectionItem("cam_01", "default", "v005"),
                DatasetSelectionItem("cam_01", "default", "v999"),
            ])
            dirs = bm.resolve_dataset_dirs(sel_ok)
            assert [d.name for d in dirs] == ["v002", "v005", "v999"]
        finally:
            db.close()

    def test_trainer_rejects_draft_and_retired_versions(self, tmp_path):
        db = _make_db(tmp_path)
        try:
            lc = BaselineLifecycle(db)
            bm = BaselineManager(tmp_path / "baselines")
            trainer = ModelTrainer(
                bm, tmp_path / "models", tmp_path / "exports", lifecycle=lc,
            )
            assert bm._lifecycle is lc

            v1 = bm.create_new_version("cam_01", "default")
            for i in range(35):
                _write_png(v1 / f"baseline_{i:05d}.png", value=60 + i * 3)
            bm.set_current_version("cam_01", "default", "v001")

            # DRAFT rejected
            res_draft = trainer.train("cam_01", "default")
            assert res_draft.status == TrainingStatus.FAILED
            assert "Draft" in (res_draft.error or "")

            # Transition to RETIRED and verify RETIRED is also rejected
            lc.verify("cam_01", "default", "v001", verified_by="eng")
            lc.activate("cam_01", "default", "v001", user="eng")
            lc.retire("cam_01", "default", "v001", user="eng")

            res_retired = trainer.train("cam_01", "default")
            assert res_retired.status == TrainingStatus.FAILED
            assert "Retired" in (res_retired.error or "")
        finally:
            db.close()

    def test_job_executor_auto_wires_lifecycle_and_blocks_draft_selection(self, tmp_path):
        db = _make_db(tmp_path)
        try:
            bm = BaselineManager(tmp_path / "baselines")
            trainer = ModelTrainer(bm, tmp_path / "models", tmp_path / "exports")
            executor = TrainingJobExecutor(
                database=db,
                trainer=trainer,
                baselines_dir=tmp_path / "baselines",
                model_packages_dir=tmp_path / "pkgs",
            )
            assert executor._lifecycle is not None
            assert trainer._lifecycle is executor._lifecycle
            assert bm._lifecycle is executor._lifecycle

            # Create a DRAFT version v001
            v1 = bm.create_new_version("cam_01", "default")
            _write_png(v1 / "baseline_00000.png")

            selection = DatasetSelection([DatasetSelectionItem("cam_01", "default", "v001")])
            job = TrainingJobRecord(
                job_id="job-draft-sel",
                job_type=TrainingJobType.ANOMALY_HEAD.value,
                camera_id="cam_01",
                zone_id="default",
                model_type="patchcore",
                trigger_type="manual",
                status=TrainingJobStatus.QUEUED.value,
                dataset_selection=selection.to_json(),
            )
            db.save_training_job(job)

            executor.execute("job-draft-sel")
            updated = db.get_training_job("job-draft-sel")
            assert updated is not None
            assert updated.status == TrainingJobStatus.FAILED.value
            assert "draft" in (updated.error or "").lower()
        finally:
            db.close()


# ---------------------------------------------------------------------------
# P1-1: Atomic BaselineLifecycle.activate()
# ---------------------------------------------------------------------------


class TestAtomicLifecycleActivate:
    def test_failed_activate_preserves_current_active_baseline(self, tmp_path):
        db = _make_db(tmp_path)
        try:
            lc = BaselineLifecycle(db)
            lc.register_version("cam_01", "default", "v001", image_count=50)
            lc.verify("cam_01", "default", "v001", verified_by="eng")
            lc.activate("cam_01", "default", "v001", user="eng")

            # v002 is still DRAFT
            lc.register_version("cam_01", "default", "v002", image_count=50)

            with pytest.raises(BaselineLifecycleError, match="Invalid transition"):
                lc.activate("cam_01", "default", "v002", user="eng")

            # v001 MUST still be ACTIVE (not retired!)
            v1 = lc.get_version("cam_01", "default", "v001")
            assert v1 is not None and v1.state == BaselineState.ACTIVE
            assert v1.retired_at is None

            # Missing target MUST also leave v001 ACTIVE
            with pytest.raises(BaselineLifecycleError, match="not found"):
                lc.activate("cam_01", "default", "v999", user="eng")
            v1_after = lc.get_version("cam_01", "default", "v001")
            assert v1_after is not None and v1_after.state == BaselineState.ACTIVE

            # Now verify v002 -> atomic switch succeeds
            lc.verify("cam_01", "default", "v002", verified_by="eng")
            activated = lc.activate("cam_01", "default", "v002", user="eng")
            assert activated.state == BaselineState.ACTIVE
            v1_final = lc.get_version("cam_01", "default", "v001")
            assert v1_final is not None and v1_final.state == BaselineState.RETIRED
        finally:
            db.close()


# ---------------------------------------------------------------------------
# P1-2: Multi-epoch callbacks, Dinomaly2 epochs, SSL register_tokens matching
# ---------------------------------------------------------------------------


class TestAnomalibCallbacksAndDinomalyBackbone:
    def test_dinomaly2_trains_multi_epoch_and_monitors_train_loss(self, tmp_path):
        assert MODEL_INFO["dinomaly2"]["epochs"] > 1

        bm = BaselineManager(tmp_path / "baselines")
        trainer = ModelTrainer(bm, tmp_path / "models", tmp_path / "exports")
        train_dir = tmp_path / "train"
        (train_dir / "normal").mkdir(parents=True)

        engine_spy = MagicMock()
        dinomaly_cls = MagicMock(return_value=MagicMock())
        with (
            patch("anomalib.data.Folder", MagicMock(), create=True),
            patch("anomalib.engine.Engine", engine_spy, create=True),
            patch("anomalib.models.Dinomaly", dinomaly_cls, create=True),
            patch("torch.cuda.is_available", return_value=False),
        ):
            trainer._train_anomalib(
                data_dir=train_dir,
                output_dir=tmp_path / "out",
                model_type="dinomaly2",
                image_size=256,
            )

        kwargs = engine_spy.call_args.kwargs
        assert kwargs["max_epochs"] == 30
        callbacks = kwargs["callbacks"]
        monitors = [getattr(cb, "monitor", None) for cb in callbacks if hasattr(cb, "monitor")]
        assert "train_loss" in monitors
        assert "image_AUROC" not in monitors

    def test_dinomaly2_adapts_non_register_ssl_backbone_before_strict_load(self, tmp_path):
        bm = BaselineManager(tmp_path / "baselines")
        trainer = ModelTrainer(bm, tmp_path / "models", tmp_path / "exports")
        train_dir = tmp_path / "train"
        (train_dir / "normal").mkdir(parents=True)

        ckpt = tmp_path / "dinov2_vits14.pth"
        ckpt.write_bytes(b"weights")
        ckpt.with_suffix(".meta.json").write_text(
            json.dumps({
                "backbone_type": "dinov2_vits14",
                "dinomaly_encoder_name": "dinov2reg_vit_small_14",
                "has_register_tokens": False,
            }),
            encoding="utf-8",
        )

        # Fake state_dict without register_tokens (facebookresearch/dinov2 format)
        no_reg_state = {"blocks.0.weight": object()}
        fake_model = MagicMock()
        dinomaly_cls = MagicMock(return_value=fake_model)

        cfg = AnomalyConfig(model_type="dinomaly2", dinomaly_backbone="dinov2_vits14")
        with (
            patch("anomalib.data.Folder", MagicMock(), create=True),
            patch("anomalib.engine.Engine", MagicMock(), create=True),
            patch("anomalib.models.Dinomaly", dinomaly_cls, create=True),
            patch("torch.cuda.is_available", return_value=False),
            patch("torch.load", return_value=no_reg_state),
        ):
            _engine, model = trainer._train_anomalib(
                data_dir=train_dir,
                output_dir=tmp_path / "out",
                model_type="dinomaly2",
                image_size=256,
                anomaly_config=cfg,
                backbone_checkpoint=str(ckpt),
            )

        # Adapted to non-register encoder name so strict=True succeeds
        dinomaly_cls.assert_called_once_with(
            encoder_name="dinov2_vit_small_14",
            target_layers=[2, 5, 8, 11],
        )
        fake_model.model.encoder.load_state_dict.assert_called_once_with(
            no_reg_state, strict=True,
        )
        assert model._argus_dinomaly_kwargs["encoder_name"] == "dinov2_vit_small_14"


# ---------------------------------------------------------------------------
# P1-3: BackboneTrainer NT-Xent loss, filtering, streaming hash, metadata
# ---------------------------------------------------------------------------


class TestBackboneTrainerFixes:
    def test_nt_xent_penalizes_constant_collapse_and_rewards_distinct_pairs(self):
        torch = pytest.importorskip("torch")
        # Collapsed encoder: every sample maps to the same constant vector
        const = torch.ones(8, 16)
        collapsed_loss = float(_nt_xent_loss(const, const, temperature=0.2).item())
        assert collapsed_loss == pytest.approx(math.log(15), rel=1e-3)
        assert collapsed_loss > 2.0

        # Distinct well-aligned pairs (orthogonal basis vectors)
        eye = torch.eye(8)
        aligned_loss = float(_nt_xent_loss(eye, eye, temperature=0.2).item())
        assert aligned_loss < 0.25
        assert aligned_loss < collapsed_loss

    def test_collect_baseline_images_skips_groups_false_positives_and_draft_retired(self, tmp_path):
        db = _make_db(tmp_path)
        try:
            lc = BaselineLifecycle(db)
            baselines = tmp_path / "baselines"
            _write_png(baselines / "_groups" / "grp1" / "default" / "v001" / "g.png")
            _write_png(baselines / "cam_01" / "default" / "false_positives" / "fp.png")
            _write_png(baselines / "cam_01" / "default" / "v001" / "draft.png")
            _write_png(baselines / "cam_01" / "default" / "v002" / "verified.png")
            _write_png(baselines / "cam_01" / "default" / "v003" / "retired.png")

            lc.register_version("cam_01", "default", "v001")
            lc.register_version("cam_01", "default", "v002")
            lc.verify("cam_01", "default", "v002", verified_by="eng")
            lc.register_version("cam_01", "default", "v003")
            lc.verify("cam_01", "default", "v003", verified_by="eng")
            lc.activate("cam_01", "default", "v003", user="eng")
            lc.retire("cam_01", "default", "v003", user="eng")

            collected = _collect_baseline_images(
                ["_groups", "cam_01"], baselines, lifecycle=lc,
            )
            names = [p.name for p in collected]
            assert names == ["verified.png"]
        finally:
            db.close()

    def test_compute_hash_streams_exact_sha256_prefix(self, tmp_path):
        payload = b"argus-backbone-test" * 10000
        f = tmp_path / "blob.pth"
        f.write_bytes(payload)
        assert _compute_hash(f) == hashlib.sha256(payload).hexdigest()[:16]

    def test_backbone_trainer_persists_has_register_tokens(self, tmp_path, monkeypatch):
        torch = pytest.importorskip("torch")
        import torch.nn as nn

        baselines = tmp_path / "baselines" / "cam_01"
        for i in range(52):
            _write_png(baselines / f"img_{i:03d}.png", value=60 + (i % 80))

        class TinyBackbone(nn.Module):
            embed_dim = 16
            n_blocks = 2

            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([nn.Linear(16, 16), nn.Linear(16, 16)])

            def forward(self, x):
                pooled = x.mean(dim=(2, 3))
                pad = torch.zeros(x.shape[0], 16, device=x.device)
                pad[:, :3] = pooled
                return self.blocks[1](self.blocks[0](pad))

        monkeypatch.setattr(torch.hub, "load", lambda *_a, **_k: TinyBackbone())
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        bt = BackboneTrainer(output_dir=tmp_path / "backbones")
        res = bt.train(
            camera_ids=["cam_01"],
            baselines_dir=tmp_path / "baselines",
            backbone_type="dinov2_vits14",
            image_size=32,
            epochs=1,
            batch_size=8,
        )
        assert res.success is True
        meta = json.loads(Path(res.metadata_path).read_text(encoding="utf-8"))
        assert meta["has_register_tokens"] is False

    def test_execute_backbone_excludes_groups_and_passes_lifecycle(self, tmp_path):
        db = _make_db(tmp_path)
        try:
            baselines = tmp_path / "baselines"
            (baselines / "_groups").mkdir(parents=True)
            (baselines / ".hidden").mkdir(parents=True)
            (baselines / "cam_01").mkdir(parents=True)

            captured = {}

            class FakeBackboneTrainer:
                def train(self, camera_ids, baselines_dir, backbone_type, epochs, lr, lifecycle=None):
                    captured["camera_ids"] = camera_ids
                    captured["lifecycle"] = lifecycle
                    return SimpleNamespace(
                        success=True,
                        checkpoint_path=str(tmp_path / "bb.pth"),
                        checkpoint_hash="abc",
                        dataset_hash="def",
                        final_loss=0.5,
                        total_images=100,
                        epochs_completed=1,
                        duration_seconds=1.0,
                        error=None,
                    )

            bm = BaselineManager(baselines)
            trainer = ModelTrainer(bm, tmp_path / "models", tmp_path / "exports")
            executor = TrainingJobExecutor(
                database=db,
                trainer=trainer,
                backbone_trainer=FakeBackboneTrainer(),
                baselines_dir=baselines,
                model_packages_dir=tmp_path / "pkgs",
            )
            job = TrainingJobRecord(
                job_id="job-bb-1",
                job_type=TrainingJobType.SSL_BACKBONE.value,
                trigger_type="manual",
                status=TrainingJobStatus.QUEUED.value,
            )
            db.save_training_job(job)
            executor.execute("job-bb-1")

            assert captured["camera_ids"] == ["cam_01"]
            assert captured["lifecycle"] is executor._lifecycle
        finally:
            db.close()


# ---------------------------------------------------------------------------
# P1-4: TrainingValidator fail-closed exceptions & 0.0 serialization
# ---------------------------------------------------------------------------


class TestTrainingValidatorFixes:
    def test_zero_metric_value_serializes_as_zero_not_none(self):
        report = ValidationReport(
            all_passed=False,
            steps=[
                StepResult(name="synthetic_recall", passed=False, metric_name="Recall", metric_value=0.0, threshold=0.95),
                StepResult(name="historical_replay", passed=True, skipped=True, skip_reason="few alerts"),
                StepResult(name="real_labeled_metrics", passed=False, skipped=False, error="db crash"),
            ],
        )
        d = report.to_dict()
        assert d["steps"][0]["metric_value"] == 0.0
        assert d["steps"][1]["metric_value"] is None
        assert d["steps"][2]["metric_value"] is None
        assert d["steps"][2]["error"] == "db crash"

    def test_step_exceptions_force_all_passed_false(self, tmp_path, monkeypatch):
        val_dir = tmp_path / "val"
        for i in range(6):
            _write_png(val_dir / f"v_{i}.png", value=40)

        class GoodDetector:
            def predict(self, frame):
                score = 0.9 if frame.mean() > 80 else 0.1
                return AnomalyResult(score, None, score >= 0.5, 0.5)

        fake_db = MagicMock()
        fake_db.get_session.side_effect = RuntimeError("sqlite exploded")

        tv = TrainingValidator(database=fake_db, foe_objects_dir=tmp_path / "no_foe")
        monkeypatch.setattr(
            "argus.validation.recall_test.evaluate_real_labeled",
            MagicMock(side_effect=RuntimeError("real eval exploded")),
        )
        report = tv.validate(
            detector=GoodDetector(),
            camera_id="cam_01",
            zone_id="default",
            val_dir=val_dir,
            baseline_dir=val_dir,
            threshold=0.5,
            auroc_threshold=0.5,
        )
        assert report.all_passed is False
        by_name = {s.name: s for s in report.steps}
        assert by_name["historical_replay"].passed is False
        assert by_name["historical_replay"].skipped is False
        assert "sqlite exploded" in by_name["historical_replay"].error
        assert by_name["real_labeled_metrics"].passed is False
        assert by_name["real_labeled_metrics"].skipped is False
        assert "real eval exploded" in by_name["real_labeled_metrics"].error
        assert report.replay is None

    def test_trainer_downgrades_grade_to_f_when_validator_crashes(self, tmp_path, monkeypatch):
        bm = BaselineManager(tmp_path / "baselines")
        v1 = bm.create_new_version("cam_01", "default")
        for i in range(55):
            _write_png(v1 / f"baseline_{i:05d}.png", value=40 + i * 3)
        bm.set_current_version("cam_01", "default", "v001")

        crashing_validator = MagicMock()
        crashing_validator.validate.side_effect = RuntimeError("validator crash")

        trainer = ModelTrainer(
            bm, tmp_path / "models", tmp_path / "exports",
            training_validator=crashing_validator,
        )
        monkeypatch.setattr(trainer, "_validate_baseline_quality", lambda *a, **k: {
            "passed": True, "corruption_rate": 0.0, "near_duplicate_rate": 0.0, "brightness_std": 20.0,
        })
        monkeypatch.setattr(trainer, "_train_anomalib", lambda **kw: (MagicMock(), MagicMock()))

        def fake_export(**kw):
            p = Path(kw["export_path"]) / "model.pt"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"pt")
            return {"actual_format": "torch", "actual_quantization": "fp32", "artifact_path": str(p)}

        monkeypatch.setattr(trainer, "_export_model", fake_export)
        monkeypatch.setattr(trainer, "_validate_output", lambda *a, **k: (
            {"checkpoint_valid": True, "smoke_test_passed": True}, MagicMock(),
        ))
        monkeypatch.setattr(trainer, "_validate_on_val_set", lambda *a, **k: {
            "scores": [0.1] * 10, "mean": 0.1, "std": 0.01, "max": 0.12, "p95": 0.11,
        })
        monkeypatch.setattr(trainer, "_restore_gpu_after_training", lambda: None)

        res = trainer.train("cam_01", "default", export_format="torch", quantization="fp32")
        assert res.status == TrainingStatus.COMPLETE
        assert res.quality_report is not None
        assert res.quality_report.grade == "F"
        assert any("三步验证执行异常" in s for s in res.quality_report.suggestions)


# ---------------------------------------------------------------------------
# P1-5: ModelPackager safe naming + job_executor hyperparams / resolved model_type
# ---------------------------------------------------------------------------


class TestModelPackagerAndExecutorFixes:
    def test_packager_handles_group_camera_id_and_rejects_traversal(self, tmp_path):
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        (model_dir / "model.ckpt").write_bytes(b"ckpt")
        export_dir = tmp_path / "export"
        export_dir.mkdir()
        (export_dir / "model.pt").write_bytes(b"pt")

        packager = ModelPackager()
        pkg = packager.package(
            output_dir=tmp_path / "pkgs",
            model_dir=model_dir,
            export_dir=export_dir,
            camera_id="group:line-01",
            model_type="dinomaly2",
        )
        assert pkg.is_dir()
        assert pkg.name.startswith("group%3Aline-01_dinomaly2_")
        assert packager.verify(pkg) is True
        assert "group:line-01" in (pkg / "model_card.md").read_text(encoding="utf-8")

        with pytest.raises(ValueError, match="camera_id"):
            packager.package(
                output_dir=tmp_path / "pkgs",
                model_dir=model_dir,
                export_dir=export_dir,
                camera_id="../escape",
                model_type="patchcore",
            )
        with pytest.raises(ValueError, match="model_type"):
            packager.package(
                output_dir=tmp_path / "pkgs",
                model_dir=model_dir,
                export_dir=export_dir,
                camera_id="cam_01",
                model_type="..\\evil",
            )

    def test_validate_hyperparameters_rejects_bool_and_non_finite(self):
        errs = validate_hyperparameters({
            "epochs": True,
            "batch_size": False,
            "lr": float("nan"),
            "image_size": True,
        })
        assert any("epochs" in e and "bool" in e for e in errs)
        assert any("batch_size" in e and "bool" in e for e in errs)
        assert any("lr" in e and "finite" in e for e in errs)
        assert any("image_size" in e and "bool" in e for e in errs)

        errs_inf = validate_hyperparameters({"lr": float("inf")})
        assert any("finite" in e for e in errs_inf)

    def test_executor_forwards_resolved_model_type_to_packager(self, tmp_path):
        db = _make_db(tmp_path)
        try:
            export_dir = tmp_path / "exports" / "cam_01" / "default" / "run-1"
            export_dir.mkdir(parents=True)
            artifact = export_dir / "model.pt"
            artifact.write_bytes(b"pt")
            training_dir = tmp_path / "models" / "cam_01" / "default" / "run-1"
            training_dir.mkdir(parents=True)
            (training_dir / "model.ckpt").write_bytes(b"ckpt")

            fake_trainer = MagicMock()
            fake_trainer.train.return_value = SimpleNamespace(
                status=TrainingStatus.COMPLETE,
                model_path=str(artifact),
                calibration_status="skipped",
                model_version_id="ver-1",
                validation_report=None,
                training_dir=str(training_dir),
                export_dir=str(export_dir),
                quality_report=SimpleNamespace(grade="A"),
                val_stats={"mean": 0.1, "p95": 0.2},
                threshold_recommended=0.4,
                duration_seconds=1.2,
                pre_validation=None,
                image_count=50,
                train_count=40,
                val_count=10,
                run_id="run-1",
                actual_export_format="torch",
                actual_quantization="fp32",
            )
            packager_spy = MagicMock()
            packager_spy.package.return_value = tmp_path / "pkgs" / "pkg1"

            executor = TrainingJobExecutor(
                database=db,
                trainer=fake_trainer,
                model_packager=packager_spy,
                model_release_service=MagicMock(),
                baselines_dir=tmp_path / "baselines",
                model_packages_dir=tmp_path / "pkgs",
            )
            job = TrainingJobRecord(
                job_id="job-resolved-mt",
                job_type=TrainingJobType.ANOMALY_HEAD.value,
                camera_id="cam_01",
                zone_id="default",
                model_type=None,
                trigger_type="manual",
                hyperparameters=json.dumps({"model_type": "dinomaly2", "export_format": "torch"}),
                status=TrainingJobStatus.QUEUED.value,
            )
            db.save_training_job(job)
            executor.execute("job-resolved-mt")

            packager_spy.package.assert_called_once()
            assert packager_spy.package.call_args.kwargs["model_type"] == "dinomaly2"
        finally:
            db.close()


# ---------------------------------------------------------------------------
# P1-6: incremental_train, reexport_model, recalibrate_model fixes
# ---------------------------------------------------------------------------


class TestIncrementalReexportRecalibrateFixes:
    def test_incremental_train_respects_torch_cuda_and_immutability(self, tmp_path, monkeypatch):
        db = _make_db(tmp_path)
        try:
            lc = BaselineLifecycle(db)
            bm = BaselineManager(tmp_path / "baselines", lifecycle=lc)
            trainer = ModelTrainer(bm, tmp_path / "models", tmp_path / "exports", lifecycle=lc)

            v1 = bm.create_new_version("cam_01", "default")
            _write_png(v1 / "baseline_00000.png")
            bm.set_current_version("cam_01", "default", "v001")
            sample = _write_png(tmp_path / "al_frame.png")
            entries = [SimpleNamespace(id=1, label="normal", frame_path=str(sample))]

            # 1. ACTIVE baseline must be refused without mutating directory
            lc.verify("cam_01", "default", "v001", verified_by="eng")
            lc.activate("cam_01", "default", "v001", user="eng")
            res_active = trainer.incremental_train("cam_01", "default", labeled_entries=entries)
            assert res_active.status == TrainingStatus.FAILED
            assert not (v1 / "al_al_frame.png").exists()

            # 2. Manifest-backed directory must be refused
            v2 = bm.create_new_version("cam_01", "default")
            bm.set_current_version("cam_01", "default", "v002")
            (v2.parent / "manifest.json").write_text("{}", encoding="utf-8")
            res_manifest = trainer.incremental_train("cam_01", "default", labeled_entries=entries)
            assert res_manifest.status == TrainingStatus.FAILED
            assert not (v2 / "al_al_frame.png").exists()
            (v2.parent / "manifest.json").unlink()

            # 3. Under torch-cuda, incremental_train forwards export_format="torch", quantization="fp32"
            train_spy = MagicMock(return_value=SimpleNamespace(
                status=TrainingStatus.COMPLETE, model_version_id="v-inc", error=None,
            ))
            monkeypatch.setattr(trainer, "train", train_spy)
            cfg = AnomalyConfig(inference_backend="torch-cuda", image_size=(384, 384))
            res_ok = trainer.incremental_train(
                "cam_01", "default", labeled_entries=entries, anomaly_config=cfg,
            )
            assert res_ok.status == TrainingStatus.COMPLETE
            assert train_spy.call_args.kwargs["export_format"] == "torch"
            assert train_spy.call_args.kwargs["quantization"] == "fp32"
            assert train_spy.call_args.kwargs["image_size"] == 384
        finally:
            db.close()

    def test_reexport_enforces_backend_format_and_group_dir_and_manifest_calibration(
        self, tmp_path, monkeypatch
    ):
        models_dir = tmp_path / "models"
        exports_dir = tmp_path / "exports"
        run = new_artifact_run(models_dir, exports_dir, "group:line-1", "default")
        (run.training_dir / "model.ckpt").write_bytes(b"ckpt")
        src_pt = run.export_dir / "model.pt"
        src_pt.write_bytes(b"pt")
        write_artifact_manifest(run, src_pt, model_type="patchcore", calibration_status="skipped")

        bm = BaselineManager(tmp_path / "baselines")
        registry = MagicMock()
        registry.register.return_value = "ver-group"
        trainer = ModelTrainer(bm, models_dir, exports_dir, model_registry=registry)

        # 1. Under torch-cuda, exporting openvino must fail even with < 50 baseline images
        err_res = trainer.reexport_model(
            src_pt,
            export_format="openvino",
            inference_backend="torch-cuda",
        )
        assert err_res["status"] == "error"
        assert "requires torch export" in err_res["error"]

        # 2. Group camera resolves get_group_baseline_dir (not get_baseline_dir)
        group_images = _make_scene_manifest_baseline(
            tmp_path / "scene_group", camera_id="group:line-1", train_count=60, cal_count=55,
        )
        monkeypatch.setattr(bm, "get_group_baseline_dir", lambda gid, zid="default": group_images)
        monkeypatch.setattr(
            bm, "get_baseline_dir",
            MagicMock(side_effect=AssertionError("must use get_group_baseline_dir")),
        )

        def fake_export(**kwargs):
            out = Path(kwargs["export_root"]) / "model.pt"
            out.write_bytes(b"exported")
            return out

        monkeypatch.setitem(
            sys.modules,
            "anomalib.engine",
            SimpleNamespace(Engine=MagicMock(return_value=SimpleNamespace(export=fake_export))),
        )
        monkeypatch.setattr(trainer, "_instantiate_model", lambda *_a, **_k: MagicMock())

        det = MagicMock(_minmax_broken=False)
        det.load.return_value = True
        scored_means: list[float] = []

        def fake_predict(frame):
            scored_means.append(float(frame.mean()))
            return AnomalyResult(0.1 + 0.001 * len(scored_means), None, False, 0.5)

        det.predict.side_effect = fake_predict
        monkeypatch.setattr("argus.anomaly.detector.AnomalibDetector", lambda **_kw: det)

        ok_res = trainer.reexport_model(
            src_pt, export_format="torch", inference_backend="torch-cuda",
        )
        assert ok_res["status"] == "ok"
        # ONLY the 55 calibration images (brightness=200) were scored, 0 train images (brightness=50)!
        assert len(scored_means) == 55
        assert all(m > 150 for m in scored_means)

    def test_recalibrate_supports_normal_subdir_and_manifest_calibration_split(
        self, tmp_path, monkeypatch
    ):
        models_dir = tmp_path / "models"
        exports_dir = tmp_path / "exports"
        run = new_artifact_run(models_dir, exports_dir, "cam_01", "default")
        src_pt = run.export_dir / "model.pt"
        src_pt.write_bytes(b"pt")
        write_artifact_manifest(run, src_pt, model_type="patchcore", calibration_status="skipped")

        bm = BaselineManager(tmp_path / "baselines")
        registry = MagicMock()
        registry.register.return_value = "ver-recal"
        trainer = ModelTrainer(bm, models_dir, exports_dir, model_registry=registry)

        # Mismatched backend vs artifact suffix rejected upfront
        bad_backend = trainer.recalibrate_model(
            src_pt, tmp_path, "cam_01", "default", inference_backend="openvino",
        )
        assert bad_backend["status"] == "error"
        assert "model.xml" in bad_backend["error"]

        # Manifest-backed directory calibrates ONLY on the calibration split
        manifest_images = _make_scene_manifest_baseline(
            tmp_path / "scene_cal", camera_id="cam_01", train_count=60, cal_count=55,
        )
        det = MagicMock(_minmax_broken=False)
        det.load.return_value = True
        scored_means: list[float] = []

        def fake_predict(frame):
            scored_means.append(float(frame.mean()))
            return AnomalyResult(0.1 + 0.001 * len(scored_means), None, False, 0.5)

        det.predict.side_effect = fake_predict
        monkeypatch.setattr("argus.anomaly.detector.AnomalibDetector", lambda **_kw: det)

        res = trainer.recalibrate_model(
            src_pt, manifest_images, "cam_01", "default", inference_backend="torch-cuda",
        )
        assert res["status"] == "ok"
        assert res["n_samples"] == 55
        assert all(m > 150 for m in scored_means)

        # Also supports baseline_dir/normal subdirectory
        normal_root = tmp_path / "normal_root"
        for i in range(52):
            _write_png(normal_root / "normal" / f"img_{i:03d}.png", value=120)
        scored_means.clear()
        res_normal = trainer.recalibrate_model(
            src_pt, normal_root, "cam_01", "default", inference_backend="torch-cuda",
        )
        assert res_normal["status"] == "ok"
        assert res_normal["n_samples"] == 52


# ---------------------------------------------------------------------------
# P1-7: metrics.py finite/binary validation & uncalibrated FPR threshold
# ---------------------------------------------------------------------------


class TestMetricsFixes:
    @pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf")])
    def test_metrics_reject_non_finite_scores(self, bad_score):
        y_true = np.array([0, 1, 0, 1])
        y_scores = np.array([0.1, bad_score, 0.2, 0.8])
        with pytest.raises(ValueError, match="non-finite"):
            compute_auroc(y_true, y_scores)
        with pytest.raises(ValueError, match="non-finite"):
            compute_pr_curve(y_true, y_scores)
        with pytest.raises(ValueError, match="non-finite"):
            compute_pr_auc(y_true, y_scores)
        with pytest.raises(ValueError, match="non-finite"):
            compute_precision_recall_f1(y_true, y_scores, 0.5)
        with pytest.raises(ValueError, match="non-finite"):
            find_optimal_threshold(y_true, y_scores, target="f1")
        with pytest.raises(ValueError, match="non-finite"):
            evaluate_at_threshold(y_true, y_scores, 0.5)

    @pytest.mark.parametrize("bad_labels", [[0, 2, 1], [0, -1, 1], [0.0, 0.5, 1.0]])
    def test_metrics_reject_non_binary_labels(self, bad_labels):
        y_scores = np.array([0.1, 0.5, 0.9])
        with pytest.raises(ValueError, match="binary"):
            compute_auroc(np.array(bad_labels), y_scores)
        with pytest.raises(ValueError, match="binary"):
            compute_pr_curve(np.array(bad_labels), y_scores)
        with pytest.raises(ValueError, match="binary"):
            evaluate_at_threshold(np.array(bad_labels), y_scores, 0.5)

    def test_metrics_reject_length_mismatch_and_non_finite_threshold(self):
        with pytest.raises(ValueError, match="same length"):
            compute_auroc(np.array([0, 1]), np.array([0.1, 0.2, 0.3]))
        with pytest.raises(ValueError, match="finite"):
            compute_precision_recall_f1(np.array([0, 1]), np.array([0.1, 0.9]), float("nan"))

    def test_find_optimal_threshold_fpr_handles_uncalibrated_scores_above_one(self):
        # All scores > 1.0; negative has the highest score (5.0), so every
        # candidate violates fpr_0.01 (1/2 = 0.5 > 0.01). Threshold must exceed
        # max score (5.0) to achieve FPR = 0.0, NOT fall back to 1.0 (FPR = 1.0).
        y_true = np.array([0, 0, 1, 1])
        y_scores = np.array([2.0, 5.0, 3.0, 4.0])
        t = find_optimal_threshold(y_true, y_scores, target="fpr_0.01")
        assert t > 5.0
        res = compute_precision_recall_f1(y_true, y_scores, t)
        assert res["confusion_matrix"]["fp"] == 0
