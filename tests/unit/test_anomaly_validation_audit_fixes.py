"""Regression tests for all 11 verified bug groups across anomaly/validation/scripts."""

from __future__ import annotations

import builtins
import concurrent.futures
import json
import random
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from argus.anomaly.backbone_manager import BackboneManager, HeadDetector
from argus.anomaly.backbone_trainer import BackboneTrainer
from argus.anomaly.detector import AnomalibDetector, AnomalyResult, MultiScaleDetector
from argus.anomaly.drift import DriftDetector
from argus.anomaly.ensemble import DetectorEnsemble, EnsembleConfig
from argus.anomaly.metrics import compute_pr_auc, compute_pr_curve
from argus.anomaly.model_compare import ModelComparator
from argus.anomaly.persistent_change import PersistentChangeScorer
from argus.anomaly.plume import PlumeHead
from argus.anomaly.quality import OutputValidator, PostTrainingValidator
from argus.anomaly.shadow_runner import ShadowRunner
from argus.anomaly.trainer import ModelTrainer, _annotate_calibration_topology
from argus.anomaly.training_validator import TrainingValidator, _compute_auroc
from argus.anomaly.water_leak import WaterLeakHead
from argus.storage.models import Base, ShadowInferenceLog
from argus.validation.recall_test import (
    evaluate_metrics,
    evaluate_real_labeled,
    evaluate_recall,
)
from argus.validation.strict_video_decoder import StrictDecodeError, StrictVideoDecoder
from argus.validation.synthetic import (
    _extract_mask,
    _random_perspective_transform,
    generate_synthetic,
)
from argus.validation.video_eval import _extract_score, evaluate_video


def _make_session_factory():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)


def _write_png(path: Path, value: int = 128, size: tuple[int, int] = (32, 32)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return path


# ---------------------------------------------------------------------------
# 1. ShadowRunner failed load caching + detection_failed logged as 0.0
# ---------------------------------------------------------------------------


class TestShadowRunnerFixes:
    def test_failed_load_does_not_cache_unloaded_detector(self, monkeypatch):
        session_factory = _make_session_factory()
        created: list[MagicMock] = []

        def fake_detector_cls(**_kwargs):
            det = MagicMock()
            det.load.return_value = False
            created.append(det)
            return det

        monkeypatch.setattr("argus.anomaly.detector.AnomalibDetector", fake_detector_cls)

        runner = ShadowRunner(
            shadow_model_path=Path("/fake/model.pt"),
            shadow_version_id="shadow-v1",
            production_version_id="prod-v1",
            camera_id="cam-01",
            session_factory=session_factory,
            sample_rate=1,
        )
        runner._retry_cooldown_frames = 5

        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        for _ in range(4):
            runner.run_shadow(frame, production_score=0.2)

        assert runner._detector is None
        assert len(created) == 1  # Cooldown respected; no retry yet
        created[0].predict.assert_not_called()

    def test_detection_failed_and_nan_not_logged_as_zero(self):
        session_factory = _make_session_factory()
        det = MagicMock()
        det.predict.side_effect = [
            AnomalyResult(
                anomaly_score=0.0,
                anomaly_map=None,
                is_anomalous=False,
                threshold=0.5,
                detection_failed=True,
            ),
            AnomalyResult(
                anomaly_score=float("nan"),
                anomaly_map=None,
                is_anomalous=False,
                threshold=0.5,
                detection_failed=False,
            ),
            None,
        ]

        runner = ShadowRunner(
            shadow_model_path=Path("/fake/model.pt"),
            shadow_version_id="shadow-v1",
            production_version_id="prod-v1",
            camera_id="cam-01",
            session_factory=session_factory,
            sample_rate=1,
        )
        runner._detector = det

        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        for _ in range(3):
            runner.run_shadow(frame, production_score=0.2)

        runner.flush()
        assert runner.inference_failures == 3
        with session_factory() as session:
            assert session.query(ShadowInferenceLog).count() == 0


# ---------------------------------------------------------------------------
# 2. Strict GPU/Backend policy in AnomalibDetector & DetectorEnsemble
# ---------------------------------------------------------------------------


class TestStrictBackendPolicy:
    def test_unloaded_strict_detector_never_falls_back_to_ssim(self, monkeypatch):
        detector = AnomalibDetector(
            model_path=Path("/missing/model.pt"),
            inference_backend="torch-cuda",
            camera_id="cam-01",
        )
        ssim_spy = MagicMock()
        monkeypatch.setattr(detector, "_predict_ssim_fallback", ssim_spy)

        result = detector.predict(np.zeros((32, 32, 3), dtype=np.uint8))

        ssim_spy.assert_not_called()
        assert result.detection_failed is True
        assert detector.status.consecutive_failures == 1

    def test_ensemble_forwards_backend_and_excludes_failed_loads(self):
        good = MagicMock()
        good.load.return_value = True
        good.predict.return_value = AnomalyResult(
            anomaly_score=0.6, anomaly_map=None, is_anomalous=False, threshold=0.7
        )
        bad = MagicMock()
        bad.load.return_value = False

        with patch("argus.anomaly.ensemble.AnomalibDetector", side_effect=[good, bad]) as cls:
            cfg = EnsembleConfig(
                model_paths=["good.pt", "bad.pt"],
                method="mean",
                inference_backend="auto",
            )
            ens = DetectorEnsemble(cfg)
            assert ens.load() is True
            assert ens.model_count == 1
            assert all(
                call.kwargs["inference_backend"] == "auto"
                for call in cls.call_args_list
            )
            res = ens.predict(np.zeros((32, 32, 3), dtype=np.uint8))
            assert res.detection_failed is False
            assert res.anomaly_score == pytest.approx(0.6)

    def test_ensemble_strict_backend_propagates_load_failure(self):
        bad = MagicMock()
        bad.load.return_value = False
        with patch("argus.anomaly.ensemble.AnomalibDetector", return_value=bad):
            cfg = EnsembleConfig(
                model_paths=["bad.pt"],
                inference_backend="torch-cuda",
            )
            ens = DetectorEnsemble(cfg)
            with pytest.raises(RuntimeError, match="torch-cuda"):
                ens.load()

    def test_ensemble_excludes_detection_failed_and_marks_failed_when_all_fail(self):
        ok_res = AnomalyResult(
            anomaly_score=0.8, anomaly_map=None, is_anomalous=True, threshold=0.7
        )
        fail_res = AnomalyResult(
            anomaly_score=0.0,
            anomaly_map=None,
            is_anomalous=False,
            threshold=0.7,
            detection_failed=True,
        )
        d1, d2 = MagicMock(), MagicMock()
        d1.predict.return_value = ok_res
        d2.predict.return_value = fail_res

        cfg = EnsembleConfig(model_paths=["a.pt", "b.pt"], method="mean")
        ens = DetectorEnsemble(cfg)
        ens._detectors = [d1, d2]
        ens._loaded = True

        res = ens.predict(np.zeros((32, 32, 3), dtype=np.uint8))
        assert res.detection_failed is False
        assert res.anomaly_score == pytest.approx(0.8)
        assert res.individual_scores == [pytest.approx(0.8)]

        # When all detectors fail, detection_failed=True
        d1.predict.return_value = fail_res
        res_all_fail = ens.predict(np.zeros((32, 32, 3), dtype=np.uint8))
        assert res_all_fail.detection_failed is True

    def test_ensemble_non_square_heatmap_shape_and_bayesian_prior_bounds(self):
        hmap = np.full((64, 64), 0.5, dtype=np.float32)
        d1 = MagicMock()
        d1.predict.return_value = AnomalyResult(
            anomaly_score=0.4, anomaly_map=hmap, is_anomalous=False, threshold=0.7
        )

        # Non-square image_size=(width=320, height=180) -> heatmap shape (180, 320)
        cfg = EnsembleConfig(
            model_paths=["a.pt"],
            method="bayesian",
            image_size=(320, 180),
            bayesian_prior=0.0,  # would crash math.log(0) without clamping
        )
        ens = DetectorEnsemble(cfg)
        ens._detectors = [d1]
        ens._loaded = True
        res = ens.predict(np.zeros((180, 320, 3), dtype=np.uint8))
        assert res.anomaly_map is not None
        assert res.anomaly_map.shape == (180, 320)
        assert np.isfinite(res.anomaly_score)

        cfg.bayesian_prior = 1.0  # would crash math.log(1 - 1) without clamping
        res2 = ens.predict(np.zeros((180, 320, 3), dtype=np.uint8))
        assert np.isfinite(res2.anomaly_score)

    def test_ensemble_dynamic_weights_thread_safe_and_does_not_mutate_config(self):
        original_weights = [0.6, 0.4]
        cfg = EnsembleConfig(
            model_paths=["a.pt", "b.pt"],
            method="weighted",
            weights=list(original_weights),
            dynamic_fpr_weighting=True,
        )
        d1, d2 = MagicMock(), MagicMock()
        d1.predict.return_value = AnomalyResult(
            anomaly_score=0.8, anomaly_map=None, is_anomalous=True, threshold=0.7
        )
        d2.predict.return_value = AnomalyResult(
            anomaly_score=0.2, anomaly_map=None, is_anomalous=False, threshold=0.7
        )
        ens = DetectorEnsemble(cfg)
        ens._detectors = [d1, d2]
        ens._model_fprs = [0.5, 0.5]
        ens._loaded = True
        frame = np.zeros((32, 32, 3), dtype=np.uint8)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = [f.result() for f in [pool.submit(ens.predict, frame) for _ in range(24)]]

        assert all(not r.detection_failed and np.isfinite(r.anomaly_score) for r in results)
        assert cfg.weights == original_weights


# ---------------------------------------------------------------------------
# 3. MultiScaleDetector calibration multiple-testing mismatch
# ---------------------------------------------------------------------------


class TestMultiScaleCalibrationFix:
    def _make_calibrated_base(self, *, topology: dict[str, object]) -> AnomalibDetector:
        det = AnomalibDetector(threshold=0.7, image_size=(16, 16))
        det._loaded = True
        det._engine = SimpleNamespace(
            predict=lambda _rgb: SimpleNamespace(
                pred_score=np.array([0.4], dtype=np.float32),
                anomaly_map=np.zeros((16, 16), dtype=np.float32),
            )
        )
        # 10 calibration scores: 9 below 0.4 -> 1 - p_value = 0.9 if calibrated
        det._calibration_scores = np.linspace(0.05, 0.45, 10)
        det._calibration_n = 10
        det._calibration_topology = topology
        return det

    def test_full_frame_calibration_not_applied_per_tile_on_multiscale(self):
        base = self._make_calibrated_base(
            topology={"multiscale": False, "tile_size": None, "pyramid_mode": False}
        )
        # Single-scale call applies calibration -> ~0.8
        single_cal = base.predict(np.zeros((32, 32, 3), dtype=np.uint8), apply_calibration=True)
        single_raw = base.predict(np.zeros((32, 32, 3), dtype=np.uint8), apply_calibration=False)
        assert single_cal.anomaly_score == pytest.approx(0.8)
        assert single_raw.anomaly_score == pytest.approx(0.4)

        ms = MultiScaleDetector(base, tile_size=64, tile_overlap=0.25)
        res = ms.predict(np.zeros((128, 128, 3), dtype=np.uint8))
        # Mismatched full-frame calibration must NOT inflate score to 0.8
        assert res.anomaly_score == pytest.approx(0.4)
        assert ms._calibration_mismatch_warned is True

    def test_matching_multiscale_calibration_applied_once(self):
        base = self._make_calibrated_base(
            topology={"multiscale": True, "tile_size": 64, "pyramid_mode": False}
        )
        apply_spy = MagicMock(wraps=base._apply_calibration)
        base._apply_calibration = apply_spy

        ms = MultiScaleDetector(base, tile_size=64, tile_overlap=0.25)
        res = ms.predict(np.zeros((128, 128, 3), dtype=np.uint8))

        apply_spy.assert_called_once()
        assert res.raw_score == pytest.approx(0.4)
        assert res.anomaly_score == pytest.approx(0.8)

    def test_annotate_calibration_topology_records_fields(self, tmp_path):
        cal_path = tmp_path / "calibration.json"
        cal_path.write_text(json.dumps({"sorted_scores": [0.1, 0.2]}), encoding="utf-8")

        base = AnomalibDetector(threshold=0.7)
        ms = MultiScaleDetector(base, tile_size=512, pyramid_mode=True)
        _annotate_calibration_topology(cal_path, detector=ms)

        data = json.loads(cal_path.read_text(encoding="utf-8"))
        assert data["multiscale"] is True
        assert data["tile_size"] == 512
        assert data["pyramid_mode"] is True
        assert data["topology"] == {
            "multiscale": True,
            "tile_size": 512,
            "pyramid_mode": True,
        }


# ---------------------------------------------------------------------------
# 4. Constant-score AUROC / PR-AUC & detection_failed rejection
# ---------------------------------------------------------------------------


class TestConstantScoreMetricsAndRejection:
    def test_constant_score_auroc_is_half(self):
        assert _compute_auroc(np.full(10, 0.5), np.full(10, 0.5)) == pytest.approx(0.5)

    def test_constant_score_pr_auc_is_prevalence_not_one(self):
        # 20% positives, 80% negatives, all scoring 0.5
        y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        y_scores = np.full(10, 0.5)
        curve = compute_pr_curve(y_true, y_scores)
        assert len(curve["thresholds"]) == 2  # anchor + single collapsed threshold
        assert compute_pr_auc(y_true, y_scores) == pytest.approx(0.2)

    def test_training_validator_and_recall_reject_detection_failed_and_nan(self, tmp_path):
        img_a = _write_png(tmp_path / "synthetic_00001.png")
        img_b = _write_png(tmp_path / "synthetic_00002.png")
        img_c = _write_png(tmp_path / "synthetic_00003.png")
        _write_png(tmp_path / "masks" / "synthetic_00001_mask.png")
        _write_png(tmp_path / "masks" / "synthetic_00002_mask.png")
        _write_png(tmp_path / "masks" / "synthetic_00003_mask.png")

        det = MagicMock()
        det.predict.side_effect = [
            AnomalyResult(0.0, None, False, 0.5, detection_failed=True),
            AnomalyResult(float("nan"), None, False, 0.5, detection_failed=False),
            AnomalyResult(0.9, None, True, 0.5, detection_failed=False),
        ]
        scores = TrainingValidator._score_images(det, [img_a, img_b, img_c])
        assert scores == [pytest.approx(0.9)]

        det.predict.side_effect = [
            AnomalyResult(0.0, None, False, 0.5, detection_failed=True),
            AnomalyResult(float("inf"), None, False, 0.5, detection_failed=False),
            AnomalyResult(0.9, None, True, 0.5, detection_failed=False),
        ]
        rec = evaluate_recall(det, tmp_path, threshold=0.5)
        assert rec["total"] == 1
        assert rec["tp"] == 1
        assert rec["fn"] == 0
        assert rec["recall"] == pytest.approx(1.0)
        assert rec["failed_prediction_count"] == 2


# ---------------------------------------------------------------------------
# 5. Real-labeled feedback directory alignment (FeedbackManager -> recall_test)
# ---------------------------------------------------------------------------


class TestFeedbackToRealLabeledIntegration:
    def test_feedback_manager_fp_read_by_evaluate_real_labeled(self, tmp_path):
        from argus.alerts.feedback import FeedbackManager
        from argus.config.schema import FeedbackConfig
        from argus.storage.database import Database
        from argus.storage.models import FeedbackType

        data_root = tmp_path / "data"
        db = Database(database_url=f"sqlite:///{tmp_path / 'fb.db'}")
        db.initialize()
        try:
            fb_mgr = FeedbackManager(
                database=db,
                baselines_dir=data_root / "baselines",
                alerts_dir=data_root / "alerts",
                config=FeedbackConfig(
                    validation_dir=data_root / "validation",
                    auto_baseline_on_fp=True,
                    auto_validation_on_confirmed=True,
                ),
            )
            snap_dir = tmp_path / "snaps"
            for i in range(10):
                fp_snap = _write_png(snap_dir / f"fp_{i}.png", value=40)
                pos_snap = _write_png(snap_dir / f"pos_{i}.png", value=220)
                fb_mgr.submit_feedback(
                    alert_id=f"alert-fp-{i}",
                    feedback_type=FeedbackType.FALSE_POSITIVE,
                    camera_id="cam_01",
                    zone_id="zone_a",
                    snapshot_path=str(fp_snap),
                )
                fb_mgr.submit_feedback(
                    alert_id=f"alert-pos-{i}",
                    feedback_type=FeedbackType.CONFIRMED,
                    camera_id="cam_01",
                    zone_id="zone_a",
                    snapshot_path=str(pos_snap),
                )
        finally:
            db.close()

        class BrightnessDetector:
            def predict(self, frame):
                score = float(frame.mean() / 255.0)
                return AnomalyResult(score, None, score >= 0.5, 0.5)

        # Zone-specific lookup matches FeedbackManager's baselines/{cam}/{zone}/false_positives
        res_zone = evaluate_real_labeled(
            BrightnessDetector(),
            camera_id="cam_01",
            data_root=data_root,
            threshold=0.5,
            zone_id="zone_a",
        )
        assert res_zone is not None
        assert res_zone["n_positive"] == 10
        assert res_zone["n_negative"] == 10
        assert res_zone["f1"] == pytest.approx(1.0)
        assert res_zone["auroc"] == pytest.approx(1.0)

        # zone_id=None aggregates across all zones PLUS legacy baselines/{cam}/false_positives
        _write_png(data_root / "baselines" / "cam_01" / "false_positives" / "legacy.png", value=30)
        res_all = evaluate_real_labeled(
            BrightnessDetector(),
            camera_id="cam_01",
            data_root=data_root,
            threshold=0.5,
            zone_id=None,
        )
        assert res_all is not None
        assert res_all["n_negative"] == 11
        assert res_all["unreadable_count"] == 0
        assert res_all["failed_prediction_count"] == 0

    def test_evaluate_metrics_tracks_unreadable_and_failed(self, tmp_path):
        pos_dir = tmp_path / "pos"
        neg_dir = tmp_path / "neg"
        for i in range(3):
            _write_png(pos_dir / f"p{i}.png", value=200)
            _write_png(neg_dir / f"n{i}.png", value=50)
        (pos_dir / "corrupt.png").write_bytes(b"not-a-png")

        calls = {"n": 0}

        class FlakyDetector:
            def predict(self, frame):
                calls["n"] += 1
                if calls["n"] == 1:
                    return AnomalyResult(0.0, None, False, 0.5, detection_failed=True)
                s = float(frame.mean() / 255.0)
                return AnomalyResult(s, None, s >= 0.5, 0.5)

        res = evaluate_metrics(
            FlakyDetector(),
            positive_dir=pos_dir,
            negative_dir=neg_dir,
            threshold=0.5,
            min_samples_per_class=2,
        )
        assert res is not None
        assert res["unreadable_count"] == 1
        assert res["failed_prediction_count"] == 1
        assert res["n_positive"] == 2
        assert res["n_negative"] == 3


# ---------------------------------------------------------------------------
# 7. CLI scripts (export_model.py & train_model.py)
# ---------------------------------------------------------------------------


class TestCliScripts:
    def test_export_script_routes_through_static_exporter(self, tmp_path, monkeypatch):
        from scripts.export_model import export_checkpoint

        ckpt = tmp_path / "weights.ckpt"
        ckpt.write_bytes(b"fake ckpt")
        out_dir = tmp_path / "out"

        fake_engine = MagicMock()

        def fake_engine_export(**kwargs):
            xml = Path(kwargs["export_root"]) / "model.xml"
            xml.write_text("<net/>", encoding="utf-8")
            xml.with_suffix(".bin").write_bytes(b"weights")
            return xml

        fake_engine.export.side_effect = fake_engine_export
        static_guard = MagicMock()
        monkeypatch.setattr("argus.anomaly._trainer_export.assert_openvino_static", static_guard)
        monkeypatch.setattr(ModelTrainer, "_instantiate_model", lambda *_a, **_k: MagicMock())
        monkeypatch.setitem(
            sys.modules,
            "anomalib.engine",
            SimpleNamespace(Engine=MagicMock(return_value=fake_engine)),
        )

        res = export_checkpoint(ckpt, out_dir, export_format="openvino", image_size=384)

        assert res["actual_format"] == "openvino"
        export_kwargs = fake_engine.export.call_args.kwargs
        assert export_kwargs["ckpt_path"] == str(ckpt)
        assert export_kwargs["input_size"] == (384, 384)
        assert export_kwargs["onnx_kwargs"] == {"dynamo": False, "dynamic_axes": {}}
        static_guard.assert_called_once_with(out_dir)

    def test_train_script_uses_70_epochs_for_efficient_ad_and_static_export(
        self, tmp_path, monkeypatch
    ):
        from scripts.train_model import train_and_export

        data_dir = tmp_path / "cam_01"
        for i in range(12):
            _write_png(data_dir / f"img_{i:02d}.png")
        out_dir = tmp_path / "out"

        fake_engine = MagicMock()
        engine_cls = MagicMock(return_value=fake_engine)
        folder_cls = MagicMock()
        export_spy = MagicMock(
            return_value={
                "actual_format": "openvino",
                "actual_quantization": "fp16",
                "artifact_path": str(out_dir / "model.xml"),
            }
        )

        monkeypatch.setattr("scripts.train_model.export_model", export_spy)
        monkeypatch.setattr(ModelTrainer, "_instantiate_model", lambda *_a, **_k: MagicMock())
        monkeypatch.setitem(sys.modules, "anomalib.data", SimpleNamespace(Folder=folder_cls))
        monkeypatch.setitem(sys.modules, "anomalib.engine", SimpleNamespace(Engine=engine_cls))

        summary = train_and_export(
            data_dir,
            out_dir,
            model_type="efficient_ad",
            image_size=320,
            export_format="openvino",
        )

        assert summary["max_epochs"] == 70
        assert engine_cls.call_args.kwargs["max_epochs"] == 70
        assert "augmentations" in folder_cls.call_args.kwargs
        export_spy.assert_called_once()
        assert export_spy.call_args.kwargs["image_size"] == 320
        assert export_spy.call_args.kwargs["export_format"] == "openvino"


# ---------------------------------------------------------------------------
# 8. BackboneManager / HeadDetector / BackboneTrainer alignment
# ---------------------------------------------------------------------------


class TestBackboneManagerAndTrainerFixes:
    def test_backbone_manager_loads_state_dict_safely_and_rejects_non_module(self, tmp_path):
        BackboneManager.reset()
        original_torch = sys.modules.get("torch")
        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = False
        reconstructed = MagicMock(name="dinov2_module")
        reconstructed.to.return_value = reconstructed
        fake_torch.hub.load.return_value = reconstructed
        sys.modules["torch"] = fake_torch
        try:
            ckpt = tmp_path / "dinov2_vitb14_test.pth"
            ckpt.write_bytes(b"state_dict")
            ckpt.with_suffix(".meta.json").write_text(
                json.dumps({"backbone_type": "dinov2_vitb14"}), encoding="utf-8"
            )

            # OrderedDict state_dict must reconstruct module cleanly (not AttributeError)
            state = OrderedDict([("blocks.0.weight", MagicMock())])
            fake_torch.load.return_value = state
            mgr = BackboneManager.get_instance()
            assert mgr.load(ckpt, "dinov2_vitb14-v1") is True
            assert fake_torch.load.call_args.kwargs["weights_only"] is True
            reconstructed.load_state_dict.assert_called_once_with(state, strict=True)
            reconstructed.eval.assert_called_once()

            # Metadata architecture mismatch rejected cleanly
            assert mgr.load(ckpt, "dinov2_vitl14-v2") is False

            # Arbitrary non-module object rejected cleanly
            fake_torch.load.return_value = ["not", "a", "module"]
            assert mgr.load(ckpt, "dinov2_vitb14-v1") is False
        finally:
            BackboneManager.reset()
            if original_torch is not None:
                sys.modules["torch"] = original_torch
            else:
                sys.modules.pop("torch", None)

    def test_head_detector_hot_reload_moves_to_device_eval_and_marks_loaded(self, tmp_path):
        BackboneManager.reset()
        original_torch = sys.modules.get("torch")
        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = False
        new_head = MagicMock(name="new_head")
        new_head.to.return_value = new_head
        fake_torch.load.return_value = new_head
        sys.modules["torch"] = fake_torch
        try:
            mgr = BackboneManager.get_instance()
            mgr._backbone_version = "dinov2_vitb14-v1"
            mgr._loaded = True

            head_path = tmp_path / "head.pt"
            head_path.write_bytes(b"weights")
            head = HeadDetector(
                head_path=head_path,
                camera_id="cam-01",
                backbone_ref="dinov2_vitb14-v1",
                device="cpu",
            )
            assert head.is_loaded is False
            assert head.hot_reload(head_path) is True
            assert head.is_loaded is True
            assert fake_torch.load.call_args.kwargs["weights_only"] is True
            new_head.to.assert_called_once_with("cpu")
            new_head.eval.assert_called_once()
        finally:
            BackboneManager.reset()
            if original_torch is not None:
                sys.modules["torch"] = original_torch
            else:
                sys.modules.pop("torch", None)

    def test_backbone_trainer_persists_architecture_metadata(self, tmp_path, monkeypatch):
        import torch
        import torch.nn as nn

        baselines = tmp_path / "baselines" / "cam_01"
        for i in range(55):
            _write_png(baselines / f"img_{i:03d}.png", value=100 + (i % 50))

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
        assert res.metadata_path is not None
        meta = json.loads(Path(res.metadata_path).read_text(encoding="utf-8"))
        assert meta["backbone_type"] == "dinov2_vits14"
        assert meta["dinomaly_encoder_name"] == "dinov2reg_vit_small_14"
        assert meta["image_size"] == 32


# ---------------------------------------------------------------------------
# 9. ModelComparator / PostTrainingValidator / OutputValidator / ModelTrainer
# ---------------------------------------------------------------------------


class TestBrokenModelRejectionAndMetadata:
    def test_model_comparator_rejects_failed_load_and_detection_failed(self, tmp_path):
        _write_png(tmp_path / "val_0.png")
        comp = ModelComparator()

        bad_load = MagicMock()
        bad_load.load.return_value = False
        with patch("argus.anomaly.model_compare.AnomalibDetector", return_value=bad_load):
            with pytest.raises(RuntimeError, match="Failed to load"):
                comp.compare(Path("a.pt"), Path("b.pt"), tmp_path)

        bad_pred = MagicMock()
        bad_pred.load.return_value = True
        bad_pred.predict.return_value = AnomalyResult(0.0, None, False, 0.7, detection_failed=True)
        with patch("argus.anomaly.model_compare.AnomalibDetector", return_value=bad_pred):
            with pytest.raises(RuntimeError, match="inference failed"):
                comp.compare(Path("a.pt"), Path("b.pt"), tmp_path)

    def test_model_comparator_pick_winner_symmetric_when_b_is_zero(self):
        comp = ModelComparator()
        winner, reason = comp._pick_winner(
            stats_a={"max": 0.6, "mean": 0.3, "std": 0.1, "p95": 0.55},
            stats_b={"max": 0.0, "mean": 0.0, "std": 0.0, "p95": 0.0},
            latency_a=1.0,
            latency_b=100.0,
        )
        assert winner == "B"
        assert "max score" in reason.lower()

    def test_post_training_validator_rejects_failed_load_and_failed_predict(self, tmp_path):
        val_dir = tmp_path / "val"
        _write_png(val_dir / "img.png")
        model_path = tmp_path / "model.pt"
        model_path.write_bytes(b"pt")
        validator = PostTrainingValidator()

        bad_load = MagicMock()
        bad_load.load.return_value = False
        with patch("argus.anomaly.detector.AnomalibDetector", return_value=bad_load):
            with pytest.raises(RuntimeError, match="Failed to load"):
                validator.validate_model(model_path, val_dir)

        bad_pred = MagicMock()
        bad_pred.load.return_value = True
        bad_pred.predict.return_value = AnomalyResult(0.0, None, False, 0.7, detection_failed=True)
        with patch("argus.anomaly.detector.AnomalibDetector", return_value=bad_pred):
            with pytest.raises(RuntimeError, match="inference failed"):
                validator.validate_model(model_path, val_dir)

    def test_output_validator_marks_load_failure_as_error(self, tmp_path):
        (tmp_path / "model.pt").write_bytes(b"nonempty")
        bad_load = MagicMock()
        bad_load.load.return_value = False
        with patch("argus.anomaly.detector.AnomalibDetector", return_value=bad_load):
            res = OutputValidator().validate_output(tmp_path)
        assert res.valid is False
        assert any("returned False" in e for e in res.errors)

    def test_trainer_instantiate_dinomaly_never_substitutes_patchcore(self, monkeypatch):
        real_import = builtins.__import__

        def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "anomalib.models" and fromlist and "Dinomaly" in fromlist:
                raise ImportError("Dinomaly unavailable")
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", blocked_import)
        with pytest.raises(ImportError, match="Dinomaly"):
            ModelTrainer._instantiate_model("dinomaly2")

    def test_trainer_compare_models_rejects_detection_failed_and_forwards_args(
        self, tmp_path, monkeypatch
    ):
        val_dir = tmp_path / "val"
        _write_png(val_dir / "img.png")
        det_a = MagicMock()
        det_a.load.return_value = True
        det_a.predict.return_value = AnomalyResult(0.2, None, False, 0.5)
        det_b = MagicMock()
        det_b.load.return_value = True
        det_b.predict.return_value = AnomalyResult(0.0, None, False, 0.5, detection_failed=True)
        factory = MagicMock(side_effect=[det_a, det_b])
        monkeypatch.setattr("argus.anomaly.detector.AnomalibDetector", factory)

        trainer = ModelTrainer(MagicMock(), tmp_path / "m", tmp_path / "e")
        with pytest.raises(RuntimeError, match="detection_failed"):
            trainer.compare_models(
                tmp_path / "a.pt",
                tmp_path / "b.pt",
                val_dir,
                image_size=384,
                inference_backend="torch-cuda",
            )
        assert factory.call_args_list[0].kwargs["image_size"] == (384, 384)
        assert factory.call_args_list[0].kwargs["inference_backend"] == "torch-cuda"

    def test_detector_infers_image_size_from_parent_metadata(self, tmp_path):
        export_root = tmp_path / "run-1"
        model_pt = export_root / "weights" / "torch" / "model.pt"
        model_pt.parent.mkdir(parents=True)
        model_pt.write_bytes(b"pt")
        (export_root / "metadata.json").write_text(
            json.dumps({"image_size": [384, 384]}), encoding="utf-8"
        )
        det = AnomalibDetector(model_path=model_pt)
        assert det._infer_model_image_size(model_pt) == (384, 384)


# ---------------------------------------------------------------------------
# 10. calibrate_raw_scores pre_processor & hot_reload_with_warmup fixes
# ---------------------------------------------------------------------------


class TestCalibrationPreprocessorAndWarmup:
    def test_calibrate_raw_scores_applies_pre_processor(self, tmp_path):
        torch = pytest.importorskip("torch")
        baseline = tmp_path / "baseline"
        for i in range(4):
            _write_png(baseline / f"img_{i}.png", value=100 + i * 10)

        pre_calls = []

        def pre_processor(tensor):
            pre_calls.append(tuple(tensor.shape))
            return tensor * 2.0

        class FakeInner:
            def __call__(self, tensor):
                return SimpleNamespace(pred_score=torch.tensor([float(tensor.mean().item() * 50)]))

        det = AnomalibDetector(threshold=0.5, image_size=(16, 16))
        det._loaded = True
        det._minmax_broken = True
        det._engine = SimpleNamespace(
            model=SimpleNamespace(model=FakeInner(), pre_processor=pre_processor)
        )
        det.calibrate_raw_scores(baseline)
        assert len(pre_calls) == 4
        assert pre_calls[0] == (1, 3, 16, 16)

    def test_hot_reload_with_warmup_rejects_ckpt_updates_size_and_preprocesses_rgb(
        self, tmp_path, monkeypatch
    ):
        det = AnomalibDetector(threshold=0.5, image_size=(64, 64))
        ckpt = tmp_path / "bad.ckpt"
        ckpt.write_bytes(b"ckpt")
        res_ckpt = det.hot_reload_with_warmup(ckpt)
        assert res_ckpt["success"] is False
        assert "checkpoint" in (res_ckpt["error"] or "").lower()

        model_dir = tmp_path / "export"
        model_dir.mkdir()
        model_pt = model_dir / "model.pt"
        model_pt.write_bytes(b"pt")
        (model_dir / "metadata.json").write_text(
            json.dumps({"image_size": [32, 32]}), encoding="utf-8"
        )

        seen_frames: list[np.ndarray] = []

        class FakeEngine:
            def predict(self, rgb):
                seen_frames.append(rgb.copy())
                return SimpleNamespace(pred_score=np.array([0.1]), anomaly_map=None)

        mod = ModuleType("anomalib.deploy")
        mod.TorchInferencer = lambda path, device="cpu": FakeEngine()
        mod.OpenVINOInferencer = lambda path: FakeEngine()
        monkeypatch.setitem(sys.modules, "anomalib.deploy", mod)

        # BGR frame with distinct B=10, G=20, R=200 at 64x48
        bgr = np.zeros((48, 64, 3), dtype=np.uint8)
        bgr[:, :] = (10, 20, 200)
        res = det.hot_reload_with_warmup(model_pt, warmup_frames=[bgr])

        assert res["success"] is True
        assert det.image_size == (32, 32)
        assert len(seen_frames) == 1
        assert seen_frames[0].shape == (32, 32, 3)
        # Verify BGR -> RGB swap occurred
        assert tuple(seen_frames[0][0, 0]) == (200, 20, 10)

    def test_load_inferencer_auto_prefers_torch_cuda_like_load(self, tmp_path, monkeypatch):
        model_pt = tmp_path / "model.pt"
        model_pt.write_bytes(b"pt")
        calls: list[tuple[str, str | None]] = []

        mod = ModuleType("anomalib.deploy")
        mod.TorchInferencer = lambda path, device="cpu": calls.append(("torch", device)) or object()
        mod.OpenVINOInferencer = lambda path: calls.append(("openvino", None)) or object()
        monkeypatch.setitem(sys.modules, "anomalib.deploy", mod)
        monkeypatch.setitem(
            sys.modules,
            "torch",
            SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
        )

        det = AnomalibDetector(inference_backend="auto")
        _engine, backend = det._load_inferencer_for_backend(model_pt)
        assert backend == "torch-cuda"
        assert calls == [("torch", "cuda")]

    def test_reexport_preserves_dinomaly_kwargs_and_forwards_backend(self, tmp_path, monkeypatch):
        from argus.anomaly.artifacts import new_artifact_run, write_artifact_manifest

        models_dir = tmp_path / "models"
        exports_dir = tmp_path / "exports"
        baseline_dir = tmp_path / "baselines" / "cam_01" / "default"
        for i in range(55):
            _write_png(baseline_dir / f"img_{i:03d}.png")

        run = new_artifact_run(models_dir, exports_dir, "cam_01", "default")
        (run.training_dir / "model.ckpt").write_bytes(b"ckpt")
        src_pt = run.export_dir / "model.pt"
        src_pt.write_bytes(b"pt")
        (run.export_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "model_type": "dinomaly2",
                    "image_size": [384, 384],
                    "model_kwargs": {
                        "encoder_name": "dinov2reg_vit_small_14",
                        "target_layers": [2, 5, 8, 11],
                    },
                }
            ),
            encoding="utf-8",
        )
        write_artifact_manifest(
            run, src_pt, model_type="dinomaly2", calibration_status="skipped"
        )

        bm = MagicMock()
        bm.get_baseline_dir.return_value = baseline_dir
        registry = MagicMock()
        registry.register.return_value = "ver-reexport"
        trainer = ModelTrainer(bm, models_dir, exports_dir, model_registry=registry)

        dinomaly_cls = MagicMock(return_value=MagicMock())
        monkeypatch.setitem(sys.modules, "anomalib.models", SimpleNamespace(Dinomaly=dinomaly_cls))

        def fake_export(**kwargs):
            out = Path(kwargs["export_root"]) / "model.pt"
            out.write_bytes(b"new pt")
            return out

        monkeypatch.setitem(
            sys.modules,
            "anomalib.engine",
            SimpleNamespace(Engine=MagicMock(return_value=SimpleNamespace(export=fake_export))),
        )

        det_instance = MagicMock(_minmax_broken=False)
        det_instance.load.return_value = True
        det_instance.predict.side_effect = [
            AnomalyResult(0.05 + i * 0.005, None, False, 0.5) for i in range(55)
        ]
        det_factory = MagicMock(return_value=det_instance)
        monkeypatch.setattr("argus.anomaly.detector.AnomalibDetector", det_factory)

        res = trainer.reexport_model(
            src_pt,
            export_format="torch",
            model_type="dinomaly2",
            image_size=384,
            inference_backend="torch-cuda",
        )
        assert res["status"] == "ok"
        dinomaly_cls.assert_called_once_with(
            encoder_name="dinov2reg_vit_small_14",
            target_layers=[2, 5, 8, 11],
        )
        assert det_factory.call_args.kwargs["image_size"] == (384, 384)
        assert det_factory.call_args.kwargs["inference_backend"] == "torch-cuda"
        # Calibration topology written alongside exported artifact
        cal_data = json.loads(
            (Path(res["model_path"]).parent / "calibration.json").read_text(encoding="utf-8")
        )
        assert cal_data["multiscale"] is False
        assert cal_data["topology"]["multiscale"] is False


# ---------------------------------------------------------------------------
# 11. FD/VideoCapture leaks, classical heads, drift, synthetic edge cases
# ---------------------------------------------------------------------------


class TestResourceLeaksAndEdgeCases:
    def test_strict_video_decoder_closes_fds_on_early_exit(self):
        dec = StrictVideoDecoder.__new__(StrictVideoDecoder)
        dec._complete = False
        stdout = MagicMock()
        proc = MagicMock()
        proc.poll.return_value = 0
        proc.stdout = stdout
        dec._process = proc
        dec._stderr_file = tempfile.TemporaryFile()

        with pytest.raises(StrictDecodeError, match="clean EOF"):
            dec.__exit__(None, None, None)

        stdout.close.assert_called_once()
        assert dec._stderr_file.closed is True

    def test_video_eval_releases_capture_on_bad_annotation_and_rejects_detection_failed(
        self, tmp_path, monkeypatch
    ):
        with pytest.raises(ValueError, match="detection_failed"):
            _extract_score(AnomalyResult(0.0, None, False, 0.5, detection_failed=True))
        with pytest.raises(ValueError, match="detection_failed"):
            _extract_score({"anomaly_score": 0.0, "detection_failed": True})

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.get.return_value = 30.0
        monkeypatch.setattr("argus.validation.video_eval.cv2.VideoCapture", lambda _p: fake_cap)

        bad_ann = tmp_path / "bad.json"
        bad_ann.write_text("{invalid json", encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            evaluate_video(MagicMock(), tmp_path / "video.mp4", annotation_path=bad_ann)
        fake_cap.release.assert_called_once()

    def test_classical_heads_handle_empty_frame_and_resolution_change(self):
        small = np.full((64, 80, 3), 120, dtype=np.uint8)
        large = np.full((96, 128, 3), 120, dtype=np.uint8)
        empty = np.zeros((0, 0, 3), dtype=np.uint8)

        for head in (
            PersistentChangeScorer(reference_frames=2),
            PlumeHead(reference_frames=2),
            WaterLeakHead(reference_frames=2),
        ):
            r_empty = head.process(empty, timestamp=1.0)
            assert r_empty.ready is False
            assert r_empty.suppression_reason == "empty_frame"

            head.process(small, timestamp=2.0)
            head.process(small, timestamp=3.0)
            assert head.is_ready is True

            # Switching resolution mid-stream must reset cleanly without cv2.error
            r_resized = head.process(large, timestamp=4.0)
            assert r_resized.ready is False
            assert r_resized.suppression_reason == "reference_warmup"
            head.process(large, timestamp=5.0)
            assert head.is_ready is True

    def test_drift_detector_rejects_empty_ref_and_ignores_non_finite_scores(self):
        with pytest.raises(ValueError, match="empty"):
            DriftDetector(reference_scores=np.array([]))
        with pytest.raises(ValueError, match="finite"):
            DriftDetector(reference_scores=np.array([0.1, float("nan")]))

        det = DriftDetector(reference_scores=np.linspace(0.1, 0.2, 50), check_interval=100)
        det.update(float("nan"))
        det.update(float("inf"))
        det.update(float("-inf"))
        assert len(det._window) == 0

    def test_synthetic_handles_grayscale_objects_and_preserves_global_random(self, tmp_path):
        gray_obj = np.full((30, 30), 255, dtype=np.uint8)
        gray_obj[8:22, 8:22] = 40
        mask = _extract_mask(gray_obj)
        assert mask.shape == (30, 30) and mask[15, 15] == 255
        warped = _random_perspective_transform(gray_obj, np.random.default_rng(1))
        assert warped.shape == (30, 30)

        b_dir = tmp_path / "baselines"
        o_dir = tmp_path / "objects"
        out_dir = tmp_path / "out"
        _write_png(b_dir / "bg_0.png", size=(120, 100))
        o_dir.mkdir()
        cv2.imwrite(str(o_dir / "gray_foe.png"), gray_obj)

        random.seed(9999)
        expected_next = random.getstate()
        generated = generate_synthetic(b_dir, o_dir, out_dir, count=3, seed=42)
        assert generated == 3
        assert random.getstate() == expected_next

    def test_pipeline_video_eval_releases_capture_on_factory_error(self, tmp_path, monkeypatch):
        from argus.validation.pipeline_video_eval import evaluate_pipeline_video

        video = tmp_path / "clip.mp4"
        video.write_bytes(b"fake video bytes")
        cfg = tmp_path / "cfg.yaml"
        cfg.write_text("cameras: []\n", encoding="utf-8")
        ref_img = _write_png(tmp_path / "ref.png")

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.get.return_value = 30.0
        monkeypatch.setattr(
            "argus.validation.pipeline_video_eval.cv2.VideoCapture", lambda _p: fake_cap
        )

        def boom(**_kwargs):
            raise RuntimeError("factory boom")

        with pytest.raises(RuntimeError, match="factory boom"):
            evaluate_pipeline_video(
                video,
                config_path=cfg,
                camera_id="cam_01",
                scene_reference_path=ref_img,
                pipeline_factory=boom,
            )
        fake_cap.release.assert_called_once()

    def test_evaluate_regression_cli_resolves_zone_and_multi_zone_fps(
        self, tmp_path, monkeypatch
    ):
        from scripts.evaluate_regression import main as eval_main

        data_root = tmp_path / "data"
        for i in range(10):
            _write_png(data_root / "validation" / "cam_01" / "confirmed" / f"p_{i}.png", value=220)
            _write_png(
                data_root / "baselines" / "cam_01" / "zone_1" / "false_positives" / f"n_{i}.png",
                value=30,
            )

        model = tmp_path / "model.pt"
        model.write_bytes(b"pt")
        out_json = tmp_path / "report.json"

        class BrightnessDetector:
            def __init__(self, **_kwargs):
                pass

            def load(self):
                return True

            def predict(self, frame):
                s = float(frame.mean() / 255.0)
                return AnomalyResult(s, None, s >= 0.5, 0.5)

        monkeypatch.setattr("argus.anomaly.detector.AnomalibDetector", BrightnessDetector)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "evaluate_regression.py",
                "--model",
                str(model),
                "--camera-id",
                "cam_01",
                "--zone-id",
                "zone_1",
                "--data-root",
                str(data_root),
                "--threshold",
                "0.5",
                "--json",
                str(out_json),
            ],
        )
        assert eval_main() == 0
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["n_positive"] == 10
        assert payload["n_negative"] == 10
        assert payload["f1"] == pytest.approx(1.0)
