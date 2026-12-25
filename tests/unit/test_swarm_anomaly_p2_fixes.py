"""Regression tests for Phase 3 anomaly-validation P2 audit fixes."""

from __future__ import annotations

import concurrent.futures
import json
import sys
import threading
import time
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from argus.anomaly import _trainer_export as trainer_export
from argus.anomaly.backbone_manager import BackboneManager
from argus.anomaly.classification_policy import localized_classification
from argus.anomaly.detector import AnomalibDetector, AnomalyResult, MultiScaleDetector
from argus.anomaly.job_executor import TrainingJobExecutor, validate_hyperparameters
from argus.anomaly.model_compare import ModelComparator
from argus.anomaly.quality import OutputValidator
from argus.anomaly.shadow_runner import ShadowRunner
from argus.anomaly.trainer import TrainingStatus
from argus.storage.database import Database
from argus.storage.models import (
    Base,
    TrainingJobRecord,
    TrainingJobStatus,
    TrainingJobType,
)


def _write_png(path: Path, value: int = 128, size: tuple[int, int] = (32, 32)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    cv2.imwrite(str(path), img)
    return path


# ---------------------------------------------------------------------------
# 1. classification_policy.py: edge midpoint IndexError fix
# ---------------------------------------------------------------------------


class TestClassificationPolicyEdgeBounds:
    def test_edge_midpoint_rounding_does_not_raise_index_error(self):
        # 10x10 heatmap where only the bottom-right corner pixel is active
        amap = np.zeros((10, 10), dtype=np.float32)
        amap[9, 9] = 0.95

        # x1 = 100.0 - 1e-14, x2 = 100.0 -> (x1 + x2) * 0.5 rounds to 100.0 in float64
        frame_w = 100
        frame_h = 100
        eps = 1e-14
        x1 = float(np.nextafter(float(frame_w), 0.0))
        y1 = float(np.nextafter(float(frame_h), 0.0))
        assert (x1 + frame_w) * 0.5 == float(frame_w)

        res = localized_classification(
            result={"label": "debris", "confidence": 0.96, "bbox": [x1, y1, frame_w, frame_h]},
            vocabulary={"debris"},
            anomaly_map=amap,
            frame_shape=(frame_h, frame_w, 3),
            crop_bbox=(90, 90, 10, 10),
        )
        assert res == ("debris", 0.96)

        # When corner pixel is NOT foreground (only (0, 0) is active), returns None cleanly
        amap_other = np.zeros((10, 10), dtype=np.float32)
        amap_other[0, 0] = 0.95
        res_miss = localized_classification(
            result={"label": "debris", "confidence": 0.96, "bbox": [x1 - eps, y1 - eps, frame_w, frame_h]},
            vocabulary={"debris"},
            anomaly_map=amap_other,
            frame_shape=(frame_h, frame_w, 3),
            crop_bbox=(90, 90, 10, 10),
        )
        assert res_miss is None


# ---------------------------------------------------------------------------
# 2. job_executor.py: bool/NaN/Inf validation & allow_nan=False on JSON dumps
# ---------------------------------------------------------------------------


class TestJobExecutorJsonAndValidation:
    def test_validate_hyperparameters_rejects_bool_nan_inf(self):
        errs = validate_hyperparameters({
            "epochs": True,
            "lr": float("nan"),
            "batch_size": False,
            "calibration_images": True,
        })
        assert len(errs) == 4
        assert any("finite" in e for e in validate_hyperparameters({"lr": float("-inf")}))

    def test_executor_rejects_nan_in_validation_report_json(self, tmp_path):
        db = Database(f"sqlite:///{tmp_path / 'test.db'}")
        db.initialize()
        try:
            export_dir = tmp_path / "exports" / "cam_01" / "default" / "run-1"
            export_dir.mkdir(parents=True)
            artifact = export_dir / "model.pt"
            artifact.write_bytes(b"pt")

            bad_report = MagicMock()
            bad_report.to_dict.return_value = {"all_passed": True, "auroc": float("nan")}

            fake_trainer = MagicMock()
            fake_trainer.train.return_value = SimpleNamespace(
                status=TrainingStatus.COMPLETE,
                model_path=str(artifact),
                calibration_status="skipped",
                model_version_id="ver-nan",
                validation_report=bad_report,
                training_dir=str(export_dir),
                export_dir=str(export_dir),
                quality_report=SimpleNamespace(grade="A"),
                val_stats={"mean": 0.1, "p95": 0.2},
                threshold_recommended=0.4,
                duration_seconds=1.0,
                pre_validation=None,
                image_count=50,
                train_count=40,
                val_count=10,
                run_id="run-1",
                actual_export_format="torch",
                actual_quantization="fp32",
            )
            executor = TrainingJobExecutor(
                database=db,
                trainer=fake_trainer,
                baselines_dir=tmp_path / "baselines",
                model_packages_dir=tmp_path / "pkgs",
            )
            job = TrainingJobRecord(
                job_id="job-nan-report",
                job_type=TrainingJobType.ANOMALY_HEAD.value,
                camera_id="cam_01",
                zone_id="default",
                model_type="patchcore",
                trigger_type="manual",
                hyperparameters=json.dumps({"export_format": "torch"}),
                status=TrainingJobStatus.QUEUED.value,
            )
            db.save_training_job(job)
            executor.execute("job-nan-report")

            updated = db.get_training_job("job-nan-report")
            assert updated is not None
            assert updated.status == TrainingJobStatus.FAILED.value
            assert "json compliant" in (updated.error or "").lower()
        finally:
            db.close()


# ---------------------------------------------------------------------------
# 3. quality.py: OutputValidator deterministic ordering & .ckpt exclusion
# ---------------------------------------------------------------------------


class TestOutputValidatorDeterministicSmoke:
    def test_prefers_deployable_xml_or_pt_and_excludes_ckpt_from_smoke(self, tmp_path):
        (tmp_path / "a_first.ckpt").write_bytes(b"lightning ckpt")
        (tmp_path / "b_torch.pt").write_bytes(b"torch artifact")
        (tmp_path / "c_openvino.xml").write_text("<net/>", encoding="utf-8")

        loaded_paths: list[Path] = []

        def fake_detector_cls(model_path, threshold=0.5):
            loaded_paths.append(Path(model_path))
            det = MagicMock()
            det.load.return_value = True
            return det

        with patch("argus.anomaly.detector.AnomalibDetector", side_effect=fake_detector_cls):
            res = OutputValidator().validate_output(tmp_path)

        assert res.valid is True
        assert [Path(p).suffix for p in res.checkpoint_files] == [".xml", ".pt", ".ckpt"]
        assert loaded_paths == [tmp_path / "c_openvino.xml"]

    def test_ckpt_only_skips_inference_smoke_with_warning(self, tmp_path):
        (tmp_path / "model.ckpt").write_bytes(b"lightning ckpt")
        detector_cls = MagicMock()

        with patch("argus.anomaly.detector.AnomalibDetector", detector_cls):
            res = OutputValidator().validate_output(tmp_path)

        assert res.valid is True
        assert res.errors == []
        detector_cls.assert_not_called()
        assert any(".ckpt" in w for w in res.warnings)


# ---------------------------------------------------------------------------
# 4. detector.py: SSIM baseline_frames=1, lock safety, & MultiScaleDetector
# ---------------------------------------------------------------------------


class TestDetectorP2Fixes:
    @pytest.mark.parametrize("baseline_frames", [1, 0])
    def test_ssim_baseline_frames_one_does_not_crash(self, baseline_frames):
        detector = AnomalibDetector(
            threshold=0.7,
            image_size=(64, 64),
            ssim_baseline_frames=baseline_frames,
            ssim_global_change_suppress_fraction=0.0,
        )
        base = np.full((64, 64, 3), 120, dtype=np.uint8)
        r1 = detector.predict(base)
        assert r1.detection_failed is False
        assert detector.get_status().ssim_calibrated is True

        # Identical second frame -> normal (score 0.0, no AttributeError)
        r2 = detector.predict(base)
        assert r2.detection_failed is False
        assert r2.anomaly_score == 0.0

        # Modified frame -> detects anomaly cleanly
        changed = base.copy()
        changed[16:48, 16:48] = 240
        r3 = detector.predict(changed)
        assert r3.detection_failed is False
        assert r3.anomaly_score > 0.5

    def test_ssim_global_suppress_cooldown_thread_safe(self):
        detector = AnomalibDetector(
            threshold=0.7,
            image_size=(64, 64),
            ssim_baseline_frames=1,
            ssim_global_change_suppress_fraction=0.05,
        )
        base = np.full((64, 64, 3), 100, dtype=np.uint8)
        detector.predict(base)
        detector._ssim_global_suppress_remaining = 4

        bright = np.full((64, 64, 3), 220, dtype=np.uint8)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = [f.result() for f in [pool.submit(detector.predict, bright) for _ in range(12)]]

        assert all(not r.detection_failed for r in results)
        assert detector._ssim_global_suppress_remaining >= 0

    def test_multiscale_uses_min_pyramid_size_when_unsorted(self):
        base = MagicMock(spec=AnomalibDetector)
        base.threshold = 0.7
        base.is_loaded = True
        base._calibration_scores = None
        base.predict.return_value = AnomalyResult(
            anomaly_score=0.2,
            anomaly_map=np.zeros((32, 32), dtype=np.float32),
            is_anomalous=False,
            threshold=0.7,
        )

        # Unsorted pyramid_sizes: first element is 1024, smallest is 512
        ms = MultiScaleDetector(
            base,
            tile_size=512,
            pyramid_mode=True,
            pyramid_sizes=[1024, 512, 768],
        )
        # 720x960 is smaller than 1024, but larger than min(pyramid_sizes)=512
        ms.predict(np.zeros((720, 960, 3), dtype=np.uint8))

        # Must have tiled at 512 (multiple tile calls + 1 global call), NOT 1 single-scale call
        assert base.predict.call_count > 2

    def test_multiscale_small_frame_enforces_calibration_topology(self):
        base = AnomalibDetector(threshold=0.7, image_size=(16, 16))
        base._loaded = True
        base._engine = SimpleNamespace(
            predict=lambda _rgb: SimpleNamespace(
                pred_score=np.array([0.4], dtype=np.float32),
                anomaly_map=np.zeros((16, 16), dtype=np.float32),
            )
        )
        base._calibration_scores = np.linspace(0.05, 0.45, 10)
        base._calibration_n = 10
        base._calibration_topology = {
            "multiscale": False,
            "tile_size": None,
            "pyramid_mode": False,
        }

        ms = MultiScaleDetector(base, tile_size=512)
        small_frame = np.zeros((128, 128, 3), dtype=np.uint8)
        res = ms.predict(small_frame)
        # Mismatched full-frame calibration must NOT inflate score to 0.8 even on small frame
        assert res.anomaly_score == pytest.approx(0.4)
        assert ms._calibration_mismatch_warned is True

        # Matching multiscale topology applies calibration once
        base._calibration_topology = {
            "multiscale": True,
            "tile_size": 512,
            "pyramid_mode": False,
        }
        res_match = ms.predict(small_frame)
        assert res_match.raw_score == pytest.approx(0.4)
        assert res_match.anomaly_score == pytest.approx(0.8)

    def test_multiscale_forwards_hot_reload_with_warmup_and_predict_batch(self, tmp_path):
        base = MagicMock(spec=AnomalibDetector)
        base.threshold = 0.7
        base.is_loaded = True
        base._calibration_scores = None
        base.hot_reload_with_warmup.return_value = {"success": True, "error": None}
        base.predict.return_value = AnomalyResult(
            anomaly_score=0.25, anomaly_map=None, is_anomalous=False, threshold=0.7,
        )

        ms = MultiScaleDetector(base, tile_size=512)
        ms._calibration_mismatch_warned = True
        out = ms.hot_reload_with_warmup(tmp_path / "model.pt", expected_hash="abc123")
        assert out == {"success": True, "error": None}
        assert ms._calibration_mismatch_warned is False
        base.hot_reload_with_warmup.assert_called_once()
        assert base.hot_reload_with_warmup.call_args.kwargs["expected_hash"] == "abc123"

        batch = ms.predict_batch([
            np.zeros((64, 64, 3), dtype=np.uint8),
            np.zeros((64, 64, 3), dtype=np.uint8),
        ])
        assert len(batch) == 2
        assert all(r.anomaly_score == pytest.approx(0.25) for r in batch)


# ---------------------------------------------------------------------------
# 5. _trainer_export.py: FP16 truthful reporting & atomic quantize_int8
# ---------------------------------------------------------------------------


class TestTrainerExportP2Fixes:
    def test_openvino_fp16_truthfully_reports_fp16_or_fp32(self, tmp_path, monkeypatch):
        def fake_engine_export(**kwargs):
            xml = Path(kwargs["export_root"]) / "model.xml"
            xml.write_bytes(b"<fp32-xml/>")
            xml.with_suffix(".bin").write_bytes(b"fp32-bin")
            return xml

        engine = MagicMock()
        engine.export.side_effect = fake_engine_export
        monkeypatch.setattr(trainer_export, "assert_openvino_static", MagicMock())

        # Case A: OpenVINO save_model(compress_to_fp16=True) succeeds -> reports "fp16"
        save_calls: list[dict] = []
        fake_ov = ModuleType("openvino")
        fake_ov.Core = lambda: SimpleNamespace(read_model=lambda p: "ov_model")

        def fake_save_model(model, path, **kwargs):
            save_calls.append({"path": path, **kwargs})
            Path(path).write_bytes(b"<fp16-xml/>")
            Path(path).with_suffix(".bin").write_bytes(b"fp16-bin")

        fake_ov.save_model = fake_save_model
        monkeypatch.setitem(sys.modules, "openvino", fake_ov)

        out_ok = tmp_path / "ok"
        out_ok.mkdir()
        res_ok = trainer_export.export_model(
            engine=engine,
            model=MagicMock(),
            export_format="openvino",
            export_path=str(out_ok),
            quantization="fp16",
        )
        assert res_ok["actual_quantization"] == "fp16"
        assert save_calls and save_calls[0]["compress_to_fp16"] is True
        assert (out_ok / "model.xml").read_bytes() == b"<fp16-xml/>"

        # Case B: FP16 compression fails -> keeps FP32 IR intact & truthfully reports "fp32"
        def failing_save_model(model, path, **kwargs):
            Path(path).write_bytes(b"corrupt partial")
            raise OSError("disk full during fp16 save")

        fake_ov.save_model = failing_save_model
        out_fail = tmp_path / "fail"
        out_fail.mkdir()
        res_fail = trainer_export.export_model(
            engine=engine,
            model=MagicMock(),
            export_format="openvino",
            export_path=str(out_fail),
            quantization="fp16",
        )
        assert res_fail["actual_quantization"] == "fp32"
        assert (out_fail / "model.xml").read_bytes() == b"<fp32-xml/>"
        assert (out_fail / "model.bin").read_bytes() == b"fp32-bin"
        assert not list(out_fail.glob("*.fp16_tmp.*"))

    def test_quantize_int8_atomic_save_preserves_fp_ir_on_failure(self, tmp_path, monkeypatch):
        export_dir = tmp_path / "export"
        export_dir.mkdir()
        model_xml = export_dir / "model.xml"
        model_bin = export_dir / "model.bin"
        model_xml.write_bytes(b"original-fp32-xml")
        model_bin.write_bytes(b"original-fp32-bin")

        val_dir = tmp_path / "val"
        _write_png(val_dir / "img_0.png")

        fake_nncf = ModuleType("nncf")
        fake_nncf.Dataset = lambda data: data
        fake_nncf.ModelType = SimpleNamespace(TRANSFORMER="transformer")
        fake_nncf.QuantizationPreset = SimpleNamespace(MIXED="mixed")
        fake_nncf.quantize = lambda model, *_a, **_k: "quantized_model"

        fake_ov = ModuleType("openvino")
        fake_ov.Core = lambda: SimpleNamespace(
            read_model=lambda _p: SimpleNamespace(
                input=lambda _idx: SimpleNamespace(shape=[1, 3, 32, 32])
            )
        )

        # Crash mid-save on temp file: original model.xml / model.bin must stay untouched
        def crashing_save(model, path):
            Path(path).write_bytes(b"truncated-partial")
            raise RuntimeError("save crashed mid-write")

        fake_ov.save_model = crashing_save
        monkeypatch.setitem(sys.modules, "nncf", fake_nncf)
        monkeypatch.setitem(sys.modules, "openvino", fake_ov)

        ok = trainer_export.quantize_int8(export_dir, val_dir=val_dir)
        assert ok is False
        assert model_xml.read_bytes() == b"original-fp32-xml"
        assert model_bin.read_bytes() == b"original-fp32-bin"
        assert not list(export_dir.glob("*.int8_tmp.*"))


# ---------------------------------------------------------------------------
# 6. shadow_runner.py, backbone_manager.py, model_compare.py
# ---------------------------------------------------------------------------


class TestShadowBackboneCompareP2Fixes:
    def test_shadow_runner_ensure_loaded_serializes_concurrent_loaders(self, monkeypatch):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        session_factory = sessionmaker(bind=engine)

        load_count = {"n": 0}
        barrier = threading.Barrier(6)

        class SlowDetector:
            def __init__(self, **_kwargs):
                pass

            def load(self):
                load_count["n"] += 1
                time.sleep(0.05)
                return True

        monkeypatch.setattr("argus.anomaly.detector.AnomalibDetector", SlowDetector)

        runner = ShadowRunner(
            shadow_model_path=Path("/fake/model.pt"),
            shadow_version_id="shadow-v1",
            production_version_id="prod-v1",
            camera_id="cam-01",
            session_factory=session_factory,
        )

        def worker():
            barrier.wait()
            return runner.prepare()

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = [f.result() for f in [pool.submit(worker) for _ in range(6)]]

        assert all(results)
        assert load_count["n"] == 1

    def test_backbone_manager_upgrade_preserves_device(self, tmp_path):
        BackboneManager.reset()
        original_torch = sys.modules.get("torch")
        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.load.side_effect = [MagicMock(name="m1"), MagicMock(name="m2")]
        sys.modules["torch"] = fake_torch
        try:
            old_pt = tmp_path / "old.pt"
            new_pt = tmp_path / "new.pt"
            old_pt.write_bytes(b"old")
            new_pt.write_bytes(b"new")

            mgr = BackboneManager.get_instance()
            # Initially loaded explicitly on cpu even though cuda.is_available() is True
            assert mgr.load(old_pt, "v1", device="cpu") is True
            assert mgr._device == "cpu"

            # upgrade() must forward device="cpu", NOT drift to "cuda"
            assert mgr.upgrade(new_pt, "v2") is True
            assert mgr._device == "cpu"
            assert fake_torch.load.call_args_list[1].kwargs["map_location"] == "cpu"
        finally:
            BackboneManager.reset()
            if original_torch is not None:
                sys.modules["torch"] = original_torch
            else:
                sys.modules.pop("torch", None)

    def test_model_comparator_releases_detector_a_before_loading_detector_b(
        self, tmp_path, monkeypatch
    ):
        val_dir = tmp_path / "val"
        _write_png(val_dir / "v0.png")
        pos_dir = tmp_path / "pos"
        neg_dir = tmp_path / "neg"
        for i in range(3):
            _write_png(pos_dir / f"p{i}.png", value=220)
            _write_png(neg_dir / f"n{i}.png", value=40)

        events: list[str] = []
        ref_a_holder: list[weakref.ReferenceType] = []

        class TrackedDetector:
            def __init__(self, model_path, **_kwargs):
                self.label = Path(model_path).stem
                if self.label == "model_b":
                    # Detector A must already be garbage-collected and VRAM cache cleared
                    assert ref_a_holder and ref_a_holder[0]() is None
                    assert "empty_cache" in events
                events.append(f"init:{self.label}")
                if self.label == "model_a":
                    ref_a_holder.append(weakref.ref(self))

            def load(self):
                events.append(f"load:{self.label}")
                return True

            def predict(self, _frame):
                return AnomalyResult(0.15 if self.label == "model_a" else 0.25, None, False, 0.7)

        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: True,
                empty_cache=lambda: events.append("empty_cache"),
            )
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setattr("argus.anomaly.model_compare.AnomalibDetector", TrackedDetector)
        monkeypatch.setattr(
            ModelComparator,
            "_evaluate_labeled",
            lambda self, det, *_a: events.append(f"labeled:{det.label}") or {
                "f1": 0.9 if det.label == "model_a" else 0.8,
                "precision": 0.9,
                "recall": 0.9,
                "auroc": 0.95,
                "pr_auc": 0.95,
            },
        )

        res = ModelComparator().compare(
            Path("model_a.pt"),
            Path("model_b.pt"),
            val_dir,
            positive_dir=pos_dir,
            negative_dir=neg_dir,
        )
        assert res.winner == "A"
        assert events.index("labeled:model_a") < events.index("empty_cache") < events.index("init:model_b")
