"""Tests for conformal prediction score calibration."""

import json

import numpy as np
import pytest

from argus.alerts.calibration import ConformalCalibrator


class TestConformalCalibrator:

    def test_calibrate_with_normal_distribution(self):
        """正态分布 scores → 阈值递增。"""
        rng = np.random.default_rng(42)
        scores = rng.normal(loc=0.3, scale=0.1, size=1000).clip(0, 1)
        calibrator = ConformalCalibrator()
        result = calibrator.calibrate(scores)

        assert result.info_threshold < result.low_threshold
        assert result.low_threshold < result.medium_threshold
        assert result.medium_threshold < result.high_threshold
        assert result.n_calibration_samples == 1000

    def test_calibrate_minimum_samples(self):
        """< 50 samples → ValueError。"""
        scores = np.array([0.1] * 30)
        calibrator = ConformalCalibrator()
        with pytest.raises(ValueError, match="Need >= 50"):
            calibrator.calibrate(scores)

    def test_threshold_ordering_guaranteed(self):
        """任何 score 分布 → info <= low <= medium <= high。"""
        # Pathological distribution: all same value
        scores = np.full(100, 0.5)
        calibrator = ConformalCalibrator()
        result = calibrator.calibrate(scores)

        assert result.info_threshold <= result.low_threshold
        assert result.low_threshold <= result.medium_threshold
        assert result.medium_threshold <= result.high_threshold

    def test_saturated_calibration_cannot_report_success(self):
        with pytest.raises(ValueError, match="179/179.*always 0"):
            ConformalCalibrator().calibrate(np.ones(179))

    def test_rounding_can_saturate_a_previously_reachable_table(self, tmp_path):
        scores = np.full(179, 0.9999998)
        calibrator = ConformalCalibrator()
        result = calibrator.calibrate(scores)
        path = tmp_path / "calibration.json"
        with pytest.raises(ValueError, match="saturated"):
            calibrator.save(result, path, sorted_scores=scores)
        assert not path.exists()

    @pytest.mark.parametrize("value", [0.0, 0.25])
    def test_tied_scores_below_one_still_distinguish_higher_inputs(self, tmp_path, value):
        from argus.anomaly.detector import AnomalibDetector

        scores = np.full(50, value)
        calibrator = ConformalCalibrator()
        calibrator.save(
            calibrator.calibrate(scores), tmp_path / "calibration.json",
            sorted_scores=scores, image_threshold=0.95,
        )
        detector = AnomalibDetector(model_path=tmp_path / "model.pt", threshold=0.95)
        detector._load_calibration()
        assert detector.is_calibrated
        assert detector._apply_calibration(value) == 0
        assert detector._apply_calibration(1.0) == 1

    def test_runtime_checks_actual_threshold_including_ties_at_one(self, tmp_path):
        from argus.anomaly.detector import AnomalibDetector

        scores = np.array([0.3] * 35 + [1.0] * 15)
        calibrator = ConformalCalibrator()
        calibrator.save(
            calibrator.calibrate(scores), tmp_path / "calibration.json",
            sorted_scores=scores, image_threshold=0.7,
        )
        detector = AnomalibDetector(model_path=tmp_path / "model.pt", threshold=0.7)
        detector._load_calibration()
        assert detector._apply_calibration(1.0) == detector.threshold

        # A legacy table with no manifest must not silently load uncalibrated.
        detector.threshold = 0.71
        detector._engine = object()
        detector._loaded = True
        with pytest.raises(RuntimeError, match="cannot reach threshold 0.71"):
            detector._load_calibration()
        assert not detector.is_loaded and not detector.is_calibrated
        assert detector._engine is None

    @pytest.mark.parametrize("scores", [[], [0.3, 0.2], [float("nan")], None, [["0.1"]]])
    def test_legacy_explicit_invalid_table_fails_closed(self, tmp_path, scores):
        from argus.anomaly.detector import AnomalibDetector

        (tmp_path / "calibration.json").write_text(json.dumps({"sorted_scores": scores}))
        detector = AnomalibDetector(model_path=tmp_path / "model.pt")
        detector._engine = object()
        detector._loaded = True
        with pytest.raises(RuntimeError, match="sorted finite scores"):
            detector._load_calibration()
        assert not detector.is_loaded and not detector.is_calibrated
        assert detector._engine is None

    def test_legacy_threshold_only_calibration_still_loads(self, tmp_path):
        from argus.anomaly.detector import AnomalibDetector

        (tmp_path / "calibration.json").write_text('{"high": 0.9}')
        detector = AnomalibDetector(model_path=tmp_path / "model.pt")
        detector._engine = object()
        detector._loaded = True
        detector._load_calibration()
        assert detector.is_loaded and not detector.is_calibrated
        assert detector._apply_calibration(0.42) == 0.42

    def test_save_and_load_roundtrip(self, tmp_path):
        """save → load → 阈值一致。"""
        calibrator = ConformalCalibrator()
        rng = np.random.default_rng(42)
        scores = rng.normal(loc=0.3, scale=0.1, size=200).clip(0, 1)
        result = calibrator.calibrate(scores)

        path = tmp_path / "calibration.json"
        calibrator.save(result, path)
        loaded = calibrator.load(path)

        assert loaded is not None
        assert abs(loaded.info_threshold - result.info_threshold) < 1e-6
        assert abs(loaded.low_threshold - result.low_threshold) < 1e-6
        assert abs(loaded.medium_threshold - result.medium_threshold) < 1e-6
        assert abs(loaded.high_threshold - result.high_threshold) < 1e-6
        assert loaded.n_calibration_samples == result.n_calibration_samples

    def test_load_missing_file(self, tmp_path):
        """文件不存在 → 返回 None。"""
        calibrator = ConformalCalibrator()
        result = calibrator.load(tmp_path / "nonexistent.json")
        assert result is None

    def test_calibrate_with_uniform_scores(self):
        """均匀分布 [0, 0.3] → 阈值全在 0.3 附近。"""
        rng = np.random.default_rng(42)
        scores = rng.uniform(0, 0.3, size=500)
        calibrator = ConformalCalibrator()
        result = calibrator.calibrate(scores)

        # All thresholds should be near 0.3 (the max of the distribution)
        assert result.info_threshold <= 0.35
        assert result.high_threshold <= 0.40  # with ordering correction
