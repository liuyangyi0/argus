"""Conformal prediction score calibration for statistically guaranteed FPR.

Given a set of anomaly scores from known-normal frames, computes thresholds
that guarantee a target false positive rate using distribution-free quantiles.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import structlog

from argus.anomaly.calibration_guard import CalibrationScoreError, validate_calibration_range

logger = structlog.get_logger()


@dataclass
class CalibrationResult:
    """Calibrated thresholds with metadata."""

    info_threshold: float
    low_threshold: float
    medium_threshold: float
    high_threshold: float
    n_calibration_samples: int
    target_fprs: dict[str, float]
    actual_fprs: dict[str, float] | None = None


class ConformalCalibrator:
    """Distribution-free threshold calibration using conformal prediction.

    Given normal-frame scores, find the score threshold that guarantees
    P(score > threshold | normal) <= target_fpr.

    The key property: for n calibration samples, the (1-alpha) quantile
    provides a coverage guarantee of at least (1-alpha) with finite-sample
    validity, regardless of the score distribution.
    """

    def calibrate(
        self,
        normal_scores: np.ndarray,
        target_fprs: dict[str, float] | None = None,
    ) -> CalibrationResult:
        """Compute calibrated thresholds from normal-frame scores.

        Args:
            normal_scores: 1D array of anomaly scores from known-normal frames.
                          Must have at least 50 samples for meaningful calibration.
            target_fprs: Target FPR per severity level.
                        Defaults: info=0.10, low=0.01, medium=0.001, high=0.0001

        Returns:
            CalibrationResult with four calibrated thresholds.

        Raises:
            ValueError: If fewer than 50 usable image scores are provided or
                the calibrated image score would be constant.
        """
        if np.ndim(normal_scores) != 1:
            raise CalibrationScoreError("calibration requires a one-dimensional score array")
        if len(normal_scores) < 50:
            raise ValueError(
                f"Need >= 50 calibration scores, got {len(normal_scores)}. "
                "Collect more baseline frames."
            )

        if target_fprs is None:
            target_fprs = {
                "info": 0.10,
                "low": 0.01,
                "medium": 0.001,
                "high": 0.0001,
            }

        scores = np.sort(normal_scores)
        validate_calibration_range(scores)
        n = len(scores)

        # Conformal quantile: for target FPR alpha, use ceil((1-alpha)*(n+1))/n
        thresholds = {}
        for level, alpha in target_fprs.items():
            quantile_idx = int(np.ceil((1 - alpha) * (n + 1))) - 1
            quantile_idx = min(quantile_idx, n - 1)
            thresholds[level] = float(scores[quantile_idx])

        # Ensure strict ordering: info < low < medium < high
        # Adaptive step: use 1% of score range or 0.01, whichever is larger,
        # to handle dense score distributions where +0.01 may be insufficient
        score_range = float(scores[-1] - scores[0]) if n > 1 else 1.0
        min_step = max(0.01, score_range * 0.01)
        ordered = ["info", "low", "medium", "high"]
        for i in range(1, len(ordered)):
            if thresholds[ordered[i]] <= thresholds[ordered[i - 1]]:
                thresholds[ordered[i]] = thresholds[ordered[i - 1]] + min_step

        # Keep calibrated thresholds within the reachable SeverityThresholds
        # upper bound (<= 0.99) while preserving strict ordering.
        max_threshold = 0.99
        if thresholds["high"] > max_threshold:
            thresholds["high"] = max_threshold
            back_step = min(min_step, 0.01)
            for i in range(len(ordered) - 2, -1, -1):
                if thresholds[ordered[i]] >= thresholds[ordered[i + 1]]:
                    thresholds[ordered[i]] = max(
                        0.0,
                        thresholds[ordered[i + 1]] - back_step,
                    )

        # Compute actual FPR for each (possibly adjusted) threshold
        actual_fprs = {}
        for level in ordered:
            actual_fprs[level] = float(np.sum(scores > thresholds[level]) / n)

        result = CalibrationResult(
            info_threshold=thresholds["info"],
            low_threshold=thresholds["low"],
            medium_threshold=thresholds["medium"],
            high_threshold=thresholds["high"],
            n_calibration_samples=n,
            target_fprs=target_fprs,
            actual_fprs=actual_fprs,
        )

        logger.info(
            "calibration.complete",
            n_samples=n,
            thresholds={k: round(v, 4) for k, v in thresholds.items()},
            actual_fprs={k: round(v, 6) for k, v in actual_fprs.items()},
        )
        return result

    def save(
        self,
        result: CalibrationResult,
        path: Path,
        sorted_scores: np.ndarray | None = None,
        *,
        image_threshold: float | None = None,
    ) -> None:
        """Save calibration to JSON file alongside model.

        If sorted_scores is provided, they are included so the detector can
        compute per-frame p-values at inference time.
        """
        data = {
            "info": result.info_threshold,
            "low": result.low_threshold,
            "medium": result.medium_threshold,
            "high": result.high_threshold,
            "n_samples": result.n_calibration_samples,
            "target_fprs": result.target_fprs,
            "actual_fprs": result.actual_fprs,
        }
        if sorted_scores is not None:
            # Rounding can turn near-1 scores into exact ties at 1. Validate
            # the values the runtime will actually read before writing anything.
            serialized = [round(float(s), 6) for s in sorted_scores]
            if len(serialized) != result.n_calibration_samples or not all(
                left <= right for left, right in zip(serialized, serialized[1:])
            ):
                raise CalibrationScoreError("calibration requires complete sorted scores")
            validate_calibration_range(serialized, image_threshold=image_threshold)
            data["sorted_scores"] = serialized
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2))

    def load(self, path: Path) -> CalibrationResult | None:
        """Load calibration from JSON file. Returns None if not found."""
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        return CalibrationResult(
            info_threshold=data["info"],
            low_threshold=data["low"],
            medium_threshold=data["medium"],
            high_threshold=data["high"],
            n_calibration_samples=data["n_samples"],
            target_fprs=data["target_fprs"],
        )

    @staticmethod
    def load_sorted_scores(path: Path) -> np.ndarray | None:
        """Load sorted calibration scores for p-value computation.

        Returns None if the file doesn't exist or lacks sorted_scores.
        """
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        if "sorted_scores" not in data:
            return None
        values = data["sorted_scores"]
        # Missing scores are valid in old threshold-only files. An explicit
        # table must be usable, even when no artifact manifest accompanies it.
        if (
            not isinstance(values, list) or not values
            or not all(type(value) in (int, float) and 0 <= value <= 1 for value in values)
            or not all(left <= right for left, right in zip(values, values[1:]))
        ):
            raise CalibrationScoreError("calibration requires non-empty sorted finite scores in [0, 1]")
        return np.asarray(values, dtype=np.float64)
