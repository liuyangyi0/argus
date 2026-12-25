"""Image-score checks shared by training, metadata validation and inference."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence


class CalibrationScoreError(ValueError):
    """The saved empirical distribution cannot support image scoring."""


def configured_image_threshold(anomaly_config: object | None) -> float | None:
    """Only a camera's calibrated-image threshold is meaningful here."""
    if not getattr(anomaly_config, "enable_calibration", True):
        return None
    return getattr(anomaly_config, "threshold", None)


def validate_calibration_range(
    sorted_scores: Sequence[float], *, image_threshold: float | None = None,
) -> None:
    """Check the exact upper bound of the detector's strict empirical rank.

    The image score is clamped to [0, 1] *before* calibration. At 1, samples
    tied at 1 still count against the rank. Repeated scores below 1, including
    all-zero scores, can still distinguish a higher input from a tied input.
    Callers supply sorted scores and repeat this check after serialization.
    """
    n = len(sorted_scores)
    if not n or not 0 <= sorted_scores[0] <= sorted_scores[-1] <= 1:
        raise CalibrationScoreError("calibration requires image scores in [0, 1]")
    saturated = n - bisect_left(sorted_scores, 1.0)
    if saturated == n:
        raise CalibrationScoreError(
            f"calibration saturated ({n}/{n} scores at 1), calibrated image score is always 0"
        )
    # Match _apply_calibration's subtraction and >= comparison at the boundary.
    ceiling = 1.0 - saturated / n
    if image_threshold is not None and ceiling < image_threshold:
        raise CalibrationScoreError(
            f"calibration maximum image score {ceiling:.8g} cannot reach threshold "
            f"{image_threshold:.8g} ({saturated}/{n} scores at 1)"
        )
