"""Pixel scale of a full-frame resize relative to the motion calibration view."""

from __future__ import annotations


def reference_factors(frame_shape: tuple[int, ...] | None) -> tuple[float, float]:
    """Return factors for x/y comparisons. None keeps native pixel thresholds.

    This accounts for resizing a fixed field of view, not a crop or a focal
    length change. The source coordinates must still be used for output.
    """
    if frame_shape is None:
        return 1.0, 1.0
    if (
        not isinstance(frame_shape, (list, tuple))
        or len(frame_shape) < 2
        or not all(type(dim) is int and dim > 0 for dim in frame_shape[:2])
    ):
        raise ValueError("expected positive frame height and width")
    h, w = frame_shape[:2]
    return 1920.0 / w, 1080.0 / h
