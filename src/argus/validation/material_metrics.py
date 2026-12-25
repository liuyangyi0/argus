"""Pixel-level comparisons for glass segmentation on the same registered view."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from argus.prefilter.glass_regions import GlassRegions


def _grid(regions: GlassRegions | None, shape: tuple[int, ...]) -> tuple[int, int]:
    if (
        not isinstance(shape, (tuple, list))
        or len(shape) not in (2, 3)
        or not all(isinstance(n, Integral) and not isinstance(n, bool) and n > 0 for n in shape)
    ):
        raise ValueError("expected a positive (height, width[, channels]) shape")
    height, width = map(int, shape[:2])
    if regions is not None:
        rw, rh = regions.reference_size
        if width * rh != height * rw:
            raise ValueError("glass map and mask aspect ratios differ")
    return height, width


def _pane_masks(regions: GlassRegions, height: int, width: int):
    # Coordinates refer to frame edges. Test pixel centres, including exact
    # edge ties, and keep computation local to each pane's bounding rectangle.
    x = (np.arange(width) + 0.5) / width
    y = (np.arange(height) + 0.5) / height
    eps = 16 * np.finfo(float).eps
    for pane in regions.regions:
        vertices = np.asarray(pane.polygon)
        x0, y0 = vertices.min(axis=0) - eps
        x1, y1 = vertices.max(axis=0) + eps
        cols = slice(x.searchsorted(x0), x.searchsorted(x1, side="right"))
        rows = slice(y.searchsorted(y0), y.searchsorted(y1, side="right"))
        xx = x[cols][None, :]
        yy = y[rows][:, None]
        inside = np.ones((yy.size, xx.size), dtype=bool)
        # GlassPane validates convexity and normalizes the winding.
        for i, (bx, by) in enumerate(pane.polygon):
            ax, ay = pane.polygon[i - 1]
            inside &= (bx - ax) * (yy - ay) - (by - ay) * (xx - ax) >= -eps
        yield pane.id, (rows, cols), inside


def glass_mask(regions: GlassRegions | None, shape: tuple[int, ...]) -> np.ndarray:
    """Rasterize the union of glass polygons at matching aspect, or all false for None.

    A pixel counts when its centre lies inside or on a polygon. Overlapping
    polygons contribute once. The caller must ensure the camera view matches.
    """
    h, w = _grid(regions, shape)
    mask = np.zeros((h, w), dtype=bool)
    if regions is not None:
        for _, roi, inside in _pane_masks(regions, h, w):
            mask[roi] |= inside
    return mask


def _binary(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 2 or not arr.size:
        raise ValueError("mask must be a nonempty 2D image")
    if arr.dtype == bool:
        return arr
    if arr.dtype.kind in "uif":
        foreground = arr != 0
        if np.array_equal(foreground, arr == 1) or np.array_equal(foreground, arr == 255):
            return foreground
    raise ValueError("expected a binary mask (bool, 0/1 or 0/255)")


def mask_metrics(predicted: np.ndarray, reference: np.ndarray) -> dict[str, int | float]:
    """Compare two aligned binary masks, without resizing or choosing a threshold.

    Undefined ratios score 0.0, including IoU when both masks have no
    foreground. Use the returned counts to pool frames before taking ratios.
    """
    pred = _binary(predicted)
    ref = _binary(reference)
    if pred.shape != ref.shape:
        raise ValueError("prediction and reference must have the same shape")
    positives = int(np.count_nonzero(pred))
    target = int(np.count_nonzero(ref))
    tp = int(np.count_nonzero(pred & ref))
    union = positives + target - tp
    return {
        "tp_pixels": tp,
        "fp_pixels": positives - tp,
        "fn_pixels": target - tp,
        "tn_pixels": ref.size - union,
        "predicted_pixels": positives,
        "reference_pixels": target,
        "union_pixels": union,
        "iou": tp / union if union else 0.0,
        "precision": tp / positives if positives else 0.0,
        "recall": tp / target if target else 0.0,
    }


def pane_coverage(predicted: np.ndarray, regions: GlassRegions) -> dict[str, float]:
    """Foreground fraction of each reference pane. A subpixel pane scores zero."""
    pred = _binary(predicted)
    h, w = _grid(regions, pred.shape)
    result = {}
    for pane_id, roi, inside in _pane_masks(regions, h, w):
        area = np.count_nonzero(inside)
        result[pane_id] = np.count_nonzero(pred[roi] & inside) / area if area else 0.0
    return result
