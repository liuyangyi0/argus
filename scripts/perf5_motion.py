"""Experimental row compaction for the RC1 fast detector's 8-connected masks.

Call install(fast) after the split runner's refine.bind. Only that detector's
candidate extraction uses the compacted masks. Other pipelines, the full
background update, motion fractions and all tracking decisions are unchanged.
"""

from __future__ import annotations

from types import FunctionType, MethodType

import cv2
import numpy as np


def _rows(mask):
    """Retain occupied row pairs and one empty pair between distinct bands."""
    height, width = mask.shape
    if height < 16 or height * width < 32768:
        return None
    occupied = np.flatnonzero(mask.max(axis=1))
    if not occupied.size or occupied.size * 2 >= height:
        return None
    # Preserve the parity of 2x2 blocks, including a possible final odd row.
    # A blank pair prevents formerly disconnected bands from touching.
    keep = np.zeros((height + 1) // 2, dtype=bool)
    keep[occupied // 2] = True
    keep[1:] |= keep[:-1].copy()
    if np.count_nonzero(keep) * 4 >= height:
        return None
    return np.flatnonzero(np.repeat(keep, 2)[:height])


def _expand(mask, rows, compact):
    labels = np.zeros(mask.shape, dtype=compact.dtype)
    labels[rows] = compact
    return labels


class _SparseLabels:
    """Implement just the two foreground label operations consumed by the detector."""

    def __getattr__(self, name):
        return getattr(cv2, name)

    @staticmethod
    def connectedComponentsWithStats(mask, *, connectivity):
        rows = _rows(mask)
        if rows is None:
            return cv2.connectedComponentsWithStats(mask, connectivity=connectivity)
        count, compact, stats, centers = cv2.connectedComponentsWithStats(
            mask[rows], connectivity=connectivity,
        )
        # Each foreground component occupies one contiguous run of retained
        # rows. Rebuild the original integer first moment before division.
        # Adding an offset to a rounded centroid can change its last bit.
        # Background statistics are deliberately unused by _extract_candidates.
        top = stats[1:, cv2.CC_STAT_TOP]
        area = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
        offset = rows[top] - top
        y = centers[1:, 1]
        y[:] = (np.rint(y * area) + offset * area) / area
        top[:] = rows[top]
        return count, _expand(mask, rows, compact), stats, centers

    @staticmethod
    def connectedComponents(mask, *, connectivity):
        # Raw and closed supports can differ at the edges of the image.
        # Compact each independently so every original raw connection survives.
        rows = _rows(mask)
        if rows is None:
            return cv2.connectedComponents(mask, connectivity=connectivity)
        count, compact = cv2.connectedComponents(mask[rows], connectivity=connectivity)
        return count, _expand(mask, rows, compact)


def install(fast):
    """Bind after refine.bind, without mutating cv2 or the shared module globals."""
    detector = fast._fast_motion
    original = detector._extract_candidates.__func__
    namespace = original.__globals__
    if isinstance(namespace.get("cv2"), _SparseLabels):
        return
    if namespace.get("cv2") is not cv2:
        raise RuntimeError("unrecognized fast candidate extractor")
    optimized = FunctionType(
        original.__code__, dict(namespace, cv2=_SparseLabels()), original.__name__,
        original.__defaults__, original.__closure__,
    )
    optimized.__kwdefaults__ = original.__kwdefaults__
    detector._extract_candidates = MethodType(optimized, detector)
