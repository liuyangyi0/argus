"""Current-pixel checks for tiny, already confirmed offline static candidates.

No annotations, window boundaries or future observations enter this reviewer.
Only compact proposals are allowed a short re-confirmation interval. A live
observation from the main detector can only gain extent on that same frame.
"""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from argus.validation.spatial_review import _iou

_KERNEL = np.ones((3, 3), dtype=np.uint8)


def _gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


class StaticRecovery:
    """Use full-resolution, registered BGR frames and two empty-scene references."""

    def __init__(self, primary: np.ndarray, alternate: np.ndarray, *, step: int, fps: float):
        if primary.shape != alternate.shape or step <= 0 or fps <= 0:
            raise ValueError("Invalid references or sample rate")
        a, b = _gray(primary), _gray(alternate)
        lo, hi = cv2.min(a, b), cv2.max(a, b)
        self._bounds = lo, hi, cv2.erode(lo, _KERNEL), cv2.dilate(hi, _KERNEL)
        self._step = step
        self._limit = round(2 * fps)  # Same duration as compact proposal confirmation.
        self._previous = None
        self._anchors = []
        self._extents = []

    def _measure(self, frame, box):
        """Find one unambiguous component, measuring only actual residual pixels."""
        x, y, u, v = box
        pad = max(u - x, v - y)
        left, top = max(x - pad, 0), max(y - pad, 0)
        roi = np.s_[top : v + pad, left : u + pad]
        current = _gray(frame[roi])
        lo, hi, low, high = (plane[roi] for plane in self._bounds)
        delta = cv2.max(cv2.subtract(current, hi), cv2.subtract(lo, current))
        local = cv2.max(cv2.subtract(current, high), cv2.subtract(low, current))
        mask = ((delta > 28) & (local > 14)).astype(np.uint8)
        if mask.mean() > 0.25:
            return None
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _KERNEL)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
        found = []
        for index in np.flatnonzero(stats[:, 4] >= 100):
            if not index:
                continue
            support = (labels == index) & (mask > 0)
            n = int(np.count_nonzero(support))
            if not 100 <= n <= 500:
                continue
            values = local[support]
            if values.max() < 84 or np.count_nonzero(values >= 56) < 16:
                continue
            cx, cy, w, h = cv2.boundingRect(support.astype(np.uint8))
            if min(w, h) < 10 or max(w, h) > 64:
                continue
            bx, by = left + cx, top + cy
            component = [bx, by, bx + w, by + h]
            if _iou(box, component) >= 0.30:
                found.append(dict(bbox=component, support_pixels=n))
        return found[0] if len(found) == 1 else None

    def observe(
        self,
        i: int,
        *,
        usable: bool,
        retained: list,
        compact: list,
        read_registered: Callable[[], np.ndarray],
    ) -> list[dict]:
        """Recheck on every usable sample. A gap or absent support drops the anchor."""
        if not usable or self._previous is None or i != self._previous + self._step:
            self._anchors.clear()
            self._extents.clear()
        self._previous = i
        if not usable:
            return []
        result = []
        anchors = [(i, b) for b in compact]
        for start, box in self._anchors:
            if i - start > self._limit or any(_iou(box, b) >= 0.30 for b in compact + retained):
                continue
            hit = self._measure(read_registered(), box)
            if hit is not None:
                result.append(dict(kind="compact_recovered", **hit))
                anchors.append((start, box))  # No renewed TTL or drift from recovered pixels.
        self._anchors = anchors
        extents = []
        for box in retained:
            x, y, u, v = box
            if max(u - x, v - y) > 32:
                continue
            hit = self._measure(read_registered(), box)
            if hit is None:
                continue
            a, b, c, d = hit["bbox"]
            # Suppress near-duplicate boxes and require coverage of the observed core.
            area = (u - x) * (v - y)
            overlap = max(0, min(c, u) - max(a, x)) * max(0, min(d, v) - max(b, y))
            if overlap >= 0.8 * area and (c - a) * (d - b) >= 1.25 * area:
                # Require stable extent as well as a persistent detector core. A
                # passing highlight touching the core on one sample is not enough.
                if any(
                    _iou(old, box) >= 0.6 and _iou(extended, hit["bbox"]) >= 0.6
                    for old, extended in self._extents
                ):
                    result.append(dict(kind="extent_recovered", source_bbox=box, **hit))
                extents.append((box, hit["bbox"]))
        self._extents = extents
        return result
