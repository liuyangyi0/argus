"""Causal evidence for repeated specular highlights on the shadow projectile lane."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from argus.prefilter.trajectory_shadow import _parse

# Development calibration in full-resolution 1080p pixels, independent of camera ROI.
_RADIUS = 48.0
_WINDOW_SEC = 10.0
_MAX_HISTORY = 600


class GlintShadow:
    """Keep only recent highlight coordinates. Never learn a permanent exclusion zone."""

    def __init__(self) -> None:
        self._history = deque(maxlen=_MAX_HISTORY)
        self.reset()

    def reset(self) -> None:
        self._history.clear()
        self._last = None

    @staticmethod
    def _signature(frame, box, scale, *, companion=False):
        left, top, right, bottom = box
        w, h = right - left, bottom - top
        if max(w, h) > 48 * scale or max(w, h) >= 3 * min(w, h):
            return None
        height, width = frame.shape[:2]
        pad = max(4, round(16 * scale))
        if min(left, top, width - right, height - bottom) < pad:
            return None

        # All channels must be bright, not just the luminance of a coloured item.
        crop = frame[top - pad : bottom + pad, left - pad : right + pad]
        white = crop.min(axis=2)
        inner = pad - max(1, round(2 * scale))
        peak = int(white[inner:-inner, inner:-inner].max())
        if peak < (225 if companion else 235):
            return None
        contrast = peak - float(np.median(white))
        if contrast < 64:
            return None
        margin = pad // 2
        local = white[margin:-margin, margin:-margin]
        area = np.count_nonzero(local >= peak - 30)
        # A hard-edged solid patch has no falloff. A large white patch may
        # be a surface even when the detector selected only one corner.
        shoulder = np.count_nonzero((local > peak - 64) & (local < peak - 8))
        minimum = 2 if companion else 3
        if not minimum * scale**2 <= area <= 80 * scale**2 or shoulder < 4 * scale**2:
            return None
        return dict(peak=peak, contrast=contrast, core_pixels=int(area))

    def observe(self, frame, rows, *, frame_id: int, timestamp: float, panes=None) -> list[dict]:
        if (
            rows is None
            or len(rows) > 5
            or not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or not math.isfinite(timestamp)
        ):
            self.reset()
            return []
        if self._last is not None:
            last, t, shape = self._last
            if (
                last + 1 != frame_id
                or not 1 / 240 <= timestamp - t <= 1 / 15
                or shape != frame.shape
            ):
                self.reset()
        points = [_parse(r, frame_id, timestamp, j) for j, r in enumerate(rows)]
        if any(p is None or p.box[2] > frame.shape[1] or p.box[3] > frame.shape[0] for p in points):
            self.reset()
            return []
        scale = min(frame.shape[1] / 1920, frame.shape[0] / 1080)
        while self._history and timestamp - self._history[0][0] > _WINDOW_SEC:
            self._history.popleft()
        current = []
        rejected = []
        for point in points:
            evidence = self._signature(frame, point.box, scale)
            if evidence is None:
                continue
            # A neighbouring pane may protect a crossing, but cannot vote
            # for a repeat on this pane. Unscoped callers retain old behaviour.
            pane = panes.get(point.box) if panes is not None else None
            if panes is not None and pane is None:
                continue
            current.append((point.center, pane))
            if not point.selected:
                continue

            # Two *distinct* earlier frames are required, including weak
            # observations. A first flash or two boxes in one frame cannot vote.
            hits = 0
            moving = False
            for t, index, centers in reversed(self._history):
                distance = min(math.dist(point.center, c) for c, _ in centers) / scale
                if index == frame_id - 1 and 1440 <= distance / (timestamp - t) <= 7200:
                    moving = True
                    break
                if distance <= _RADIUS and any(
                    key == pane and math.dist(point.center, c) <= _RADIUS * scale
                    for c, key in centers
                ):
                    hits += 1
                    if hits == 2:
                        break
            if hits == 2 and not moving:
                rejected.append(dict(bbox=list(point.box), reason="repeated_glint", **evidence))
        if current:
            self._history.append((timestamp, frame_id, current))
        self._last = frame_id, timestamp, frame.shape
        return rejected
