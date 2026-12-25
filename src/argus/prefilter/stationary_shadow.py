"""Prior-frame checks for bright surface changes on the isolated fast lane."""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from argus.prefilter.lighting_history import LightingHistory, gray_half as _gray
from argus.prefilter.motion_scale import reference_factors
from argus.prefilter.trajectory_shadow import _overlaps, _parse

_KERNEL = np.ones((3, 3), np.uint8)


def _slow_expansion(point, previous, factors):
    x, y, right, bottom = point.box
    sx, sy = factors
    if point.area * sx * sy > 256:
        return False
    for other in previous:
        a, b, c, d = other.box
        if (
            not other.selected
            and x <= a
            and y <= b
            and right >= c
            and bottom >= d
            and 1.5 * other.area <= point.area <= 3 * other.area
            and math.hypot(
                (point.center[0] - other.center[0]) * sx,
                (point.center[1] - other.center[1]) * sy,
            )
            <= 150 * (point.timestamp - other.timestamp)
        ):
            return True
    return False


def _fading(delta):
    # Small changes in one direction. A moving dark target normally leaves
    # a region that brightens again as the target moves out of it.
    return -48 <= delta.min() <= -16 and delta.max() <= 6 and np.abs(delta).mean() <= 16


def _evidence(current, previous, reference, box, repeated, anchored, *, votes=None, older=None):
    x, y, r, b = box
    # Allow one working pixel around edges closed by the fast detector.
    roi = np.s_[max(0, y // 2 - 1) : (b + 1) // 2, max(0, x // 2 - 1) : (r + 1) // 2]
    now = current[roi]
    prev = previous[roi]
    delta = now.astype(np.int16) - prev
    magnitude = np.abs(delta)
    mean = float(magnitude.mean())
    # A lingering weak observation can cross the score threshold as the
    # background adapts. Require independent evidence of a still surface.
    if repeated and mean <= 16 and np.count_nonzero(magnitude > 64) <= 0.04 * now.size:
        return "stationary_contrast", mean

    if older is not None and _fading(delta) and _fading(prev.astype(np.int16) - older[roi]):
        return "short_fade", mean

    if reference is None:
        return None
    ref = reference[roi]
    lit = ref >= 225
    decision = _highlight(lit, now, prev, delta, magnitude, mean, anchored)
    if decision or votes is None:
        return decision
    # Only restore a previously observed bright state. Do not reject a
    # passing shadow or a new dark object just because the site was once lit.
    historic = votes[roi] >= 3
    if np.count_nonzero(historic & (now >= 175)) < 0.65 * np.count_nonzero(historic):
        return None
    decision = _highlight(historic, now, prev, delta, magnitude, mean, False)
    if decision:
        return "history_" + decision[0], mean
    return None


def _highlight(lit, now, prev, delta, magnitude, mean, anchored):
    nlit = np.count_nonzero(lit)
    if nlit < max(10, 0.08 * now.size):
        return None
    if mean <= 5 and magnitude.max() <= 24:
        return "settled_highlight", mean

    # A reference light can switch on or be partly shaded. Reject a return
    # only if most of the old footprint comes back. Partial shading requires
    # a preceding overlapping observation; darkness alone is insufficient.
    changed = magnitude > 35
    count = np.count_nonzero(changed)
    if count < 6:
        return None
    footprint = cv2.dilate(lit.astype(np.uint8), _KERNEL) > 0
    if np.count_nonzero(changed & ~footprint) > 0.12 * count:
        return None
    if (
        np.count_nonzero((delta > 35) & lit & (now >= 175)) >= 0.65 * nlit
        and np.count_nonzero(delta < -35) <= 0.05 * count
    ):
        return "highlight_restored", mean
    if anchored and np.count_nonzero((prev >= 200) & lit) >= 0.12 * nlit:
        return "highlight_edge", mean
    return None


class StationaryShadow:
    """Compare only registered consecutive frames. No learned mask or alert delay."""

    def __init__(self, *, multilight=False, short_residue=False, normalize_motion=False):
        self.history = deque(maxlen=4)
        self.lighting = LightingHistory() if multilight else None
        self.short_residue = short_residue
        self.normalize_motion = normalize_motion
        self.reset()

    def reset(self):
        if self.lighting is not None:
            self.lighting.reset()
        self._clear_frames()

    def _clear_frames(self):
        self.history.clear()
        self._last = None
        self._previous = None
        self._older = None
        self._reference = None
        self._identity = None

    def anchored_pane(self, box, regions, shape):
        """A slowly expanding highlight can touch the rim after starting inside.

        Only continue the same spot across three consecutive, substantially
        overlapping observations. Never extend the polygon for other objects.
        """
        if len(self.history) != 4:
            return None
        x, y, u, v = box
        area = (u - x) * (v - y)
        panels = []
        for points in list(self.history)[:-1]:
            matches = []
            for point in points:
                a, b, c, d = point.box
                inter = max(0, min(u, c) - max(x, a)) * max(0, min(v, d) - max(y, b))
                if 2 * inter >= area + point.area - inter:
                    matches.append(point.box)
            if len(matches) != 1:
                return None
            panel = regions.region_id(matches[0], shape)
            if panel is not None:
                panels.append(panel)
        return panels[0] if len(panels) >= 2 and len(set(panels)) == 1 else None

    def observe(self, frame, rows, *, frame_id, timestamp, reference=None, global_motion=False):
        if rows is None and not global_motion:
            self._clear_frames()
            return []
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
            or min(frame.shape[:2]) < 2
            or not math.isfinite(timestamp)
            or (rows is not None and len(rows) > 5)
        ):
            self.reset()
            return []
        if reference is not None and (
            not isinstance(reference, np.ndarray)
            or reference.shape != frame.shape
            or reference.dtype != np.uint8
        ):
            self.reset()
            return []
        if self._last is not None:
            last, t, shape = self._last
            if shape != frame.shape or self._identity is not reference or timestamp <= t:
                self.reset()
            elif last + 1 != frame_id or not 1 / 240 <= timestamp - t <= 1 / 15:
                self._clear_frames()

        points = [_parse(p, frame_id, timestamp, j) for j, p in enumerate(rows or [])]
        h, w = frame.shape[:2]
        if any(p is None or p.box[2] > w or p.box[3] > h for p in points):
            self.reset()
            return []
        if self._identity is not reference:
            self._reference = _gray(reference)
            self._identity = reference
        current = _gray(frame)
        votes = None
        if self.lighting is not None and reference is not None:
            votes = self.lighting.prior_votes(reference, timestamp)
            if not points and not global_motion:
                self.lighting.record(frame, reference, timestamp)
        decisions = []
        if global_motion:
            # Photometry is valid on the aligned image. Never link tracks
            # or count a skipped frame as a weak observation.
            self.history.clear()
        elif self._previous is not None:
            for p in points:
                if not p.selected:
                    continue
                matches = [any(_overlaps(p, q) for q in layer) for layer in self.history]
                anchored = bool(matches and matches[-1])
                fade = (
                    self.short_residue
                    and anchored
                    and len(self.history) >= 2
                    and _slow_expansion(
                        p,
                        self.history[-1],
                        reference_factors(frame.shape if self.normalize_motion else None),
                    )
                )
                decision = _evidence(
                    current,
                    self._previous,
                    self._reference,
                    p.box,
                    anchored and sum(matches) >= 3,
                    anchored,
                    votes=votes,
                    older=self._older if fade else None,
                )
                if decision:
                    reason, mean = decision
                    decisions.append(
                        dict(
                            bbox=list(p.box),
                            reason=reason,
                            previous_overlap_frames=sum(matches),
                            mean_frame_change=round(mean, 3),
                            **(
                                {"lighting_samples": len(self.lighting.times)}
                                if reason.startswith("history_")
                                else {}
                            ),
                        )
                    )
        if not global_motion:
            self.history.append(points)
        if self.short_residue:
            self._older = self._previous
        self._previous = current
        self._last = (frame_id, timestamp, frame.shape)
        return decisions
