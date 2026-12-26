"""Causal recovery of compact, moving foreground in the offline projectile peer."""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from argus.prefilter.motion_scale import reference_factors
from argus.prefilter.trajectory_shadow import _Point, _velocity

_GRID = (480, 270)
_CLOSE = np.ones((3, 3), np.uint8)
_TILE_ROWS, _TILE_COLS = 6, 8
_TILE_H, _TILE_W = _GRID[1] // _TILE_ROWS, _GRID[0] // _TILE_COLS
_MIN_ACTIVE_TILES = (_TILE_ROWS * _TILE_COLS) // 3 + 1
_MIN_TILE_PIXELS = (_TILE_H * _TILE_W) // 100 + 1


def _extent(values):
    # Drop the outer 2.5% at either end, using only pixels that changed.
    # Morphological closing can otherwise attach a thin reflection to a streak.
    n = len(values)
    rank = n // 40
    ordered = np.partition(values, [rank, n - rank - 1])
    return int(ordered[rank]), int(ordered[-rank - 1]) + 1


def _foreground(now, history, threshold):
    # Three earlier samples, separated in time so that one fast crossing
    # does not contaminate the background or generate a departure ghost.
    a, b, c = history[0], history[2], history[4]
    reference = cv2.max(cv2.min(a, b), cv2.min(cv2.max(a, b), c))
    delta = cv2.absdiff(now, reference)
    raw = (delta > threshold).astype(np.uint8)
    pixels = cv2.countNonZero(raw)
    if pixels > raw.size // 20:  # Strictly more than 5% breaks the history.
        return None
    if pixels < 16:  # Closing cannot create the 16 raw support pixels required below.
        return []
    # More than a third of tiles above 1% needs at least 17 * 28 changed pixels.
    if pixels >= _MIN_ACTIVE_TILES * _MIN_TILE_PIXELS:
        tiles = raw.reshape(_TILE_ROWS, _TILE_H, _TILE_COLS, _TILE_W)
        counts = tiles.sum(axis=(1, 3), dtype=np.int32)
        if np.count_nonzero(counts >= _MIN_TILE_PIXELS) >= _MIN_ACTIVE_TILES:
            return None
    changed = cv2.absdiff(now, history[-1]) > threshold
    mask = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, _CLOSE)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    found = []
    for label in np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 16) + 1:
        x, y, w, h, area = map(int, stats[label])
        if min(w, h) < 3 or max(w, h) > max(_GRID) // 4 or area < 0.12 * w * h:
            continue
        region = np.s_[y : y + h, x : x + w]
        support = (labels[region] == label) & (raw[region] != 0)
        count = np.count_nonzero(support)
        if count < 16 or 2 * np.count_nonzero(changed[region] & support) < count:
            continue
        yy, xx = np.nonzero(support)
        left, right = _extent(xx)
        top, bottom = _extent(yy)
        cx, cy = map(float, centers[label])
        box = (x + left, y + top, x + right, y + bottom)
        center = (cx + 0.5, cy + 0.5)
        if not (box[0] <= center[0] < box[2] and box[1] <= center[1] < box[3]):
            continue
        confidence = 0.45 + 0.55 * float(delta[region][support].mean()) / 255
        found.append((area, box, center, confidence))
    return sorted(found, key=lambda row: -row[0])[:5]


def _clipped(point):
    x, y, right, bottom = point.box
    return not x or not y or right == _GRID[0] or bottom == _GRID[1]


def _quality(a, b, c):
    # Two truncated leading observations have unreliable centres and areas.
    if _clipped(a) and _clipped(b):
        return 0
    if math.dist(a.motion_center, c.motion_center) < 160:
        return 0
    areas = (a.area, b.area, c.area)
    if max(areas) > 6 * min(areas):
        return 0
    first, second = _velocity(a, b), _velocity(b, c)
    if first is None or second is None:
        return 0
    u, v, s = first
    x, y, t = second
    cosine = (u * x + v * y) / (s * t)
    ratio = min(s, t) / max(s, t)
    return cosine * ratio if cosine >= 0.94 and ratio >= 0.60 else 0


class TemporalProjectile:
    """Independent short history. Only the current visible endpoint can be graded."""

    def __init__(self, threshold: int):
        self.threshold = threshold
        self.images = deque(maxlen=6)
        self.positions = deque(maxlen=3)
        self.layers = deque(maxlen=4)
        self.reported = deque(maxlen=12)
        self.reset()

    def reset(self):
        self.images.clear()
        self.positions.clear()
        self.layers.clear()
        self.reported.clear()
        self.last = None
        self.used = set()

    def remember(self, alerts):
        # Only a graded report in this lane can suppress a later path. A proposal
        # rejected by the zone or incident grader is not an observation here.
        for alert in alerts:
            for obj in alert.detected_objects or ():
                origin = obj.get("recovery_origin") or obj.get("shadow_origin")
                if origin in {"three_points", "temporal_three_points"}:
                    self.reported.append((origin, obj["trajectory_points"]))

    def repeated(self, path, shape):
        """Merge two reports of the same crossing, never unrelated simultaneous motion."""
        points = path["trajectory_points"]
        sx, sy = reference_factors(shape)
        x = (points[-1]["x"] - points[0]["x"]) * sx
        y = (points[-1]["y"] - points[0]["y"]) * sy
        for origin, prior in self.reported:
            if "temporal_three_points" not in (origin, path["shadow_origin"]):
                continue
            if points[0]["t"] > prior[-1]["t"]:
                continue
            u = (prior[-1]["x"] - prior[0]["x"]) * sx
            v = (prior[-1]["y"] - prior[0]["y"]) * sy
            if x * u + y * v <= 0.5 * math.hypot(x, y) * math.hypot(u, v):
                continue
            if any(
                abs(p["t"] - q["t"]) < 1e-5
                and math.hypot((p["x"] - q["x"]) * sx, (p["y"] - q["y"]) * sy) < 40
                for p in points
                for q in prior
            ):
                return True
        return False

    def observe(self, frame, index, timestamp, *, can_emit):
        if frame is None or not math.isfinite(timestamp):
            self.reset()
            return None
        h, w = frame.shape[:2]
        if self.last is not None:
            previous, t, shape = self.last
            if index != previous + 1 or shape != (h, w) or not 1 / 240 <= timestamp - t <= 1 / 15:
                self.reset()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        now = cv2.resize(gray, _GRID, interpolation=cv2.INTER_AREA)
        cells = _foreground(now, self.images, self.threshold) if len(self.images) == 6 else []
        if cells is None:
            self.reset()
            return None
        self.last = (index, timestamp, (h, w))
        self.images.append(now)
        moving = []
        positions = []
        for j, (_, box, center, _) in enumerate(cells):
            # Kinematics use the same 1920x1080 reference as ShadowPath.
            motion = (center[0] * 4, center[1] * 4)
            positions.append(motion)
            if any(math.dist(motion, old) < 40 for layer in self.positions for old in layer):
                continue
            area = (box[2] - box[0]) * (box[3] - box[1])
            moving.append(_Point(index, timestamp, j, box, center, motion, area, False))
        self.positions.append(positions)
        best = None
        quality = 0
        for c in moving:
            for j in range(1, min(2, len(self.layers)) + 1):
                for b in self.layers[-j]:
                    for k in range(j + 1, min(j + 2, len(self.layers)) + 1):
                        for a in self.layers[-k]:
                            score = _quality(a, b, c)
                            if score > quality:
                                best = (a, b, c)
                                quality = score
        self.layers.append(moving)
        self.used = {p for p in self.used if index - p[0] <= 4}
        if not best or not can_emit:
            return None
        keys = {(p.frame_id, p.index) for p in best}
        fresh = keys.isdisjoint(self.used)
        self.used.update(keys)
        if not fresh:
            return None
        end = best[-1]
        sx, sy = w / _GRID[0], h / _GRID[1]
        x, y, u, v = end.box
        return dict(
            class_name="fast_projectile",
            bbox=[math.floor(x * sx), math.floor(y * sy), math.ceil(u * sx), math.ceil(v * sy)],
            centroid=[end.center[0] * sx, end.center[1] * sy],
            confidence=cells[end.index][3],
            trajectory_points=[
                dict(t=p.timestamp, x=p.center[0] * sx, y=p.center[1] * sy) for p in best
            ],
            track_id=f"temporal-{best[0].frame_id}-{best[0].index}",
            shadow_origin="temporal_three_points",
        )
