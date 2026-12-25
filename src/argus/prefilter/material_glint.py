"""Causal, post-grade review of compact specular flashes at glass edges."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from argus.prefilter.glint_shadow import GlintShadow
from argus.prefilter.motion_scale import reference_factors

_FAST = 1440.0  # measured px/s in the motion calibration view
_RADIUS = 48.0


def _pane(route):
    if route["coarse"] != 1.0 or route["fine"] is None or route["fine"] < 0.5:
        return None
    return route["panel"] or route["rim"] or route["boundary"]


def _number(v):
    return type(v) in (float, int) and math.isfinite(v)


def _motion(points, scale):
    if not isinstance(points, list) or not points:
        return None
    peak = 0.0
    last = None
    for p in points:
        if not isinstance(p, dict) or not all(_number(p.get(k)) for k in ("t", "x", "y")):
            return None
        if last:
            dt = p["t"] - last["t"]
            if dt <= 0 or dt > 0.25:
                return None
            peak = max(
                peak,
                math.hypot((p["x"] - last["x"]) * scale[0], (p["y"] - last["y"]) * scale[1]) / dt,
            )
        last = p
    return peak


class MaterialGlint:
    """Adjacent weak candidates can explain a long streak with little displacement.

    Only positions from the same pane are remembered. A second spot can
    corroborate a point-sized glint only if it has independent optical and
    temporal evidence on that pane. No future frame is used.
    """

    def __init__(self, regions):
        self.regions = regions
        self.scale = reference_factors(regions.mask.shape)
        self.history = deque(maxlen=600)

    def reset(self):
        self.history.clear()

    def observations(self, frame, candidates):
        observed = {}
        if (
            frame is None
            or not isinstance(frame, np.ndarray)
            or frame.shape[:2] != self.regions.mask.shape[:2]
            or not isinstance(candidates, list)
        ):
            return observed
        sx, sy = self.scale
        for row in candidates:
            if not isinstance(row, dict):
                continue
            box = row.get("bbox")
            route = self.regions.route(box, frame.shape)
            pane = _pane(route)
            # An unselected fragment may be trimmed entirely by refinement.
            # It cannot itself be suppressed or establish a pane identity.
            if not pane and not (route["coarse"] == 1.0 and row.get("selected") is False):
                continue
            x, y, r, b = box
            if max((r - x) * sx, (b - y) * sy) > _RADIUS:
                continue
            center = row.get("centroid")
            if not (
                isinstance(center, (list, tuple))
                and len(center) == 2
                and all(_number(n) for n in center)
                and x <= center[0] <= r
                and y <= center[1] <= b
            ):
                continue
            point = (center[0] * sx, center[1] * sy)
            observed[tuple(box)] = (pane, point, row.get("selected") is True)
        return observed

    def remember(self, index, timestamp, observed):
        if observed:
            self.history.append(
                (
                    index,
                    timestamp,
                    tuple((pane, point, box) for box, (pane, point, _) in observed.items()),
                )
            )

    def _support(self, index, timestamp, pane, center, box):
        nearby = 0
        steps = 0
        pos = center
        time = timestamp
        for i, t, points in reversed(self.history):
            if timestamp - t > 10:
                break
            spots = [p for key, p, _ in points if key == pane]
            # Only the immediately preceding weak box fully contained by
            # the current, validated edge highlight may cross refinement.
            if i == index - 1 and not spots:
                x, y, r, b = box
                spots = [
                    p
                    for key, p, (u, v, w, h) in points
                    if key is None and x <= u < w <= r and y <= v < h <= b
                ]
            if not spots:
                continue
            if any(math.dist(center, p) <= _RADIUS for p in spots):
                nearby += 1
            if i == index - steps - 1 and 0 < time - t <= 1 / 15:
                previous = min(spots, key=lambda p: math.dist(pos, p))
                if math.dist(previous, pos) < _FAST * (time - t) * 0.5:
                    steps += 1
                    pos, time = previous, t
        return nearby, steps

    def review(self, alert, routes, index, timestamp, frame, reference, observed, glints):
        objects = alert.get("objects")
        if (
            len(routes) != 1
            or not _pane(routes[0])
            or not isinstance(objects, list)
            or len(objects) != 1
            or not isinstance(objects[0], dict)
        ):
            return dict(keep=True, reason="no_single_glass_target")
        obj = objects[0]
        box = routes[0]["bbox"]
        if (
            obj.get("class_name") != "fast_projectile"
            or obj.get("shadow_origin")
            or obj.get("object_safety_alert_contributed") is not False
            or type(obj.get("track_id")) is not int
            or alert.get("boxes") != [box]
            or obj.get("bbox") != box
        ):
            return dict(keep=True, reason="protected_target")
        current = observed.get(tuple(box))
        if current is None or not current[2]:
            return dict(keep=True, reason="no_candidate")
        pane, center, _ = current
        trajectory = obj.get("trajectory_points")
        speed = _motion(trajectory, self.scale)
        estimate = obj.get("speed_px_per_sec")
        if speed is None or not _number(estimate) or estimate < 0 or speed >= _FAST:
            return dict(keep=True, reason="motion_protected")
        nearby, steps = self._support(index, timestamp, pane, center, box)
        stats = dict(
            nearby_frames=nearby,
            slow_steps=steps,
            measured_peak=round(speed, 2) if len(trajectory) > 1 else None,
        )
        if estimate * min(self.scale) >= _FAST and (len(trajectory) > 1 or steps < 2):
            return dict(keep=True, reason="possible_fast_motion", **stats)
        if (
            frame is None
            or not isinstance(frame, np.ndarray)
            or reference is None
            or not isinstance(reference, np.ndarray)
            or reference.shape != frame.shape
            or frame.shape[:2] != self.regions.mask.shape[:2]
        ):
            return dict(keep=True, reason="missing_reference", **stats)
        x, y, r, b = box
        change = frame[y:b, x:r].astype(np.int16) - reference[y:b, x:r]
        if change.size == 0:
            return dict(keep=True, reason="missing_reference", **stats)
        if np.mean(change) < 15 or (change.mean(-1) < -12).mean() >= 0.10:
            return dict(keep=True, reason="non_additive_change", **stats)
        scale = 1 / max(self.scale)
        bright = GlintShadow._signature(frame, box, scale)
        if bright and (nearby >= 2 or steps >= 1):
            return dict(keep=False, reason="glass_glint", **bright, **stats)
        # A tiny second highlight may be attenuated by registration. Require
        # an independently rejected, distinct repeated glint on the same pane.
        if len(trajectory) == 1 and max(r - x, b - y) <= 8 * scale and isinstance(glints, list):
            for other in glints:
                if not isinstance(other, dict) or other.get("reason") != "repeated_glint":
                    continue
                partner = other.get("bbox")
                if _pane(self.regions.route(partner, frame.shape)) != pane:
                    continue
                u, v, w, h = partner
                distance = math.dist(((u + w) / 2, (v + h) / 2), ((x + r) / 2, (y + b) / 2)) / scale
                if not _RADIUS < distance <= 3 * _RADIUS:
                    continue
                if not GlintShadow._signature(frame, partner, scale):
                    continue
                signature = GlintShadow._signature(frame, box, scale, companion=True)
                if signature:
                    return dict(
                        keep=False, reason="companion_glint", partner=partner, **stats, **signature
                    )
        return dict(keep=True, reason="unconfirmed_glint", **stats)
