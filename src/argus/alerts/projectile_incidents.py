"""Causal grouping of already graded projectile alerts for a single stream.

Input uses the alert_shadow_replay.serialize schema. Never feed the grouped
output back to a detector, tracker or grader. Retain the original alerts
alongside the links for audit. Create a new instance on a stream/epoch change.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from argus.prefilter.motion_scale import reference_factors

# Same 1080p-equivalent velocity band as the three-point path detector.
_MIN_SPEED, _MAX_SPEED = 1440.0, 7200.0
_MAX_AGE = 0.5  # from the FIRST report, never a sliding cooldown
_EPS = 1e-6  # native paths may use epoch seconds
_Point = tuple[float, complex]
_Path = tuple[_Point, ...]
_Scope = tuple[str, str]


@dataclass
class _Incident:
    key: _Scope
    first_id: str
    first_frame: int
    start: float
    severity: str
    path: _Path


def _path(alert, now, shape) -> _Path:
    objects = alert.get("objects")
    if not isinstance(objects, list) or len(objects) != 1:
        return ()
    obj = objects[0]
    if not isinstance(obj, dict) or obj.get("class_name") != "fast_projectile":
        return ()
    points = obj.get("trajectory_points")
    if not isinstance(points, list) or len(points) not in (1, 3):
        return ()
    sx, sy = reference_factors(shape)
    try:
        # Native and recovered observations have different time origins.
        # Anchor both paths to the frame carrying the final observation.
        end = points[-1]["t"]
        path = []
        for p in points:
            t, x, y = p["t"], p["x"], p["y"]
            if not all(type(n) in (float, int) and math.isfinite(n) for n in (t, x, y)):
                return ()
            if not (0 <= x < shape[1] and 0 <= y < shape[0]):
                return ()
            dt = t - end
            if not -_MAX_AGE <= dt <= 0:
                return ()
            point = (now + dt, complex(x * sx, y * sy))
            if path and (point[0] <= path[-1][0] + _EPS or not _fast(_velocity(path[-1], point))):
                return ()
            path.append(point)
        return tuple(path)
    except (KeyError, OverflowError, TypeError, ValueError):
        return ()


def _velocity(a: _Point, b: _Point) -> complex:
    return (b[1] - a[1]) / (b[0] - a[0])


def _fast(v):
    return _MIN_SPEED * (1 - 2e-5) <= abs(v) < _MAX_SPEED


def _cos(a, b):
    return (a.conjugate() * b).real / (abs(a) * abs(b)) if a and b else -1.0


def _position(path, t):
    a, b = path[:2] if t < path[1][0] else path[1:]
    return a[1] + (t - a[0]) * _velocity(a, b)


def _match(a: _Path, b: _Path) -> str | None:
    # Only an established path can absorb an isolated streak.
    if len(a) != 3 or b[0][0] < a[0][0] - _EPS or b[-1][0] <= a[-1][0] + _EPS:
        return None
    bridge = _velocity(a[-1], b[-1])
    va = _velocity(a[0], a[-1])
    if not _fast(bridge) or _cos(va, bridge) <= 0:
        return None
    if len(b) == 1:
        tail = _velocity(a[-2], a[-1])
        if (
            b[0][0] - a[-1][0] <= 0.2 + _EPS
            and _cos(va, bridge) >= 0.90
            and min(abs(va), abs(bridge)) >= 0.6 * max(abs(va), abs(bridge))
            and _cos(tail, bridge) >= 0.96
            and abs(tail - bridge) <= min(_MIN_SPEED, abs(bridge) / 3)
        ):
            return "single_continuation"
        return None

    vb = _velocity(b[0], b[-1])
    ta = (a[0][0] + a[-1][0]) / 2
    tb = (b[0][0] + b[-1][0]) / 2
    if tb <= ta + _EPS or _cos(vb, bridge) <= 0:
        return None
    # Under constant acceleration the secant velocity equals the velocity
    # at its midpoint. Check displacement as well as heading, including arcs.
    acceleration = (vb - va) / (tb - ta)

    def residual(p, q):
        expected = va + acceleration * ((p[0] + q[0]) / 2 - ta)
        return abs(_velocity(p, q) - expected)

    if residual(a[-1], b[-1]) > min(_MIN_SPEED, 0.4 * abs(bridge)):
        return None
    gap = b[0][0] - a[-1][0]
    if gap <= _EPS:
        # The greatest separation of two polylines occurs at a breakpoint.
        times = [t for t, _ in a + b if b[0][0] - _EPS <= t <= a[-1][0] + _EPS]
        if _cos(va, vb) < 0.90 or any(
            abs(_position(a, t) - _position(b, t)) > _MIN_SPEED / 15 for t in times
        ):
            return None
        return "overlapping_paths"
    if gap >= 1 / 15 - _EPS:
        # A gap large enough to estimate a second independent velocity
        # must also agree at the two closest (rather than final) points.
        across = _velocity(a[-1], b[0])
        if not _fast(across) or residual(a[-1], b[0]) > min(_MIN_SPEED * 2 / 3, abs(across) / 3):
            return None
    return "path_continuation"


class ProjectileIncidents:
    """Call once per frame, including empty frames. Return first reports and links."""

    def __init__(self, *, strict_consecutive_frames: bool = False):
        self._strict_consecutive_frames = bool(strict_consecutive_frames)
        self.reset()

    def reset(self):
        self._active: list[_Incident] = []
        self._last = None

    def group(self, alerts: list[dict], *, frame: int, timestamp: float, shape: tuple):
        if not math.isfinite(timestamp):
            self.reset()
            return list(alerts), []
        if self._last is not None:
            i, prior, size = self._last
            frame_step = frame - i
            dt = timestamp - prior
            if (
                frame_step <= 0
                or (self._strict_consecutive_frames and frame_step != 1)
                or dt <= 0
                or dt > _MAX_AGE + _EPS
                or shape[:2] != size
            ):
                self.reset()
        self._last = (frame, timestamp, shape[:2])
        self._active = [a for a in self._active if timestamp - a.start <= _MAX_AGE + _EPS]

        def scope(alert):
            return alert.get("camera_id"), alert.get("zone_id")

        def projectile(alert):
            return alert.get("type") == "projectile"

        counts = Counter(scope(a) for a in alerts if projectile(a))
        kept, links = [], []
        for alert in alerts:
            if not projectile(alert):
                kept.append(alert)
                continue
            key = scope(alert)
            path = _path(alert, timestamp, shape)
            uid, severity = alert.get("id"), alert.get("severity")
            if (
                not path
                or counts[key] != 1
                or not all(isinstance(x, str) and x for x in (*key, uid, severity))
            ):
                # Ambiguous or multi-object reports break association in this zone.
                self._active = [a for a in self._active if a.key != key]
                kept.append(alert)
                continue
            matches = [
                (a, reason)
                for a in self._active
                if a.key == key and (reason := _match(a.path, path))
            ]
            if len(matches) == 1 and matches[0][0].severity == severity:
                parent, reason = matches[0]
                links.append(
                    dict(
                        id=uid,
                        first_id=parent.first_id,
                        first_frame=parent.first_frame,
                        reason=reason,
                    )
                )
                parent.path = path
            else:
                kept.append(alert)
                if len(path) == 3:
                    self._active.append(_Incident(key, uid, frame, timestamp, severity, path))
        return kept, links
