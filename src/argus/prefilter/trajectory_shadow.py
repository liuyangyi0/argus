"""Causal, per-camera review of fast-motion observations without changing detection."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from argus.prefilter.motion_scale import reference_factors

# Exploratory velocities in 1080p reference pixels/second when scale is provided.
_MIN_SPEED = 1440.0
_MAX_SPEED = 7200.0
_MAX_CANDIDATES = 50  # FastMotionConfig.max_candidates_per_frame upper bound
# Allow timestamp subtraction error even when replay timestamps use epoch seconds.
_TIME_RTOL = 2e-5


@dataclass(frozen=True, slots=True)
class _Point:
    frame_id: int
    timestamp: float
    index: int
    box: tuple[int, int, int, int]
    center: tuple[float, float]
    motion_center: tuple[float, float]
    area: int
    selected: bool


@dataclass(slots=True)
class _Frame:
    frame_id: int
    timestamp: float
    points: list[_Point]
    # Current index -> previous observation. Points have no reference to their
    # frame, so even a very long track cannot keep older history alive.
    incoming: dict[int, _Point] = field(default_factory=dict)


def _number(value: object) -> bool:
    return type(value) in (float, int) and 0 <= value < 2**53


def _parse(
    row: dict, frame_id: int, timestamp: float, index: int, factors=(1.0, 1.0)
) -> _Point | None:
    if not isinstance(row, dict):
        return None
    box, center = row.get("bbox"), row.get("centroid")
    if (
        not isinstance(box, (list, tuple))
        or len(box) != 4
        or not all(_number(v) and int(v) == v for v in box)
        or not isinstance(center, (list, tuple))
        or len(center) != 2
        or not all(_number(v) for v in center)
        or type(row.get("selected")) is not bool
        or not _number(row.get("confidence"))
        or row["confidence"] > 1
    ):
        return None
    x, y, u, v = map(int, box)
    if not (x <= center[0] < u and y <= center[1] < v):
        return None
    motion_center = (center[0] * factors[0], center[1] * factors[1])
    return _Point(
        frame_id,
        timestamp,
        index,
        (x, y, u, v),
        tuple(center),
        motion_center,
        (u - x) * (v - y),
        row["selected"],
    )


def _overlaps(a: _Point, b: _Point) -> bool:
    x, y, u, v = a.box
    x2, y2, u2, v2 = b.box
    overlap = max(0, min(u, u2) - max(x, x2)) * max(0, min(v, v2) - max(y, y2))
    return overlap >= 0.30 * (a.area + b.area - overlap)


def _fast(speed: float | np.ndarray) -> bool | np.ndarray:
    return (speed >= _MIN_SPEED * (1 - _TIME_RTOL)) & (speed < _MAX_SPEED * (1 - _TIME_RTOL))


def _agrees(s, t, dot):
    """Use the same speed ratio and direction test for scalar and batched paths."""
    limit = 2 * (1 + _TIME_RTOL)
    return (s <= limit * t) & (t <= limit * s) & (dot >= 0.8 * s * t)


def _velocity(a: _Point, b: _Point) -> tuple[float, float, float] | None:
    dt = b.timestamp - a.timestamp
    vx = (b.motion_center[0] - a.motion_center[0]) / dt
    vy = (b.motion_center[1] - a.motion_center[1]) / dt
    speed = math.hypot(vx, vy)
    if not _fast(speed):
        return None
    return vx, vy, speed


def _consistent(a: _Point, b: _Point, c: _Point) -> bool:
    first, second = _velocity(a, b), _velocity(b, c)
    if not first or not second:
        return False
    x, y, s = first
    u, v, t = second
    return _agrees(s, t, x * u + y * v)


def _nearest(point: _Point, others: list[_Point]) -> int | None:
    distances = [math.dist(point.motion_center, other.motion_center) for other in others]
    best = min(distances)
    return distances.index(best) if distances.count(best) == 1 else None


def _match(earlier: _Frame, current: _Frame) -> dict[int, _Point]:
    if not earlier.points or not current.points:
        return {}
    forward = [_nearest(p, current.points) for p in earlier.points]
    links = {}
    for p in current.points:
        index = _nearest(p, earlier.points)
        if index is None or forward[index] != p.index:
            continue
        old = earlier.points[index]
        if 0.5 <= p.area / old.area <= 2 and _velocity(old, p):
            links[p.index] = old
    return links


def _proposal(kind: str, *points: _Point) -> dict:
    return {
        "kind": kind,
        "bbox": list(points[-1].box),
        "frame_ids": [p.frame_id for p in points],
        "boxes": [list(p.box) for p in points],
        "candidate_indices": [p.index for p in points],
    }


def _isolated_paths(before: _Frame, middle: _Frame, after: _Frame) -> list[dict]:
    """Only a unique three-frame path confirms a short strong observation."""
    if not before.points or not after.points:
        return []
    neighbours = before.points + after.points
    mids = [p for p in middle.points if p.selected and not any(_overlaps(p, n) for n in neighbours)]
    if not mids:
        return []

    # Bounded matrices avoid cubic Python loops at high candidate counts.
    # Each row corresponds to one isolated middle observation.
    centers = np.asarray([p.motion_center for p in mids], dtype=np.float64)[:, None, :]
    areas = np.asarray([p.area for p in mids], dtype=np.float64)[:, None]

    def legs(side: _Frame):
        offset = np.asarray([p.motion_center for p in side.points]) - centers
        velocity = offset / (side.timestamp - middle.timestamp)
        speed = np.hypot(velocity[:, :, 0], velocity[:, :, 1])
        ratio = np.asarray([p.area for p in side.points], dtype=np.float64) / areas
        valid = (ratio >= 1 / 3) & (ratio <= 3) & _fast(speed)
        return velocity, speed, valid

    left, s, ok_left = legs(before)
    right, t, ok_right = legs(after)
    dot = left @ right.swapaxes(1, 2)
    paths = ok_left[:, :, None] & ok_right[:, None, :]
    paths &= _agrees(s[:, :, None], t[:, None, :], dot)
    proposals = []
    for index in np.flatnonzero(paths.sum(axis=(1, 2)) == 1):
        left_ids, right_ids = np.nonzero(paths[index])
        a, c = before.points[left_ids[0]], after.points[right_ids[0]]
        proposals.append(_proposal("triple_single", a, mids[index], c))
    return proposals


class TrajectoryShadow:
    """Retain two frames and their incoming links. Never store images or issue alerts.

    Pass an empty list for a valid comparison with no candidates. Call reset()
    on suppressed or unavailable frames. Each proposal is dated at its last point.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._frame_size = None
        self._prev: _Frame | None = None
        self._older: _Frame | None = None

    def observe(
        self, candidates: list[dict], *, frame_id: int, timestamp: float, frame_shape=None
    ) -> dict:
        """Consume FastMotionResult.review_candidates in capture order, using source seconds."""
        if (
            type(frame_id) is not int
            or not _number(frame_id)
            or not _number(timestamp)
            or not isinstance(candidates, list)
            or len(candidates) > _MAX_CANDIDATES
        ):
            self.reset()
            return {"state": "invalid_input", "proposals": []}
        try:
            factors = reference_factors(frame_shape)
        except ValueError:
            self.reset()
            return {"state": "invalid_input", "proposals": []}
        size = tuple(frame_shape[:2]) if frame_shape is not None else None
        changed = size != self._frame_size
        self._frame_size = size
        current = _Frame(frame_id, timestamp, [])
        for i, row in enumerate(candidates):
            point = _parse(row, frame_id, timestamp, i, factors)
            if point is None or (size and (point.box[2] > size[1] or point.box[3] > size[0])):
                self.reset()
                return {"state": "invalid_input", "proposals": []}
            current.points.append(point)

        prev, older = self._prev, self._older
        # A skipped source frame is different from a processed frame with no
        # observation. Only the latter can be bridged. Reject tiny or stale dt.
        if (
            prev is None
            or changed
            or frame_id != prev.frame_id + 1
            or not (1 / 240 <= timestamp - prev.timestamp <= 1 / 15)
        ):
            self._older, self._prev = None, current
            return {"state": "warming_up" if prev is None else "discontinuity", "proposals": []}

        current.incoming = _match(prev, current)
        proposals = [
            _proposal("adjacent", old, current.points[index])
            for index, old in current.incoming.items()
        ]
        if older is not None:
            # A gap link is tentative until two consecutive links agree. It
            # must not steal either end of a mutually matched adjacent pair.
            used = {p.index for p in prev.incoming.values() if p.frame_id == older.frame_id}
            for index, old in _match(older, current).items():
                if old.index not in used and index not in current.incoming:
                    current.incoming[index] = old
            for index, b in current.incoming.items():
                source = prev if b.frame_id == prev.frame_id else older
                a = source.incoming.get(b.index)
                c = current.points[index]
                if a is not None and c.frame_id - a.frame_id > 2 and _consistent(a, b, c):
                    proposals.append(_proposal("triple_gap", a, b, c))
            proposals.extend(_isolated_paths(older, prev, current))

        self._older, self._prev = prev, current
        return {"state": "reviewed", "proposals": proposals}
