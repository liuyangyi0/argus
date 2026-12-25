"""Optional three-observation corroboration for the isolated projectile grader."""

from __future__ import annotations
from collections import deque
from math import dist

from argus.prefilter.motion_scale import reference_factors
from argus.prefilter.trajectory_shadow import _parse, _velocity


class ShadowPath:
    """Bounded causal paths. Never bridge unavailable frames or emit a past box."""

    def __init__(self, *, recover_partial=False):
        self.recover_partial = recover_partial
        self.history = deque(maxlen=6)
        self.background = deque(maxlen=3)
        self.recent = deque(maxlen=8)
        self.corroborated = set()
        self._frame_size = None

    def reset(self):
        self._frame_size = None
        self.corroborated.clear()
        self.history.clear()
        self.background.clear()
        self.recent.clear()

    def observe(self, rows, *, frame_id: int, timestamp: float, frame_shape=None):
        self.corroborated.clear()
        if rows is None or len(rows) > 5:
            self.reset()
            return []
        try:
            factors = reference_factors(frame_shape)
        except ValueError:
            self.reset()
            return []
        size = tuple(frame_shape[:2]) if frame_shape is not None else None
        if self.history:
            last, t, _ = self.history[-1]
            if (
                size != self._frame_size
                or last + 1 != frame_id
                or not 1 / 240 <= timestamp - t <= 1 / 15
            ):
                self.reset()
        self._frame_size = size
        points = [_parse(r, frame_id, timestamp, n, factors) for n, r in enumerate(rows)]
        if any(p is None or (size and (p.box[2] > size[1] or p.box[3] > size[0])) for p in points):
            self.reset()
            return []
        # Static glints repeatedly detected in the same places can make a
        # plausible line if different neighbours are linked across frames.
        # Require each leg to move into a previously unoccupied position.
        moving = [
            p
            for p in points
            if not any(
                dist(p.motion_center, prev.motion_center)
                < min(40.0, 1200.0 * (timestamp - prev.timestamp))
                for cells in self.background
                for prev in cells
            )
        ]
        self.background.append(points)
        # The same physical crossing can yield many overlapping triples.
        # Keep their identities for six input frames, even on a quiet observation.
        used = {p for i, keys in self.recent if frame_id - i <= 6 for p in keys}
        paths = []
        growth = 6 if self.recover_partial else 3
        for c in moving:
            best = None
            for mid, _, cells in reversed(self.history):
                if frame_id - mid > 3:
                    break
                for b in cells:
                    if not 1 / growth <= b.area / c.area <= 3:
                        continue
                    v = _velocity(b, c)
                    if v is None:
                        continue
                    for start, _, first in self.history:
                        if not 1 <= mid - start <= 3:
                            continue
                        for a in first:
                            if not 1 / growth <= a.area / b.area <= 3:
                                continue
                            u = _velocity(a, b)
                            if u is None:
                                continue
                            speed_ratio = min(u[2], v[2]) / max(u[2], v[2])
                            partial = b.area > 3 * a.area or c.area > 3 * b.area
                            ordinary = not partial and speed_ratio >= 0.60
                            # A clipped/blurred leading observation can grow,
                            # and a missed frame can skew a measured velocity.
                            # Never relax both checks, nor prefer such a link.
                            if not ordinary and (
                                not self.recover_partial
                                or speed_ratio < 0.45
                                or (
                                    speed_ratio < 0.60
                                    and (partial or mid - start == frame_id - mid)
                                )
                            ):
                                continue
                            cos = (u[0] * v[0] + u[1] * v[1]) / (u[2] * v[2])
                            if (
                                cos < (0.94 if ordinary else 0.96)
                                or dist(a.motion_center, c.motion_center) < 160
                            ):
                                continue
                            quality = (ordinary, cos * speed_ratio)
                            if best is None or quality > best[0]:
                                best = (quality, (a, b, c))
            if best is None:
                continue
            a, b, c = best[1]
            # Strong endpoints stay on the regular path. Preserve their
            # motion evidence even when this triple has already been used.
            self.corroborated.add(c.box)
            keys = {(p.frame_id, p.index) for p in (a, b, c)}
            fresh = keys.isdisjoint(used)
            used.update(keys)
            self.recent.append((frame_id, keys))
            # A strong observation follows the unchanged primary path.
            if not fresh or any(p.selected for p in (a, b, c)):
                continue
            paths.append(
                {
                    "class_name": "fast_projectile",
                    "bbox": list(c.box),
                    "confidence": rows[c.index]["confidence"],
                    "shadow_origin": "three_points",
                    "centroid": list(c.center),
                    "trajectory_points": [
                        dict(t=p.timestamp, x=p.center[0], y=p.center[1]) for p in (a, b, c)
                    ],
                    "track_id": f"shadow-{a.frame_id}-{a.index}",
                }
            )
        # A candidate still at the departure point in an intervening
        # frame is evidence of flicker. Retire that observation before
        # future links. Adjacent steps have already been evaluated.
        if points:
            for i, (index, t, cells) in enumerate(self.history):
                if frame_id - index <= 2:
                    cells = [
                        prev
                        for prev in cells
                        if not any(
                            (not self.recover_partial or p.area * 3 >= prev.area)
                            and dist(prev.motion_center, p.motion_center)
                            < min(40.0, 1200.0 * (timestamp - t))
                            for p in points
                        )
                    ]
                    self.history[i] = index, t, cells
        self.history.append((frame_id, timestamp, moving))
        return paths
