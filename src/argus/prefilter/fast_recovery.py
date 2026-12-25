"""Causal fast candidates independent of the glass peer and its decisions."""

from __future__ import annotations

from itertools import count
from math import dist

import numpy as np

from argus.prefilter.fast_motion import FastMotionCandidate, FastMotionResult
from argus.prefilter.motion_scale import reference_factors

from argus.prefilter.shadow_path import ShadowPath
from argus.prefilter.temporal_projectile import TemporalProjectile


def consistent_speed(path, shape):
    """Require the ordinary path's speed agreement even with missing samples."""
    sx, sy = reference_factors(shape)
    points = path["trajectory_points"]
    if len(points) != 3:
        return False
    speeds = []
    for a, b in zip(points, points[1:]):
        dt = b["t"] - a["t"]
        if dt <= 0:
            return False
        speeds.append(dist((a["x"] * sx, a["y"] * sy), (b["x"] * sx, b["y"] * sy)) / dt)
    return min(speeds) > 0 and min(speeds) >= 0.60 * max(speeds)


class FastTrajectoryRecovery:
    """One camera's weak three-point and registered-foreground histories."""

    def __init__(self, threshold: int):
        # Native tracks start at +1. Do not recycle IDs across seeks or gaps.
        self._ids = count(-1, -1)
        self.path = ShadowPath(recover_partial=True)
        self.temporal = TemporalProjectile(threshold)
        self._stream = None

    @property
    def stream(self):
        """Current recovery epoch, also used by the independent glass review."""
        return self._stream

    def reset(self):
        self.path.reset()
        self.temporal.reset()
        self._stream = None

    def observe(self, frame, candidates, *, index, timestamp, global_motion=False, stream=None):
        if self._stream != stream:
            self.reset()
            self._stream = stream
        if frame is None or (candidates is None and not global_motion):
            self.reset()
            return []
        # Global motion may fill the native area budget. The image can still
        # update short-term background history but cannot confirm an endpoint.
        rows = None if global_motion else candidates
        paths = self.path.observe(
            rows, frame_id=index, timestamp=timestamp, frame_shape=frame.shape
        )
        extra = self.temporal.observe(frame, index, timestamp, can_emit=rows is not None)
        if rows is None or any(c["selected"] for c in rows):
            return []
        if extra and not paths:
            paths = [extra]
        results = []
        for path in paths:
            # Accept partial silhouettes, but keep the peer's looser gap
            # extrapolation out of the primary high-severity lane.
            if not consistent_speed(path, frame.shape):
                continue
            if self.temporal.repeated(path, frame.shape):
                continue
            item = dict(path)
            item["recovery_origin"] = item.pop("shadow_origin")
            item["track_id"] = "recovery-" + str(item["track_id"]).removeprefix("shadow-")
            results.append(item)
        return results

    def remember(self, alerts):
        self.temporal.remember(alerts)

    def as_result(self, paths, shape):
        """Adapt measured endpoints to the native scoring/recording contract."""
        heat = np.zeros(shape[:2], dtype=np.float32)
        items = []
        for path in paths:
            x, y, r, b = path["bbox"]
            points = [(p["t"], p["x"], p["y"]) for p in path["trajectory_points"]]
            distance = sum(dist(a[1:], c[1:]) for a, c in zip(points, points[1:]))
            score = float(path["confidence"])
            items.append(
                FastMotionCandidate(
                    bbox=(x, y, r, b),
                    centroid=tuple(path["centroid"]),
                    area_px=(r - x) * (b - y),
                    streak_length_px=0.0,
                    confidence=score,
                    track_id=next(self._ids),
                    trajectory=points,
                    recovery_origin=path["recovery_origin"],
                    speed_px_per_sec=distance / (points[-1][0] - points[0][0]),
                )
            )
            heat[y:b, x:r] = np.maximum(heat[y:b, x:r], score)
        return FastMotionResult(
            has_detection=bool(items),
            candidates=items,
            anomaly_map=heat,
            max_confidence=max((c.confidence for c in items), default=0.0),
        )
