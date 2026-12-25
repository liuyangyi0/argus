"""Causal glass review of already graded, native single-point projectiles."""

from __future__ import annotations

import math

import numpy as np

from argus.prefilter.background_review import BackgroundReview
from argus.prefilter.glint_shadow import GlintShadow
from argus.prefilter.material_glint import MaterialGlint, _motion, _number
from argus.prefilter.material_mask import MaterialGlassMask


class PrimaryGlintReview:
    """One calibrated view. Independent of the shadow lane and future frames."""

    def __init__(self, regions: MaterialGlassMask, reference: np.ndarray, *, background=False):
        if (
            not isinstance(regions, MaterialGlassMask)
            or regions.coarse_mask is None
            or not isinstance(reference, np.ndarray)
            or reference.dtype != np.uint8
            or reference.shape != (*regions.mask.shape, 3)
        ):
            raise ValueError("expected two material masks and their registered BGR reference")
        self.reference = reference
        self.regions = regions
        self.spots = GlintShadow()
        self.material = MaterialGlint(regions)
        self.background = BackgroundReview(regions, reference) if background else None
        self.reset()

    def reset(self):
        if self.background is not None:
            self.background.reset()
        self.last = None
        self.spots.reset()
        self.material.reset()
        self.observed = {}
        self.protected = set()
        self.repeated = []

    def observe(self, frame, rows, *, index, timestamp, stream, corroborated, global_motion=False):
        """The current observation cannot vote for itself."""
        if (
            not isinstance(frame, np.ndarray)
            or frame.shape != self.reference.shape
            or frame.dtype != np.uint8
            or (not isinstance(rows, list) and not (global_motion and self.background is not None))
            or not math.isfinite(timestamp)
        ):
            self.reset()
            return
        if self.last is not None:
            i, t, source = self.last
            if source != stream or index != i + 1 or not 1 / 240 <= timestamp - t <= 1 / 15:
                self.reset()
            else:
                self.material.remember(i, t, self.observed)
        self.protected = set(corroborated)
        if self.background is not None:
            self.background.observe(frame, rows, index, timestamp, global_motion, self.protected)
        if global_motion:
            self.last = (index, timestamp, stream)
            self.observed = {}
            self.repeated = []
            self.spots.reset()
            self.material.reset()
            return
        self.observed = self.material.observations(frame, rows)
        panes = {}
        for box in self.observed:
            route = self.regions.route(box, frame.shape)
            if route["material"] == "glass" and route["coarse"] == 1.0:
                panes[box] = route["panel"]
        self.repeated = [
            r
            for r in self.spots.observe(
                frame, rows, frame_id=index, timestamp=timestamp, panes=panes
            )
            if tuple(r["bbox"]) not in self.protected
        ]
        self.last = (index, timestamp, stream)

    def review(self, alert, frame, *, index, timestamp, stream):
        """A missing or ambiguous association leaves the native alert untouched."""
        objects = alert.get("objects")
        if (
            self.last != (index, timestamp, stream)
            or alert.get("type") != "projectile"
            or not isinstance(objects, list)
            or len(objects) != 1
            or not isinstance(objects[0], dict)
        ):
            return dict(keep=True, reason="no_single_target")
        obj = objects[0]
        points = obj.get("trajectory_points")
        box = obj.get("bbox")
        speed = obj.get("speed_px_per_sec")
        if (
            obj.get("class_name") != "fast_projectile"
            or obj.get("recovery_origin")
            or obj.get("shadow_origin")
            or obj.get("object_safety_alert_contributed") is not False
            or type(obj.get("track_id")) is not int
            or obj["track_id"] < 1
            or not _number(speed)
            or speed < 0
            or not isinstance(points, list)
            or len(points) not in (1, 2)
            or _motion(points, self.material.scale) is None
            or not isinstance(box, list)
            or len(box) != 4
            or alert.get("boxes") != [box]
            or tuple(box) in self.protected
        ):
            return dict(keep=True, reason="protected_target")
        route = self.regions.route(box, frame.shape)
        paired = len(points) == 2
        if paired:
            if self.background is None or not self.background.paired(box, points):
                return dict(keep=True, reason="unconfirmed_pair")
            measured = _motion(points, self.material.scale)
            if measured >= 1440 or speed * min(self.material.scale) >= 1440:
                return dict(keep=True, reason="motion_protected")
        if self.background is not None:
            evidence = self.background.decisions.get(tuple(box))
            if evidence and (not paired or measured < 720 or
                             evidence["reason"] == "background_light_continuation"):
                return dict(keep=False, route=route, **evidence)
        if paired and measured >= 720:
            return dict(keep=True, reason="possible_motion")
        hit = self.observed.get(tuple(box))
        if hit is None or not hit[2] or not hit[0]:
            return dict(keep=True, reason="no_selected_glass_spot", route=route)
        # The one-point speed is streak extent times nominal FPS, not a
        # measured velocity. A repeated optical signature is independent evidence.
        for r in self.repeated:
            if r["bbox"] == box:
                return dict(keep=False, route=route, **r)
        verdict = self.material.review(
            alert, [route], index, timestamp, frame, self.reference, self.observed, self.repeated
        )
        return dict(route=route, **verdict)
