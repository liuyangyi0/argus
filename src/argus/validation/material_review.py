"""One opt-in shadow entry point for every graded channel on a registered stream."""

from __future__ import annotations

import math

import numpy as np

from argus.prefilter.material_glint import MaterialGlint
from argus.prefilter.material_mask import MaterialGlassMask
from argus.validation.appearance_review import review
from argus.validation.static_history import StaticHistory


class MaterialReview:
    """Route *all* graded alerts, retaining old appearance and history decisions.

    Call once per source frame. Pixels must be registered at sample times and
    when alerts are present. Candidate positions are in reference coordinates.
    One instance per camera, session and starting view.
    """

    def __init__(self, reference, glass, coarse, *, ssim_threshold=0.7):
        self.history = StaticHistory(reference, glass)
        self.reference = reference.copy()
        self.regions = MaterialGlassMask("review", glass, coarse_mask=coarse)
        self.glint = MaterialGlint(self.regions)
        self.threshold = ssim_threshold
        self.reset()

    def reset(self):
        self.last = None
        self.history.reset()
        self.glint.reset()

    def needs_sample(self, timestamp):
        return self.history.needs_sample(timestamp)

    def step(self, index, timestamp, frame, alerts, *, fast_candidates=None, glints=None):
        if self.last is not None:
            i, t = self.last
            if i + 1 != index or not 0 < timestamp - t <= 1:
                self.reset()
            elif timestamp - t > 1 / 15:
                self.glint.reset()
        if (
            not isinstance(frame, np.ndarray)
            or frame.shape != self.reference.shape
            or frame.dtype != np.uint8
            or not math.isfinite(timestamp)
        ):
            self.reset()
            frame = None
        else:
            self.last = (index, timestamp)
        shape = frame.shape if frame is not None else None
        routes = [self.regions.route_alert(a, shape) for a in alerts]
        observed = self.glint.observations(frame, fast_candidates)
        prior = [
            review(a, frame, self.reference, self.regions.mask, ssim_threshold=self.threshold)
            for a in alerts
        ]
        eligible = [a for a, p in zip(alerts, prior, strict=True) if p["keep"]]
        old = iter(self.history.step(index, timestamp, frame, eligible))
        results = []
        for alert, route, appearance in zip(alerts, routes, prior, strict=True):
            history = next(old) if appearance["keep"] else None
            previous = history if history is not None else appearance
            outcome = previous
            if frame is not None and previous["keep"] and alert.get("type") == "projectile":
                outcome = self.glint.review(
                    alert, route, index, timestamp, frame, self.reference, observed, glints
                )
            results.append(
                dict(
                    appearance=appearance,
                    history=history,
                    routes=route,
                    baseline_keep=previous["keep"],
                    **outcome,
                )
            )
        if frame is not None:
            self.glint.remember(index, timestamp, observed)
        return results
