"""Past-only checks for persistent contrast and lighting changes in a registered view."""

from __future__ import annotations

from collections import deque
from math import dist

import cv2
import numpy as np

from argus.prefilter.lighting_history import LightingHistory, gray_half
from argus.prefilter.material_glint import _pane
from argus.prefilter.stationary_shadow import _highlight
from argus.prefilter.trajectory_shadow import _overlaps, _parse


class BackgroundReview:
    """Photometry survives a global-motion veto, but positional links never do."""

    def __init__(self, regions, reference):
        self.regions = regions
        self.reference = reference
        self.lighting = LightingHistory()
        self.recent = deque(maxlen=4)
        self.reset()

    def reset(self):
        self.lighting.reset()
        self.recent.clear()
        self.previous = None
        self.decisions = {}
        self.selected = {}
        self.prior = {}

    def observe(self, frame, rows, index, timestamp, global_motion, protected):
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim < 2
            or frame.shape[:2] != self.reference.shape[:2]
        ):
            self.reset()
            return
        points = [_parse(r, index, timestamp, j) for j, r in enumerate(rows or [])]
        h, w = frame.shape[:2]
        if any(p is None or p.box[2] > w or p.box[3] > h for p in points):
            self.reset()
            return
        current = gray_half(frame)
        if self.previous is not None and current.shape != self.previous.shape:
            self.reset()
            return
        before = self.decisions
        self.decisions = {}
        self.prior = self.selected
        self.selected = {}
        if global_motion:
            self.recent.clear()
            self.prior = {}
        else:
            votes = self.lighting.prior_votes(self.reference, timestamp)
            for p in points:
                if not p.selected or p.box in protected:
                    continue
                self.selected[p.box] = p
                if (
                    votes is not None
                    and self.previous is not None
                    and votes.shape == current.shape
                ):
                    decision = self._evidence(p, current, votes, before)
                    if decision:
                        self.decisions[p.box] = decision
            self.recent.append(points)
            if not points:
                self.lighting.record(frame, self.reference, timestamp)
        self.previous = current

    def paired(self, box, points):
        """Bind the displayed trajectory to two actual consecutive strong observations."""
        now = self.selected.get(tuple(box))
        if now is None or len(points) != 2:
            return False
        a, b = points
        if dist(now.center, (b["x"], b["y"])) > 0.1:
            return False
        matches = [p for p in self.prior.values() if dist(p.center, (a["x"], a["y"])) <= 0.1]
        if len(matches) != 1:
            return False
        prev, = matches
        region = _pane(self.regions.route(prev.box, self.reference.shape))
        return region == _pane(self.regions.route(box, self.reference.shape))

    def _evidence(self, point, current, votes, before):
        x, y, r, b = point.box
        roi = np.s_[max(0, y//2-1):(b+1)//2+1, max(0, x//2-1):(r+1)//2+1]
        now, prev = current[roi], self.previous[roi]
        delta = now.astype(np.int16) - prev
        mag = np.abs(delta)
        mean = float(mag.mean())
        historic = votes[roi] >= 3
        matches = [any(_overlaps(point, p) for p in obs) for obs in self.recent]
        anchored = bool(matches and matches[-1])
        route = self.regions.route(point.box, self.reference.shape)
        pane = _pane(route)
        reason = None
        lit = int(historic.sum())
        if pane or route["material"] == "boundary":
            decision = _highlight(historic, now, prev, delta, mag, mean, anchored)
            if decision and (pane or decision[0] == "settled_highlight"):
                reason = decision[0]
            # A returning light can merge with a neighbouring component. Require
            # the previous footprint to remain bright and no separate new change.
            if pane and lit:
                for other, proof in before.items():
                    if proof["reason"] != "background_highlight_restored" or proof["pane"] != pane:
                        continue
                    u, v, s, t = other
                    if not (x <= u < s <= r and y <= v < t <= b):
                        continue
                    footprint = cv2.dilate(historic.astype(np.uint8), np.ones((3, 3), np.uint8))
                    if (np.count_nonzero(historic & (now >= 175)) >= 0.65 * lit
                            and not np.any((mag > 35) & (footprint == 0))):
                        reason = "light_continuation"
                        break
        elif (len(matches) >= 3 and all(matches[-3:]) and mean <= 16
              and np.count_nonzero(mag > 64) <= 0.04 * now.size):
            # Outside glass only an already stationary contrast patch is eligible.
            reason = "stationary_contrast"
        if not reason:
            return None
        return dict(
            reason="background_" + reason,
            pane=pane, lighting_samples=len(self.lighting.times), bright_pixels=lit,
            previous_overlap_frames=sum(matches), mean_frame_change=round(mean, 3),
        )
