"""Causal, per-stream glass review after grading. Never feed decisions to the grader."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from argus.validation.appearance_review import _valid_box


@dataclass(frozen=True)
class _Sample:
    time: float
    index: int
    view: np.ndarray


@dataclass(frozen=True)
class _Report:
    time: float
    index: int
    uid: str
    scope: tuple
    box: tuple
    appearance: np.ndarray


def _overlap(a, b):
    x, y, right, bottom = a
    lft, top, r, bot = b
    area = max(0, min(right, r) - max(x, lft)) * max(0, min(bottom, bot) - max(y, top))
    return area / ((right - x) * (bottom - y) + (r - lft) * (bot - top) - area)


def _gray(a):
    return a[..., 0] * 0.114 + a[..., 1] * 0.587 + a[..., 2] * 0.299


def _difference(a, b):
    return np.abs(a.astype(np.float32, copy=False) - b).mean(axis=-1)


def _same(delta):
    # Compare the body AND the local residual. A small second object may
    # contribute little to the average error in a large overlapping box.
    return float(delta.mean()) <= 8 and float(np.percentile(delta, 95)) <= 20 and delta.max() < 48


class StaticHistory:
    """One instance per registered camera and reference. All times are media seconds.

    Keep a dense recent history and a sparser long history. These are past
    observations, not trusted background. An unbroken stationary foreground
    can never validate itself merely by surviving in the buffer.
    """

    def __init__(self, reference, glass):
        if reference.dtype != np.uint8 or reference.ndim != 3 or reference.shape[2] != 3:
            raise ValueError("expected a registered uint8 BGR reference")
        if glass.shape != reference.shape[:2] or glass.dtype != np.bool_:
            raise ValueError("glass mask must match the reference")
        self._glass = glass.copy()
        h, w = glass.shape
        ratio = min(1.0, 480 / w, 270 / h)
        self._size = max(1, round(w * ratio)), max(1, round(h * ratio))
        self._ref = self._compact(reference)
        self.reset()

    def reset(self):
        self._recent = deque(maxlen=90)
        self._long = deque(maxlen=180)
        self._reports = deque(maxlen=64)
        self._last = None

    def _compact(self, frame):
        if frame.shape[1::-1] == self._size:
            return frame.copy()
        return cv2.resize(frame, self._size, interpolation=cv2.INTER_AREA)

    def needs_sample(self, timestamp):
        return not self._recent or timestamp - self._recent[-1].time >= 1.0 - 1e-6

    def _samples(self, now):
        cut = self._recent[0].time if self._recent else now
        return [s for s in self._long if now - 900 <= s.time < cut] + list(self._recent)

    def _scaled_box(self, box):
        x, y, right, bottom = box
        w, h = self._size
        sx, sy = w / self._glass.shape[1], h / self._glass.shape[0]
        return int(x * sx), int(y * sy), math.ceil(right * sx), math.ceil(bottom * sy)

    def _continuation(self, p, box, now):
        # Check the entire interval at the history cadence. A return to
        # the starting appearance or a new foreground breaks association.
        x, y, r, b = self._scaled_box(
            (
                min(box[0], p.box[0]),
                min(box[1], p.box[1]),
                max(box[2], p.box[2]),
                max(box[3], p.box[3]),
            )
        )
        prior = p.appearance[y:b, x:r]
        between = [s.view[y:b, x:r] for s in self._recent if s.time > p.time]
        start = self._ref[y:b, x:r]
        if len(between) < 2 or _difference(prior, start).mean() < 16:
            return False
        for view in [*between, now[y:b, x:r]]:
            if _difference(view, start).mean() < 10 or not _same(_difference(view, prior)):
                return False
        return True

    def _moving_shadow(self, box, view, metrics):
        """Check whether a much larger, darkening region moves with the patch.

        Spatial spill on a single image is insufficient. Compare per-pixel
        brightness traces to the core mean over the last twenty samples.
        Exclude a guard band so box jitter cannot explain the outside vote.
        """
        x, y, r, b = box
        pad = max(4, round(min(self._size) * 0.09))
        left, top = max(0, x - pad), max(0, y - pad)
        area = np.s_[top : b + pad, left : r + pad]
        core = np.s_[y - top : b - top, x - left : r - left]
        group = [s.view[area] for s in list(self._recent)[-20:]]
        baseline = _gray(self._ref[area].astype(np.float32))
        changes = baseline - _gray(np.stack([*group, view[area]]).astype(np.float32))
        trace = changes[:, core[0], core[1]].mean((1, 2))
        # Require a visible pre-shadow state and a non-constant trace.
        if trace.std() < 8 or np.count_nonzero(np.abs(trace[:-1]) < 8) < 2:
            return False
        centered = changes - changes.mean(0)
        sigma = centered.std(0)
        corr = (centered * (trace - trace.mean())[:, None, None]).mean(0) / (
            np.maximum(1, sigma) * trace.std()
        )
        mask = (corr >= 0.7) & (sigma >= 7) & (changes[-1] > 15)
        inside = float(mask[core].mean())
        gap = max(1, round(pad / 8))
        mask[max(0, y - top - gap) : b - top + gap, max(0, x - left - gap) : r - left + gap] = False
        outside = float(mask.sum() / ((b - y) * (r - x)))
        metrics.update(synchronous_inside=inside, synchronous_outside=outside)
        return inside >= 0.60 and outside >= 1.5

    def _review(self, alert, index, timestamp, view):
        if alert.get("type") != "persistent_change":
            return dict(keep=True, reason="other_channel")
        objects = alert.get("objects")
        if not isinstance(objects, list) or len(objects) != 1 or not isinstance(objects[0], dict):
            return dict(keep=True, reason="ambiguous")
        obj = objects[0]
        box = obj.get("bbox")
        if (
            obj.get("class_name") != "static_foreign"
            or type(obj.get("track_id")) is not int
            or obj.get("object_safety_alert_contributed") is not False
            or obj.get("observed") is False
            or not _valid_box(box, self._glass.shape)
            or alert.get("boxes") != [box]
        ):
            return dict(keep=True, reason="protected_channel")
        scope = tuple(alert.get(key) for key in ("camera_id", "zone_id", "severity"))
        if not all(isinstance(s, str) and s for s in (*scope, alert.get("id"))):
            return dict(keep=True, reason="ambiguous")
        x0, y0, r0, b0 = box
        coverage = float(self._glass[y0:b0, x0:r0].mean())
        x, y, r, b = self._scaled_box(box)
        if coverage < 0.60 or min(r - x, b - y) < 2:
            return dict(keep=True, reason="outside_glass", glass=coverage)
        # Bound the temporary comparison stack, and leave large occlusions alone.
        if (r - x) * (b - y) > self._size[0] * self._size[1] * 0.10:
            return dict(keep=True, reason="large_foreground", glass=coverage)
        sl = np.s_[y:b, x:r]
        now = view[sl].astype(np.float32)
        original = self._ref[sl].astype(np.float32)

        def keep(reason, **kw):
            self._reports.append(_Report(timestamp, index, alert["id"], scope, tuple(box), view))
            return dict(keep=True, reason=reason, glass=coverage, **kw)

        nearby = [
            p
            for p in self._reports
            if p.scope[:2] == scope[:2]
            and 0 < timestamp - p.time <= 60
            and _overlap(p.box, box) >= 0.50
        ]
        if any(p.scope != scope for p in nearby):
            return keep("changed_severity")
        if len(nearby) == 1:
            first = nearby[0]
            if _overlap(first.box, box) >= 0.75 and self._continuation(first, box, view):
                return dict(
                    keep=False,
                    reason="continuous_repeat",
                    first_id=first.uid,
                    first_frame=first.index,
                    glass=coverage,
                )

        samples = self._samples(timestamp)
        if len(samples) < 12:
            return keep("cold_start", samples=len(samples))
        # Never count the observation being reviewed in its own history.
        history = np.stack([s.view[sl] for s in samples]).astype(np.float32)
        diffs = _difference(history, now)
        mae = diffs.mean((1, 2))
        start_delta = _difference(original, now)
        initial = float(start_delta.mean())
        metrics = dict(samples=len(samples), startup_mae=initial)
        if _same(start_delta) and np.count_nonzero(mae[-8:] > 20) >= 2:
            return dict(keep=False, reason="returned_background", glass=coverage, **metrics)

        # Ignore the last few seconds when deciding whether the surface has
        # cycled through earlier appearances. Require older matches, a visible
        # intervening departure and several separate changes in the past.
        ages = np.array([timestamp - s.time for s in samples])
        old = ages >= 10
        between = np.flatnonzero(mae > max(16, initial * 0.5))
        limit = int(between[-1]) if between.size else 0
        candidates = np.flatnonzero(old & (np.arange(len(mae)) < limit - 1))
        if len(candidates) >= 2 and initial >= 10:
            best = int(candidates[np.argmin(mae[candidates])])
            prev = history[old]
            delta = np.abs(np.diff(prev, axis=0)).mean((1, 2, 3))
            switches = int(np.count_nonzero((delta > 10) & np.r_[True, delta[:-1] <= 10]))
            close = diffs[candidates]
            matches = (mae[candidates] <= 10) & (np.percentile(close, 95, axis=(1, 2)) <= 24)
            metrics.update(
                nearest_frame=samples[best].index,
                nearest_mae=float(mae[best]),
                switches=switches,
                matches=int(matches.sum()),
            )
            # A single placement followed by removal gives two transitions.
            # It must not turn the next placement into familiar background.
            if switches >= 3 and matches.sum() >= 2 and _same(diffs[best]):
                return dict(keep=False, reason="recurring_appearance", glass=coverage, **metrics)
            # Reflected video content can change without exactly repeating.
            # Require frequent changes, broad temporal variation and agreement
            # with previously seen colours at each registered pixel.
            if switches >= 8 and mae[best] <= 16 and np.median(prev.std(0).mean(-1)) >= 15:
                local = np.min(close, axis=0)
                metrics["novel95"] = float(np.percentile(local, 95))
                if metrics["novel95"] <= 10 and local.max() < 24 and np.median(local) < 4:
                    return dict(keep=False, reason="variable_reflection", glass=coverage, **metrics)

        # Broad illumination can shift hue as well as luminance. Require
        # a correlated textured background and the same photometric change
        # outside the candidate. Never infer this from a flat patch alone.
        pad = 4
        left, top = max(0, x - pad), max(0, y - pad)
        area = np.s_[top : b + pad, left : r + pad]
        core = np.s_[y - top : b - top, x - left : r - left]
        patch = view[area].astype(np.float32)
        base = self._ref[area].astype(np.float32)
        lum = _gray(patch) - _gray(base)
        ring = np.ones(lum.shape, bool)
        ring[core] = False
        if not ring.any():
            return keep("insufficient_context", **metrics)
        shift = np.median(lum[core])
        same = float((np.sign(shift) * lum[ring] > 15).mean())
        ref_y, cur_y = _gray(original), _gray(now)
        contrast = float(ref_y.std())
        corr = float(
            np.mean((ref_y - ref_y.mean()) * (cur_y - cur_y.mean()))
            / max(1e-6, contrast * cur_y.std())
        )
        metrics.update(corr=corr, spill=same, shift=float(shift))
        if abs(shift) >= 18 and same >= 0.20 and contrast >= 8 and corr >= 0.85:
            # Estimate an additive BGR illumination component. Strong novel
            # residuals, including thin saturated objects, are protected.
            change = now - original
            residual = np.abs(change - np.median(change, axis=(0, 1)))
            metrics["residual95"] = float(np.percentile(residual, 95))
            if metrics["residual95"] <= 25 and residual.max() < 60:
                return dict(keep=False, reason="distributed_light", glass=coverage, **metrics)
            # A moving shadow may change both gain and offset. Fit a single
            # gain across the channels only if the texture survives intact.
            gain = float(cur_y.std() / contrast)
            if corr >= 0.95 and 0.5 <= gain <= 2:
                change = now - gain * original
                fitted = np.abs(change - np.median(change, axis=(0, 1)))
                metrics["gain"] = gain
                if np.percentile(fitted, 95) <= 20 and fitted.max() < 48:
                    return dict(keep=False, reason="shadow_contrast", glass=coverage, **metrics)
        # A moving reflection is often not an affine illumination change.
        # Demand preserved texture, limited colour novelty, temporal support
        # beyond the box, and no extreme new pixel in the compact crop.
        if (
            shift <= -20
            and contrast >= 6
            and corr >= 0.5
            and np.abs(now - original).max() < 115
            and np.percentile(np.ptp(now - original, axis=-1), 95) < 60
            and self._moving_shadow((x, y, r, b), view, metrics)
        ):
            return dict(keep=False, reason="moving_shadow", glass=coverage, **metrics)
        return keep("not_confirmed", **metrics)

    def step(self, index, timestamp, frame, alerts):
        """Consume a frame in order. Only sample instants and alert frames need pixels."""
        if self._last is not None:
            i, t = self._last
            if i + 1 != index or not 0 < timestamp - t <= 1.0:
                self.reset()
        if (
            not math.isfinite(timestamp)
            or not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
            or frame.shape[:2] != self._glass.shape
        ):
            self.reset()
            return [dict(keep=True, reason="unavailable") for _ in alerts]
        self._last = (index, timestamp)
        sample = self.needs_sample(timestamp)
        if not sample and not alerts:
            return []
        view = self._compact(frame)
        # Never resolve two simultaneous overlapping static reports by order.
        boxes = []
        for alert in alerts:
            raw = alert.get("boxes")
            boxes.append(
                [b for b in raw if _valid_box(b, self._glass.shape)]
                if alert.get("type") == "persistent_change" and isinstance(raw, list)
                else []
            )
        decisions = []
        for j, alert in enumerate(alerts):
            if any(
                _overlap(a, b) > 0
                for a in boxes[j]
                for k, other in enumerate(boxes)
                if j != k
                for b in other
            ):
                decisions.append(dict(keep=True, reason="ambiguous"))
            else:
                decisions.append(self._review(alert, index, timestamp, view))
        if sample:
            item = _Sample(timestamp, index, view)
            self._recent.append(item)
            if not self._long or timestamp - self._long[-1].time >= 5 - 1e-6:
                self._long.append(item)
        return decisions
