"""Causal review of localized, already graded SSIM and static shadow events.

Only the registered startup view is trusted. No learning from an event, frame
lookahead, coordinates, track whitelist or change to the primary dispatcher.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def _valid_box(box, shape):
    if not isinstance(box, (tuple, list)) or len(box) != 4 or any(type(x) is not int for x in box):
        return False
    x, y, right, bottom = box
    return 0 <= x < right <= shape[1] and 0 <= y < bottom <= shape[0]


def _features(reference, frame, glass, box):
    x, y, right, bottom = box
    # Inspect neighboring pixels in the same field of view, not just a
    # brightness change inside a possibly very tight detection rectangle.
    scale = min(frame.shape[0] / 1080, frame.shape[1] / 1920)
    pad = max(2, round(16 * scale))
    left, top = max(0, x - pad), max(0, y - pad)
    region = np.s_[top : bottom + pad, left : right + pad]
    core = np.s_[y - top : bottom - top, x - left : right - left]

    def image(view):
        data = cv2.cvtColor(view[region], cv2.COLOR_BGR2YCrCb)
        gray = data[:, :, 0]
        blur = cv2.GaussianBlur(gray, (0, 0), max(0.6, 1.2 * scale))
        return data, cv2.Canny(blur, 30, 65) > 0

    original, edges = image(reference)
    now, current_edges = image(frame)
    delta = now.astype(np.int16) - original
    lum = delta[:, :, 0]
    dark, bright = (lum[core] < -20).mean(), (lum[core] > 20).mean()
    surround = np.ones(lum.shape, dtype=bool)
    surround[core] = False
    outside = (-lum if dark >= bright else lum)[surround]
    spread = float((outside > 20).mean()) if outside.size else 0.0
    # Color can move along both chroma axes without crossing either
    # individual channel threshold (for example a muted purple label).
    chroma = np.hypot(delta[core][:, :, 1], delta[core][:, :, 2])

    # Allow small registration errors at pre-existing boundaries.
    radius = max(1, round(2 * scale))
    kernel = np.ones((2 * radius + 1,) * 2, dtype=np.uint8)

    def near(edge):
        return cv2.dilate(edge.astype(np.uint8), kernel).astype(bool)[core]

    aligned = edges[core] & near(current_edges)
    count = int(edges[core].sum())
    retained = float(aligned.sum() / count) if count > 0 else 0.0
    novel = current_edges[core] & ~near(edges)
    baseline = original[core][:, :, 0].astype(float)
    target = now[core][:, :, 0].astype(float)
    baseline -= baseline.mean()
    target -= target.mean()
    norm = math.sqrt(float(np.sum(baseline**2) * np.sum(target**2)))
    corr = float(np.sum(baseline * target) / norm) if norm else 0.0
    return dict(
        glass=float(glass[y:bottom, x:right].mean()),
        dark=float(dark),
        bright=float(bright),
        outside=spread,
        corr=corr,
        retained=retained,
        edge_count=count,
        novel=float(novel.mean()),
        contrast=float((np.abs(lum[core]) >= 64).mean()),
        color=float((chroma > 20).mean()),
        mae=float(np.abs(lum[core]).mean()),
    )


def review(alert, frame, reference, glass, *, ssim_threshold):
    """Return a reasoned decision without mutating the alert. Missing evidence passes."""
    kind = alert.get("type")
    objects = alert.get("objects")
    support = alert.get("map_support")
    if kind == "anomaly":
        if objects != [] or alert.get("boxes") != [] or not isinstance(support, dict):
            return dict(keep=True, reason="no_isolated_map")
        box = support.get("bbox")
    elif kind == "persistent_change":
        if not isinstance(objects, list) or len(objects) != 1 or not isinstance(objects[0], dict):
            return dict(keep=True, reason="ambiguous_static")
        obj = objects[0]
        box = obj.get("bbox")
        if (
            obj.get("class_name") != "static_foreign"
            or obj.get("object_safety_alert_contributed")
            or type(obj.get("track_id")) is not int
            or alert.get("boxes") != [box]
        ):
            return dict(keep=True, reason="independent_channel")
    else:
        return dict(keep=True, reason="other_channel")
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or not isinstance(reference, np.ndarray)
        or frame.shape != reference.shape
        or reference.dtype != frame.dtype
        or not isinstance(glass, np.ndarray)
        or glass.shape != frame.shape[:2]
        or glass.dtype != np.bool_
        or not _valid_box(box, frame.shape)
    ):
        return dict(keep=True, reason="missing_geometry")

    f = _features(reference, frame, glass, box)
    # A thin dark item can follow an existing edge and add little color.
    # Protect substantial high-contrast changes even along a known contour.
    if f["contrast"] >= 0.10:
        return dict(keep=True, reason="strong_contrast", metrics=f)
    reason = None
    if kind == "anomaly":
        # The parent heatmap crossed the frame threshold. A second SSIM
        # component may only have crossed half of the global dynamic range.
        # Require independent local support or a novel contour / color change.
        score, peak = alert.get("score"), support.get("peak")
        if (
            not all(type(v) in (float, int) and 0 < v <= 1 for v in (score, peak, ssim_threshold))
            or alert.get("severity") != "info"
        ):
            return dict(keep=True, reason="protected_anomaly", metrics=f)
        if max(score, peak) < ssim_threshold and f["novel"] < 0.05 and f["color"] < 0.05:
            reason = "weak_local_component"
    elif f["glass"] >= 0.5 and f["novel"] < 0.05 and f["color"] < 0.05:
        # Fading illumination and residual tracks are only reviewed on glass.
        # A flat patch or a covered texture is insufficient evidence.
        texture = f["edge_count"] >= 8 and f["corr"] >= 0.65 and f["retained"] >= 0.75
        if texture and f["mae"] < 10 and f["dark"] + f["bright"] < 0.10:
            reason = "reference_restored"
        elif (
            texture
            and max(f["dark"], f["bright"]) >= 0.5
            and min(f["dark"], f["bright"]) < 0.05
            and f["outside"] >= 0.1
        ):
            reason = "glass_light_change"
    return dict(keep=reason is None, reason=reason or "unresolved", metrics=f)
