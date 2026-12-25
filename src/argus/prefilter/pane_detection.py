"""Find framed, textured panes as review candidates. No material classification."""

from __future__ import annotations

import cv2
import numpy as np

from argus.prefilter.glass_regions import GlassPane, GlassRegions


def _quad(points, height):
    hull = cv2.convexHull(points)
    poly = cv2.approxPolyDP(hull, 0.03 * height, True).reshape(-1, 2)
    if len(poly) != 4:
        return None
    # Order corners TL, TR, BR, BL even if the image clips a panel.
    top, bottom = np.split(poly[np.argsort(poly[:, 1])], 2)
    q = np.vstack((top[np.argsort(top[:, 0])], bottom[np.argsort(-bottom[:, 0])])).astype(
        np.float32
    )
    edges = np.roll(q, -1, axis=0) - q
    for a, b in ((0, 2), (1, 3)):
        u, v = edges[a], edges[b]
        if min(np.linalg.norm(u), np.linalg.norm(v)) < 0.45 * max(
            np.linalg.norm(u), np.linalg.norm(v)
        ):
            return None
        if abs(u[1 - a]) > 0.35 * abs(u[a]) or abs(v[1 - a]) > 0.35 * abs(v[a]):
            return None
    return q if cv2.isContourConvex(q) else None


def _iou(a, b):
    # OpenCV can miss coincident edges with nearly identical endpoints.
    if a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-6):
        return 1.0
    # OpenCV's absolute intersection tolerance can treat nearly parallel
    # normalized edges as coincident in only one argument order.
    if a.max() <= 1 and b.max() <= 1:
        a, b = a * 1024.0, b * 1024.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    return inter / max(1e-9, cv2.contourArea(a) + cv2.contourArea(b) - inter)


def _boundary_score(q, gray):
    # Check for a continuous transition from the framing material into
    # the pane. A border cut by the camera contributes no evidence.
    scores = []
    for a, b in zip(q, np.roll(q, -1, axis=0), strict=True):
        line = a + (b - a) * np.linspace(0.05, 0.95, 48)[:, None]
        normal = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
        inner = np.rint(line + normal * 4).astype(int)
        outer = np.rint(line - normal * 4).astype(int)
        valid = (
            (outer[:, 0] >= 0)
            & (outer[:, 0] < gray.shape[1])
            & (outer[:, 1] >= 0)
            & (outer[:, 1] < gray.shape[0])
        )
        valid &= (
            (inner[:, 0] >= 0)
            & (inner[:, 0] < gray.shape[1])
            & (inner[:, 1] >= 0)
            & (inner[:, 1] < gray.shape[0])
        )
        if valid.sum() < 10:
            continue
        inside = inner[valid]
        outside = outer[valid]
        delta = gray[outside[:, 1], outside[:, 0]].astype(float) - gray[inside[:, 1], inside[:, 0]]
        scores.append(float(np.clip(delta / 24, 0, 1).mean()))
    return np.mean(scores) if len(scores) >= 3 else 0


def _extend_partial(q, lines, row_height):
    """Recover a missing edge only if a long straight rim supports both corners."""
    extent = np.ptp(q[:, 1])
    if extent >= 0.90 * row_height or extent < 0.5 * row_height:
        return q
    options = []
    for x, y, r, b in lines:
        if x > r:
            x, y, r, b = r, b, x, y
        if r - x < 10 or abs(b - y) > 0.22 * (r - x):
            continue
        top = y < q[:, 1].min()
        current, opposite = (q[:2], q[[3, 2]]) if top else (q[[3, 2]], q[:2])
        new_height = abs((y + b) * 0.5 - opposite[:, 1].mean())
        if not 0.88 * row_height <= new_height <= 1.13 * row_height:
            continue
        corners = np.array([[x, y], [r, b]], np.float32)
        denom = current[:, 1] - opposite[:, 1]
        if np.any(np.abs(denom) < 1e-6):
            continue
        expected = current[:, 0] + (current[:, 0] - opposite[:, 0]) * (
            corners[:, 1] - current[:, 1]
        ) / denom
        if not np.all(np.isfinite(expected)):
            continue
        offset = np.max(np.abs(corners[:, 0] - expected))
        if offset > max(6, 0.10 * (r - x)):
            continue
        copy = q.copy()
        copy[[0, 1] if top else [3, 2]] = corners
        if cv2.isContourConvex(copy):
            options.append((offset + abs(new_height - row_height) * 0.15, copy))
    return min(options, key=lambda p: p[0])[1] if options else q


def _panels(image):
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.std() < 8:
        return []
    # Use the local exposure distribution, not the absolute intensity of
    # cabinet paint. The frame itself must surround a textured interior.
    masks = [
        gray < t for t in np.unique(np.percentile(gray, [24, 32, 40, 46, 50, 52, 54, 56, 58, 60]))
    ]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    tone = np.median(lab[gray >= np.percentile(gray, 65)], axis=0)
    delta = lab.astype(np.float32) - tone
    chroma = np.linalg.norm(delta[:, :, 1:], axis=2)
    masks.extend((delta[:, :, 0] < -2 * t) | (chroma > t) for t in (8, 12, 16))
    choices = []
    for mask in masks:
        region = cv2.morphologyEx(
            mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 9), np.uint8)
        )
        region = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        for p in cv2.findContours(region, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, bw, bh = cv2.boundingRect(p)
            clipped = x == 0 or x + bw == w
            if not (
                bh >= 0.18 * h
                and bw >= 0.015 * w
                and (clipped or bw >= bh * 0.18)
                and bw < bh * 1.1
            ):
                continue
            q = _quad(p, bh)
            if q is None:
                continue
            area = cv2.contourArea(q)
            if area < 0.006 * w * h or cv2.contourArea(p) < 0.58 * area:
                continue
            patch = gray[y : y + bh, x : x + bw]
            if patch[bh // 6 : 5 * bh // 6, bw // 6 : 5 * bw // 6].std() < 9:
                continue
            score = _boundary_score(q, gray)
            if score > 0.3:
                choices.append((score * (bh / h) ** 0.5, q))
    selected = []
    for _, q in sorted(choices, key=lambda v: v[0], reverse=True):
        if any(_iou(q, other) > 0.25 for other in selected):
            continue
        selected.append(q)
    if len(selected) < 2:
        return []
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is not None:
        row_height = np.median([np.ptp(q[:, 1]) for q in selected])
        horizontal = lines[:, 0, :]
        horizontal = horizontal[np.abs(horizontal[:, 0] - horizontal[:, 2]) >= 10]
        full = [q for q in selected if np.ptp(q[:, 1]) >= row_height]

        def reference_height(q):
            # Perspective can change panel height across a row. Prefer the
            # closest intact neighbour, particularly near a clipped edge.
            near = min(full, key=lambda p: abs(p[:, 0].mean() - q[:, 0].mean()))
            return np.ptp(near[:, 1])

        selected = [_extend_partial(q, horizontal, reference_height(q)) for q in selected]

    # Require a row of similarly sized panels, not a single dark rectangle.
    def pair(a, b):
        ah, bh = np.ptp(a[:, 1]), np.ptp(b[:, 1])
        return (
            a is not b
            and min(ah, bh) >= 0.70 * max(ah, bh)
            and abs(a[:, 1].min() - b[:, 1].min()) < 0.2 * max(ah, bh)
        )

    return [a for a in selected if any(pair(a, b) for b in selected)]


def find_glass_candidates(frame):
    """Propose normalized quadrilaterals for framed glass, without fixed ROIs."""
    h, w = frame.shape[:2]
    if min(h, w) < 16 or frame.ndim != 3 or frame.shape[2] != 3:
        return []
    width = round(960 * w / max(w, h))
    if width < 16:
        return []
    height = max(1, round(h * width / w))
    im = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return [q / np.array([width, height], np.float32) for q in _panels(im)]


def occluded_panes(previous: GlassRegions | None, current: GlassRegions | None):
    """Preview only. Carry missing outlines for at most one refresh in a stable view."""
    if not previous or not current or previous.camera_id != current.camera_id:
        return []
    if previous.reference_size != current.reference_size:
        return []
    n = len(current.regions)
    if not 2 <= n < len(previous.regions) <= n * 2:
        return []
    old = [np.array(r.polygon, np.float32) for r in previous.regions]
    matched = set()
    stable = 0
    for region in current.regions:
        polygon = np.array(region.polygon, np.float32)
        scores = [_iou(polygon, p) for p in old]
        i = int(np.argmax(scores))
        if scores[i] < 0.50 or i in matched or sum(score > 0.1 for score in scores) != 1:
            return []
        matched.add(i)
        stable += int(scores[i] >= 0.90)
    if stable < max(2, n - 1):
        return []
    return [r for i, r in enumerate(previous.regions) if i not in matched]


def consensus(camera_id, size, frames):
    """Keep a two-of-three majority, allowing one occluded sample."""
    if len(frames) != 3:
        return None
    panes = []
    stable = []
    for i, group in enumerate(frames[:-1]):
        for q in group:
            matches = [
                max(others, key=lambda other: _iou(q, other), default=None)
                for others in frames[i + 1 :]
            ]
            agree = [other for other in matches if other is not None and _iou(q, other) >= 0.8]
            if agree:
                candidate = np.median([q, *agree], axis=0)
                if not cv2.isContourConvex(candidate):
                    continue
                if not any(
                    _iou(candidate, p) > 0.25 or np.max(np.abs(candidate - p)) < 0.003
                    for p in stable
                ):
                    stable.append(candidate)
    for vertices in sorted(stable, key=lambda p: p[:, 0].mean()):
        if not np.all(np.isfinite(vertices)):
            continue
        clipped = np.clip(vertices, 0.0, 1.0)
        poly = tuple((float(x), float(y)) for x, y in clipped)
        try:
            panes.append(GlassPane(id=f"glass-{len(panes) + 1}", polygon=poly))
        except ValueError:
            continue
    if not panes:
        return None
    return GlassRegions(version=1, camera_id=camera_id, reference_size=size, regions=tuple(panes))
