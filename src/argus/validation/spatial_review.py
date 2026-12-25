"""Diagnostic-only location checks on final alerts from a pipeline replay."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict

_MIN_IOU = 0.3
_MAX_PIXEL = 2**31 - 1  # OpenCV image dimensions use signed int.
_Box = tuple[float, float, float, float]


def _box(value: object) -> _Box | None:
    """Validate half-open xyxy coordinates in the original image."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    # Range-check before any float conversion or area arithmetic. JSON integers
    # can exceed float capacity even when the JSON itself parsed successfully.
    if any(type(v) not in (int, float) or not 0 <= v <= _MAX_PIXEL for v in value):
        return None
    x1, y1, x2, y2 = value
    if x1 < x2 and y1 < y2 and (x2 - x1) * (y2 - y1) > 0:
        return x1, y1, x2, y2
    return None


def _iou(a: _Box, b: _Box) -> float:
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return (w * h) / (area_a + area_b - w * h)


def _bounds(item: dict, fps: float) -> tuple[int, int] | None:
    """Match video_eval's inclusive ranges and round seconds to source frames."""

    def frame(index: str, seconds: str) -> int | None:
        if index in item:
            return item[index] if type(item[index]) is int else None
        value = item.get(seconds)
        if type(value) in (int, float) and fps > 0 and math.isfinite(value * fps):
            return round(value * fps)
        return None

    start = frame("start_frame", "start_sec")
    if "start_frame" not in item and "start_sec" not in item:
        start = frame("frame", "time_sec")
    end = frame("end_frame", "end_sec") if "end_frame" in item or "end_sec" in item else start
    if start is None or end is None or not 0 <= start <= end:
        return None
    return start, end


def _eligible(record: dict) -> bool:
    return (
        record.get("score_eligible", True) is True
        and record.get("decision") not in ("excluded", "ignored")
        and not record.get("exclusion_reason")
    )


def _index_replay(result: dict, ignored: list[tuple[int, int]]) -> tuple[dict, dict]:
    frames = {}
    for row in result.get("frames") or []:
        index = row.get("frame_index")
        if type(index) is not int or index < 0 or not _eligible(row):
            continue
        if not any(start <= index <= end for start, end in ignored):
            frames[index] = row

    alerts = defaultdict(list)
    for alert in result.get("alerts") or []:
        index = alert.get("frame_number", alert.get("frame_index"))
        if type(index) is not int or index not in frames or not _eligible(alert):
            continue
        if (
            result.get("camera_id")
            and alert.get("camera_id", result["camera_id"]) != result["camera_id"]
        ):
            continue
        row = frames[index]
        ids = row.get("alert_ids")
        if ids is None and row.get("alert_id") is not None:
            ids = [row["alert_id"]]
        if row.get("predicted", 1) == 1 and (ids is None or alert.get("alert_id") in ids):
            alerts[index].append(alert)
    return frames, alerts


def _vector(value: object, size: int) -> bool:
    return (
        isinstance(value, (list, tuple)) and len(value) == size
        and all(type(v) in (int, float) and -_MAX_PIXEL <= v <= _MAX_PIXEL for v in value)
    )


def _project_box(box: _Box, matrix: object) -> _Box | None:
    """Project all four source corners into the scene reference, then enclose them."""
    if not isinstance(matrix, (list, tuple)) or len(matrix) != 3:
        return None
    if not all(_vector(row, 3) for row in matrix):
        return None
    (a, b, c), (d, e, f), (g, h, k) = matrix
    determinant = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g)
    if determinant == 0:
        return None
    left, top, right, bottom = box
    corners = [(x, y) for x in (left, right) for y in (top, bottom)]
    weights = [g * x + h * y + k for x, y in corners]
    if min(weights) <= 0 <= max(weights):
        return None  # A corner or edge crosses the projective horizon.
    xs = [(a * x + b * y + c) / w for (x, y), w in zip(corners, weights)]
    ys = [(d * x + e * y + f) / w for (x, y), w in zip(corners, weights)]
    if not _vector(xs, 4) or not _vector(ys, 4):
        return None
    if min(xs) == max(xs) or min(ys) == max(ys):
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _detector_truth(raw_box: _Box, row: dict) -> _Box | None:
    # The pipeline applies scene registration before phase correlation. Old
    # reports may record that a warp occurred without retaining its matrix.
    guard = row.get("scene_guard") or {}
    if guard.get("geometry_normalization_applied"):
        projected = _project_box(raw_box, guard.get("homography"))
        if projected is None:
            return None
        raw_box = projected
    shift = row.get("alignment_shift_px", (0.0, 0.0))
    if not _vector(shift, 2):
        return None
    dx, dy = shift
    x1, y1, x2, y2 = raw_box
    return x1 - dx, y1 - dy, x2 - dx, y2 - dy


def _motion_in_window(by_frame: dict, indices: list[int], frames: dict) -> dict:
    """Require both ends of a displacement to overlap this annotated target."""
    observed = selected = comparable = displaced = 0
    previous_index = None
    previous_matches: set[int] = set()
    for index in indices:
        review = frames[index].get("fast_motion_review") or {}
        raw = _box(by_frame.get(str(index)))
        truth = _detector_truth(raw, frames[index]) if raw is not None else None
        if truth is None or "proposals" not in review:
            continue
        observed += 1
        proposals = review["proposals"]
        matches = {
            i for i, item in enumerate(proposals)
            if (box := _box(item.get("bbox"))) and _iou(box, truth) >= _MIN_IOU
        }
        selected += int(any(proposals[i]["selected"] for i in matches))
        if previous_index == index - 1 and review["state"] == "compared":
            comparable += 1
            displaced += int(any(
                proposals[i].get("motion") == "displaced"
                and proposals[i].get("previous_index") in previous_matches
                for i in matches
            ))
        previous_matches = matches
        previous_index = index
    return {
        "observed_labeled_frames": observed,
        "selected_on_target_frames": selected,
        "comparable_labeled_pairs": comparable,
        "displaced_on_target_pairs": displaced,
    }


def _review_window(
    item: dict, indices: list[int], frames: dict, alerts: dict, expected: set[str] | None,
) -> dict:
    by_frame = item.get("boxes_by_frame")
    fixed = None if "boxes_by_frame" in item else _box(item.get("bbox"))
    best = None
    best_frame = best_id = None
    has_alert = has_type = has_truth = has_comparable_geometry = False
    for index in indices:
        raw = _box(by_frame.get(str(index))) if isinstance(by_frame, dict) else fixed
        for alert in alerts.get(index, ()):
            has_alert = True
            if expected and str(alert.get("detection_type") or "").lower() not in expected:
                continue
            has_type = True
            if raw is None:
                continue
            has_truth = True
            truth = _detector_truth(raw, frames[index])
            if truth is None:
                continue
            has_comparable_geometry = True
            for obj in alert.get("detected_objects") or []:
                box = _box(obj.get("bbox")) if isinstance(obj, dict) else None
                if box is None:
                    continue
                iou = _iou(box, truth)
                if best is None or iou > best:
                    best, best_frame, best_id = iou, index, alert.get("alert_id")
    if not indices:
        status = "excluded"
    elif not has_alert:
        status = "no_alert"
    elif not has_type:
        status = "wrong_type"
    elif not has_truth:
        status = "missing_ground_truth"
    elif not has_comparable_geometry:
        status = "unverified_geometry"
    elif best is None:
        status = "missing_location"
    else:
        status = "matched" if best >= _MIN_IOU else "wrong_location"
    return {
        "eligible_frames": len(indices),
        "status": status,
        "best_iou": best,
        "frame_index": best_frame,
        "alert_id": best_id,
    }


def review_alert_locations(
    result: dict,
    raw_annotations: dict,
    *,
    expected_types: set[str] | None = None,
) -> dict:
    """Review each raw positive window without changing official event scores.

    Supply original annotations because the normal replay loader drops boxes.
    A moving target's boxes_by_frame maps decimal source-frame keys to xyxy
    boxes and takes precedence over bbox. Never interpolate absent frames.
    Alert type and location must come from the same serialized final alert.
    """
    fps = result.get("fps") or 0
    parsed = result.get("annotations") or {}
    positives = [
        item
        for key in ("positive_ranges", "anomaly_ranges", "events")
        if isinstance(raw_annotations.get(key), list)
        for item in raw_annotations[key]
    ] or parsed.get("positive_ranges") or []
    if not positives:
        return {"iou_threshold": _MIN_IOU, "status_counts": {}, "events": []}
    ignored = [
        span
        for source in (parsed, raw_annotations)
        if isinstance(source.get("ignore_ranges"), list)
        for item in source["ignore_ranges"]
        if isinstance(item, dict) and (span := _bounds(item, fps)) is not None
    ]
    frames, alerts = _index_replay(result, ignored)
    indices = sorted(frames)
    events = []
    for item in positives:
        item = item if isinstance(item, dict) else {}
        name = str(item.get("name") or item.get("label") or "")
        span = _bounds(item, fps)
        start, end = span or (None, None)
        window = indices[bisect_left(indices, start) : bisect_right(indices, end)] if span else []
        review = _review_window(item, window, frames, alerts, expected_types)
        if isinstance(item.get("boxes_by_frame"), dict) and any(
            "fast_motion_review" in frames[i] for i in window
        ):
            review["motion"] = _motion_in_window(item["boxes_by_frame"], window, frames)
        if span is None:
            review["status"] = "invalid_annotation"
        events.append({"name": name, "start_frame": start, "end_frame": end, **review})
    return {
        "iou_threshold": _MIN_IOU,
        "status_counts": dict(Counter(event["status"] for event in events)),
        "events": events,
    }
