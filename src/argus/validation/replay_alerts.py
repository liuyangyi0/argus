"""Bind final pipeline alerts to a complete source video for diagnostic overlays."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from itertools import groupby
from pathlib import Path

import numpy as np

from argus.validation.spatial_review import _box, _project_box, _vector


def _matches(value: object, expected: float) -> bool:
    return (
        type(value) in (int, float)
        and 0 <= value < 2**63
        and math.isclose(
            value,
            expected,
            abs_tol=1e-7,
            rel_tol=1e-7,
        )
    )


def _validate_source(
    data: dict,
    sha256: str,
    total_frames: int,
    fps: float,
    camera_id: str | None,
) -> None:
    # Pin the supported file format without importing the live detection pipeline.
    if (
        not isinstance(data, dict)
        or data.get("schema_version") != "argus.pipeline-video-eval.v1"
        or data.get("evaluation_mode") != "pipeline"
    ):
        raise ValueError("Expected per-clip pipeline video_eval JSON")
    if data.get("evaluation_origin") == "cached":
        cache = data.get("cached_evaluation_validation")
        if not isinstance(cache, dict) or cache.get("valid") is not True:
            raise ValueError("Unverified cached pipeline replay")
    elif data.get("evaluation_origin") != "fresh":
        raise ValueError("Unknown pipeline evaluation_origin")
    if (
        not isinstance(sha256, str)
        or not re.fullmatch("[0-9a-f]{64}", sha256)
        or data.get("source_video_sha256") != sha256
    ):
        raise ValueError("Replay source_video_sha256 mismatch")
    camera = data.get("camera_id")
    if not isinstance(camera, str) or not camera.strip() or camera_id not in (None, camera):
        raise ValueError("Replay camera_id missing or mismatched")
    for key in (
        "source_artifacts_stable",
        "source_fps_available",
        "source_total_frames_known",
        "source_exhausted",
    ):
        if data.get(key) is not True:
            raise ValueError(f"Replay requires {key}=true")
    for key in ("truncated_by_max_frames", "source_read_error"):
        if data.get(key) is not False:
            raise ValueError(f"Replay requires {key}=false")
    if type(fps) not in (int, float) or not 0 < fps < 2**63:
        raise ValueError("Invalid source fps")
    for key in ("fps", "reported_fps", "effective_eval_fps"):
        if not _matches(data.get(key), fps):
            raise ValueError(f"Replay {key} mismatch")
    for key in ("frames", "failed_frames", "alerts"):
        if not isinstance(data.get(key), list) or not all(isinstance(r, dict) for r in data[key]):
            raise ValueError(f"Invalid replay {key}")
    counts = {
        "sample_every": 1,
        "total_frames": total_frames,
        "source_total_frames": total_frames,
        "expected_processed_frames": total_frames,
        "processed_frames": len(data["frames"]),
    }
    for key, expected in counts.items():
        if type(data.get(key)) is not int or data[key] != expected:
            raise ValueError(f"Replay {key} mismatch")
    if len(data["frames"]) + len(data["failed_frames"]) != total_frames:
        raise ValueError("Incomplete replay frame inventory")


def _source_boxes(objects: list, row: dict, width: int, height: int) -> tuple[list, str]:
    """Undo phase alignment, then invert only the scene warp applied to this frame."""
    if not objects:
        return [], "missing"
    guard = row["scene_guard"]
    shift = row.get("alignment_shift_px", (0, 0))
    applied = guard.get("geometry_normalization_applied")
    if type(applied) is not bool or not _vector(shift, 2):
        return [], "unverified_geometry"
    inverse = None
    if applied:
        matrix = guard.get("homography")
        if _project_box((0, 0, width, height), matrix) is None:
            return [], "unverified_geometry"
        try:
            inverse = np.linalg.inv(np.asarray(matrix, dtype=float)).tolist()
        except np.linalg.LinAlgError:
            return [], "unverified_geometry"

    dx, dy = shift
    boxes = []
    for obj in objects:
        box = _box(obj.get("bbox")) if isinstance(obj, dict) else None
        if box is None:
            continue
        left, top, right, bottom = box
        shifted = (left + dx, top + dy, right + dx, bottom + dy)
        raw = _project_box(shifted, inverse) if inverse is not None else shifted
        if raw is None:
            continue
        x1, y1, x2, y2 = raw
        clipped = _box((max(0, x1), max(0, y1), min(width, x2), min(height, y2)))
        if clipped is not None:
            boxes.append(list(clipped))
    if not boxes:
        return [], "unverified_geometry"
    return boxes, "verified" if len(boxes) == len(objects) else "partial"


def _frame_alerts(
    row: dict,
    pending: dict,
    camera: str,
    width: int,
    height: int,
) -> list[dict]:
    index = row["frame_index"]
    ids = row.get("alert_ids", [])
    types = row.get("detection_types", [])
    if (
        not isinstance(ids, list)
        or not isinstance(types, list)
        or len(ids) != len(types)
        or type(row.get("predicted")) is not int
        or row["predicted"] != int(bool(ids))
        or row.get("alert_count", 0) != len(ids)
        or row.get("alert_id") != (ids[0] if ids else None)
        or row.get("detection_type") != (types[0] if types else None)
    ):
        raise ValueError(f"Inconsistent final alert evidence at frame {index}")

    result = []
    for alert_id, kind in zip(ids, types):
        alert = pending.pop(alert_id, None) if isinstance(alert_id, str) else None
        if (
            not alert
            or alert.get("camera_id") != camera
            or type(alert.get("frame_number")) is not int
            or alert["frame_number"] != index
            or not _matches(alert.get("timestamp_sec"), row["timestamp_sec"])
            or not isinstance(kind, str)
            or not kind.strip()
            or alert.get("detection_type") != kind
            or alert.get("score_eligible") is not row["score_eligible"]
            or alert.get("exclusion_reason") != row.get("exclusion_reason")
            or not isinstance(alert.get("detected_objects"), list)
        ):
            raise ValueError(f"Mismatched final alert at frame {index}")
        objects = alert["detected_objects"]
        boxes, geometry = _source_boxes(objects, row, width, height)
        evidence = alert.get("evidence_json")
        features = evidence.get("features") if isinstance(evidence, dict) else None
        incident = features.get("incident_key") if isinstance(features, dict) else None
        track = alert.get("track_id")
        if track is None and len(objects) == 1 and isinstance(objects[0], dict):
            track = objects[0].get("track_id")
        result.append(
            {
                "alert_id": alert_id,
                "detection_type": kind,
                "camera_id": camera,
                "zone_id": alert.get("zone_id"),
                "event_group_id": alert.get("event_group_id"),
                "incident_key": incident or alert.get("incident_key"),
                "track_id": track,
                "boxes": boxes,
                "geometry_state": geometry,
            }
        )
    return result


def _frame_state(row: dict, fps: float) -> tuple[str, str | None]:
    index = row["frame_index"]
    label = row.get("label")
    eligible = row.get("score_eligible")
    reason = row.get("exclusion_reason")
    guard = row.get("scene_guard")
    if (
        not _matches(row.get("timestamp_sec"), index / fps)
        or "label" not in row
        or (label is not None and (type(label) is not int or label not in (0, 1)))
        or eligible is not (reason is None)
        or not isinstance(guard, dict)
        or type(guard.get("usable")) is not bool
    ):
        raise ValueError(f"Invalid replay frame {index}")
    expected = "unlabeled"
    if not eligible:
        expected = "excluded"
    elif label == 1:
        expected = "tp" if row.get("predicted") else "fn"
    elif label == 0:
        expected = "fp" if row.get("predicted") else "tn"
    if row.get("decision") != expected:
        raise ValueError(f"Inconsistent replay decision at frame {index}")
    if not eligible:
        return "excluded", reason
    if not guard["usable"]:
        return "scene_blocked", guard.get("reason") or guard.get("state") or "scene_blocked"
    if label is None:
        return "unlabeled", "unlabeled"
    return "scored", None


def load_replay_alerts(
    path: str | Path,
    *,
    source_sha256: str,
    total_frames: int,
    fps: float,
    width: int,
    height: int,
    camera_id: str | None = None,
) -> dict:
    """Read video_eval/<clip>.json, with one result at each source frame index.

    Only emitted alerts supply half-open source xyxy boxes. The original decision
    and eligibility are retained independently of display state. No candidate,
    interpolated box or inferred normal frame is substituted for missing evidence.
    """
    if any(type(v) is not int or v <= 0 for v in (total_frames, width, height)):
        raise ValueError("Expected positive source frame count and dimensions")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    _validate_source(data, source_sha256, total_frames, fps, camera_id)
    pending = {}
    for alert in data["alerts"]:
        key = alert.get("alert_id")
        if not isinstance(key, str) or not key.strip() or key in pending:
            raise ValueError("Missing or duplicate final alert_id")
        pending[key] = alert

    by_index = {}
    for key in ("frames", "failed_frames"):
        for row in data[key]:
            index = row.get("frame_index")
            if type(index) is not int or not 0 <= index < total_frames or index in by_index:
                raise ValueError(f"Duplicate or invalid replay frame_index: {index}")
            if key == "failed_frames":
                by_index[index] = {
                    "frame_index": index,
                    "state": "failed",
                    "score_eligible": False,
                    "reason": row.get("error") or "pipeline_failed",
                    "decision": "failed",
                    "alerts": [],
                }
                continue
            state, reason = _frame_state(row, fps)
            by_index[index] = {
                "frame_index": index,
                "state": state,
                "score_eligible": row["score_eligible"],
                "reason": reason,
                "decision": row["decision"],
                "alerts": _frame_alerts(row, pending, data["camera_id"], width, height),
            }
    if pending:
        raise ValueError("Unlinked final alerts in pipeline replay")
    return {
        "camera_id": data["camera_id"],
        "model_version_id": data.get("model_version_id"),
        "model_identity": data.get("model_identity"),
        "evaluation_origin": data["evaluation_origin"],
        "annotations": data.get("annotations"),
        "spatial_review": data.get("spatial_review"),
        "frames": [by_index[i] for i in range(total_frames)],
    }


_STATES = {
    "excluded": "未计分",
    "failed": "处理失败",
    "scene_blocked": "场景阻断",
    "unlabeled": "未标注",
}


def _positive_cases(result: dict, fps: float) -> list[dict]:
    """Review inclusive annotated windows, never treat a pre-alert FN frame as a miss."""
    frames = result["frames"]
    ranges = (result.get("annotations") or {}).get("positive_ranges") or []
    locations = (result.get("spatial_review") or {}).get("events") or []
    cases = []
    for n, span in enumerate(ranges):
        start, end = span.get("start_frame"), span.get("end_frame")
        if type(start) is not int or type(end) is not int or not 0 <= start <= end < len(frames):
            raise ValueError("Invalid positive interval in replay annotations")
        window = frames[start : end + 1]
        at = next((r["frame_index"] for r in window if r["alerts"]), start)
        location = locations[n] if n < len(locations) else {}
        same_span = location.get("start_frame") == start and location.get("end_frame") == end
        best = location.get("frame_index")
        if any(r["state"] != "scored" or r["decision"] not in ("tp", "fn") for r in window):
            status, note = "unknown", "标注时段有未判读帧或标注冲突，请核对原始报告。"
        elif not any(r["alerts"] for r in window):
            status, note = "miss", "整个标注时段未发出最终告警。"
        elif (
            same_span
            and location.get("status") == "matched"
            and type(best) is int
            and start <= best <= end
            and any(
                a["alert_id"] == location.get("alert_id") and a["boxes"]
                for a in frames[best]["alerts"]
            )
        ):
            at, status, note = best, "hit", "原报告确认同帧告警框与标注位置匹配。"
        else:
            status = "partial"
            note = {
                "wrong_type": "时段内有告警，但类型与目标不符。",
                "wrong_location": "时段内有告警，但告警框与标注位置不符。",
            }.get(location.get("status") if same_span else None, "时段内有告警，目标位置尚未确认。")
        cases.append(
            {
                "id": f"target-{n}",
                "title": span.get("name") or f"标注目标 {n + 1}",
                "start": start / fps,
                "end": (end + 1) / fps,
                "at": at / fps,
                "status": status,
                "note": note,
            }
        )
    return cases


def _review_group(frame: dict) -> tuple | None:
    """Group consecutive display frames only. This is not official event counting."""
    state = frame["state"]
    if state == "scored":
        return ("suspect",) if frame["decision"] == "fp" else None
    if state in ("failed", "scene_blocked") or frame["alerts"]:
        return state, bool(frame["alerts"])
    return None


def _caption(row: dict) -> str:
    alerts = row["alerts"]
    parts = [_STATES[row["state"]]] if row["state"] != "scored" else []
    if alerts:
        parts.append(f"最终告警 {len(alerts)} 条")
        if row["state"] == "scored" and row["decision"] == "fp":
            parts.append("疑似误报")
        if any(a["geometry_state"] != "verified" for a in alerts):
            parts.append("定位框不全")
    elif not parts and row["decision"] == "fn":
        parts.append("标注时段 · 本帧无告警")
    return " · ".join(parts)[:30]


def summarize_alerts(
    result: dict,
    *,
    fps: float,
    add_box: Callable,
    add_caption: Callable,
) -> dict:
    """Add final-alert overlays and review links, leaving official metrics to the suite."""
    frames = result["frames"]
    counts = Counter(r["state"] for r in frames)
    counts.update(final_alerts=0, localized_alerts=0, alert_frames=0, false_positive_frames=0)
    cases = _positive_cases(result, fps)
    for row in frames:
        i, alerts = row["frame_index"], row["alerts"]
        if not alerts:
            continue
        counts["final_alerts"] += len(alerts)
        counts["alert_frames"] += 1
        if row["state"] == "scored" and row["decision"] == "fp":
            counts["false_positive_frames"] += 1
        for alert in alerts:
            counts["localized_alerts"] += bool(alert["boxes"])
            for box in alert["boxes"]:
                add_box(i, i + 1, box, "kept")

    for caption, rows in groupby(frames, _caption):
        if caption:
            start = next(rows)["frame_index"]
            add_caption(start, start + 1 + sum(1 for _ in rows), caption)

    for key, rows in groupby(frames, _review_group):
        if key is None:
            continue
        group = list(rows)
        start = group[0]["frame_index"]
        end = group[-1]["frame_index"] + 1
        if key[0] == "suspect":
            title, status = "正常时段告警", "suspect"
            note = "正常标注帧发出告警，请核实画面。相邻帧合并展示，正式事件数见回归报告。"
        else:
            title, status = _STATES[key[0]], "unknown"
            note = "该时段有告警，缺少有效判读依据。" if key[1] else "无法判定该时段有无漏报。"
        cases.append(
            {
                "id": f"review-{start}",
                "title": title,
                "status": status,
                "start": start / fps,
                "end": end / fps,
                "at": start / fps,
                "note": note,
            }
        )
    return {
        "counts": dict(counts),
        "metrics": [
            {"label": "最终告警 · 条", "value": str(counts["final_alerts"])},
            {"label": "有定位框的告警 · 条", "value": str(counts["localized_alerts"])},
            {"label": "正常标注帧有告警 · 帧", "value": str(counts["false_positive_frames"])},
            {
                "label": "场景阻断 / 处理失败 · 帧",
                "value": f"{counts['scene_blocked']} / {counts['failed']}",
            },
            {
                "label": "未计分 / 未标注 · 帧",
                "value": f"{counts['excluded']} / {counts['unlabeled']}",
            },
        ],
        "cases": sorted(cases, key=lambda item: item["at"]),
    }
