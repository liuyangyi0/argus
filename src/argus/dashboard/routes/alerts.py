"""Alert management API routes (Chinese UI with bulk actions and export)."""

from __future__ import annotations

import asyncio
import csv
from html import escape as html_escape
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import structlog
from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from argus.dashboard._security import (
    has_symlink_between,
    is_link_or_reparse,
    is_safe_segment,
    sanitize_csv_cell,
)
from argus.dashboard.api_contracts import (
    AlertBulkMutationResponse,
    AlertIdListRequest,
    AlertMutationResponse,
    AlertWorkflowTransitionRequest,
    AlertWorkflowTransitionResponse,
)
from argus.dashboard.api_response import (
    ApiEnvelope,
    ErrorCode,
    api_error,
    api_forbidden,
    api_internal_error,
    api_not_found,
    api_success,
    api_typed_success,
    api_unavailable,
    api_validation_error,
)
from argus.dashboard.auth import current_username, require_permission, require_role

if TYPE_CHECKING:
    from argus.storage.alert_recording import AlertRecordingStore

logger = structlog.get_logger()

router = APIRouter()

# Database/CSV-friendly timestamp format used in exports and audit fields.
_TIMESTAMP_FMT = "%Y-%m-%d %H:%M:%S"
_CANDIDATE_EVIDENCE_LIMIT = 6
_CANDIDATE_TRIGGER_WINDOW = 2
_MAX_ANNOTATIONS_COUNT = 200
_MAX_ANNOTATIONS_BYTES = 256 * 1024


def _cleanup_alert_images(
    alert_id: str,
    image_paths: list[str],
    recording_store: AlertRecordingStore | None,
    alerts_dir: Path | None = None,
) -> None:
    """Remove on-disk image files (strictly contained in alerts_dir) and recording directory."""
    safe_root = Path(alerts_dir) if alerts_dir is not None else None
    for path_str in image_paths:
        if not path_str:
            continue
        p = Path(path_str)
        if safe_root is not None:
            if not _is_safe_path(path_str, safe_root):
                logger.warning("alerts.image_delete_outside_root", alert_id=alert_id, path=path_str)
                continue
            try:
                if has_symlink_between(p, safe_root) or (p.exists() and is_link_or_reparse(p)):
                    logger.warning("alerts.image_delete_symlink_rejected", alert_id=alert_id, path=path_str)
                    continue
            except OSError:
                continue
        try:
            p.unlink(missing_ok=True)
        except OSError:
            logger.debug("alerts.image_delete_failed", path=path_str, exc_info=True)

    if safe_root is not None and is_safe_segment(alert_id):
        anno_dir = safe_root / alert_id
        anno_path = anno_dir / "annotations.json"
        if _is_safe_path(str(anno_path), safe_root):
            try:
                if not has_symlink_between(anno_path, safe_root) and not (
                    anno_path.exists() and is_link_or_reparse(anno_path)
                ):
                    anno_path.unlink(missing_ok=True)
                    if (
                        anno_dir.is_dir()
                        and not is_link_or_reparse(anno_dir)
                        and not any(anno_dir.iterdir())
                    ):
                        anno_dir.rmdir()
            except OSError:
                logger.debug(
                    "alerts.annotation_delete_failed",
                    alert_id=alert_id,
                    path=str(anno_path),
                    exc_info=True,
                )

    if recording_store is not None:
        recording_store.delete_recording(alert_id)


def _load_alert_annotations(alerts_dir: Path, alert_id: str) -> list[dict]:
    """Load persisted bbox annotations for an alert under alerts_dir, or []."""
    if not is_safe_segment(alert_id):
        return []
    safe_root = Path(alerts_dir)
    anno_path = safe_root / alert_id / "annotations.json"
    if not _is_safe_path(str(anno_path), safe_root):
        return []
    try:
        if (
            not anno_path.is_file()
            or has_symlink_between(anno_path, safe_root)
            or is_link_or_reparse(anno_path)
        ):
            return []
        payload = json.loads(anno_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.debug("alerts.annotation_load_failed", alert_id=alert_id, exc_info=True)
        return []
    raw = payload.get("annotations", []) if isinstance(payload, dict) else []
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def _generate_composite(
    snapshot_path: str, heatmap_path: str, alpha: float = 0.4
) -> bytes | None:
    """Blend heatmap onto snapshot and return JPEG bytes."""
    snapshot = cv2.imread(snapshot_path)
    heatmap = cv2.imread(heatmap_path)
    if snapshot is None or heatmap is None:
        return None
    if heatmap.shape[:2] != snapshot.shape[:2]:
        heatmap = cv2.resize(heatmap, (snapshot.shape[1], snapshot.shape[0]))
    composite = cv2.addWeighted(snapshot, 1.0, heatmap, alpha, 0)
    _, buffer = cv2.imencode(".jpg", composite, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buffer.tobytes()


def _is_safe_path(file_path: str, alerts_dir: Path) -> bool:
    """Verify that a file path is under the alerts directory."""
    try:
        resolved = Path(file_path).resolve()
        safe_root = alerts_dir.resolve()
        resolved.relative_to(safe_root)
        return True
    except (ValueError, OSError):
        return False


def _get_recording_state(
    db,
    recording_store: AlertRecordingStore | None,
    alert_id: str,
) -> dict:
    """Resolve whether an alert has replay evidence and its current status."""
    has_db_record = False
    recording_status: str | None = None
    replay_ready = False
    unavailable_reason: str | None = None

    if hasattr(db, "get_alert_recording"):
        try:
            record = db.get_alert_recording(alert_id)
            if record is not None:
                has_db_record = True
                recording_status = record.status
        except Exception:
            logger.debug("alerts.recording_db_lookup_failed", alert_id=alert_id, exc_info=True)

    if recording_store is not None:
        try:
            availability = recording_store.get_availability(alert_id)
            if availability.replay_ready:
                replay_ready = True
                recording_status = availability.status or recording_status or "complete"
            elif availability.unavailable_reason != "missing_directory":
                recording_status = availability.status or recording_status or "incomplete"
                unavailable_reason = availability.unavailable_reason
            elif has_db_record:
                unavailable_reason = "missing_directory"
        except Exception:
            logger.debug("alerts.recording_store_lookup_failed", alert_id=alert_id, exc_info=True)
            if has_db_record:
                unavailable_reason = "recording_store_error"
    elif has_db_record:
        # Unit-test and legacy deployments can expose recording DB rows without
        # wiring a disk store. Preserve that old contract, but new runtime paths
        # should always validate artifacts through AlertRecordingStore.
        replay_ready = True

    has_recording = replay_ready
    if replay_ready and recording_status is None:
        recording_status = "complete"
    if not replay_ready and recording_status is None and has_db_record:
        recording_status = "incomplete"
    return {
        "has_recording": has_recording,
        "replay_ready": replay_ready,
        "recording_status": recording_status,
        "recording_unavailable_reason": unavailable_reason,
    }


def _safe_int(value) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _candidate_events_from_signals(signals: dict) -> list[dict]:
    """Return flattened candidate events from current or older replay signals."""
    raw_events = signals.get("candidate_events")
    if isinstance(raw_events, list):
        events = [item for item in raw_events if isinstance(item, dict)]
        if events or "candidate_records" not in signals:
            return events

    events: list[dict] = []
    frame_records = signals.get("candidate_records")
    if not isinstance(frame_records, list):
        return events

    timestamps = signals.get("timestamps")
    frame_numbers = signals.get("frame_numbers")
    for frame_index, records in enumerate(frame_records):
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            event = dict(record)
            event.setdefault("frame_index", frame_index)
            if isinstance(frame_numbers, list) and frame_index < len(frame_numbers):
                event.setdefault("frame_number", frame_numbers[frame_index])
            else:
                event.setdefault("frame_number", frame_index)
            if isinstance(timestamps, list) and frame_index < len(timestamps):
                event.setdefault("timestamp", timestamps[frame_index])
            events.append(event)
    return events


def _event_score(event: dict) -> float | None:
    evidence = event.get("evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    for key in ("score", "anomaly_score", "max_score", "confidence"):
        score = _safe_float(evidence.get(key))
        if score is not None:
            return score

    persistent = evidence.get("persistent_change")
    if isinstance(persistent, dict):
        score = _safe_float(persistent.get("score"))
        if score is not None:
            return score
    return None


def _compact_candidate_event(event: dict) -> dict:
    """Keep alert-detail candidate evidence small and operator-readable."""
    evidence = event.get("evidence")
    evidence = evidence if isinstance(evidence, dict) else {}
    frame_index = _safe_int(event.get("frame_index"))
    frame_number = _safe_int(event.get("frame_number"))
    compact = {
        "candidate_id": event.get("candidate_id"),
        "candidate_type": event.get("candidate_type"),
        "decision": event.get("decision"),
        "stage": event.get("stage"),
        "suppression_reason": event.get("suppression_reason"),
        "frame_index": frame_index,
        "frame_number": frame_number,
        "timestamp": _safe_float(event.get("timestamp")),
        "score": _event_score(event),
    }

    compact_evidence = {}
    for key in (
        "ready",
        "has_detection",
        "changed_fraction",
        "candidate_count",
        "active_track_count",
        "warmup_remaining",
        "suppression_reason",
        "low_light",
        "brightness_jump",
        "exposure_recovering",
    ):
        if key in evidence:
            compact_evidence[key] = evidence[key]

    persistent = evidence.get("persistent_change")
    if isinstance(persistent, dict):
        compact_evidence["persistent_change"] = {
            key: persistent[key]
            for key in (
                "score",
                "changed_fraction",
                "candidate_count",
                "active_track_count",
                "suppression_reason",
            )
            if key in persistent
        }
        candidates = persistent.get("candidates")
    else:
        candidates = evidence.get("candidates")

    if isinstance(candidates, list) and candidates:
        compact_evidence["candidates"] = candidates[:3]

    if compact_evidence:
        compact["evidence"] = compact_evidence
    return compact


def _candidate_event_distance(event: dict, trigger_frame_index: int) -> int:
    frame_index = _safe_int(event.get("frame_index"))
    if frame_index is None:
        frame_index = _safe_int(event.get("frame_number"))
    if frame_index is None:
        return 1_000_000
    return abs(frame_index - trigger_frame_index)


def _get_candidate_evidence_summary(
    recording_store: AlertRecordingStore | None,
    alert_id: str,
) -> dict | None:
    """Load a bounded candidate-evidence summary for the alert detail drawer."""
    if recording_store is None:
        return None
    try:
        metadata = recording_store.load_metadata(alert_id) or {}
        signals = recording_store.load_signals(alert_id)
    except Exception:
        logger.debug(
            "alerts.candidate_evidence_lookup_failed",
            alert_id=alert_id,
            exc_info=True,
        )
        return None

    if not isinstance(signals, dict):
        return None

    events = _candidate_events_from_signals(signals)
    if not events:
        return {
            "event_count": 0,
            "events": [],
            "trigger_frame_index": _safe_int(metadata.get("trigger_frame_index")),
            "trigger_window": _CANDIDATE_TRIGGER_WINDOW,
        }

    trigger_frame_index = _safe_int(metadata.get("trigger_frame_index"))
    if trigger_frame_index is not None:
        near_trigger = [
            event
            for event in events
            if _candidate_event_distance(event, trigger_frame_index)
            <= _CANDIDATE_TRIGGER_WINDOW
        ]
        selected = near_trigger or sorted(
            events,
            key=lambda event: _candidate_event_distance(event, trigger_frame_index),
        )
    else:
        selected = events

    selected = selected[:_CANDIDATE_EVIDENCE_LIMIT]
    return {
        "event_count": len(events),
        "events": [_compact_candidate_event(event) for event in selected],
        "trigger_frame_index": trigger_frame_index,
        "trigger_window": _CANDIDATE_TRIGGER_WINDOW,
        "truncated": len(events) > len(selected),
    }


@router.get("/{alert_id}/detail")
def alert_detail(request: Request, alert_id: str):
    """Get single alert detail as JSON."""
    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    alert = db.get_alert(alert_id)
    if not alert:
        return api_not_found("告警不存在")

    recording_store: AlertRecordingStore | None = getattr(
        request.app.state, "recording_store", None,
    )
    recording_state = _get_recording_state(db, recording_store, alert_id)

    alerts_dir = Path(getattr(request.app.state, "alerts_dir", "data/alerts"))
    annotations = _load_alert_annotations(alerts_dir, alert_id)

    data = {
        "alert_id": alert.alert_id,
        "timestamp": alert.timestamp.strftime(_TIMESTAMP_FMT) if alert.timestamp else None,
        "camera_id": alert.camera_id,
        "zone_id": getattr(alert, "zone_id", ""),
        "severity": alert.severity,
        "anomaly_score": alert.anomaly_score,
        "detection_type": getattr(alert, "detection_type", None),
        "evidence_summary": getattr(alert, "evidence_summary", None),
        "evidence_json": getattr(alert, "to_dict", lambda: {})().get("evidence_json"),
        "suppression_reason": getattr(alert, "suppression_reason", None),
        "acknowledged": alert.acknowledged,
        "false_positive": alert.false_positive,
        "has_recording": recording_state["has_recording"],
        "replay_ready": recording_state["replay_ready"],
        "recording_status": recording_state["recording_status"],
        "recording_unavailable_reason": recording_state["recording_unavailable_reason"],
        "workflow_status": getattr(alert, "workflow_status", "new"),
        "notes": getattr(alert, "notes", ""),
        "classification_label": getattr(alert, "classification_label", None),
        "classification_confidence": getattr(alert, "classification_confidence", None),
        "model_version_id": getattr(alert, "model_version_id", None),
        "category": getattr(alert, "category", None),
        "severity_adjusted_by_classifier": getattr(
            alert, "severity_adjusted_by_classifier", None,
        ),
        "corroborated": getattr(alert, "corroborated", None),
        "correlation_partner": getattr(alert, "correlation_partner", None),
        "segmentation_count": getattr(alert, "segmentation_count", None),
        "segmentation_total_area_px": getattr(alert, "segmentation_total_area_px", None),
        "event_group_id": getattr(alert, "event_group_id", None),
        "event_group_count": getattr(alert, "event_group_count", None),
        "snapshot_path": getattr(alert, "snapshot_path", None),
        "heatmap_path": getattr(alert, "heatmap_path", None),
        "speed_ms": getattr(alert, "speed_ms", None),
        "assigned_to": getattr(alert, "assigned_to", None),
        "resolved_at": getattr(alert, "resolved_at", None),
        "annotations": annotations,
        "annotation_count": len(annotations),
        "candidate_evidence": _get_candidate_evidence_summary(
            recording_store,
            alert_id,
        ),
    }

    return api_success(data)


@router.get("/{alert_id}/evidence.zip")
def export_evidence_package(request: Request, alert_id: str):
    """Download a self-contained evidence package for one alert."""
    if not require_permission(request, "view_replay"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    alert = db.get_alert(alert_id)
    if alert is None:
        return api_not_found("告警不存在")

    alerts_dir = getattr(request.app.state, "alerts_dir", Path("data/alerts"))
    recording_store: AlertRecordingStore | None = getattr(
        request.app.state, "recording_store", None,
    )

    manifest = alert.to_dict()
    manifest["exported_at"] = datetime.now(timezone.utc).isoformat()
    manifest["files"] = []

    def _safe_existing(path_str: str | None) -> Path | None:
        if not path_str or not _is_safe_path(path_str, alerts_dir):
            return None
        path = Path(path_str)
        return path if path.exists() else None

    def _add_json(zf: zipfile.ZipFile, name: str, data: dict | list) -> None:
        zf.writestr(
            name,
            json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"),
        )
        manifest["files"].append(name)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        snapshot = _safe_existing(getattr(alert, "snapshot_path", None))
        if snapshot is not None:
            target = f"images/snapshot{snapshot.suffix or '.jpg'}"
            zf.write(snapshot, target)
            manifest["files"].append(target)

        heatmap = _safe_existing(getattr(alert, "heatmap_path", None))
        if heatmap is not None:
            target = f"images/heatmap{heatmap.suffix or '.jpg'}"
            zf.write(heatmap, target)
            manifest["files"].append(target)

        if snapshot is not None and heatmap is not None:
            composite = _generate_composite(str(snapshot), str(heatmap))
            if composite is not None:
                zf.writestr("images/composite.jpg", composite)
                manifest["files"].append("images/composite.jpg")

        annotations = _load_alert_annotations(Path(alerts_dir), alert_id)
        if annotations:
            _add_json(
                zf,
                "annotations.json",
                {"alert_id": alert_id, "annotations": annotations},
            )

        if recording_store is not None:
            availability = recording_store.get_availability(alert_id)
            manifest["has_recording"] = availability.has_recording
            manifest["replay_ready"] = availability.replay_ready
            manifest["recording_status"] = availability.status
            manifest["recording_unavailable_reason"] = availability.unavailable_reason
            if availability.replay_ready:
                metadata = recording_store.load_metadata(alert_id)
                signals = recording_store.load_signals(alert_id)
                video_path = availability.video_path
                if metadata is not None:
                    _add_json(zf, "replay/metadata.json", metadata)
                if signals is not None:
                    _add_json(zf, "replay/signals.json", signals)
                if video_path is not None and video_path.exists():
                    target = f"replay/{video_path.name}"
                    zf.write(video_path, target)
                    manifest["files"].append(target)
        else:
            manifest["has_recording"] = False
            manifest["replay_ready"] = False

        zf.writestr(
            "manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
        )

    buf.seek(0)
    safe_alert_id = "".join(
        ch for ch in alert_id if ch.isalnum() or ch in ("-", "_")
    ) or "alert"
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_alert_id}_evidence.zip"',
        },
    )


# ── Image serving (must be before /{alert_id} catch-all) ──

@router.get("/{alert_id}/image/{image_type}")
def alert_image(request: Request, alert_id: str, image_type: str):
    """Serve alert snapshot, heatmap, or composite overlay image."""
    if image_type not in ("snapshot", "heatmap", "composite"):
        return api_validation_error("不支持的图片类型")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    alert = db.get_alert(alert_id)
    if alert is None:
        return api_not_found("告警不存在")

    alerts_dir = getattr(request.app.state, "alerts_dir", Path("data/alerts"))

    if image_type == "composite":
        if not alert.snapshot_path or not alert.heatmap_path:
            if alert.snapshot_path and _is_safe_path(alert.snapshot_path, alerts_dir):
                path = Path(alert.snapshot_path)
                if path.exists():
                    return Response(content=path.read_bytes(), media_type="image/jpeg")
            return api_not_found("告警快照不存在")
        if not _is_safe_path(alert.snapshot_path, alerts_dir) or not _is_safe_path(
            alert.heatmap_path,
            alerts_dir,
        ):
            return api_forbidden("证据文件路径无权访问")
        data = _generate_composite(alert.snapshot_path, alert.heatmap_path)
        if data is None:
            return api_not_found("合成证据图不存在")
        return Response(content=data, media_type="image/jpeg")

    path_str = alert.snapshot_path if image_type == "snapshot" else alert.heatmap_path
    if not path_str:
        return api_not_found("证据图片不存在")
    if not _is_safe_path(path_str, alerts_dir):
        return api_forbidden("证据文件路径无权访问")
    path = Path(path_str)
    if not path.exists():
        return api_not_found("证据图片不存在")
    return Response(content=path.read_bytes(), media_type="image/jpeg")


_WF_LABELS = {
    "new": ("待处理", "var(--status-warn)"),
    "acknowledged": ("已确认", "var(--status-info)"),
    "investigating": ("调查中", "var(--status-info)"),
    "resolved": ("已解决", "var(--status-ok)"),
    "closed": ("已关闭", "var(--text-tertiary)"),
    "false_positive": ("误报", "var(--status-alert)"),
    "uncertain": ("不确定", "var(--status-warn)"),
}

_FEEDBACK_CATEGORIES = [
    ("lens_glare", "镜头反光"),
    ("insect", "昆虫"),
    ("shadow", "光影变化"),
    ("vibration", "相机振动"),
    ("insulation", "保温棉脱落"),
    ("condensation", "冷凝水/雾气"),
    ("other", "其他"),
]


@router.post(
    "/{alert_id}/workflow",
    response_model=ApiEnvelope[AlertWorkflowTransitionResponse],
)
async def alert_workflow_transition(
    request: Request,
    alert_id: str,
    body: AlertWorkflowTransitionRequest,
):
    """Transition alert workflow status with severity-based handling (UX v2 §5.1).

    Handling policy by severity:
    - LOW/INFO: Quick actions allowed (acknowledge, false_positive) without confirmation
    - MEDIUM: Quick actions allowed but require `confirmed: true` in request body
    - HIGH: Only "investigate" action accepted from quick panel; must enter detail page
            for full workflow transitions

    JSON request body: {status, notes?, category?, assigned_to?, confirmed?}
    JSON response: {success, severity, handling_policy, require_confirmation,
                    require_detail_view, next_actions}
    """
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    new_status = body.status
    notes = body.notes
    category = body.category
    assigned_to = body.assigned_to
    confirmed = body.confirmed
    from_detail_view = body.from_detail_view

    actor = current_username(request)
    audit = getattr(request.app.state, "audit_logger", None)
    client_ip = request.client.host if request.client else ""

    if category and notes:
        notes = f"[{category}] {notes}"
    elif category:
        notes = f"[{category}]"

    def _apply_transition():
        # Fetch alert to check severity
        alert = db.get_alert(alert_id)
        if alert is None:
            return "not_found", None

        severity = alert.severity
        quick_actions = {"acknowledged", "false_positive"}

        # UX v2 §5.1: Severity-based handling enforcement
        if severity == "high" and new_status in quick_actions and not from_detail_view:
            return "high_forbidden", None

        if severity == "medium" and new_status in quick_actions and not confirmed:
            return "medium_confirm", severity

        # Execute the transition
        success = db.update_alert_workflow(
            alert_id,
            new_status,
            notes=notes or None,
            assigned_to=assigned_to or None,
            acknowledged_by=actor,
        )
        if not success:
            return "failed", None

        if audit:
            detail_parts = [f"status={new_status}"]
            if category:
                detail_parts.append(f"category={category}")
            if assigned_to:
                detail_parts.append(f"assigned_to={assigned_to}")
            if notes:
                detail_parts.append(f"notes={notes[:120]}")
            audit.log(
                user=actor,
                action="alert_workflow_transition",
                target_type="alert",
                target_id=alert_id,
                detail=", ".join(detail_parts),
                ip_address=client_ip,
            )

        # Submit to feedback queue if applicable
        _submit_workflow_feedback(request, alert_id, new_status, category, notes)
        return "ok", severity

    outcome, severity = await asyncio.to_thread(_apply_transition)
    if outcome == "not_found":
        return api_not_found("告警不存在")
    if outcome == "high_forbidden":
        return api_forbidden("HIGH 级告警必须进入详情页处理")
    if outcome == "medium_confirm":
        return api_error(
            ErrorCode.VALIDATION_ERROR,
            "MEDIUM 级告警需要确认后处理",
            status_code=400,
            data={
                "severity": severity,
                "handling_policy": "confirm",
                "require_confirmation": True,
                "next_actions": ["acknowledged", "false_positive", "investigating"],
            },
        )
    if outcome == "failed":
        return api_internal_error("状态转换失败")

    # Determine handling metadata from canonical mapping (guard against legacy DB values)
    from argus.alerts.grader import HANDLING_POLICIES
    from argus.config.schema import AlertSeverity as _Sev
    try:
        sev_enum = _Sev(severity)
    except ValueError:
        sev_enum = None
    handling_policy = HANDLING_POLICIES.get(sev_enum, "quick") if sev_enum is not None else "quick"

    _next_actions_map = {
        "new": ["acknowledged", "investigating", "false_positive"],
        "acknowledged": ["investigating", "resolved", "false_positive"],
        "investigating": ["resolved", "false_positive", "uncertain"],
        "resolved": ["closed"],
    }
    next_actions = _next_actions_map.get(new_status, [])

    return api_typed_success(
        {
            "severity": severity,
            "handling_policy": handling_policy,
            "require_confirmation": severity == "medium",
            "require_detail_view": severity == "high",
            "next_actions": next_actions,
        },
        AlertWorkflowTransitionResponse,
    )


# ── Bulk operations ──

@router.post(
    "/bulk-acknowledge",
    response_model=ApiEnvelope[AlertBulkMutationResponse],
)
async def bulk_acknowledge(request: Request, body: AlertIdListRequest):
    """Bulk acknowledge alerts."""
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    alert_ids = body.alert_ids
    acknowledged_by = current_username(request)
    audit = getattr(request.app.state, "audit_logger", None)
    client_ip = request.client.host if request.client else ""

    def _run_bulk_ack() -> int:
        count = 0
        for aid in alert_ids:
            if db.acknowledge_alert(aid, acknowledged_by):
                count += 1
        if audit:
            audit.log(
                user=acknowledged_by,
                action="bulk_acknowledge",
                target_type="alert",
                target_id=",".join(alert_ids[:10]),
                detail=f"批量确认 {count} 条告警",
                ip_address=client_ip,
            )
        return count

    count = await asyncio.to_thread(_run_bulk_ack)

    return api_typed_success(
        {"count": count, "message": f"已确认 {count} 条告警"},
        AlertBulkMutationResponse,
    )


@router.post(
    "/bulk-false-positive",
    response_model=ApiEnvelope[AlertBulkMutationResponse],
)
async def bulk_false_positive(request: Request, body: AlertIdListRequest):
    """Bulk mark alerts as false positive."""
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    alert_ids = body.alert_ids
    actor = current_username(request)
    audit = getattr(request.app.state, "audit_logger", None)
    client_ip = request.client.host if request.client else ""

    def _run_bulk_fp() -> int:
        count = 0
        for aid in alert_ids:
            if db.mark_false_positive(aid):
                count += 1
                _submit_workflow_feedback(request, aid, "false_positive")
        if audit:
            audit.log(
                user=actor,
                action="bulk_false_positive",
                target_type="alert",
                target_id=",".join(alert_ids[:10]),
                detail=f"批量标记 {count} 条为误报",
                ip_address=client_ip,
            )
        return count

    count = await asyncio.to_thread(_run_bulk_fp)

    return api_typed_success(
        {"count": count, "message": f"已标记 {count} 条为误报"},
        AlertBulkMutationResponse,
    )


@router.post(
    "/bulk-delete",
    response_model=ApiEnvelope[AlertBulkMutationResponse],
)
async def bulk_delete(request: Request, body: AlertIdListRequest):
    """Bulk delete alerts."""
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    alert_ids = body.alert_ids
    alerts_dir = Path(getattr(request.app.state, "alerts_dir", "data/alerts"))
    recording_store = getattr(request.app.state, "recording_store", None)
    actor = current_username(request)
    audit = getattr(request.app.state, "audit_logger", None)
    client_ip = request.client.host if request.client else ""

    def _run_bulk_delete() -> int:
        count = 0
        for aid in alert_ids:
            success, image_paths = db.delete_alert(aid)
            if success:
                count += 1
                _cleanup_alert_images(aid, image_paths, recording_store, alerts_dir=alerts_dir)
        if audit:
            audit.log(
                user=actor,
                action="bulk_delete",
                target_type="alert",
                target_id=",".join(alert_ids[:10]),
                detail=f"批量删除 {count} 条告警",
                ip_address=client_ip,
            )
        return count

    count = await asyncio.to_thread(_run_bulk_delete)

    return api_typed_success(
        {"count": count, "message": f"已删除 {count} 条告警"},
        AlertBulkMutationResponse,
    )


# ── Event Group ──

@router.get("/group/{event_group_id}")
def get_alert_group(
    request: Request,
    event_group_id: str,
    limit: int = Query(50, ge=1, le=200),
):
    """Get all alerts belonging to an event group."""
    from sqlalchemy import select
    from argus.storage.models import AlertRecord

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    with db.get_session() as session:
        stmt = (
            select(AlertRecord)
            .where(AlertRecord.event_group_id == event_group_id)
            .order_by(AlertRecord.timestamp.desc())
            .limit(limit)
        )
        records = list(session.scalars(stmt).all())

    return api_success(data={
        "event_group_id": event_group_id,
        "count": len(records),
        "alerts": [r.to_dict() for r in records],
    })


# ── CSV Export ──

@router.get("/export-csv")
def export_csv(
    request: Request,
    camera_id: str | None = Query(None),
    severity: str | None = Query(None),
):
    """Export alerts as CSV file."""
    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    alerts = db.get_alerts(camera_id=camera_id, severity=severity, limit=10000)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["告警ID", "时间", "摄像头", "区域", "严重度", "异常分数", "已确认", "误报", "备注"])

    for a in alerts:
        ts = a.timestamp.strftime(_TIMESTAMP_FMT) if a.timestamp else ""
        writer.writerow([
            sanitize_csv_cell(a.alert_id),
            sanitize_csv_cell(ts),
            sanitize_csv_cell(a.camera_id),
            sanitize_csv_cell(a.zone_id),
            sanitize_csv_cell(a.severity),
            f"{a.anomaly_score:.4f}",
            "是" if a.acknowledged else "否",
            "是" if a.false_positive else "否",
            sanitize_csv_cell(a.notes or ""),
        ])

    content = output.getvalue()
    return Response(
        content=content.encode("utf-8-sig"),  # BOM for Excel compatibility
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=argus_alerts.csv"},
    )


@router.get("/export-pdf", response_model=None)
def export_pdf_report(
    request: Request,
    camera_id: str | None = Query(None),
    severity: str | None = Query(None),
):
    """Export alerts as a printable HTML report (use browser Ctrl+P to save as PDF)."""
    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    alerts = db.get_alerts(camera_id=camera_id, severity=severity, limit=10000)

    severity_cn = {"high": "高", "medium": "中", "low": "低", "info": "提示"}
    from datetime import datetime as dt

    rows_parts: list[str] = []
    for i, a in enumerate(alerts, 1):
        ts = html_escape(a.timestamp.strftime(_TIMESTAMP_FMT) if a.timestamp else "", quote=True)
        cam = html_escape(str(a.camera_id or ""), quote=True)
        zone = html_escape(str(a.zone_id or ""), quote=True)
        sev = html_escape(str(severity_cn.get(a.severity, a.severity) or ""), quote=True)
        status = html_escape(
            "已确认" if a.acknowledged else ("误报" if a.false_positive else "待处理"),
            quote=True,
        )
        notes = html_escape(str(a.notes or ""), quote=True)
        rows_parts.append(
            f"<tr><td>{i}</td><td>{ts}</td><td>{cam}</td>"
            f"<td>{zone}</td><td>{sev}</td>"
            f"<td>{a.anomaly_score:.4f}</td><td>{status}</td>"
            f"<td>{notes}</td></tr>"
        )
    rows_html = "".join(rows_parts)

    now = html_escape(dt.now().strftime("%Y-%m-%d %H:%M"), quote=True)
    filter_desc = ""
    if camera_id:
        filter_desc += f" | 摄像头: {html_escape(str(camera_id), quote=True)}"
    if severity:
        filter_desc += f" | 严重度: {html_escape(str(severity_cn.get(severity, severity)), quote=True)}"

    html_doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Argus 告警报告</title>
<style>
  body {{ font-family: 'Microsoft YaHei', sans-serif; padding: 20px; color: #333; }}
  h1 {{ font-size: 18px; border-bottom: 2px solid #333; padding-bottom: 8px; }}
  .meta {{ font-size: 12px; color: #666; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid #ccc; padding: 4px 8px; text-align: left; }}
  th {{ background: #f5f5f5; font-weight: bold; }}
  tr:nth-child(even) {{ background: #fafafa; }}
  @media print {{ body {{ padding: 0; }} }}
</style></head><body>
<h1>Argus 视觉异常检测 — 告警报告</h1>
<div class="meta">生成时间: {now} | 共 {len(alerts)} 条{filter_desc}</div>
<table>
<tr><th>#</th><th>时间</th><th>摄像头</th><th>区域</th><th>严重度</th><th>异常分数</th><th>状态</th><th>备注</th></tr>
{rows_html}
</table>
</body></html>"""

    return HTMLResponse(
        content=html_doc,
        headers={"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'"},
    )


# ── Single alert operations ──

@router.post(
    "/{alert_id}/acknowledge",
    response_model=ApiEnvelope[AlertMutationResponse],
)
def acknowledge_alert(request: Request, alert_id: str):
    """Acknowledge an alert."""
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")
    if db.acknowledge_alert(alert_id, current_username(request)):
        audit = getattr(request.app.state, "audit_logger", None)
        client_ip = request.client.host if request.client else ""
        if audit:
            audit.log(
                user=current_username(request),
                action="acknowledge_alert",
                target_type="alert",
                target_id=alert_id,
                ip_address=client_ip,
            )
        return api_typed_success(
            {"alert_id": alert_id, "message": "已确认"},
            AlertMutationResponse,
        )
    return api_not_found("告警不存在或操作失败")


@router.post(
    "/{alert_id}/confirm-anomaly",
    response_model=ApiEnvelope[AlertMutationResponse],
)
def confirm_real_anomaly(request: Request, alert_id: str):
    """痛点 10: explicitly mark an alert as a real anomaly (FN feedback).

    Mirrors mark_false_positive but with positive intent — the snapshot
    flows into the validation set via FeedbackManager so the next training
    run sees this case as a confirmed positive sample.
    """
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")
    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")
    success = db.update_alert_workflow(
        alert_id, "confirmed_anomaly", notes="确认真异常 / FN 反馈",
    )
    if not success:
        return api_not_found("告警不存在或操作失败")

    audit = getattr(request.app.state, "audit_logger", None)
    client_ip = request.client.host if request.client else ""
    if audit:
        audit.log(
            user=current_username(request),
            action="confirm_anomaly",
            target_type="alert",
            target_id=alert_id,
            ip_address=client_ip,
        )

    _submit_workflow_feedback(request, alert_id, "confirmed_anomaly")
    return api_typed_success(
        {"alert_id": alert_id, "message": "已确认真异常"},
        AlertMutationResponse,
    )


@router.get("/feedback-stats")
def feedback_stats(request: Request, camera_id: str | None = None):
    """痛点 10: aggregate FP / Confirmed counts for the alerts dashboard card."""
    if not require_role(request, "admin", "engineer", "operator"):
        return api_forbidden("权限不足")
    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")
    summary_fn = getattr(db, "get_feedback_summary", None)
    if summary_fn is None:
        return api_success({"fp_count": 0, "confirmed_count": 0, "fp_rate": 0.0})
    raw = summary_fn(camera_id=camera_id) if camera_id else summary_fn()
    fp_count = int(raw.get("false_positive", 0) if isinstance(raw, dict) else 0)
    confirmed_count = int(raw.get("confirmed", 0) if isinstance(raw, dict) else 0)
    total = fp_count + confirmed_count
    fp_rate = round(fp_count / total, 4) if total else 0.0
    return api_success({
        "fp_count": fp_count,
        "confirmed_count": confirmed_count,
        "fp_rate": fp_rate,
    })


@router.post(
    "/{alert_id}/false-positive",
    response_model=ApiEnvelope[AlertMutationResponse],
)
def mark_false_positive(request: Request, alert_id: str):
    """Mark an alert as a false positive and submit to feedback queue.

    False positive feedback loop (A4-3 / Section 6): when a normal scene
    triggers a false alarm, the feedback is queued for retraining and the
    snapshot is copied to the baseline directory via FeedbackManager.
    """
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")
    if db.mark_false_positive(alert_id):
        audit = getattr(request.app.state, "audit_logger", None)
        client_ip = request.client.host if request.client else ""
        if audit:
            audit.log(
                user=current_username(request),
                action="mark_false_positive",
                target_type="alert",
                target_id=alert_id,
                ip_address=client_ip,
            )

        # Submit to feedback queue (handles baseline copy + queue entry)
        _submit_workflow_feedback(request, alert_id, "false_positive")

        return api_typed_success(
            {"alert_id": alert_id, "message": "已标记误报"},
            AlertMutationResponse,
        )
    return api_not_found("告警不存在或操作失败")


@router.delete(
    "/{alert_id}",
    response_model=ApiEnvelope[AlertMutationResponse],
)
def delete_alert(request: Request, alert_id: str):
    """Delete a single alert by ID."""
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    success, image_paths = db.delete_alert(alert_id)
    if not success:
        return api_not_found("告警不存在")

    alerts_dir = Path(getattr(request.app.state, "alerts_dir", "data/alerts"))
    recording_store = getattr(request.app.state, "recording_store", None)
    _cleanup_alert_images(alert_id, image_paths, recording_store, alerts_dir=alerts_dir)

    audit = getattr(request.app.state, "audit_logger", None)
    client_ip = request.client.host if request.client else ""
    if audit:
        audit.log(
            user=current_username(request),
            action="delete_alert",
            target_type="alert",
            target_id=alert_id,
            ip_address=client_ip,
        )

    return api_typed_success(
        {"alert_id": alert_id, "message": "已删除"},
        AlertMutationResponse,
    )


def _submit_workflow_feedback(
    request: Request,
    alert_id: str,
    workflow_status: str,
    category: str | None = None,
    notes: str | None = None,
) -> None:
    """Submit feedback to the queue when an alert workflow transition happens.

    Maps workflow statuses to feedback types:
    - confirmed_anomaly → confirmed (痛点 10: explicit "this WAS a real anomaly")
    - acknowledged     → confirmed (legacy alias kept for backwards compat —
                                    UX v2 prefers confirmed_anomaly)
    - false_positive   → false_positive
    - uncertain        → uncertain
    Other statuses (investigating, resolved, closed) don't generate feedback.
    """
    _STATUS_TO_FEEDBACK = {
        "acknowledged": "confirmed",
        "confirmed_anomaly": "confirmed",
        "false_positive": "false_positive",
        "uncertain": "uncertain",
    }
    feedback_type = _STATUS_TO_FEEDBACK.get(workflow_status)
    if feedback_type is None:
        return

    feedback_mgr = getattr(request.app.state, "feedback_manager", None)
    if feedback_mgr is None:
        # Fallback to legacy _add_fp_snapshot_to_baseline for FP
        if workflow_status == "false_positive":
            _add_fp_snapshot_to_baseline(request, alert_id)
        return

    db = request.app.state.db
    if not db:
        return
    alert = db.get_alert(alert_id)
    if alert is None:
        return

    try:
        feedback_mgr.submit_feedback(
            alert_id=alert_id,
            feedback_type=feedback_type,
            camera_id=alert.camera_id,
            zone_id=getattr(alert, "zone_id", "default") or "default",
            category=category,
            notes=notes,
            submitted_by=current_username(request),
            anomaly_score=alert.anomaly_score,
            snapshot_path=alert.snapshot_path,
        )
    except Exception:
        import structlog
        structlog.get_logger().warning(
            "feedback.submit_failed",
            alert_id=alert_id,
            feedback_type=feedback_type,
            exc_info=True,
        )


def _add_fp_snapshot_to_baseline(request: Request, alert_id: str) -> None:
    """Copy the false-positive alert's snapshot into the current baseline version.

    This creates a feedback loop: FP -> add to baseline -> retrain -> fewer FPs.
    """
    import shutil
    import structlog

    log = structlog.get_logger()

    db = request.app.state.db
    if not db:
        return

    alert = db.get_alert(alert_id)
    if alert is None or not alert.snapshot_path:
        return

    alerts_dir = Path(getattr(request.app.state, "alerts_dir", "data/alerts"))
    if not _is_safe_path(alert.snapshot_path, alerts_dir):
        log.warning("fp_feedback.snapshot_outside_alerts_dir", alert_id=alert_id)
        return

    snapshot = Path(alert.snapshot_path)
    try:
        if has_symlink_between(snapshot, alerts_dir) or is_link_or_reparse(snapshot):
            log.warning("fp_feedback.snapshot_symlink_rejected", alert_id=alert_id)
            return
    except OSError:
        return
    if not snapshot.is_file():
        log.warning("fp_feedback.snapshot_missing", alert_id=alert_id, path=str(snapshot))
        return

    camera_id = alert.camera_id
    zone_id = getattr(alert, "zone_id", "default") or "default"
    if not (is_safe_segment(camera_id) and is_safe_segment(zone_id) and is_safe_segment(alert_id)):
        log.warning(
            "fp_feedback.unsafe_segment",
            alert_id=alert_id,
            camera_id=camera_id,
            zone_id=zone_id,
        )
        return

    # Get baseline manager (wired with lifecycle when available)
    lifecycle = getattr(request.app.state, "baseline_lifecycle", None)
    baseline_mgr = getattr(request.app.state, "baseline_manager", None)
    if baseline_mgr is None:
        config = getattr(request.app.state, "config", None)
        if config is None:
            return
        from argus.anomaly.baseline import BaselineManager
        baseline_mgr = BaselineManager(
            baselines_dir=str(config.storage.baselines_dir),
            lifecycle=lifecycle,
        )

    baseline_dir = baseline_mgr.get_baseline_dir(camera_id, zone_id)
    if lifecycle is not None:
        rec = lifecycle.get_version(camera_id, zone_id, baseline_dir.name)
        if rec is not None and rec.state in {"active", "retired"}:
            log.warning(
                "fp_feedback.immutable_baseline_skipped",
                alert_id=alert_id,
                camera_id=camera_id,
                zone_id=zone_id,
                version=baseline_dir.name,
                state=rec.state,
            )
            return
    baseline_dir.mkdir(parents=True, exist_ok=True)

    # Generate a unique filename based on alert id to avoid collisions
    ext = snapshot.suffix or ".png"
    dest = baseline_dir / f"fp_{alert_id[:16]}{ext}"
    try:
        shutil.copy2(str(snapshot), str(dest))
    except OSError as exc:
        log.error("fp_feedback.copy_failed", alert_id=alert_id, error=str(exc))
        return

    # Audit trail
    audit = getattr(request.app.state, "audit_logger", None)
    if audit:
        client_ip = request.client.host if request.client else ""
        audit.log(
            user=current_username(request),
            action="fp_add_to_baseline",
            target_type="baseline",
            target_id=f"{camera_id}/{zone_id}",
            detail=f"Added FP snapshot {alert_id} as {dest.name}",
            ip_address=client_ip,
        )

    log.info(
        "fp_feedback.added_to_baseline",
        alert_id=alert_id,
        camera_id=camera_id,
        zone_id=zone_id,
        dest=str(dest),
    )


@router.get("/{alert_id}/annotations")
async def get_annotations(request: Request, alert_id: str):
    """Retrieve saved operator bounding-box annotations for an alert frame."""
    if not require_permission(request, "read_alerts"):
        return api_forbidden("权限不足")

    if not is_safe_segment(alert_id):
        return api_validation_error("无效的告警 ID")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    alert = await asyncio.to_thread(db.get_alert, alert_id)
    if not alert:
        return api_not_found("告警不存在")

    alerts_dir = Path(getattr(request.app.state, "alerts_dir", "data/alerts"))
    annotations = await asyncio.to_thread(_load_alert_annotations, alerts_dir, alert_id)

    return api_success({
        "alert_id": alert_id,
        "annotations": annotations,
        "count": len(annotations),
    })


@router.post("/{alert_id}/annotations")
async def save_annotations(request: Request, alert_id: str):
    """Save operator-drawn annotations (bounding boxes) for an alert frame.

    Used by the Canvas annotation overlay for marking anomalies/false positives.
    Body: {"annotations": [{"x":int,"y":int,"width":int,"height":int,"label":str}]}
    """
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    if not is_safe_segment(alert_id):
        return api_validation_error("无效的告警 ID")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    alert = await asyncio.to_thread(db.get_alert, alert_id)
    if not alert:
        return api_not_found("告警不存在")

    try:
        body = await request.json()
    except Exception:
        return api_validation_error("无效的 JSON 请求")
    if not isinstance(body, dict):
        return api_validation_error("JSON 请求必须是对象")

    annotations = body.get("annotations", [])
    if not isinstance(annotations, list):
        return api_validation_error("annotations 必须是列表")
    if len(annotations) > _MAX_ANNOTATIONS_COUNT:
        return api_validation_error(f"annotations 数量不能超过 {_MAX_ANNOTATIONS_COUNT}")

    serialized = json.dumps({"alert_id": alert_id, "annotations": annotations})
    if len(serialized.encode("utf-8")) > _MAX_ANNOTATIONS_BYTES:
        return api_validation_error("annotations 数据过大，上限 256 KB")

    # Store annotations as JSON in alert metadata directory (with path containment)
    alerts_dir = Path(getattr(request.app.state, "alerts_dir", "data/alerts"))
    anno_path = alerts_dir / alert_id / "annotations.json"
    if not _is_safe_path(str(anno_path), alerts_dir):
        return api_validation_error("告警标注路径无效")

    def _write_annotations() -> None:
        anno_path.parent.mkdir(parents=True, exist_ok=True)
        with open(anno_path, "w", encoding="utf-8") as f:
            f.write(serialized)

    await asyncio.to_thread(_write_annotations)

    return api_success({"alert_id": alert_id, "count": len(annotations)})


@router.get("/json")
def alerts_json(
    request: Request,
    camera_id: str | None = Query(None),
    severity: str | None = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """JSON API for alerts (for external integrations)."""
    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    alerts = db.get_alerts(
        camera_id=camera_id,
        severity=severity,
        limit=limit,
        offset=offset,
    )

    recording_store: AlertRecordingStore | None = getattr(
        request.app.state, "recording_store", None,
    )

    result = []
    for a in alerts:
        d = a.to_dict()
        recording_state = _get_recording_state(db, recording_store, a.alert_id)
        d.update(recording_state)
        result.append(d)

    total = db.get_alert_count(camera_id=camera_id, severity=severity)
    return api_success({"alerts": result, "total": total})
