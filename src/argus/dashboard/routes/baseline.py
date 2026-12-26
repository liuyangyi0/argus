"""Baseline and model management routes (Chinese UI)."""

from __future__ import annotations

import asyncio
import math
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import structlog
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse
from starlette.datastructures import UploadFile

from argus.dashboard.api_response import (
    api_conflict,
    api_forbidden,
    api_internal_error,
    api_not_found,
    api_success,
    api_unavailable,
    api_validation_error,
)
from argus.capture.baseline_job import run_baseline_capture_job, BaselineCaptureJobConfig
from argus.dashboard._security import (
    has_symlink_between,
    is_safe_segment,
    resolve_contained_path,
)
from argus.dashboard.auth import current_username, require_permission
from argus.dashboard.forms import parse_request_form
from argus.dashboard.model_runtime import (
    find_registered_model_by_path,
    get_registry,
)

logger = structlog.get_logger()

router = APIRouter()

_DEFAULT_ZONE_ID = "default"


def _safe_segment(value: str) -> bool:
    """Validate a single baseline path segment (camera_id, zone_id, version, group_id)."""
    return is_safe_segment(value)


def _resolve_baseline_subdir(
    baselines_dir: Path,
    *segments: str,
    require_dir: bool = False,
) -> Path | None:
    """Resolve a path strictly inside *baselines_dir* with segment & symlink validation."""
    if not segments or not all(_safe_segment(seg) for seg in segments):
        return None
    root = baselines_dir.resolve()
    candidate = root.joinpath(*segments)
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        return None
    if not resolved.is_relative_to(root) or resolved == root:
        return None
    if has_symlink_between(candidate, root):
        return None
    if require_dir and not resolved.is_dir():
        return None
    return resolved


def _camera_baseline_root(
    baselines_dir: Path,
    camera_id: str,
    zone_id: str = _DEFAULT_ZONE_ID,
) -> Path:
    """Return the default-zone root for a camera, with legacy flat-layout fallback."""
    zone_root = baselines_dir / camera_id / zone_id
    if zone_root.is_dir():
        return zone_root
    return baselines_dir / camera_id


def _iter_camera_baseline_versions(
    baselines_dir: Path,
    camera_id: str,
    zone_id: str = _DEFAULT_ZONE_ID,
):
    """Yield version directories for one camera's default baseline zone."""
    base_dir = _camera_baseline_root(baselines_dir, camera_id, zone_id)
    if not base_dir.exists():
        return
    for version_dir in sorted(base_dir.iterdir()):
        if version_dir.is_dir():
            yield version_dir


def _resolve_baseline_version_dir(
    baselines_dir: Path,
    camera_id: str,
    version: str,
    zone_id: str = _DEFAULT_ZONE_ID,
) -> Path:
    """Resolve a version directory for the default zone, including legacy flat paths."""
    return _camera_baseline_root(baselines_dir, camera_id, zone_id) / version


def _read_capture_meta(version_dir: Path) -> dict:
    """Load capture metadata if present."""
    import json as _json

    meta_path = version_dir / "capture_meta.json"
    if not meta_path.exists():
        return {}
    try:
        return _json.loads(meta_path.read_text())
    except (ValueError, OSError):
        return {}


def _count_version_images(version_dir: Path) -> int:
    """Count images stored in a baseline version directory."""
    return len(list(version_dir.glob("*.png"))) + len(list(version_dir.glob("*.jpg")))


def _reset_current_marker_after_delete(base_dir: Path, deleted_version: str) -> None:
    """Update current.txt when the referenced version has been deleted."""
    marker = base_dir / "current.txt"
    if not marker.exists():
        return
    current_version = marker.read_text().strip()
    if current_version != deleted_version:
        return

    remaining_versions = sorted([path for path in base_dir.iterdir() if path.is_dir()])
    if remaining_versions:
        marker.write_text(remaining_versions[-1].name)
        return

    marker.unlink(missing_ok=True)


@router.get("/collections/json")
def baseline_collections_json(request: Request):
    """痛点 5: full collection inventory (incl. failed_* dirs) for the
    Collections management page and DatasetSelector.

    Returns one row per (camera_id, zone_id, version) directory under
    ``data/baselines/`` with status (ok | partial | failed), captured_at,
    acceptance_rate, session_label and image_count. Failed directories
    are surfaced too so users can inspect what went wrong.
    """
    config = request.app.state.config
    if not config:
        return api_unavailable("配置不可用")

    baselines_dir = Path(config.storage.baselines_dir)
    if not baselines_dir.exists():
        return api_success({"collections": []})

    lifecycle = _get_lifecycle(request)
    rows: list[dict] = []

    for cam_dir in sorted(baselines_dir.iterdir()):
        if not cam_dir.is_dir() or cam_dir.name == "_groups":
            continue
        camera_id = cam_dir.name
        for zone_dir in sorted(cam_dir.iterdir()):
            if not zone_dir.is_dir():
                continue
            zone_id = zone_dir.name
            current_marker = zone_dir / "current.txt"
            current_version = (
                current_marker.read_text().strip()
                if current_marker.exists() else None
            )
            for version_dir in sorted(zone_dir.iterdir()):
                if not version_dir.is_dir():
                    continue
                if version_dir.name in {"__pycache__", "false_positives"}:
                    continue
                meta = _read_capture_meta(version_dir)
                image_count = _count_version_images(version_dir)
                # Failed dirs are renamed `failed_<ts>_v00x`; trust capture_meta
                # status when present, otherwise infer from prefix.
                status = meta.get("status") or (
                    "failed" if version_dir.name.startswith("failed_") else "ok"
                )
                stats_block = meta.get("stats") or {}
                acceptance = None
                if isinstance(stats_block, dict):
                    accepted = stats_block.get("accepted")
                    grabbed = stats_block.get("total_grabbed")
                    if accepted is not None and grabbed:
                        try:
                            acceptance = round(float(accepted) / float(grabbed), 4)
                        except (TypeError, ValueError, ZeroDivisionError):
                            acceptance = None
                version_state = None
                if lifecycle and not version_dir.name.startswith("failed_"):
                    ver_rec = lifecycle.get_version(camera_id, zone_id, version_dir.name)
                    version_state = ver_rec.state if ver_rec else None
                rows.append({
                    "camera_id": camera_id,
                    "zone_id": zone_id,
                    "version": version_dir.name,
                    "image_count": image_count,
                    "status": status,
                    "captured_at": meta.get("captured_at"),
                    "session_label": meta.get("session_label", ""),
                    "acceptance_rate": acceptance,
                    "error": meta.get("error"),
                    "state": version_state,
                    "is_current": (
                        current_version == version_dir.name
                        if current_version else False
                    ),
                })

    return api_success({"collections": rows})


@router.post("/collections/{camera_id}/{zone_id}/{version}/activate")
def collections_activate(
    request: Request, camera_id: str, zone_id: str, version: str,
):
    """Set a verified baseline version as active and sync ``current.txt`` (痛点 5)."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")
    if not (_safe_segment(camera_id) and _safe_segment(zone_id) and _safe_segment(version)):
        return api_validation_error("基线路径参数不合法")
    config = request.app.state.config
    if not config:
        return api_unavailable("配置不可用")
    baselines_dir = Path(config.storage.baselines_dir)
    target = _resolve_baseline_subdir(baselines_dir, camera_id, zone_id, version, require_dir=True)
    if target is None:
        return api_not_found(f"版本不存在: {camera_id}/{zone_id}/{version}")
    if version.startswith("failed_"):
        return api_validation_error("不能激活失败的采集版本")

    lifecycle = _get_lifecycle(request)
    if lifecycle is not None:
        from argus.anomaly.baseline_lifecycle import BaselineLifecycleError

        actor = current_username(request)
        client_ip = request.client.host if request.client else ""
        try:
            lifecycle.activate(
                camera_id,
                zone_id,
                version,
                user=actor,
                ip_address=client_ip,
            )
        except BaselineLifecycleError as e:
            return api_validation_error(f"状态转换失败: {e}")

    bm = _get_baseline_manager(request)
    if bm is None:
        from argus.anomaly.baseline import BaselineManager
        bm = BaselineManager(baselines_dir=str(baselines_dir), lifecycle=lifecycle)
    bm.set_current_version(camera_id, zone_id, version)
    return api_success({"camera_id": camera_id, "zone_id": zone_id, "version": version})


@router.post("/collections/{camera_id}/{zone_id}/{version}/retire")
def collections_retire(
    request: Request, camera_id: str, zone_id: str, version: str,
):
    """Mark an active baseline version as retired via the lifecycle state machine."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")
    if not (_safe_segment(camera_id) and _safe_segment(zone_id) and _safe_segment(version)):
        return api_validation_error("基线路径参数不合法")
    lifecycle = _get_lifecycle(request)
    if lifecycle is None:
        return api_unavailable("baseline lifecycle 未启用")
    from argus.anomaly.baseline_lifecycle import BaselineLifecycleError

    actor = current_username(request)
    client_ip = request.client.host if request.client else ""
    try:
        lifecycle.retire(
            camera_id,
            zone_id,
            version,
            user=actor,
            reason="manual retirement",
            ip_address=client_ip,
        )
    except BaselineLifecycleError as e:
        return api_validation_error(f"状态转换失败: {e}")
    return api_success({"camera_id": camera_id, "zone_id": zone_id, "version": version})


@router.delete("/collections/{camera_id}/{zone_id}/{version}")
def collections_delete(
    request: Request, camera_id: str, zone_id: str, version: str,
    confirm: bool = False,
):
    """Delete a non-active baseline version directory and its lifecycle record."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")
    if not (_safe_segment(camera_id) and _safe_segment(zone_id) and _safe_segment(version)):
        return api_validation_error("基线路径参数不合法")
    config = request.app.state.config
    if not config:
        return api_unavailable("配置不可用")
    baselines_dir = Path(config.storage.baselines_dir)
    target = _resolve_baseline_subdir(baselines_dir, camera_id, zone_id, version, require_dir=True)
    if target is None:
        return api_not_found(f"版本不存在: {camera_id}/{zone_id}/{version}")

    lifecycle = _get_lifecycle(request)
    if lifecycle is not None:
        ver_rec = lifecycle.get_version(camera_id, zone_id, version)
        if ver_rec is not None and ver_rec.state == "active":
            return api_validation_error("生产中的基线版本不能直接删除，请先退役")

    current_marker = target.parent / "current.txt"
    is_active = (
        current_marker.exists() and current_marker.read_text().strip() == version
    )
    if is_active and not confirm:
        return api_validation_error(
            "该版本是当前激活基线，请先激活其它版本或带 confirm=true 强制删除"
        )
    shutil.rmtree(target, ignore_errors=False)
    if is_active:
        _reset_current_marker_after_delete(target.parent, version)
    if lifecycle is not None:
        actor = current_username(request)
        client_ip = request.client.host if request.client else ""
        lifecycle.delete_version(
            camera_id, zone_id, version, user=actor, ip_address=client_ip,
        )
    return api_success({"camera_id": camera_id, "zone_id": zone_id, "version": version})


@router.get("/list/json")
def baseline_list_json(request: Request):
    """JSON API: list baselines by camera with version info."""
    config = request.app.state.config
    if not config:
        return api_unavailable("配置不可用")

    baselines_dir = Path(config.storage.baselines_dir)
    if not baselines_dir.exists():
        return api_success({"baselines": []})

    baselines = []
    for cam_dir in sorted(baselines_dir.iterdir()):
        if not cam_dir.is_dir():
            continue
        camera_id = cam_dir.name
        for ver_dir in _iter_camera_baseline_versions(baselines_dir, camera_id):
            image_count = _count_version_images(ver_dir)
            if not image_count:
                continue
            meta = _read_capture_meta(ver_dir)
            lifecycle = _get_lifecycle(request)
            version_state = None
            if lifecycle:
                ver_rec = lifecycle.get_version(camera_id, _DEFAULT_ZONE_ID, ver_dir.name)
                version_state = ver_rec.state if ver_rec else None
            baselines.append({
                "camera_id": camera_id,
                "version": ver_dir.name,
                "image_count": image_count,
                "session_label": meta.get("session_label", ""),
                "status": "ready",
                "state": version_state,
            })

    return api_success({"baselines": baselines})


@router.get("/models/json")
async def models_list_json(request: Request):
    """JSON API: list trained models found in configured models_dir."""
    config = request.app.state.config
    if not config:
        return api_unavailable("配置不可用")

    models_dir = Path(config.storage.models_dir).resolve()

    def _scan_models() -> list[dict]:
        if not models_dir.exists():
            return []
        result = []
        for cam_dir in sorted(models_dir.iterdir()):
            if not cam_dir.is_dir():
                continue
            camera_id = cam_dir.name

            for pattern, fmt in [
                ("model.xml", "openvino"),
                ("model.onnx", "onnx"),
                ("model.pt", "pytorch"),
                ("model.ckpt", "checkpoint"),
            ]:
                candidates: list[tuple[float, Path, int, str]] = []
                for model_file in cam_dir.rglob(pattern):
                    try:
                        st = model_file.stat()
                        rel_path = model_file.resolve().relative_to(models_dir).as_posix()
                    except (OSError, ValueError):
                        logger.debug(
                            "baseline.model_scan_skipped_invalid",
                            path=str(model_file),
                            exc_info=True,
                        )
                        continue
                    candidates.append((st.st_mtime, model_file, st.st_size, rel_path))

                for mtime_ts, _model_file, size_bytes, rel_path in sorted(
                    candidates,
                    key=lambda item: item[0],
                    reverse=True,
                ):
                    mtime = time.strftime(
                        "%Y-%m-%dT%H:%M:%S",
                        time.localtime(mtime_ts),
                    )
                    size_mb = size_bytes / (1024 * 1024)
                    result.append({
                        "camera_id": camera_id,
                        "format": fmt,
                        "size_mb": round(size_mb, 1),
                        "trained_at": mtime,
                        "model_path": rel_path,
                    })
        return result

    result = await asyncio.to_thread(_scan_models)
    return api_success({"models": result})


@router.delete("/models/by-path")
async def delete_model_by_path(request: Request):
    """Delete a trained model file by its path (for filesystem-only models)."""
    if not require_permission(request, "manage_models"):
        return api_forbidden("权限不足")

    config = request.app.state.config
    if not config:
        return api_unavailable("配置不可用")

    try:
        body = await request.json()
    except Exception:
        return api_validation_error("无效的 JSON 请求")
    if not isinstance(body, dict):
        return api_validation_error("JSON 请求必须是对象")

    model_path = body.get("model_path")
    if not isinstance(model_path, str) or not model_path.strip():
        return api_validation_error("model_path is required")

    models_dir = Path(config.storage.models_dir).resolve()
    target = resolve_contained_path(
        model_path,
        [models_dir],
        allow_root_itself=False,
        must_exist=True,
        allow_legacy_cwd_relative=True,
    )
    if target is None:
        # Check whether the path would have been contained (to distinguish 403 vs 404 safely)
        contained = resolve_contained_path(
            model_path,
            [models_dir],
            allow_root_itself=False,
            must_exist=False,
            allow_legacy_cwd_relative=False,
        )
        if contained is None:
            return api_forbidden("路径不在模型目录下")
        return api_not_found("文件不存在")

    def _delete() -> None:
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=False)
        else:
            target.unlink(missing_ok=True)

    await asyncio.to_thread(_delete)
    logger.info("model.file_deleted", path=str(target.relative_to(models_dir)), user=current_username(request))

    return api_success({"deleted": target.relative_to(models_dir).as_posix()})


@router.get("/training-history/json")
async def training_history_json(request: Request):
    """JSON API: training history with quality grades."""
    database = getattr(request.app.state, "database", None)
    if not database:
        return api_success({"records": []})

    camera_id = request.query_params.get("camera_id")
    records = database.get_training_history(camera_id=camera_id, limit=50)
    return api_success({"records": [r.to_dict() for r in records]})


@router.get("/training-history/{record_id}/metrics")
async def training_history_metrics(request: Request, record_id: int):
    """Phase 2: per-record P/R curve + raw scores/labels for threshold slider.

    Returns scores/labels as two aligned arrays (length ≤ a few hundred typically),
    plus a pre-computed PR curve. The frontend can recompute P/R/F1 at any
    threshold locally by thresholding the scores — no model re-run needed.
    """
    database = getattr(request.app.state, "database", None)
    if not database:
        return api_unavailable("数据库不可用")

    record = database.get_training_record(record_id)
    if record is None:
        return api_not_found(f"训练记录不存在: {record_id}")

    if not record.val_scores_json or not record.val_labels_json:
        return api_success({
            "record_id": record_id,
            "has_labeled_eval": False,
            "message": "本次训练没有真实标注评估数据",
        })

    import json as _json
    try:
        scores = _json.loads(record.val_scores_json)
        labels = _json.loads(record.val_labels_json)
    except Exception:
        logger.warning("baseline.metrics_json_parse_failed", record_id=record_id, exc_info=True)
        return api_internal_error("评估数据解析失败")

    if len(scores) != len(labels):
        return api_internal_error(
            f"评估数据长度不一致: scores={len(scores)} vs labels={len(labels)}",
        )

    from argus.anomaly.metrics import (
        compute_pr_curve,
        evaluate_at_threshold,
        find_optimal_threshold,
    )

    y_scores = np.asarray(scores, dtype=np.float64)
    y_true = np.asarray(labels, dtype=np.int64)

    threshold_used = record.threshold_recommended if record.threshold_recommended else 0.7
    metrics_at_threshold = evaluate_at_threshold(y_true, y_scores, threshold_used)
    pr_curve = compute_pr_curve(y_true, y_scores)
    optimal_threshold = find_optimal_threshold(y_true, y_scores, target="f1")

    cm_stored = None
    if record.val_confusion_matrix:
        try:
            cm_stored = _json.loads(record.val_confusion_matrix)
        except Exception:
            cm_stored = None

    return api_success({
        "record_id": record_id,
        "has_labeled_eval": True,
        "scores": scores,
        "labels": labels,
        "threshold_used": threshold_used,
        "metrics_at_threshold": metrics_at_threshold,
        "pr_curve": pr_curve,
        "optimal_f1_threshold": optimal_threshold,
        "stored_confusion_matrix": cm_stored,
        "stored_metrics": {
            "precision": record.val_precision,
            "recall": record.val_recall,
            "f1": record.val_f1,
            "auroc": record.val_auroc,
            "pr_auc": record.val_pr_auc,
        },
        "sample_count": len(scores),
    })


@router.delete("/version")
async def delete_baseline_version(request: Request):
    """Delete an entire baseline version directory and its lifecycle record."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")

    try:
        data = await request.json()
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    camera_id = data.get("camera_id", "")
    zone_id = data.get("zone_id", _DEFAULT_ZONE_ID)
    version = data.get("version", "")

    if not camera_id:
        camera_id = request.query_params.get("camera_id", "")
    if not version:
        version = request.query_params.get("version", "")
    if zone_id == _DEFAULT_ZONE_ID:
        zone_id = request.query_params.get("zone_id", zone_id)

    if not camera_id or not version:
        return api_validation_error("camera_id and version are required")
    if not (_safe_segment(str(camera_id)) and _safe_segment(str(zone_id)) and _safe_segment(str(version))):
        return api_validation_error("基线路径参数不合法")

    config = request.app.state.config
    if not config:
        return api_unavailable("配置不可用")

    baselines_dir = Path(config.storage.baselines_dir).resolve()
    # Check zoned layout first, then legacy flat layout, strictly contained without symlinks.
    version_dir = _resolve_baseline_subdir(baselines_dir, camera_id, zone_id, version, require_dir=True)
    if version_dir is not None:
        base_dir = version_dir.parent
    else:
        version_dir = _resolve_baseline_subdir(baselines_dir, camera_id, version, require_dir=True)
        if version_dir is None:
            return api_not_found("基线版本不存在")
        base_dir = version_dir.parent

    lifecycle = _get_lifecycle(request)
    if lifecycle is not None:
        version_record = lifecycle.get_version(camera_id, zone_id, version)
        if version_record is not None and version_record.state == "active":
            return api_validation_error("生产中的基线版本不能直接删除，请先退役")

    actor = current_username(request)
    await asyncio.to_thread(shutil.rmtree, version_dir)
    _reset_current_marker_after_delete(base_dir, version)

    if lifecycle is not None:
        client_ip = request.client.host if request.client else ""
        lifecycle.delete_version(camera_id, zone_id, version, user=actor, ip_address=client_ip)

    logger.info(
        "baseline.version_dir_deleted",
        camera_id=camera_id,
        zone_id=zone_id,
        version=version,
        user=actor,
    )
    return api_success({"camera_id": camera_id, "version": version})


@router.post("/version/delete")
async def delete_baseline_version_post(request: Request):
    """POST alias for version deletion to avoid DELETE-body compatibility issues."""
    return await delete_baseline_version(request)


@router.post("/deploy")
async def deploy_model(request: Request):
    """Reject the legacy path-based hot-deploy command.

    Model artifacts are selected by immutable registry identity, not by a path
    supplied by the browser.  The only supported mutation path is the
    two-phase model release endpoint in ``routes.models``.
    """
    if not require_permission(request, "manage_models"):
        return api_forbidden("权限不足")

    try:
        data = await request.json()
    except Exception:
        return api_validation_error("无效的JSON请求")
    if not isinstance(data, dict):
        return api_validation_error("JSON请求必须是对象")
    camera_id = data.get("camera_id", "")
    model_path = data.get("model_path", "")

    if not camera_id or not model_path:
        return api_validation_error("缺少参数")

    registry_record = find_registered_model_by_path(
        request,
        Path(model_path),
        camera_id=camera_id,
    )
    if get_registry(request) is None:
        return api_unavailable("数据库不可用")
    if registry_record is None:
        return api_validation_error("模型未注册，无法直接部署。请先完成模型注册与发布流程。")
    return api_conflict(
        "路径部署入口已关闭，未修改 registry 或运行时。请在模型页对版本 "
        f"{registry_record.model_version_id} 使用受控 promote 流程；production "
        "必须通过 baseline v3 与可信 72 小时 soak 门禁。"
    )


# ── Advanced Baseline Capture Job Endpoints ──


@router.post("/job")
async def start_capture_job(request: Request):
    """Start an advanced baseline capture job with strategy selection."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")

    app = request.app
    camera_manager = app.state.camera_manager
    task_manager = app.state.task_manager
    config = app.state.config
    if not camera_manager or not task_manager or not config:
        return api_unavailable("服务不可用")

    form = await parse_request_form(request)
    camera_id = form.get("camera_id", "")
    session_label = form.get("session_label", "daytime")

    if not camera_id:
        return api_validation_error("请选择摄像头")
    if not _safe_segment(camera_id):
        return api_validation_error("camera_id 不合法")

    try:
        if "count" in form or "interval" in form:
            target_frames = int(form.get("count", 100))
            interval = float(form.get("interval", 2.0))
            if target_frames < 1 or target_frames > 100000:
                return api_validation_error("count 必须在 1 到 100000 之间")
            if not math.isfinite(interval) or interval <= 0 or interval > 3600:
                return api_validation_error("interval 必须为有效正数 (<= 3600)")
            duration_hours = max(target_frames * interval / 3600, 1 / 3600)
            sampling_strategy = "uniform"
            diversity_threshold = config.baseline_capture.diversity_threshold
            frames_per_period = config.baseline_capture.frames_per_period
        else:
            target_frames = int(form.get("target_frames", 1000))
            duration_hours = float(form.get("duration_hours", 24.0))
            sampling_strategy = form.get("sampling_strategy", config.baseline_capture.default_strategy)
            diversity_threshold = float(
                form.get("diversity_threshold", config.baseline_capture.diversity_threshold)
            )
            frames_per_period = int(
                form.get("frames_per_period", config.baseline_capture.frames_per_period)
            )
            if target_frames < 1 or target_frames > 100000:
                return api_validation_error("target_frames 必须在 1 到 100000 之间")
            if not math.isfinite(duration_hours) or duration_hours <= 0 or duration_hours > 720:
                return api_validation_error("duration_hours 必须为有效正数 (<= 720)")
            if not math.isfinite(diversity_threshold) or not (0.0 < diversity_threshold <= 1.0):
                return api_validation_error("diversity_threshold 必须在 (0, 1] 范围内")
            if frames_per_period < 1 or frames_per_period > 10000:
                return api_validation_error("frames_per_period 必须在 1 到 10000 之间")
    except (TypeError, ValueError):
        return api_validation_error("采集参数格式无效，请提供合法数值")

    job_config = BaselineCaptureJobConfig(
        camera_id=camera_id,
        session_label=session_label,
        target_frames=target_frames,
        duration_hours=duration_hours,
        sampling_strategy=sampling_strategy,
        storage_path=str(config.storage.baselines_dir),
        quality_config=config.capture_quality,
        pause_on_anomaly_lock=config.baseline_capture.pause_on_anomaly_lock,
        diversity_threshold=diversity_threshold,
        dino_backbone=config.baseline_capture.dino_backbone,
        dino_image_size=config.baseline_capture.dino_image_size,
        active_sleep_min_seconds=config.baseline_capture.active_sleep_min_seconds,
        active_cpu_threads=config.baseline_capture.active_cpu_threads,
        schedule_periods=dict(config.baseline_capture.schedule_periods),
        frames_per_period=frames_per_period,
        post_capture_review=config.baseline_capture.post_capture_review,
        review_flag_percentile=config.baseline_capture.review_flag_percentile,
        models_dir=str(config.storage.models_dir),
        exports_dir=str(config.models.anomalib_export_dir),
    )

    pause_ev = threading.Event()
    pause_ev.set()  # not paused
    abort_ev = threading.Event()
    lifecycle = getattr(app.state, "baseline_lifecycle", None)

    try:
        task_id = task_manager.submit(
            "baseline_capture",
            run_baseline_capture_job,
            camera_id=camera_id,
            job_config=job_config,
            camera_manager=camera_manager,
            pause_event=pause_ev,
            abort_event=abort_ev,
            lifecycle=lifecycle,
        )
        # Sync events so TaskManager.pause_task/abort_task work
        task_info = task_manager.get_task(task_id)
        if task_info:
            task_info.pause_event = pause_ev
            task_info.abort_event = abort_ev
    except RuntimeError as e:
        return api_conflict(str(e))

    return api_success({"task_id": task_id})


@router.post("/capture")
async def start_capture_legacy(request: Request):
    """Backward-compatible alias for quick capture clients still posting to /capture."""
    return await start_capture_job(request)


@router.post("/job/{task_id}/pause")
async def pause_capture_job(task_id: str, request: Request):
    """Pause a running baseline capture job."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")
    task_manager = getattr(request.app.state, "task_manager", None)
    if task_manager is None:
        return api_unavailable("任务管理器不可用")
    if task_manager.pause_task(task_id):
        return api_success({"task_id": task_id, "status": "paused"})
    return api_not_found("任务不存在或未在运行")


@router.post("/job/{task_id}/resume")
async def resume_capture_job(task_id: str, request: Request):
    """Resume a paused baseline capture job."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")
    task_manager = getattr(request.app.state, "task_manager", None)
    if task_manager is None:
        return api_unavailable("任务管理器不可用")
    if task_manager.resume_task(task_id):
        return api_success({"task_id": task_id, "status": "resumed"})
    return api_not_found("任务不存在或未暂停")


@router.post("/job/{task_id}/abort")
async def abort_capture_job(task_id: str, request: Request):
    """Abort a running or paused baseline capture job."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")
    task_manager = getattr(request.app.state, "task_manager", None)
    if task_manager is None:
        return api_unavailable("任务管理器不可用")
    if task_manager.abort_task(task_id):
        return api_success({"task_id": task_id, "status": "aborting"})
    return api_not_found("任务不存在或未激活")


@router.get("/job/{task_id}")
async def get_capture_job_status(task_id: str, request: Request):
    """Get the status of a baseline capture job."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")
    task_manager = getattr(request.app.state, "task_manager", None)
    if task_manager is None:
        return api_unavailable("任务管理器不可用")
    task = task_manager.get_task(task_id)
    if task is None:
        return api_not_found("任务不存在")
    return api_success({
        "task_id": task.task_id,
        "task_type": task.task_type,
        "camera_id": task.camera_id,
        "status": task.status.value,
        "progress": task.progress,
        "message": task.message,
        "error": task.error,
        "result": task.result if task.status.value in ("complete", "aborted", "failed") else None,
    })


@router.post("/compare")
async def compare_models_route(request: Request):
    """Compare two trained models (TRN-008)."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")

    database = getattr(request.app.state, "database", None)
    if not database:
        return api_unavailable("数据库不可用")

    try:
        data = await request.json()
    except Exception:
        return api_validation_error("无效的 JSON 请求")
    if not isinstance(data, dict):
        return api_validation_error("JSON 请求必须是对象")

    old_record_id = data.get("old_record_id")
    new_record_id = data.get("new_record_id")

    if not old_record_id or not new_record_id:
        return api_validation_error("缺少参数")

    try:
        old_id_int = int(old_record_id)
        new_id_int = int(new_record_id)
    except (TypeError, ValueError):
        return api_validation_error("记录 ID 必须为整数")

    old_record = database.get_training_record(old_id_int)
    new_record = database.get_training_record(new_id_int)

    if not old_record or not new_record:
        return api_not_found("训练记录不存在")

    if not old_record.model_path or not new_record.model_path:
        return api_validation_error("模型路径不存在")

    # Find a validation set (resolve actual versioned vNNN/ dir, not zone parent)
    config = request.app.state.config
    if not config:
        return api_unavailable("配置不可用")
    baselines_dir = Path(config.storage.baselines_dir)
    if not (_safe_segment(str(new_record.camera_id)) and _safe_segment(str(new_record.zone_id))):
        return api_validation_error("基线路径参数不合法")

    val_dir: Path | None = None
    record_ver = getattr(new_record, "baseline_version", None)
    if isinstance(record_ver, str) and record_ver and _safe_segment(record_ver):
        candidate = _resolve_baseline_subdir(
            baselines_dir,
            new_record.camera_id,
            new_record.zone_id,
            record_ver,
            require_dir=True,
        )
        if candidate is not None and _count_version_images(candidate) > 0:
            val_dir = candidate

    if val_dir is None:
        zone_dir = _resolve_baseline_subdir(
            baselines_dir,
            new_record.camera_id,
            new_record.zone_id,
            require_dir=True,
        )
        if zone_dir is None:
            return api_validation_error("验证集目录不存在")
        from argus.anomaly.baseline import BaselineManager

        bm_lookup = BaselineManager(baselines_dir=str(baselines_dir))
        resolved_ver = bm_lookup.get_baseline_dir(new_record.camera_id, new_record.zone_id)
        if resolved_ver.is_dir() and _count_version_images(resolved_ver) > 0:
            val_dir = resolved_ver
        elif _count_version_images(zone_dir) > 0:
            val_dir = zone_dir
        else:
            return api_validation_error("验证集为空")

    def _run_compare():
        from argus.anomaly.baseline import BaselineManager
        from argus.anomaly.trainer import ModelTrainer

        bm = BaselineManager(baselines_dir=str(baselines_dir))
        trainer = ModelTrainer(baseline_manager=bm)

        old_model = trainer._find_best_model_file(Path(old_record.model_path))
        new_model = trainer._find_best_model_file(Path(new_record.model_path))

        if not old_model or not new_model:
            return None, "无法找到模型文件"

        return trainer.compare_models(old_model, new_model, val_dir), None

    try:
        result, err = await asyncio.to_thread(_run_compare)
    except Exception as exc:
        logger.warning("baseline.compare_models_failed", error=str(exc))
        return api_internal_error("模型对比失败，请查看服务端日志")

    if err is not None:
        return api_validation_error(err)
    if isinstance(result, dict) and result.get("error"):
        return api_validation_error(str(result["error"]))
    return api_success(result)



# ── Background task functions ──


def _train_model_task(
    progress_callback, *, baselines_dir, models_dir, camera_id, model_type,
    export_format, quantization="fp16", database_url=None, anomaly_config=None,
    resume_from=None, skip_baseline_validation=False,
):
    """Train an anomaly detection model with full validation pipeline.

    Uses ModelTrainer with progress callback for UI updates.
    Saves TrainingRecord to database when available.
    """
    progress_callback(5, "正在验证基线数据...")

    try:
        from argus.anomaly.baseline import BaselineManager
        from argus.anomaly.trainer import ModelTrainer, TrainingStatus
    except ImportError:
        raise RuntimeError("Anomalib 未安装，无法训练模型")

    bm = BaselineManager(baselines_dir=baselines_dir)

    trainer = ModelTrainer(
        baseline_manager=bm,
        models_dir=models_dir,
        exports_dir=str(Path(models_dir).parent / "exports"),
    )

    # Train with progress callback
    fmt = export_format if export_format != "none" else None
    result = trainer.train(
        camera_id=camera_id,
        zone_id="default",
        model_type=model_type,
        export_format=fmt,
        quantization=quantization,
        progress_callback=progress_callback,
        anomaly_config=anomaly_config,
        resume_from=resume_from,
        skip_baseline_validation=skip_baseline_validation,
    )

    if result.status == TrainingStatus.FAILED:
        raise RuntimeError(result.error or "训练失败（未知原因）")

    # Save training record to database
    if database_url:
        db = None
        try:
            from argus.anomaly.artifacts import artifact_metadata
            from argus.storage.database import Database
            from argus.storage.model_registry import ModelRegistry
            from argus.storage.models import TrainingRecord

            db = Database(database_url=database_url)
            db.initialize()
            actual_format = getattr(result, "actual_export_format", None) or fmt
            actual_quantization = getattr(result, "actual_quantization", None) or quantization

            # Get baseline version
            baseline_dir = bm.get_baseline_dir(camera_id, "default")
            baseline_version = baseline_dir.name

            pre_val = result.pre_validation or {}
            output_val = result.output_validation or {}
            val_stats = result.val_stats or {}
            quality = result.quality_report

            # Phase 1: extract real-labeled metrics from ValidationReport when present
            vr = result.validation_report
            val_cm_json = None
            val_scores_json_str = None
            val_labels_json_str = None
            if vr is not None:
                import json as _json
                if getattr(vr, "real_confusion_matrix", None):
                    val_cm_json = _json.dumps(vr.real_confusion_matrix)
                # Phase 2: persist raw scores/labels for frontend threshold slider
                if getattr(vr, "real_scores", None) is not None:
                    val_scores_json_str = _json.dumps([round(float(s), 6) for s in vr.real_scores])
                if getattr(vr, "real_labels", None) is not None:
                    val_labels_json_str = _json.dumps([int(label) for label in vr.real_labels])

            record = TrainingRecord(
                camera_id=camera_id,
                zone_id="default",
                model_type=model_type,
                export_format=actual_format,
                baseline_version=baseline_version,
                baseline_count=result.image_count,
                train_count=result.train_count,
                val_count=result.val_count,
                # Missing or merely truthy report fields are unverified, not
                # evidence that baseline quality checks actually passed.
                pre_validation_passed=pre_val.get("passed") is True,
                corruption_rate=pre_val.get("corruption_rate"),
                near_duplicate_rate=pre_val.get("near_duplicate_rate"),
                brightness_std=pre_val.get("brightness_std"),
                val_score_mean=val_stats.get("mean"),
                val_score_std=val_stats.get("std"),
                val_score_max=val_stats.get("max"),
                val_score_p95=val_stats.get("p95"),
                quality_grade=quality.grade if quality else None,
                threshold_recommended=result.threshold_recommended,
                val_precision=getattr(vr, "real_precision", None) if vr else None,
                val_recall=getattr(vr, "real_recall", None) if vr else None,
                val_f1=getattr(vr, "real_f1", None) if vr else None,
                val_auroc=getattr(vr, "real_auroc", None) if vr else None,
                val_pr_auc=getattr(vr, "real_pr_auc", None) if vr else None,
                val_confusion_matrix=val_cm_json,
                val_real_sample_count=getattr(vr, "real_sample_count", None) if vr else None,
                val_scores_json=val_scores_json_str,
                val_labels_json=val_labels_json_str,
                model_path=result.model_path,
                export_path=getattr(result, "export_dir", None),
                checkpoint_valid=output_val.get("checkpoint_valid"),
                export_valid=output_val.get("export_valid"),
                smoke_test_passed=output_val.get("smoke_test_passed"),
                inference_latency_ms=output_val.get("inference_latency_ms"),
                status=result.status.value,
                error=result.error,
                duration_seconds=result.duration_seconds,
                trained_at=datetime.now(timezone.utc),
            )
            if result.model_path and not result.model_version_id:
                registry = ModelRegistry(session_factory=db.get_session)
                result.model_version_id = registry.register(
                    model_path=result.model_path,
                    baseline_dir=baseline_dir,
                    camera_id=camera_id,
                    model_type=model_type,
                    training_params={
                        "export_format": actual_format,
                        "quantization": actual_quantization,
                        "train_count": result.train_count,
                        "val_count": result.val_count,
                        "quality_grade": result.quality_report.grade if result.quality_report else None,
                        "zone_id": "default",
                        "run_id": getattr(result, "run_id", None),
                        "training_dir": getattr(result, "training_dir", None),
                        "export_dir": getattr(result, "export_dir", None),
                        "artifact_manifest": artifact_metadata(Path(result.model_path)),
                    },
                )
            db.save_training_record(record)
        except Exception as e:
            logger.warning("training.record_save_failed", error=str(e))
            raise RuntimeError(f"训练产物登记失败: {e}") from e
        finally:
            if db is not None:
                db.close()

    grade_str = f" | 质量: {result.quality_report.grade}" if result.quality_report else ""
    threshold_str = f" | 推荐阈值: {result.threshold_recommended:.3f}" if result.threshold_recommended else ""
    progress_callback(100, f"训练完成 — 耗时 {result.duration_seconds:.0f} 秒{grade_str}{threshold_str}")

    return {
        "model_path": result.model_path,
        "model_version_id": result.model_version_id,
        "training_dir": getattr(result, "training_dir", None),
        "export_dir": getattr(result, "export_dir", None),
        "run_id": getattr(result, "run_id", None),
        "status": result.status.value,
        "duration": result.duration_seconds,
        "image_count": result.image_count,
        "train_count": result.train_count,
        "val_count": result.val_count,
        "quality_grade": result.quality_report.grade if result.quality_report else None,
        "threshold_recommended": result.threshold_recommended,
    }


def _get_baseline_manager(request: Request):
    """Get or create a BaselineManager wired with BaselineLifecycle."""
    lifecycle = _get_lifecycle(request)
    baseline_mgr = getattr(request.app.state, "baseline_manager", None)
    if baseline_mgr is not None:
        if lifecycle is not None and getattr(baseline_mgr, "_lifecycle", None) is None:
            baseline_mgr._lifecycle = lifecycle
        return baseline_mgr
    config = request.app.state.config
    if config:
        from argus.anomaly.baseline import BaselineManager
        return BaselineManager(
            baselines_dir=str(config.storage.baselines_dir),
            lifecycle=lifecycle,
        )
    return None


def _resolve_optimize_target(
    baseline_mgr,
    camera_id: str,
    zone_id: str,
    version: str | None,
) -> tuple[Path | None, str | None, str | None]:
    """Resolve and validate the target baseline directory for optimize endpoints.

    Returns ``(baseline_dir, resolved_version, error_kind)`` where ``error_kind``
    is ``None``, ``"validation"``, or ``"not_found"``.
    """
    if version is not None and version != "":
        if not isinstance(version, str) or not _safe_segment(version):
            return None, None, "validation"
        root = Path(baseline_mgr.baselines_dir).resolve()
        resolved = _resolve_baseline_subdir(
            root, camera_id, zone_id, version, require_dir=True,
        )
        if resolved is None:
            return None, None, "not_found"
        return resolved, version, None

    baseline_dir = baseline_mgr.get_baseline_dir(camera_id, zone_id)
    return baseline_dir, baseline_dir.name, None


@router.get("/optimize/preview")
def optimize_preview(
    request: Request,
    camera_id: str = "",
    zone_id: str = "default",
    version: str | None = None,
    target_ratio: float = 0.2,
):
    """Preview how many images would be kept/moved by optimization."""
    if not camera_id:
        return api_validation_error("camera_id is required")
    if not (_safe_segment(camera_id) and _safe_segment(zone_id)):
        return api_validation_error("基线路径参数不合法")
    if not math.isfinite(target_ratio) or not (0.0 < target_ratio <= 1.0):
        return api_validation_error("target_ratio 必须在 (0, 1] 范围内")

    baseline_mgr = _get_baseline_manager(request)
    if baseline_mgr is None:
        return api_unavailable("基线管理器不可用")

    baseline_dir, resolved_version, err_kind = _resolve_optimize_target(
        baseline_mgr, camera_id, zone_id, version,
    )
    if err_kind == "validation":
        return api_validation_error("基线路径参数不合法")
    if err_kind == "not_found" or baseline_dir is None or resolved_version is None:
        return api_not_found("基线版本不存在")

    lifecycle = _get_lifecycle(request)
    if lifecycle is not None:
        rec = lifecycle.get_version(camera_id, zone_id, resolved_version)
        if rec is not None and rec.state in {"active", "retired"}:
            return api_validation_error("生产中或已退役的基线版本不可优化，请先创建新版本")

    all_images = sorted(
        list(baseline_dir.glob("*.png")) + list(baseline_dir.glob("*.jpg"))
    )
    total = len(all_images)
    if total == 0:
        return api_success({"total": 0, "keep": 0, "move": 0, "version": resolved_version})

    target_count = max(30, int(total * target_ratio))
    keep = min(target_count, total)
    return api_success({
        "total": total,
        "keep": keep,
        "move": total - keep,
        "version": resolved_version,
    })


@router.post("/optimize/json")
async def optimize_baseline_json(request: Request):
    """JSON API: Optimize baseline by selecting most diverse subset (A4-2).

    Params (JSON body):
        camera_id: str (required)
        zone_id: str (default "default")
        version: str (optional; defaults to current baseline version)
        target_ratio: float (default 0.2)

    Returns: {"selected": N, "moved": M, "version": str, "backup_dir": str}
    """
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")

    try:
        data = await request.json()
    except Exception:
        return api_validation_error("无效的 JSON 请求")
    if not isinstance(data, dict):
        return api_validation_error("JSON 请求必须是对象")

    camera_id = data.get("camera_id", "")
    zone_id = data.get("zone_id", "default")
    version = data.get("version")
    try:
        target_ratio = float(data.get("target_ratio", 0.2))
    except (TypeError, ValueError):
        return api_validation_error("target_ratio 必须为数值")
    if not math.isfinite(target_ratio) or not (0.0 < target_ratio <= 1.0):
        return api_validation_error("target_ratio 必须在 (0, 1] 范围内")

    if not camera_id:
        return api_validation_error("camera_id is required")
    if not (_safe_segment(str(camera_id)) and _safe_segment(str(zone_id))):
        return api_validation_error("基线路径参数不合法")

    baseline_mgr = _get_baseline_manager(request)
    if baseline_mgr is None:
        return api_unavailable("基线管理器不可用")

    baseline_dir, resolved_version, err_kind = _resolve_optimize_target(
        baseline_mgr, str(camera_id), str(zone_id), version,
    )
    if err_kind == "validation":
        return api_validation_error("基线路径参数不合法")
    if err_kind == "not_found" or baseline_dir is None or resolved_version is None:
        return api_not_found("基线版本不存在")

    lifecycle = _get_lifecycle(request)
    if lifecycle is not None:
        rec = lifecycle.get_version(str(camera_id), str(zone_id), resolved_version)
        if rec is not None and rec.state in {"active", "retired"}:
            return api_validation_error("生产中或已退役的基线版本不可优化，请先创建新版本")

    def _run_optimize():
        all_images = sorted(
            list(baseline_dir.glob("*.png")) + list(baseline_dir.glob("*.jpg"))
        )
        if not all_images:
            return None
        target_count = max(30, int(len(all_images) * target_ratio))
        selected = baseline_mgr.diversity_select(baseline_dir, target_count)
        selected_set = set(selected)
        backup_dir = baseline_dir / "backup"
        backup_dir.mkdir(exist_ok=True)
        moved = 0
        for img_path in all_images:
            if img_path not in selected_set:
                shutil.move(str(img_path), str(backup_dir / img_path.name))
                moved += 1
        if lifecycle is not None:
            rec = lifecycle.get_version(str(camera_id), str(zone_id), resolved_version)
            if rec is not None:
                lifecycle.register_version(
                    camera_id=str(camera_id),
                    zone_id=str(zone_id),
                    version=resolved_version,
                    image_count=len(selected),
                )
        return len(selected), moved, backup_dir.name

    outcome = await asyncio.to_thread(_run_optimize)
    if outcome is None:
        return api_not_found("未找到基线图片")

    selected_count, moved, backup_name = outcome

    logger.info(
        "baseline.optimized",
        camera_id=camera_id,
        zone_id=zone_id,
        version=resolved_version,
        selected=selected_count,
        moved=moved,
    )

    # Audit trail
    audit = getattr(request.app.state, "audit_logger", None)
    if audit:
        client_ip = request.client.host if request.client else ""
        audit.log(
            user=current_username(request),
            action="optimize_baseline",
            target_type="baseline",
            target_id=f"{camera_id}/{zone_id}/{resolved_version}",
            detail=f"保留 {selected_count} 张, 移除 {moved} 张",
            ip_address=client_ip,
        )

    return api_success({
        "version": resolved_version,
        "selected": selected_count,
        "moved": moved,
        "backup_dir": backup_name,
    })


# ── Camera Group Endpoints ──


@router.get("/groups/json")
def camera_groups_json(request: Request):
    """JSON API: list configured camera groups with baseline status."""
    config = request.app.state.config
    if not config:
        return api_success({"groups": []})

    groups = []
    baseline_mgr = _get_baseline_manager(request)
    for grp in getattr(config, "camera_groups", []):
        image_count = 0
        current_version = None
        if baseline_mgr:
            group_dir = baseline_mgr.get_group_baseline_dir(grp.group_id, grp.zone_id)
            if group_dir.is_dir():
                image_count = (
                    len(list(group_dir.glob("*.png")))
                    + len(list(group_dir.glob("*.jpg")))
                )
                current_version = group_dir.name
        groups.append({
            "group_id": grp.group_id,
            "name": grp.name,
            "camera_ids": grp.camera_ids,
            "zone_id": grp.zone_id,
            "image_count": image_count,
            "current_version": current_version,
        })
    return api_success({"groups": groups})


@router.post("/groups/merge")
async def merge_group_baseline(request: Request):
    """Merge baselines from member cameras into a group baseline version."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")

    try:
        data = await request.json()
    except Exception:
        return api_validation_error("无效的 JSON 请求")
    if not isinstance(data, dict):
        return api_validation_error("JSON 请求必须是对象")

    group_id = data.get("group_id", "")
    zone_id = data.get("zone_id", "default")
    raw_target_count = data.get("target_count")
    parsed_target_count: int | None = None
    if raw_target_count not in (None, ""):
        try:
            parsed_target_count = int(raw_target_count)
        except (TypeError, ValueError):
            return api_validation_error("target_count 必须为正整数")
        if parsed_target_count < 1:
            return api_validation_error("target_count 必须为正整数")

    if not group_id:
        return api_validation_error("group_id is required")
    if not (_safe_segment(str(group_id)) and _safe_segment(str(zone_id))):
        return api_validation_error("基线路径参数不合法")

    config = request.app.state.config
    if not config:
        return api_unavailable("配置不可用")

    group_cfg = next(
        (g for g in getattr(config, "camera_groups", []) if g.group_id == group_id),
        None,
    )
    if group_cfg is None:
        return api_not_found(f"分组 {group_id} 不存在")

    baseline_mgr = _get_baseline_manager(request)
    if baseline_mgr is None:
        return api_unavailable("基线管理器不可用")

    def _run_merge():
        version_dir = baseline_mgr.merge_camera_baselines(
            group_id=group_id,
            camera_ids=group_cfg.camera_ids,
            zone_id=zone_id,
            target_count=parsed_target_count,
        )
        image_count = (
            len(list(version_dir.glob("*.png")))
            + len(list(version_dir.glob("*.jpg")))
        )
        return version_dir.name, image_count

    version_name, image_count = await asyncio.to_thread(_run_merge)

    return api_success({
        "group_id": group_id,
        "version": version_name,
        "image_count": image_count,
    })


# ── False Positive Merge Endpoint ──


@router.post("/merge-fp")
async def merge_false_positives(request: Request):
    """Merge false positive candidate pool into a new baseline version (Draft state)."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")

    try:
        data = await request.json()
    except Exception:
        return api_validation_error("无效的 JSON 请求")
    if not isinstance(data, dict):
        return api_validation_error("JSON 请求必须是对象")

    camera_id = data.get("camera_id", "")
    zone_id = data.get("zone_id", "default")
    raw_max_fp = data.get("max_fp_images")
    parsed_max_fp: int | None = None
    if raw_max_fp not in (None, ""):
        try:
            parsed_max_fp = int(raw_max_fp)
        except (TypeError, ValueError):
            return api_validation_error("max_fp_images 必须为正整数")
        if parsed_max_fp < 1:
            return api_validation_error("max_fp_images 必须为正整数")

    if not camera_id:
        return api_validation_error("camera_id is required")
    if not (_safe_segment(str(camera_id)) and _safe_segment(str(zone_id))):
        return api_validation_error("基线路径参数不合法")

    feedback_mgr = getattr(request.app.state, "feedback_manager", None)
    if feedback_mgr is None:
        return api_unavailable("反馈管理器未初始化")

    baseline_mgr = _get_baseline_manager(request)
    if baseline_mgr is None:
        return api_unavailable("基线管理器不可用")

    result = await asyncio.to_thread(
        feedback_mgr.merge_fp_into_baseline,
        camera_id=camera_id,
        zone_id=zone_id,
        baseline_manager=baseline_mgr,
        max_fp_images=parsed_max_fp,
    )

    if "error" in result:
        return api_validation_error(result["error"])

    return api_success(result)


# ── Baseline Lifecycle Endpoints ──


def _get_lifecycle(request: Request):
    """Get BaselineLifecycle from app state."""
    return getattr(request.app.state, "baseline_lifecycle", None)


@router.get("/versions/json")
def baseline_versions_json(request: Request):
    """JSON API: list baseline versions with lifecycle state."""
    camera_id = request.query_params.get("camera_id", "")
    zone_id = request.query_params.get("zone_id", "default")
    if not camera_id:
        return api_validation_error("camera_id is required")
    if not (_safe_segment(camera_id) and _safe_segment(zone_id)):
        return api_validation_error("基线路径参数不合法")

    lifecycle = _get_lifecycle(request)
    if lifecycle is None:
        return api_unavailable("生命周期管理器未初始化")

    versions = lifecycle.get_versions(camera_id, zone_id)
    return api_success({"versions": [v.to_dict() for v in versions]})


@router.post("/verify")
async def verify_baseline(request: Request):
    """Verify a baseline version (Draft -> Verified)."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")

    try:
        data = await request.json()
    except Exception:
        return api_validation_error("无效的 JSON 请求")
    if not isinstance(data, dict):
        return api_validation_error("JSON 请求必须是对象")

    camera_id = data.get("camera_id", "")
    zone_id = data.get("zone_id", "default")
    version = data.get("version", "")
    verified_by = current_username(request)
    raw_secondary = data.get("verified_by_secondary")
    verified_by_secondary: str | None = None
    if raw_secondary is not None:
        if not isinstance(raw_secondary, str):
            return api_validation_error("verified_by_secondary 必须为字符串")
        verified_by_secondary = raw_secondary.strip() or None
        if verified_by_secondary is not None:
            if len(verified_by_secondary) > 100:
                return api_validation_error("双人复核人名称长度不能超过 100 字符")
            if verified_by_secondary.lower() == verified_by.strip().lower():
                return api_validation_error("双人复核人不能与主审批人相同")

    if not camera_id or not version:
        return api_validation_error("camera_id and version are required")
    if not (_safe_segment(str(camera_id)) and _safe_segment(str(zone_id)) and _safe_segment(str(version))):
        return api_validation_error("基线路径参数不合法")

    lifecycle = _get_lifecycle(request)
    if lifecycle is None:
        return api_unavailable("生命周期管理器未初始化")

    try:
        client_ip = request.client.host if request.client else ""
        record = await asyncio.to_thread(
            lifecycle.verify,
            camera_id,
            zone_id,
            version,
            verified_by=verified_by,
            verified_by_secondary=verified_by_secondary,
            ip_address=client_ip,
        )
        return api_success({"version": record.to_dict()})
    except Exception as e:
        return api_validation_error(str(e))


@router.post("/activate-baseline")
async def activate_baseline(request: Request):
    """Activate a baseline version (Verified -> Active). Auto-retires previous."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")

    try:
        data = await request.json()
    except Exception:
        return api_validation_error("无效的 JSON 请求")
    if not isinstance(data, dict):
        return api_validation_error("JSON 请求必须是对象")

    camera_id = data.get("camera_id", "")
    zone_id = data.get("zone_id", "default")
    version = data.get("version", "")
    actor = current_username(request)

    if not camera_id or not version:
        return api_validation_error("camera_id and version are required")
    if not (_safe_segment(str(camera_id)) and _safe_segment(str(zone_id)) and _safe_segment(str(version))):
        return api_validation_error("基线路径参数不合法")

    lifecycle = _get_lifecycle(request)
    if lifecycle is None:
        return api_unavailable("生命周期管理器未初始化")

    try:
        client_ip = request.client.host if request.client else ""
        record = await asyncio.to_thread(
            lifecycle.activate,
            camera_id,
            zone_id,
            version,
            user=actor,
            ip_address=client_ip,
        )
        baseline_mgr = _get_baseline_manager(request)
        if baseline_mgr is not None:
            await asyncio.to_thread(
                baseline_mgr.set_current_version,
                camera_id,
                zone_id,
                version,
            )
        return api_success({"version": record.to_dict()})
    except Exception as e:
        return api_validation_error(str(e))


@router.post("/retire")
async def retire_baseline(request: Request):
    """Retire a baseline version (Active -> Retired)."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")

    try:
        data = await request.json()
    except Exception:
        return api_validation_error("无效的 JSON 请求")
    if not isinstance(data, dict):
        return api_validation_error("JSON 请求必须是对象")

    camera_id = data.get("camera_id", "")
    zone_id = data.get("zone_id", "default")
    version = data.get("version", "")
    actor = current_username(request)
    reason = str(data.get("reason", "") or "")

    if not camera_id or not version:
        return api_validation_error("camera_id and version are required")
    if not (_safe_segment(str(camera_id)) and _safe_segment(str(zone_id)) and _safe_segment(str(version))):
        return api_validation_error("基线路径参数不合法")

    lifecycle = _get_lifecycle(request)
    if lifecycle is None:
        return api_unavailable("生命周期管理器未初始化")

    try:
        client_ip = request.client.host if request.client else ""
        record = await asyncio.to_thread(
            lifecycle.retire,
            camera_id,
            zone_id,
            version,
            user=actor,
            reason=reason,
            ip_address=client_ip,
        )
        return api_success({"version": record.to_dict()})
    except Exception as e:
        return api_validation_error(str(e))


# ── Per-image CRUD for baseline versions ──

# Keep upload cap conservative — 10 MB covers high-res PNGs but blocks junk.
_IMAGE_UPLOAD_MAX_BYTES = 10 * 1024 * 1024
_IMAGE_UPLOAD_ALLOWED_CONTENT_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",  # non-standard but seen in the wild
    # Fallback: some browsers send application/octet-stream for drag-and-drop.
    "application/octet-stream",
}
# Strict filename safety for path parameters — must match the canonical
# pattern emitted by BaselineManager.add_image_from_bytes / save_frame, plus
# tolerate legacy fp_* and img_* prefixes that older installs may contain.
_IMAGE_FILENAME_PATTERN = r"^[A-Za-z0-9_\-]+\.(png|jpg|jpeg)$"


def _validate_filename_param(filename: str) -> bool:
    """Reject traversal / null / oversized filenames in URL path params."""
    import re as _re

    if not filename or len(filename) > 128:
        return False
    if "/" in filename or "\\" in filename or "\x00" in filename or ".." in filename:
        return False
    return bool(_re.match(_IMAGE_FILENAME_PATTERN, filename))


@router.get("/{camera_id}/{version}/images")
def list_version_images(camera_id: str, version: str, request: Request):
    """List images stored in a baseline version directory."""
    zone_id = request.query_params.get("zone_id", _DEFAULT_ZONE_ID)
    if not (_safe_segment(camera_id) and _safe_segment(zone_id) and _safe_segment(version)):
        return api_validation_error("基线路径参数不合法")

    baseline_mgr = _get_baseline_manager(request)
    if baseline_mgr is None:
        return api_unavailable("基线管理器不可用")

    images = baseline_mgr.list_images(camera_id, version, zone_id=zone_id)
    total_bytes = sum(item["size_bytes"] for item in images)

    # Active state info lets the frontend disable buttons without a second call.
    lifecycle = _get_lifecycle(request)
    is_active = False
    version_state = None
    if lifecycle:
        rec = lifecycle.get_version(camera_id, zone_id, version)
        if rec is not None:
            version_state = rec.state
            is_active = rec.state == "active"

    return api_success({
        "camera_id": camera_id,
        "zone_id": zone_id,
        "version": version,
        "state": version_state,
        "is_active": is_active,
        "total": len(images),
        "total_bytes": total_bytes,
        "images": images,
    })


@router.get("/{camera_id}/{version}/images/{filename}/content")
async def get_version_image_content(
    camera_id: str,
    version: str,
    filename: str,
    request: Request,
):
    """Serve a single baseline image file (for thumbnail <img> tags)."""
    zone_id = request.query_params.get("zone_id", _DEFAULT_ZONE_ID)
    if not (_safe_segment(camera_id) and _safe_segment(zone_id) and _safe_segment(version)):
        return api_validation_error("基线路径参数不合法")
    if not _validate_filename_param(filename):
        return api_validation_error("文件名不合法")

    config = request.app.state.config
    if not config:
        return api_unavailable("配置不可用")

    baselines_dir = Path(config.storage.baselines_dir).resolve()
    resolved_version = _resolve_baseline_subdir(baselines_dir, camera_id, zone_id, version, require_dir=True)
    if resolved_version is None:
        return api_not_found("图片不存在")

    resolved_file = resolve_contained_path(
        resolved_version / filename,
        [resolved_version],
        must_exist=True,
        require_file=True,
    )
    if resolved_file is None or resolved_file.parent != resolved_version:
        return api_not_found("图片不存在")

    suffix = resolved_file.suffix.lower().lstrip(".")
    media_type = {
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
    }.get(suffix, "application/octet-stream")
    return FileResponse(
        str(resolved_file),
        media_type=media_type,
        headers={"Cache-Control": "private, max-age=60"},
    )


@router.delete("/{camera_id}/{version}/images/{filename}")
def delete_version_image(
    camera_id: str,
    version: str,
    filename: str,
    request: Request,
):
    """Delete a single baseline image. Refuses ACTIVE versions."""
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")

    zone_id = request.query_params.get("zone_id", _DEFAULT_ZONE_ID)
    if not (_safe_segment(camera_id) and _safe_segment(zone_id) and _safe_segment(version)):
        return api_validation_error("基线路径参数不合法")
    if not _validate_filename_param(filename):
        return api_validation_error("文件名不合法")

    baseline_mgr = _get_baseline_manager(request)
    if baseline_mgr is None:
        return api_unavailable("基线管理器不可用")

    config = getattr(request.app.state, "config", None)
    if config is not None:
        baselines_dir = Path(config.storage.baselines_dir).resolve()
        resolved_version = _resolve_baseline_subdir(baselines_dir, camera_id, zone_id, version, require_dir=True)
        if resolved_version is None:
            return api_not_found("图片不存在或删除失败")
        resolved_file = resolve_contained_path(
            resolved_version / filename,
            [resolved_version],
            must_exist=True,
            require_file=True,
        )
        if resolved_file is None or resolved_file.parent != resolved_version:
            return api_not_found("图片不存在或删除失败")

    lifecycle = _get_lifecycle(request)
    if lifecycle is not None:
        rec = lifecycle.get_version(camera_id, zone_id, version)
        if rec is not None and rec.state == "active":
            return api_validation_error("生产中的基线图片不可删除，请先退役")

    ok = baseline_mgr.delete_image(camera_id, version, filename, zone_id=zone_id)
    if not ok:
        return api_not_found("图片不存在或删除失败")

    # Sync lifecycle image_count so the version drawer stays accurate.
    if lifecycle is not None:
        rec = lifecycle.get_version(camera_id, zone_id, version)
        if rec is not None:
            try:
                new_count = len(baseline_mgr.list_images(camera_id, version, zone_id=zone_id))
                lifecycle.register_version(
                    camera_id=camera_id,
                    zone_id=zone_id,
                    version=version,
                    image_count=new_count,
                )
            except Exception:
                logger.debug("baseline.image_count_sync_failed", exc_info=True)

    audit = getattr(request.app.state, "audit_logger", None)
    if audit:
        client_ip = request.client.host if request.client else ""
        audit.log(
            user=current_username(request),
            action="delete_baseline_image",
            target_type="baseline",
            target_id=f"{camera_id}/{zone_id}/{version}",
            detail=filename,
            ip_address=client_ip,
        )
    return api_success({"filename": filename})


@router.post("/{camera_id}/{version}/images")
async def upload_version_image(
    camera_id: str,
    version: str,
    request: Request,
):
    """Upload a single image into a baseline version.

    Form field name is ``file``; multipart/form-data.
    Rejects ACTIVE versions, files >10 MB, and non-image content types.
    """
    if not require_permission(request, "manage_baselines"):
        return api_forbidden("权限不足")

    zone_id = request.query_params.get("zone_id", _DEFAULT_ZONE_ID)
    if not (_safe_segment(camera_id) and _safe_segment(zone_id) and _safe_segment(version)):
        return api_validation_error("基线路径参数不合法")

    # Parse the multipart body manually so we keep control over size/validation.
    try:
        form = await request.form()
    except Exception:
        return api_validation_error("请求体无法解析（需要 multipart/form-data）")
    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        return api_validation_error("缺少 file 字段（multipart/form-data）")

    content_type = (upload.content_type or "").lower()
    if content_type and content_type not in _IMAGE_UPLOAD_ALLOWED_CONTENT_TYPES:
        return api_validation_error(f"不支持的 content-type: {content_type}")

    # Derive extension — prefer content-type, fall back to filename.
    if content_type == "image/png":
        ext = "png"
    elif content_type in {"image/jpeg", "image/jpg"}:
        ext = "jpg"
    else:
        # Fall back to the filename suffix for octet-stream uploads.
        original_name = upload.filename or ""
        suffix = Path(original_name).suffix.lower().lstrip(".")
        if suffix == "jpeg":
            suffix = "jpg"
        if suffix not in {"png", "jpg"}:
            return api_validation_error("只支持 png/jpg/jpeg 图片")
        ext = suffix

    data = await upload.read(_IMAGE_UPLOAD_MAX_BYTES + 1)
    if len(data) > _IMAGE_UPLOAD_MAX_BYTES:
        return api_validation_error(
            f"图片过大（>{_IMAGE_UPLOAD_MAX_BYTES // (1024 * 1024)} MB），上限 10 MB",
        )
    if not data:
        return api_validation_error("图片内容为空")

    baseline_mgr = _get_baseline_manager(request)
    if baseline_mgr is None:
        return api_unavailable("基线管理器不可用")

    lifecycle = _get_lifecycle(request)
    config = getattr(request.app.state, "config", None)
    audit = getattr(request.app.state, "audit_logger", None)
    actor = current_username(request)
    client_ip = request.client.host if request.client else ""

    def _upload_and_sync():
        if config is not None:
            baselines_dir = Path(config.storage.baselines_dir).resolve()
            if _resolve_baseline_subdir(baselines_dir, camera_id, zone_id, version) is None:
                return "validation", "基线路径参数不合法"

        # Explicitly enforce lifecycle immutability for ACTIVE and RETIRED versions.
        if lifecycle is not None:
            rec = lifecycle.get_version(camera_id, zone_id, version)
            if rec is not None and rec.state in {"active", "retired"}:
                return "validation", "生产中或已退役的基线版本不可上传图片，请先创建新版本"

        try:
            new_filename = baseline_mgr.add_image_from_bytes(
                camera_id=camera_id,
                version=version,
                data=data,
                ext=ext,
                zone_id=zone_id,
            )
        except ValueError as exc:
            return "validation", str(exc)

        # Keep lifecycle image_count in sync so the draft/verified page is accurate.
        if lifecycle is not None:
            rec = lifecycle.get_version(camera_id, zone_id, version)
            if rec is not None:
                try:
                    new_count = len(baseline_mgr.list_images(camera_id, version, zone_id=zone_id))
                    lifecycle.register_version(
                        camera_id=camera_id,
                        zone_id=zone_id,
                        version=version,
                        image_count=new_count,
                    )
                except Exception:
                    logger.debug("baseline.image_count_sync_failed", exc_info=True)

        if audit:
            audit.log(
                user=actor,
                action="upload_baseline_image",
                target_type="baseline",
                target_id=f"{camera_id}/{zone_id}/{version}",
                detail=new_filename,
                ip_address=client_ip,
            )
        return "ok", new_filename

    status, payload = await asyncio.to_thread(_upload_and_sync)
    if status != "ok":
        return api_validation_error(str(payload))
    return api_success({"filename": payload, "size_bytes": len(data)})
