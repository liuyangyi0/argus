"""Labeling queue API routes for active learning (closed-loop retraining).

Provides endpoints for operators to label uncertain frames, view queue
statistics, and trigger incremental retraining when enough labels are
accumulated.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from pathlib import Path

import structlog
from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, JSONResponse

from argus.anomaly.job_executor import validate_hyperparameters
from argus.dashboard._security import (
    has_symlink_between,
    is_safe_segment,
    resolve_contained_path,
)
from argus.dashboard.api_response import (
    api_forbidden,
    api_not_found,
    api_success,
    api_unavailable,
    api_validation_error,
)
from argus.dashboard.auth import current_username, require_permission

logger = structlog.get_logger()

router = APIRouter()


def _baselines_root(request: Request) -> Path:
    config = getattr(request.app.state, "config", None)
    storage = getattr(config, "storage", None) if config is not None else None
    if storage is not None and getattr(storage, "baselines_dir", None) is not None:
        return Path(storage.baselines_dir)
    return Path("data/baselines")


def _validation_root(request: Request) -> Path:
    config = getattr(request.app.state, "config", None)
    feedback = getattr(config, "feedback", None) if config is not None else None
    if feedback is not None and getattr(feedback, "validation_dir", None) is not None:
        return Path(feedback.validation_dir)
    return _baselines_root(request).parent / "validation"


def _count_untrained_labeled(db, camera_id: str | None = None) -> int:
    """Count entries with status='labeled' that have not yet been consumed by training."""
    get_session = getattr(db, "get_session", None)
    if callable(get_session):
        try:
            from sqlalchemy import func as sa_func, select
            from argus.storage.models import LabelingQueueRecord, LabelingQueueStatus

            with get_session() as session:
                stmt = (
                    select(sa_func.count())
                    .select_from(LabelingQueueRecord)
                    .where(
                        LabelingQueueRecord.status == LabelingQueueStatus.LABELED,
                        LabelingQueueRecord.trained_into.is_(None),
                    )
                )
                if camera_id:
                    stmt = stmt.where(LabelingQueueRecord.camera_id == camera_id)
                result = session.execute(stmt).scalar()
                if isinstance(result, int):
                    return result
        except Exception:
            logger.debug("labeling.count_untrained_query_failed", exc_info=True)

    get_labeled = getattr(db, "get_labeled_entries", None)
    if callable(get_labeled):
        try:
            return len(get_labeled(camera_id=camera_id, trained_into=""))
        except Exception:
            logger.debug("labeling.count_untrained_fallback_failed", exc_info=True)
    return 0


def _approved_labeling_image_roots(request: Request) -> list[Path]:
    roots: list[Path] = []
    sampler = getattr(request.app.state, "active_learning_sampler", None)
    sampler_dir = getattr(sampler, "_output_dir", None)
    if sampler_dir is not None:
        roots.append(Path(sampler_dir))

    config = getattr(request.app.state, "config", None)
    storage = getattr(config, "storage", None) if config is not None else None
    feedback = getattr(config, "feedback", None) if config is not None else None
    alerts_dir = getattr(request.app.state, "alerts_dir", None)

    for candidate in (
        getattr(storage, "baselines_dir", None) if storage is not None else None,
        getattr(storage, "alerts_dir", None) if storage is not None else None,
        alerts_dir,
        getattr(feedback, "validation_dir", None) if feedback is not None else None,
    ):
        if candidate is not None:
            roots.append(Path(candidate))

    baselines_dir = _baselines_root(request)
    roots.append(baselines_dir.parent / "active_learning")
    roots.append(Path("data/active_learning"))
    return roots


_ALLOWED_RETRAIN_MODEL_TYPES = frozenset({
    "patchcore",
    "efficient_ad",
    "fastflow",
    "padim",
    "dinomaly2",
})


@router.get("/queue")
def labeling_queue(
    request: Request,
    camera_id: str | None = Query(None),
    status: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> JSONResponse:
    """Get pending labeling queue entries sorted by entropy (most uncertain first)."""
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if db is None:
        return api_unavailable("数据库未初始化")

    entries = db.get_labeling_queue(
        camera_id=camera_id,
        status=status,
        limit=limit,
        offset=offset,
    )
    return api_success(data={
        "entries": [e.to_dict() for e in entries],
        "count": len(entries),
    })


@router.post("/{entry_id}/label")
async def label_entry(
    request: Request,
    entry_id: int,
) -> JSONResponse:
    """Label an uncertain frame as normal or anomaly.

    Body: {"label": "normal"|"anomaly"}
    """
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if db is None:
        return api_unavailable("数据库未初始化")

    try:
        body = await request.json()
    except Exception:
        return api_validation_error("无效的请求体")
    if not isinstance(body, dict):
        return api_validation_error("请求体必须是 JSON 对象")

    label = body.get("label")
    if label not in ("normal", "anomaly"):
        return api_validation_error("label 必须为 'normal' 或 'anomaly'")

    labeled_by = current_username(request)
    baselines_root = _baselines_root(request)
    validation_root = _validation_root(request)
    allowed_src_roots = _approved_labeling_image_roots(request)
    lifecycle = getattr(request.app.state, "baseline_lifecycle", None)
    baseline_mgr = getattr(request.app.state, "baseline_manager", None)

    def _label_and_copy():
        record = db.label_entry(entry_id, label=label, labeled_by=labeled_by)
        if record is None:
            return None
        if label == "normal" and record.frame_path:
            _copy_to_baselines(
                record.camera_id,
                record.frame_path,
                record.zone_id,
                baselines_root=baselines_root,
                allowed_src_roots=allowed_src_roots,
                lifecycle=lifecycle,
                baseline_manager=baseline_mgr,
            )
        elif label == "anomaly" and record.frame_path:
            _copy_to_validation(
                record.camera_id,
                record.frame_path,
                validation_root=validation_root,
                allowed_src_roots=allowed_src_roots,
            )
        return record

    record = await asyncio.to_thread(_label_and_copy)
    if record is None:
        return api_not_found("标注条目不存在")

    logger.info(
        "labeling.entry_labeled",
        entry_id=entry_id,
        camera_id=record.camera_id,
        label=label,
        labeled_by=labeled_by,
    )

    return api_success(data=record.to_dict(), msg="标注成功")


@router.post("/{entry_id}/skip")
def skip_entry(
    request: Request,
    entry_id: int,
) -> JSONResponse:
    """Skip a labeling entry (mark as skipped)."""
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if db is None:
        return api_unavailable("数据库未初始化")

    from argus.storage.models import LabelingQueueRecord, LabelingQueueStatus
    from sqlalchemy import select

    with db.get_session() as session:
        record = session.scalar(
            select(LabelingQueueRecord).where(LabelingQueueRecord.id == entry_id)
        )
        if record is None:
            return api_not_found("标注条目不存在")
        record.status = LabelingQueueStatus.SKIPPED
        session.commit()

    return api_success(msg="已跳过")


@router.get("/stats")
def labeling_stats(
    request: Request,
    camera_id: str | None = Query(None),
) -> JSONResponse:
    """Get labeling queue statistics."""
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if db is None:
        return api_unavailable("数据库未初始化")

    stats = dict(db.get_labeling_stats(camera_id=camera_id))
    if "untrained_labeled" not in stats:
        stats["untrained_labeled"] = _count_untrained_labeled(db, camera_id=camera_id)

    # Also include active learning sampler stats if available
    sampler = getattr(request.app.state, "active_learning_sampler", None)
    stats["sampler"] = sampler.get_stats() if sampler else None
    return api_success(data=stats)


@router.post("/trigger-retrain")
async def trigger_retrain(
    request: Request,
) -> JSONResponse:
    """Trigger incremental retraining using accumulated labels.

    Body: {"camera_id": "cam_01", "zone_id": "default", "model_type": "patchcore"} (optional)
    Omitted filters select the largest matching single-camera, single-zone group.
    """
    if not require_permission(request, "manage_training"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if db is None:
        return api_unavailable("数据库未初始化")

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return api_validation_error("请求体必须是 JSON 对象")

    camera_id = body.get("camera_id")
    if camera_id is not None:
        if not isinstance(camera_id, str) or not is_safe_segment(camera_id):
            return api_validation_error("camera_id 参数不合法")
        config = getattr(request.app.state, "config", None)
        if config and config.cameras and not any(c.camera_id == camera_id for c in config.cameras):
            return api_validation_error(f"摄像头 '{camera_id}' 在配置中不存在")

    model_type = body.get("model_type", "patchcore")
    if not isinstance(model_type, str) or model_type not in _ALLOWED_RETRAIN_MODEL_TYPES:
        return api_validation_error(
            f"model_type 必须是 {sorted(_ALLOWED_RETRAIN_MODEL_TYPES)} 之一",
        )

    requested_zone = body.get("zone_id")
    if "zone_id" in body:
        if requested_zone is None or requested_zone == "":
            requested_zone = "default"
        if not isinstance(requested_zone, str) or not is_safe_segment(requested_zone):
            return api_validation_error("zone_id 参数不合法")

    raw_hyperparams = body.get("hyperparameters")
    if raw_hyperparams is not None and not isinstance(raw_hyperparams, dict):
        return api_validation_error("hyperparameters 必须为对象")
    hyperparameters = dict(raw_hyperparams) if isinstance(raw_hyperparams, dict) else {}
    if "scene_workflow" in hyperparameters:
        return api_validation_error("场景训练必须从受控场景工作流提交，不能直接指定 lineage")
    if hyperparameters:
        param_errors = validate_hyperparameters(hyperparameters)
        if param_errors:
            return api_validation_error(
                f"超参数校验失败: {'; '.join(param_errors)}",
            )

    triggered_by = current_username(request)
    baselines_root = _baselines_root(request)
    validation_root = _validation_root(request)
    allowed_src_roots = _approved_labeling_image_roots(request)
    lifecycle = getattr(request.app.state, "baseline_lifecycle", None)
    baseline_mgr = getattr(request.app.state, "baseline_manager", None)
    config = getattr(request.app.state, "config", None)

    def _prepare_and_create_job():
        # The trainer reads one baseline directory. Scope the query before
        # limiting the batch so older labels from other zones cannot hide it.
        target_entries = db.get_labeled_entries(
            camera_id=camera_id, zone_id=requested_zone, trained_into="", single_scope=True,
        )
        if len(target_entries) < 5:
            return (
                "validation",
                f"同一摄像头、同一区域未训练标注不足: {len(target_entries)} 条 (需要 >= 5 条)",
            )

        target_camera = target_entries[0].camera_id
        target_zone = target_entries[0].zone_id or "default"
        if not target_camera or not is_safe_segment(target_camera):
            return "validation", "camera_id 参数不合法"
        if config and config.cameras and not any(c.camera_id == target_camera for c in config.cameras):
            return "validation", f"摄像头 '{target_camera}' 在配置中不存在"
        if not is_safe_segment(target_zone):
            return "validation", "zone_id 参数不合法"

        normal_entries = [e for e in target_entries if e.label == "normal"]
        anomaly_entries = [e for e in target_entries if e.label == "anomaly"]

        copied = 0
        for entry in normal_entries:
            if entry.frame_path and _copy_to_baselines(
                entry.camera_id,
                entry.frame_path,
                target_zone,
                baselines_root=baselines_root,
                allowed_src_roots=allowed_src_roots,
                lifecycle=lifecycle,
                baseline_manager=baseline_mgr,
            ):
                copied += 1

        copied_validation = 0
        for entry in anomaly_entries:
            if entry.frame_path and _copy_to_validation(
                entry.camera_id,
                entry.frame_path,
                validation_root=validation_root,
                allowed_src_roots=allowed_src_roots,
            ):
                copied_validation += 1

        from argus.storage.models import TrainingJobRecord, TrainingJobStatus, TrainingTriggerType

        job_id = f"al-{uuid.uuid4().hex[:12]}"
        entry_ids = [e.id for e in target_entries]
        job_hyperparams = dict(hyperparameters)
        job_hyperparams["labeling_entry_ids"] = entry_ids

        job = TrainingJobRecord(
            job_id=job_id,
            job_type="anomaly_head",
            camera_id=target_camera,
            zone_id=target_zone,
            model_type=model_type,
            trigger_type=TrainingTriggerType.DRIFT_SUGGESTED.value,
            triggered_by=triggered_by,
            confirmation_required=True,
            status=TrainingJobStatus.PENDING_CONFIRMATION.value,
            hyperparameters=json.dumps(job_hyperparams),
        )
        db.save_training_job(job)
        return "ok", {
            "job_id": job_id,
            "camera_id": target_camera,
            "zone_id": target_zone,
            "normal_count": len(normal_entries),
            "anomaly_count": len(anomaly_entries),
            "copied_baselines": copied,
            "copied_validation": copied_validation,
            "labeling_entry_count": len(entry_ids),
        }

    status, result = await asyncio.to_thread(_prepare_and_create_job)
    if status != "ok":
        return api_validation_error(str(result))

    assert isinstance(result, dict)
    logger.info(
        "labeling.retrain_triggered",
        job_id=result["job_id"],
        camera_id=result["camera_id"],
        zone_id=result["zone_id"],
        normal_count=result["normal_count"],
        anomaly_count=result["anomaly_count"],
        copied_baselines=result["copied_baselines"],
        labeling_entry_count=result["labeling_entry_count"],
    )

    return api_success(data={
        "job_id": result["job_id"],
        "camera_id": result["camera_id"],
        "zone_id": result["zone_id"],
        "normal_count": result["normal_count"],
        "anomaly_count": result["anomaly_count"],
        "copied_baselines": result["copied_baselines"],
        "copied_validation": result["copied_validation"],
        "message": f"已创建训练任务 {result['job_id']}，需要工程师确认后执行",
    })


@router.get("/{entry_id}/image", response_model=None)
def labeling_image(
    request: Request,
    entry_id: int,
):
    """Serve the uncertain frame image for labeling UI."""
    if not require_permission(request, "handle_alerts"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if db is None:
        return api_unavailable("数据库未初始化")

    from argus.storage.models import LabelingQueueRecord
    from sqlalchemy import select

    with db.get_session() as session:
        record = session.scalar(
            select(LabelingQueueRecord).where(LabelingQueueRecord.id == entry_id)
        )
        if record is None:
            return api_not_found("标注条目不存在")
        frame_path = record.frame_path

    if not frame_path:
        return api_not_found("图片文件不存在")

    resolved = resolve_contained_path(
        frame_path,
        _approved_labeling_image_roots(request),
        must_exist=True,
        require_file=True,
        allow_legacy_cwd_relative=True,
    )
    if resolved is None:
        return api_forbidden("图片路径无权访问")

    return FileResponse(str(resolved), media_type="image/jpeg")


def _copy_to_baselines(
    camera_id: str,
    frame_path: str,
    zone_id: str = "default",
    *,
    baselines_root: Path | None = None,
    allowed_src_roots: list[Path] | None = None,
    lifecycle: object | None = None,
    baseline_manager: object | None = None,
) -> bool:
    """Copy a labeled normal frame into a writable versioned ``vNNN`` DRAFT baseline dir.

    Never writes into the unversioned ``baselines/<cam>/<zone>/`` parent dir and
    never mutates an ``ACTIVE``, ``VERIFIED``, or ``RETIRED`` version.
    """
    from argus.anomaly.baseline import BaselineManager

    effective_zone = zone_id or "default"
    if not (is_safe_segment(camera_id) and is_safe_segment(effective_zone)):
        logger.warning(
            "labeling.unsafe_baseline_target",
            camera_id=camera_id,
            zone_id=effective_zone,
        )
        return False

    if allowed_src_roots is not None:
        src = resolve_contained_path(
            frame_path,
            allowed_src_roots,
            must_exist=True,
            require_file=True,
            allow_legacy_cwd_relative=True,
        )
        if src is None:
            logger.warning("labeling.unsafe_frame_source", camera_id=camera_id)
            return False
    else:
        src = Path(frame_path)
        if not src.is_file():
            return False

    root = (baselines_root if baselines_root is not None else Path("data/baselines")).resolve()
    zone_dir = root / camera_id / effective_zone
    if has_symlink_between(zone_dir, root):
        return False

    if isinstance(baseline_manager, BaselineManager) and baseline_manager.baselines_dir.resolve() == root:
        bm = baseline_manager
        effective_lifecycle = lifecycle or getattr(bm, "_lifecycle", None)
        if effective_lifecycle is not None and getattr(bm, "_lifecycle", None) is None:
            bm._lifecycle = effective_lifecycle
    else:
        effective_lifecycle = lifecycle
        bm = BaselineManager(baselines_dir=root, lifecycle=effective_lifecycle)

    try:
        target_dir = bm.get_or_create_writable_draft_version(camera_id, effective_zone)
    except ValueError:
        logger.warning(
            "labeling.unsafe_baseline_version",
            camera_id=camera_id,
            zone_id=effective_zone,
            exc_info=True,
        )
        return False

    resolved_target = target_dir.resolve(strict=False)
    if not resolved_target.is_relative_to(root) or resolved_target == root:
        return False
    if has_symlink_between(target_dir, root):
        return False

    safe_name = Path(src.name).name
    if not is_safe_segment(safe_name):
        return False

    dst = resolved_target / f"al_{safe_name}"
    if dst.exists():
        return False

    try:
        shutil.copy2(str(src), str(dst))
        if effective_lifecycle is not None:
            try:
                new_count = len(bm.list_images(camera_id, resolved_target.name, zone_id=effective_zone))
                effective_lifecycle.register_version(
                    camera_id=camera_id,
                    zone_id=effective_zone,
                    version=resolved_target.name,
                    image_count=new_count,
                )
            except Exception:
                logger.debug("labeling.image_count_sync_failed", exc_info=True)
        logger.debug(
            "labeling.frame_copied_to_baselines",
            camera_id=camera_id,
            version=resolved_target.name,
            dst=dst.name,
        )
        return True
    except Exception:
        logger.warning(
            "labeling.copy_failed",
            camera_id=camera_id,
            exc_info=True,
        )
        return False


def _copy_to_validation(
    camera_id: str,
    frame_path: str,
    *,
    validation_root: Path | None = None,
    allowed_src_roots: list[Path] | None = None,
) -> bool:
    """Copy a labeled anomaly frame into ``<validation_root>/<camera_id>/confirmed/``."""
    if not is_safe_segment(camera_id):
        logger.warning("labeling.unsafe_validation_target", camera_id=camera_id)
        return False

    if allowed_src_roots is not None:
        src = resolve_contained_path(
            frame_path,
            allowed_src_roots,
            must_exist=True,
            require_file=True,
            allow_legacy_cwd_relative=True,
        )
        if src is None:
            logger.warning("labeling.unsafe_frame_source", camera_id=camera_id)
            return False
    else:
        src = Path(frame_path)
        if not src.is_file():
            return False

    root = (validation_root if validation_root is not None else Path("data/validation")).resolve()
    target_candidate = root / camera_id / "confirmed"
    target_dir = target_candidate.resolve(strict=False)
    if not target_dir.is_relative_to(root) or target_dir == root:
        return False
    if has_symlink_between(target_candidate, root):
        return False

    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(src.name).name
    if not is_safe_segment(safe_name):
        return False

    dst = target_dir / f"al_{safe_name}"
    if dst.exists():
        return False

    try:
        shutil.copy2(str(src), str(dst))
        logger.debug(
            "labeling.frame_copied_to_validation",
            camera_id=camera_id,
            dst=dst.name,
        )
        return True
    except Exception:
        logger.warning(
            "labeling.validation_copy_failed",
            camera_id=camera_id,
            exc_info=True,
        )
        return False
