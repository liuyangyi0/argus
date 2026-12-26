"""Data backup and restore API routes (Chinese UI)."""

from __future__ import annotations

import asyncio
import re

import structlog
from fastapi import APIRouter, Request

from argus.dashboard.api_response import (
    api_error,
    api_forbidden,
    api_not_found,
    api_success,
    api_unavailable,
)
from argus.dashboard.auth import (
    current_username,
    require_human_permission,
    require_role,
)
from argus.dashboard.forms import parse_request_form

logger = structlog.get_logger()

router = APIRouter()

_BACKUP_NAME_RE = re.compile(r"argus_backup_\d{8}_\d{6}(?:_\d+)?")


def _is_valid_backup_name(backup_name: str) -> bool:
    return bool(isinstance(backup_name, str) and _BACKUP_NAME_RE.fullmatch(backup_name))


def _deny_non_admin(request: Request):
    if require_role(request, "admin"):
        return None
    return api_forbidden("需要管理员权限")


def _log_backup_audit(
    request: Request,
    *,
    action: str,
    target_id: str | None = None,
    detail: str | None = None,
    user: str | None = None,
    ip_address: str | None = None,
) -> None:
    audit = getattr(request.app.state, "audit_logger", None)
    if audit is None:
        return
    try:
        audit.log(
            user=user or current_username(request),
            action=action,
            target_type="backup",
            target_id=target_id,
            detail=detail,
            ip_address=(
                ip_address
                if ip_address is not None
                else (request.client.host if request.client else "")
            ),
        )
    except Exception:
        logger.warning("backup.audit_log_failed", action=action, exc_info=True)


@router.get("/list/json")
async def backup_list_json(request: Request):
    """List backups as JSON for Vue frontend (admin only)."""
    denied = _deny_non_admin(request)
    if denied:
        return denied

    backup_manager = getattr(request.app.state, "backup_manager", None)
    if not backup_manager:
        return api_unavailable("备份管理器不可用")

    backups = await asyncio.to_thread(backup_manager.list_backups)
    return api_success({"backups": backups})


@router.post("/create")
async def create_backup(request: Request):
    """Create a new backup (submitted as background task)."""
    denied = _deny_non_admin(request)
    if denied:
        return denied

    backup_manager = getattr(request.app.state, "backup_manager", None)
    task_manager = getattr(request.app.state, "task_manager", None)

    if not backup_manager:
        return api_unavailable("备份管理器不可用")

    # Parse include_models from form
    form = await parse_request_form(request)
    include_models = form.get("include_models") == "true"
    actor = current_username(request)
    client_ip = request.client.host if request.client else ""

    def _do_backup(progress_callback, include_models: bool = False):
        progress_callback(10, "正在备份数据库...")
        result = backup_manager.create_backup(include_models=include_models)
        if isinstance(result, dict) and result.get("ok") is False:
            err = str(result.get("db_error") or result.get("error") or "数据库备份失败")
            logger.error("backup.create_failed", error=err, backup=result.get("name"))
            _log_backup_audit(
                request,
                action="backup_create_failed",
                target_id=str(result.get("name") or "") or None,
                detail=err,
                user=actor,
                ip_address=client_ip,
            )
            raise RuntimeError(err)
        backup_name = str(result.get("name") or "") if isinstance(result, dict) else ""
        size_mb = result.get("size_mb", 0) if isinstance(result, dict) else 0
        _log_backup_audit(
            request,
            action="backup_create",
            target_id=backup_name or None,
            detail=f"include_models={include_models}, size_mb={size_mb}",
            user=actor,
            ip_address=client_ip,
        )
        progress_callback(100, f"备份完成，大小 {size_mb} MB")
        return result

    if task_manager:
        try:
            task_id = task_manager.submit(
                "backup_create",
                _do_backup,
                include_models=include_models,
            )
            logger.info("backup.task_submitted", task_id=task_id)
            return api_success({"task_id": task_id})
        except RuntimeError as e:
            return api_error(42900, str(e), status_code=429)
    else:
        # Fallback: run in worker thread
        try:
            result = await asyncio.to_thread(
                backup_manager.create_backup,
                include_models=include_models,
            )
            if isinstance(result, dict) and result.get("ok") is False:
                err = str(result.get("db_error") or result.get("error") or "数据库备份失败")
                logger.error("backup.create_failed", error=err, backup=result.get("name"))
                await asyncio.to_thread(
                    _log_backup_audit,
                    request,
                    action="backup_create_failed",
                    target_id=str(result.get("name") or "") or None,
                    detail=err,
                    user=actor,
                    ip_address=client_ip,
                )
                return api_error(50000, "备份失败，请查看服务端日志", status_code=500)
            backup_name = str(result.get("name") or "") if isinstance(result, dict) else ""
            size_mb = result.get("size_mb", 0) if isinstance(result, dict) else 0
            await asyncio.to_thread(
                _log_backup_audit,
                request,
                action="backup_create",
                target_id=backup_name or None,
                detail=f"include_models={include_models}, size_mb={size_mb}",
                user=actor,
                ip_address=client_ip,
            )
            return api_success(result)
        except Exception as e:
            logger.error("backup.create_failed", error=str(e))
            return api_error(50000, "备份失败，请查看服务端日志", status_code=500)


@router.post("/restore")
async def restore_backup(request: Request):
    """Restore database from a named backup."""
    # A whole-database restore can reinstate passwords and user privileges.
    # Shared automation credentials must not mint a personal approval identity.
    if not await asyncio.to_thread(require_human_permission, request, "manage_users"):
        return api_forbidden("恢复数据库需要启用认证并使用有效的个人管理员账号登录")

    backup_manager = getattr(request.app.state, "backup_manager", None)
    if not backup_manager:
        return api_unavailable("备份管理器不可用")

    form = await parse_request_form(request)
    backup_name = form.get("backup_name", "").strip()
    if not backup_name:
        return api_error(40000, "未指定备份名称")

    if not _is_valid_backup_name(backup_name):
        return api_error(40000, "备份名称无效")

    success = await asyncio.to_thread(backup_manager.restore_database, backup_name)
    if success:
        logger.info("restore.ok", backup=backup_name)
        await asyncio.to_thread(
            _log_backup_audit,
            request,
            action="backup_restore",
            target_id=backup_name,
            detail="database_restored",
        )
        return api_success({"backup_name": backup_name, "restored": True})
    else:
        return api_error(50000, "恢复失败，请查看日志", status_code=500)


@router.delete("/{backup_name}")
def delete_backup(request: Request, backup_name: str):
    """Delete a specific backup."""
    denied = _deny_non_admin(request)
    if denied:
        return denied

    backup_manager = getattr(request.app.state, "backup_manager", None)
    if not backup_manager:
        return api_unavailable("备份管理器不可用")

    if not _is_valid_backup_name(backup_name):
        return api_error(40000, "备份名称无效")

    success = backup_manager.delete_backup(backup_name)
    if success:
        _log_backup_audit(
            request,
            action="backup_delete",
            target_id=backup_name,
            detail="backup_deleted",
        )
        return api_success({"backup_name": backup_name, "deleted": True})
    return api_not_found("备份不存在")

