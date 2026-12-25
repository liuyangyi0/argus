"""User management routes for the system settings panel."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Query, Request
from sqlalchemy.exc import IntegrityError

from argus.dashboard.api_contracts import UserCreateRequest, UserUpdateRequest
from argus.dashboard.api_response import (
    api_conflict,
    api_forbidden,
    api_not_found,
    api_success,
    api_unavailable,
    api_validation_error,
)
from argus.dashboard.auth import VALID_ROLES, hash_password, require_human_permission, require_role

router = APIRouter()


def _user_to_dict(user) -> dict:
    """Convert a User ORM object to a JSON-serializable dict."""
    return {
        "username": user.username,
        "role": user.role,
        "display_name": user.display_name or "",
        "active": user.active,
        "last_login": user.last_login.isoformat() if user.last_login else None,
        "created_at": user.created_at.isoformat() if user.created_at else None,
    }


def _audit(request: Request, action: str, target_id: str, detail: str) -> None:
    audit = getattr(request.app.state, "audit_logger", None)
    if not audit:
        return

    current_user = getattr(request.state, "user", {}) or {}
    audit.log(
        user=current_user.get("username", "unknown"),
        action=action,
        target_type="user",
        target_id=target_id,
        detail=detail,
        ip_address=getattr(request.client, "host", "") or "",
    )


async def _disconnect_user_sessions(request: Request, username: str) -> None:
    """Force live sockets to re-authenticate after a user-row mutation."""
    ws_manager = getattr(request.app.state, "ws_manager", None)
    disconnect = getattr(ws_manager, "disconnect_principal", None)
    if disconnect is not None:
        await disconnect(username)


@router.get("/json")
def users_json(
    request: Request,
    username: str | None = Query(None),
    display_name: str | None = Query(None),
    role: str | None = Query(None),
):
    """JSON API: list users with optional filters."""
    if not require_role(request, "admin"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    users = db.get_all_users()
    username_filter = (username or "").strip().lower()
    display_name_filter = (display_name or "").strip().lower()
    role_filter = (role or "").strip()

    if username_filter:
        users = [user for user in users if username_filter in user.username.lower()]
    if display_name_filter:
        users = [
            user for user in users
            if display_name_filter in (user.display_name or "").lower()
        ]
    if role_filter:
        users = [user for user in users if user.role == role_filter]

    return api_success({"users": [_user_to_dict(user) for user in users]})


@router.post("/json")
async def create_user_json(request: Request, body: UserCreateRequest):
    """JSON API: create a new user."""
    if not await asyncio.to_thread(require_human_permission, request, "manage_users"):
        return api_forbidden("用户管理需要启用认证并使用有效的个人管理员账号登录")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    username = body.username.strip()
    password = body.password
    display_name = body.display_name.strip() if body.display_name else None
    role = body.role
    active = body.active

    if not username or not password:
        return api_validation_error("用户名和密码不能为空")
    if role not in VALID_ROLES:
        return api_validation_error("角色无效")
    if len(password) < 6:
        return api_validation_error("密码至少 6 位")

    def _create_user():
        if db.get_user(username) is not None:
            return "conflict", None
        password_hash = hash_password(password)
        try:
            user = db.create_user(username, password_hash, role, display_name)
        except IntegrityError:
            return "conflict", None
        if not active:
            db.update_user(username, active=False)
            refreshed = db.get_user(username)
            if refreshed is not None:
                user = refreshed
        _audit(request, "create_user", username, f"新增用户 {username}")
        return "ok", _user_to_dict(user)

    status, user_dict = await asyncio.to_thread(_create_user)
    if status == "conflict":
        return api_conflict(f"用户 {username} 已存在")
    return api_success({"user": user_dict})


@router.put("/{username}/json")
async def update_user_json(
    request: Request,
    username: str,
    body: UserUpdateRequest,
):
    """JSON API: update a user."""
    if not await asyncio.to_thread(require_human_permission, request, "manage_users"):
        return api_forbidden("用户管理需要启用认证并使用有效的个人管理员账号登录")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    supplied_fields = body.model_fields_set
    current_user = getattr(request.state, "user", {}) or {}

    def _update_user():
        user = db.get_user(username)
        if user is None:
            return "not_found", "用户不存在"

        role = body.role if "role" in supplied_fields else user.role
        password = body.password if "password" in supplied_fields else None
        active = body.active if "active" in supplied_fields else user.active

        if role not in VALID_ROLES:
            return "validation", "角色无效"
        if "password" in supplied_fields and (not password or len(password) < 6):
            return "validation", "密码至少 6 位"
        if username == current_user.get("username") and not active:
            return "validation", "不能禁用当前登录用户"

        # Prevent removing or disabling the sole remaining active administrator.
        if user.role == "admin" and user.active and (role != "admin" or not active):
            other_active_admins = [
                u for u in db.get_all_users()
                if u.username != username and u.role == "admin" and u.active
            ]
            if not other_active_admins:
                return "validation", "不能降级或禁用最后一个活跃管理员账号"

        update_fields: dict[str, object] = {}
        if "display_name" in supplied_fields:
            update_fields["display_name"] = (
                body.display_name.strip() if body.display_name else None
            )
        if "role" in supplied_fields:
            update_fields["role"] = role
        if "active" in supplied_fields:
            update_fields["active"] = active
        if password:
            update_fields["password_hash"] = hash_password(password)

        try:
            db.update_user(username, **update_fields)
        except IntegrityError:
            return "conflict", f"用户 {username} 更新冲突"
        updated = db.get_user(username)
        if updated is None:
            return "not_found", "用户不存在"
        _audit(request, "update_user", username, f"编辑用户 {username}")
        return "ok", _user_to_dict(updated)

    status, payload = await asyncio.to_thread(_update_user)
    if status == "not_found":
        return api_not_found(str(payload))
    if status == "validation":
        return api_validation_error(str(payload))
    if status == "conflict":
        return api_conflict(str(payload))

    await _disconnect_user_sessions(request, username)
    return api_success({"user": payload})


@router.delete("/{username}/json")
async def delete_user_json(request: Request, username: str):
    """JSON API: delete a user."""
    if not await asyncio.to_thread(require_human_permission, request, "manage_users"):
        return api_forbidden("用户管理需要启用认证并使用有效的个人管理员账号登录")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    current_user = getattr(request.state, "user", {}) or {}
    if username == current_user.get("username"):
        return api_validation_error("不能删除当前登录用户")

    def _delete_user():
        user = db.get_user(username)
        if user is None:
            return "not_found", "用户不存在"
        if user.role == "admin" and user.active:
            other_active_admins = [
                u for u in db.get_all_users()
                if u.username != username and u.role == "admin" and u.active
            ]
            if not other_active_admins:
                return "validation", "不能删除最后一个活跃管理员账号"
        db.delete_user(username)
        _audit(request, "delete_user", username, f"删除用户 {username}")
        return "ok", None

    status, msg = await asyncio.to_thread(_delete_user)
    if status == "not_found":
        return api_not_found(str(msg))
    if status == "validation":
        return api_validation_error(str(msg))

    await _disconnect_user_sessions(request, username)
    return api_success({"username": username})


@router.post("/{username}/toggle-active/json")
async def toggle_active_json(request: Request, username: str):
    """JSON API: toggle user active status."""
    if not await asyncio.to_thread(require_human_permission, request, "manage_users"):
        return api_forbidden("用户管理需要启用认证并使用有效的个人管理员账号登录")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    current_user = getattr(request.state, "user", {}) or {}

    def _toggle():
        user = db.get_user(username)
        if user is None:
            return "not_found", "用户不存在"
        if username == current_user.get("username") and user.active:
            return "validation", "不能禁用当前登录用户"
        if user.role == "admin" and user.active:
            other_active_admins = [
                u for u in db.get_all_users()
                if u.username != username and u.role == "admin" and u.active
            ]
            if not other_active_admins:
                return "validation", "不能禁用最后一个活跃管理员账号"
        new_active = not user.active
        db.update_user(username, active=new_active)
        _audit(request, "toggle_user_active", username, f"切换用户状态 {username}")
        return "ok", new_active

    status, payload = await asyncio.to_thread(_toggle)
    if status == "not_found":
        return api_not_found(str(payload))
    if status == "validation":
        return api_validation_error(str(payload))

    await _disconnect_user_sessions(request, username)
    return api_success({
        "username": username,
        "active": bool(payload),
    })
