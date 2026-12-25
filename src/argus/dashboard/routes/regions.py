"""Region management routes for the system settings panel.

The notification template / email surface was removed in 2026-05; regions
now carry only ``name / owner / phone`` as a contact-card entry.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Query, Request
from sqlalchemy.exc import IntegrityError

from argus.dashboard.api_response import (
    api_conflict,
    api_forbidden,
    api_not_found,
    api_success,
    api_unavailable,
    api_validation_error,
)
from argus.dashboard.auth import require_permission, require_role

router = APIRouter()


def _region_to_dict(region) -> dict:
    return {
        "id": region.id,
        "name": region.name,
        "owner": region.owner,
        "phone": region.phone or "",
        "created_at": region.created_at.isoformat() if region.created_at else None,
        "updated_at": region.updated_at.isoformat() if region.updated_at else None,
    }


def _normalize_region_payload(body: dict) -> tuple[dict | None, str | None]:
    if not isinstance(body, dict):
        return None, "请求体必须是 JSON 对象"

    name = str(body.get("name", "")).strip()
    owner = str(body.get("owner", "")).strip()
    phone = str(body.get("phone", "")).strip() or None

    if not name:
        return None, "区域名称不能为空"
    if not owner:
        return None, "负责人不能为空"

    return {"name": name, "owner": owner, "phone": phone}, None


def _audit(request: Request, action: str, target_id: str, detail: str) -> None:
    audit = getattr(request.app.state, "audit_logger", None)
    if not audit:
        return
    current_user = getattr(request.state, "user", {}) or {}
    audit.log(
        user=current_user.get("username", "unknown"),
        action=action,
        target_type="region",
        target_id=target_id,
        detail=detail,
        ip_address=getattr(request.client, "host", "") or "",
    )


@router.get("/json")
def regions_json(
    request: Request,
    name: str | None = Query(None),
    owner: str | None = Query(None),
    phone: str | None = Query(None),
):
    """JSON API: list regions with optional filters."""
    if not require_permission(request, "read_cameras"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    regions = db.get_regions(
        name=(name or "").strip() or None,
        owner=(owner or "").strip() or None,
        phone=(phone or "").strip() or None,
    )
    return api_success({"regions": [_region_to_dict(region) for region in regions]})


@router.post("/json")
async def create_region_json(request: Request):
    """JSON API: create a region entry."""
    if not require_role(request, "admin"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    try:
        body = await request.json()
    except Exception:
        return api_validation_error("无效的 JSON 请求")
    payload, error = _normalize_region_payload(body)
    if error:
        return api_validation_error(error)

    if payload is None:
        return api_validation_error("请求体无效")

    def _create_region():
        exists = db.get_region_by_name(payload["name"])
        if exists is not None:
            return "conflict", None
        try:
            region = db.create_region(**payload)
        except IntegrityError:
            return "conflict", None
        _audit(request, "create_region", str(region.id), f"新增区域 {region.name}")
        return "ok", _region_to_dict(region)

    status, region_dict = await asyncio.to_thread(_create_region)
    if status == "conflict":
        return api_conflict(f"区域 {payload['name']} 已存在")
    return api_success({"region": region_dict})


@router.put("/{region_id}/json")
async def update_region_json(request: Request, region_id: int):
    """JSON API: update a region entry."""
    if not require_role(request, "admin"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    try:
        body = await request.json()
    except Exception:
        return api_validation_error("无效的 JSON 请求")
    payload, error = _normalize_region_payload(body)
    if error:
        return api_validation_error(error)
    if payload is None:
        return api_validation_error("请求体无效")

    def _update_region():
        region = db.get_region(region_id)
        if region is None:
            return "not_found", None
        exists = db.get_region_by_name(payload["name"])
        if exists is not None and exists.id != region_id:
            return "conflict", None
        try:
            db.update_region(region_id, **payload)
        except IntegrityError:
            return "conflict", None
        updated = db.get_region(region_id)
        if updated is None:
            return "not_found", None
        _audit(request, "update_region", str(region_id), f"编辑区域 {updated.name}")
        return "ok", _region_to_dict(updated)

    status, region_dict = await asyncio.to_thread(_update_region)
    if status == "not_found":
        return api_not_found("区域不存在")
    if status == "conflict":
        return api_conflict(f"区域 {payload['name']} 已存在")
    return api_success({"region": region_dict})


@router.delete("/{region_id}/json")
def delete_region_json(request: Request, region_id: int):
    """JSON API: delete a region entry."""
    if not require_role(request, "admin"):
        return api_forbidden("权限不足")

    db = request.app.state.db
    if not db:
        return api_unavailable("数据库不可用")

    region = db.get_region(region_id)
    if region is None:
        return api_not_found("区域不存在")

    db.delete_region(region_id)
    _audit(request, "delete_region", str(region_id), f"删除区域 {region.name}")
    return api_success({"id": region_id})
