"""Zone management API routes (Chinese UI)."""

from __future__ import annotations

import asyncio
import logging
from fastapi import APIRouter, Request
from fastapi.responses import Response
from pydantic import BaseModel, ValidationError

from argus.dashboard._security import get_config_lock
from argus.dashboard.api_response import (
    api_conflict,
    api_forbidden,
    api_not_found,
    api_success,
    api_unavailable,
    api_validation_error,
)
from argus.dashboard.auth import current_username, require_permission, require_role
from argus.dashboard.forms import htmx_toast_headers

logger = logging.getLogger(__name__)
router = APIRouter()


def _deny_without_zone_edit(request: Request):
    if require_role(request, "admin", "engineer"):
        return None
    return api_forbidden("权限不足")


def _find_config_camera(request: Request, camera_id: str):
    """Find a configured camera in ``app.state.config`` without touching manager internals."""
    config = getattr(request.app.state, "config", None)
    if config is None:
        return None
    return next(
        (
            cam
            for cam in getattr(config, "cameras", []) or []
            if getattr(cam, "camera_id", None) == camera_id
        ),
        None,
    )


def _get_camera_zones(request: Request, camera_manager, camera_id: str) -> list | None:
    """Read zones from a running pipeline first, then fall back to configured cameras."""
    if camera_manager is not None:
        get_zones = getattr(camera_manager, "get_camera_zones_snapshot", None)
        if callable(get_zones):
            snapshot = get_zones(camera_id)
            if snapshot is not None:
                return list(snapshot)
    cfg_cam = _find_config_camera(request, camera_id)
    if cfg_cam is not None:
        return list(getattr(cfg_cam, "zones", []) or [])
    return None


def _persist_zones(request: Request, camera_id: str, zones: list) -> None:
    """Persist zone changes for *camera_id* to in-memory config and YAML on disk.

    Always updates ``app.state.config`` when present (even if ``config_path`` is
    None in tests) and writes to disk whenever ``config_path`` is configured.
    """
    config = getattr(request.app.state, "config", None)
    config_path = getattr(request.app.state, "config_path", None)
    if config is None:
        return

    with get_config_lock(request):
        for cam in getattr(config, "cameras", []):
            if cam.camera_id == camera_id:
                cam.zones = list(zones)
                break

        if config_path is None:
            return
        try:
            from argus.config.loader import save_config
            save_config(config, config_path)
        except Exception:
            logger.exception("zone_persist.failed camera_id=%s", camera_id)


async def _apply_and_persist_zones(
    request: Request,
    camera_manager,
    camera_id: str,
    zones: list,
) -> bool:
    """Push zones to the runtime manager when present and persist to config.

    Succeeds for any configured camera (running, source-only, or stopped) and
    returns False only when *camera_id* does not exist in manager or config.
    """
    updated_runtime = False
    if camera_manager is not None:
        update_runtime_zones = getattr(camera_manager, "update_camera_zones", None)
        if callable(update_runtime_zones):
            updated_runtime = update_runtime_zones(camera_id, list(zones)) is True

    cfg_cam = _find_config_camera(request, camera_id)
    if not updated_runtime and cfg_cam is None:
        return False

    await asyncio.to_thread(_persist_zones, request, camera_id, list(zones))
    return True


class ZoneCreateRequest(BaseModel):
    camera_id: str
    zone_id: str
    name: str
    polygon: list[tuple[int, int]]
    zone_type: str = "include"
    priority: str = "standard"
    anomaly_threshold: float = 0.7
    require_corroboration: bool = False


@router.post("")
async def create_zone(request: Request, zone_req: ZoneCreateRequest):
    """Add a new zone to a camera's pipeline."""
    denied = _deny_without_zone_edit(request)
    if denied:
        return denied

    from argus.config.schema import ZoneConfig, ZonePriority

    camera_manager = request.app.state.camera_manager
    if not camera_manager and getattr(request.app.state, "config", None) is None:
        return api_unavailable("摄像头管理器不可用")

    current_zones = _get_camera_zones(request, camera_manager, zone_req.camera_id)
    if current_zones is None:
        return api_not_found(f"摄像头 {zone_req.camera_id} 不存在")

    if any(z.zone_id == zone_req.zone_id for z in current_zones):
        return api_conflict(f"区域 {zone_req.zone_id} 已存在")

    priority_map = {
        "critical": ZonePriority.CRITICAL,
        "standard": ZonePriority.STANDARD,
        "low_priority": ZonePriority.LOW_PRIORITY,
    }
    if zone_req.priority not in priority_map:
        return api_validation_error("priority 无效")

    try:
        new_zone = ZoneConfig(
            zone_id=zone_req.zone_id,
            name=zone_req.name,
            polygon=zone_req.polygon,
            zone_type=zone_req.zone_type,
            priority=priority_map[zone_req.priority],
            anomaly_threshold=zone_req.anomaly_threshold,
            require_corroboration=zone_req.require_corroboration,
        )
    except (ValidationError, ValueError) as exc:
        return api_validation_error(f"区域配置无效: {exc}")

    current_zones = list(current_zones)
    current_zones.append(new_zone)
    if not await _apply_and_persist_zones(
        request, camera_manager, zone_req.camera_id, current_zones,
    ):
        return api_not_found(f"摄像头 {zone_req.camera_id} 不存在")

    audit = getattr(request.app.state, "audit_logger", None)
    client_ip = request.client.host if request.client else ""
    if audit:
        await asyncio.to_thread(
            audit.log,
            user=current_username(request),
            action="update_zone",
            target_type="zone",
            target_id=f"{zone_req.camera_id}/{zone_req.zone_id}",
            detail=f"添加区域 {zone_req.name}",
            ip_address=client_ip,
        )

    return api_success(
        {"zone_id": zone_req.zone_id},
        headers=htmx_toast_headers("区域已添加"),
    )


class ZoneBulkItem(BaseModel):
    zone_id: str
    name: str | None = None
    zone_type: str = "include"
    vertices: list[dict]
    priority: str = "standard"
    anomaly_threshold: float = 0.7
    require_corroboration: bool = False


@router.put("/{camera_id}")
async def update_zones(request: Request, camera_id: str, payload: list[ZoneBulkItem]):
    """Replace all zones for a camera with the provided list."""
    denied = _deny_without_zone_edit(request)
    if denied:
        return denied

    from argus.config.schema import ZoneConfig, ZonePriority

    camera_manager = request.app.state.camera_manager
    if not camera_manager and getattr(request.app.state, "config", None) is None:
        return api_unavailable("摄像头管理器不可用")

    # Preserve existing human-readable zone names when callers omit ``name``.
    existing_names: dict[str, str] = {}
    current_zones = _get_camera_zones(request, camera_manager, camera_id)
    if current_zones is None:
        return api_not_found(f"摄像头 {camera_id} 不存在")
    existing_names = {
        z.zone_id: z.name
        for z in current_zones
        if getattr(z, "zone_id", None) and getattr(z, "name", None)
    }

    priority_map = {
        "critical": ZonePriority.CRITICAL,
        "standard": ZonePriority.STANDARD,
        "low_priority": ZonePriority.LOW_PRIORITY,
    }

    seen_zone_ids: set[str] = set()
    new_zones = []
    for item in payload:
        if item.zone_id in seen_zone_ids:
            return api_validation_error(f"重复的区域 ID: {item.zone_id}")
        seen_zone_ids.add(item.zone_id)
        if item.priority not in priority_map:
            return api_validation_error("priority 无效")
        try:
            polygon = [(int(v.get("x", 0)), int(v.get("y", 0))) for v in item.vertices]
            resolved_name = (
                item.name.strip()
                if isinstance(item.name, str) and item.name.strip()
                else existing_names.get(item.zone_id, item.zone_id)
            )
            new_zones.append(ZoneConfig(
                zone_id=item.zone_id,
                name=resolved_name,
                polygon=polygon,
                zone_type=item.zone_type,
                priority=priority_map[item.priority],
                anomaly_threshold=item.anomaly_threshold,
                require_corroboration=item.require_corroboration,
            ))
        except (ValidationError, ValueError, TypeError) as exc:
            return api_validation_error(f"区域配置无效: {exc}")

    if not await _apply_and_persist_zones(request, camera_manager, camera_id, new_zones):
        return api_not_found(f"摄像头 {camera_id} 不存在")

    audit = getattr(request.app.state, "audit_logger", None)
    client_ip = request.client.host if request.client else ""
    if audit:
        await asyncio.to_thread(
            audit.log,
            user=current_username(request),
            action="update_zone",
            target_type="zone",
            target_id=camera_id,
            detail=f"批量更新区域 ({len(new_zones)} 个)",
            ip_address=client_ip,
        )

    return api_success(
        {"count": len(new_zones)},
        headers=htmx_toast_headers("区域配置已保存"),
    )


@router.delete("/{camera_id}/{zone_id}")
async def delete_zone(request: Request, camera_id: str, zone_id: str):
    """Remove a zone from a camera's pipeline."""
    denied = _deny_without_zone_edit(request)
    if denied:
        return denied

    camera_manager = request.app.state.camera_manager
    if not camera_manager and getattr(request.app.state, "config", None) is None:
        return api_unavailable("摄像头管理器不可用")

    current_zones = _get_camera_zones(request, camera_manager, camera_id)
    if current_zones is None:
        return api_not_found(f"摄像头 {camera_id} 不存在")

    new_zones = [z for z in current_zones if z.zone_id != zone_id]
    if not await _apply_and_persist_zones(request, camera_manager, camera_id, new_zones):
        return api_not_found(f"摄像头 {camera_id} 不存在")

    audit = getattr(request.app.state, "audit_logger", None)
    client_ip = request.client.host if request.client else ""
    if audit:
        await asyncio.to_thread(
            audit.log,
            user=current_username(request),
            action="update_zone",
            target_type="zone",
            target_id=f"{camera_id}/{zone_id}",
            detail="删除区域",
            ip_address=client_ip,
        )

    return api_success(
        {"deleted": True},
        headers=htmx_toast_headers("区域已删除"),
    )


@router.get("/snapshot/{camera_id}")
async def camera_snapshot(request: Request, camera_id: str):
    """Get the latest cached JPEG frame for the zone editor.

    The detection pipeline is the sole consumer of the capture adapter.  A
    second direct ``read()`` here can steal a frame, block the request thread,
    or race reconnect logic, so the editor only reads the manager's public
    latest-frame cache.
    """
    if not require_permission(request, "read_cameras"):
        return api_forbidden("权限不足")

    import cv2
    from argus.dashboard.routes.cameras import _STREAM_EXECUTOR

    camera_manager = request.app.state.camera_manager
    if not camera_manager:
        return api_unavailable("摄像头管理器不可用")

    get_raw_frame = getattr(camera_manager, "get_raw_frame", None)
    get_latest_frame = getattr(camera_manager, "get_latest_frame", None)
    if not callable(get_raw_frame) and not callable(get_latest_frame):
        return api_unavailable("摄像头最新画面接口不可用")

    frame = None
    try:
        if callable(get_raw_frame):
            frame = await asyncio.to_thread(get_raw_frame, camera_id)
        if frame is None and callable(get_latest_frame):
            frame = await asyncio.to_thread(get_latest_frame, camera_id)
    except Exception:
        logger.exception("zone_snapshot.latest_frame_failed camera_id=%s", camera_id)
        return api_unavailable("无法读取最新画面")
    if frame is None:
        return api_unavailable("暂无可用的最新画面")

    def _encode_jpeg(img):
        return cv2.imencode(
            ".jpg",
            img,
            [cv2.IMWRITE_JPEG_QUALITY, 80],
        )

    loop = asyncio.get_running_loop()
    try:
        encoded, jpeg = await loop.run_in_executor(_STREAM_EXECUTOR, _encode_jpeg, frame)
    except (cv2.error, TypeError, ValueError):
        logger.exception("zone_snapshot.encode_failed camera_id=%s", camera_id)
        return api_unavailable("最新画面编码失败")
    if not encoded:
        return api_unavailable("最新画面编码失败")
    return Response(
        content=jpeg.tobytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, no-store"},
    )


@router.get("/{camera_id}")
def get_camera_zones(request: Request, camera_id: str):
    """Return configured zones for a camera (running, source-only, or stopped)."""
    if not require_permission(request, "read_cameras"):
        return api_forbidden("权限不足")

    camera_manager = getattr(request.app.state, "camera_manager", None)
    zones = _get_camera_zones(request, camera_manager, camera_id)
    if zones is None:
        return api_not_found(f"摄像头 {camera_id} 不存在")

    serialized = [
        z.model_dump(mode="json") if hasattr(z, "model_dump") else z
        for z in zones
    ]
    return api_success({"camera_id": camera_id, "zones": serialized})
