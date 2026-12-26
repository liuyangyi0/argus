"""External sensor fusion API routes.

Generic endpoint that lets any external sensor push a short-lived
multiplier for a ``(camera_id, zone_id)`` pair. The grader consults the
fusion store during severity computation.

Endpoints:
- ``POST   /api/sensors/signal``  — upsert an entry
- ``POST   /api/sensors/reading`` — evaluate a typed sensor reading
- ``GET    /api/sensors/signals`` — list currently active (non-expired) entries
- ``DELETE /api/sensors/signal``  — remove an entry
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from argus.dashboard.api_response import (
    api_forbidden,
    api_not_found,
    api_success,
    api_unavailable,
    api_validation_error,
)
from argus.dashboard.auth import require_permission

logger = structlog.get_logger()
router = APIRouter()


class SensorSignalRequest(BaseModel):
    """Payload for ``POST /api/sensors/signal``."""

    camera_id: str = Field(description="Camera ID or '*' for a global signal")
    zone_id: str = Field(description="Zone ID or '*' for a camera-wide signal")
    multiplier: float = Field(
        allow_inf_nan=False,
        description="Severity bias (0.1-5.0, 1.0 = neutral)",
    )
    valid_for_s: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Signal TTL in seconds. Falls back to sensor_fusion.default_valid_for_s",
    )


class SensorReadingRequest(BaseModel):
    """Payload for ``POST /api/sensors/reading``."""

    camera_id: str = Field(description="Camera ID or '*' for a global signal")
    zone_id: str = Field(description="Zone ID or '*' for a camera-wide signal")
    sensor_type: str = Field(
        description="gas_ppm, pressure_drop_kpa, humidity, or temperature_c",
    )
    value: float = Field(allow_inf_nan=False, description="Raw sensor value")
    unit: str | None = Field(default=None, description="Optional display unit")
    source: str | None = Field(default=None, description="Sensor identifier")
    valid_for_s: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description="Signal TTL in seconds. Falls back to sensor_fusion.default_valid_for_s",
    )


class SensorSignalDeleteRequest(BaseModel):
    """Payload for ``DELETE /api/sensors/signal``."""

    camera_id: str
    zone_id: str


def _get_fusion(request: Request):
    """Fetch the app-wide SensorFusion instance or ``None`` if unavailable."""
    return getattr(request.app.state, "sensor_fusion", None)


def _is_fusion_enabled(request: Request, fusion: object) -> bool:
    """Return True only when sensor fusion is enabled in both runtime and config."""
    if not bool(getattr(fusion, "enabled", False)):
        return False
    config = getattr(request.app.state, "config", None)
    sf_cfg = getattr(config, "sensor_fusion", None)
    if sf_cfg is not None and not bool(getattr(sf_cfg, "enabled", False)):
        return False
    return True


@router.post("/signal")
async def set_signal(request: Request, payload: SensorSignalRequest) -> JSONResponse:
    """Upsert an external sensor signal.

    Returns 503 if fusion was never configured on this app, 400 on
    validation errors (including out-of-range multiplier).
    """
    if not require_permission(request, "edit_config"):
        return api_forbidden("权限不足")

    fusion = _get_fusion(request)
    if fusion is None:
        return api_unavailable("传感器融合未配置")

    if not _is_fusion_enabled(request, fusion):
        return api_success({"applied": False, "reason": "sensors_disabled"})

    try:
        fusion.set_signal(
            camera_id=payload.camera_id,
            zone_id=payload.zone_id,
            multiplier=payload.multiplier,
            valid_for_s=payload.valid_for_s,
        )
    except ValueError as exc:
        return api_validation_error(str(exc))

    logger.info(
        "sensors.signal_set",
        camera_id=payload.camera_id,
        zone_id=payload.zone_id,
        multiplier=payload.multiplier,
        valid_for_s=payload.valid_for_s,
    )
    return api_success({"applied": True})


@router.post("/reading")
async def set_reading(request: Request, payload: SensorReadingRequest) -> JSONResponse:
    """Evaluate and upsert a typed external sensor reading."""
    if not require_permission(request, "edit_config"):
        return api_forbidden("权限不足")

    fusion = _get_fusion(request)
    if fusion is None:
        return api_unavailable("传感器融合未配置")

    if not _is_fusion_enabled(request, fusion):
        return api_success({
            "applied": False,
            "reason": "sensors_disabled",
            "decision": None,
        })

    try:
        decision = fusion.set_reading(
            camera_id=payload.camera_id,
            zone_id=payload.zone_id,
            sensor_type=payload.sensor_type,
            value=payload.value,
            unit=payload.unit,
            source=payload.source,
            valid_for_s=payload.valid_for_s,
        )
    except ValueError as exc:
        return api_validation_error(str(exc))

    logger.info(
        "sensors.reading_set",
        camera_id=payload.camera_id,
        zone_id=payload.zone_id,
        sensor_type=payload.sensor_type,
        value=payload.value,
        unit=payload.unit,
        source=payload.source,
        multiplier=decision.multiplier,
        severity=decision.severity,
        reason=decision.reason,
    )
    return api_success({
        "applied": decision.active,
        "decision": decision.to_dict(),
    })


@router.get("/signals")
async def list_signals(request: Request) -> JSONResponse:
    """Return all currently-active sensor signals."""
    if not require_permission(request, "read_cameras"):
        return api_forbidden("权限不足")

    fusion = _get_fusion(request)
    if fusion is None:
        return api_unavailable("传感器融合未配置")

    return api_success({
        "enabled": bool(getattr(fusion, "enabled", False)),
        "signals": fusion.active_signals(),
    })


@router.delete("/signal")
async def delete_signal(
    request: Request, payload: SensorSignalDeleteRequest
) -> JSONResponse:
    """Remove a sensor signal."""
    if not require_permission(request, "edit_config"):
        return api_forbidden("权限不足")

    fusion = _get_fusion(request)
    if fusion is None:
        return api_unavailable("传感器融合未配置")

    removed = fusion.remove_signal(payload.camera_id, payload.zone_id)
    if not removed:
        return api_not_found(
            f"信号不存在: camera_id={payload.camera_id} zone_id={payload.zone_id}",
        )

    logger.info(
        "sensors.signal_removed",
        camera_id=payload.camera_id,
        zone_id=payload.zone_id,
    )
    return api_success({"removed": True})
