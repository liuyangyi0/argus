"""Bridge pipeline degradation events into dashboard-wide degradation state."""

from __future__ import annotations

from typing import Any

import structlog

from argus.core.degradation import DEGRADATION_TEMPLATES, DegradationLevel

logger = structlog.get_logger()

DEGRADATION_TEMPLATES.setdefault(
    "scene_guard_blocked",
    {
        "level": DegradationLevel.WARNING,
        "title": "场景校验未通过，检测已暂停",
        "impact": "当前画面未匹配已批准场景基线，异常检测已暂停",
        "action": "检查摄像头视角并在场景工作流中确认基线",
    },
)

_COMPONENT_TO_CATEGORY: dict[str, str] = {
    "anomaly": "model_fallback",
    "scene_guard": "scene_guard_blocked",
}


def publish_pipeline_degradation(
    ws_manager: object,
    degradation_manager: object | None,
    topic: str,
    payload: dict[str, Any],
) -> None:
    """Broadcast a pipeline degradation event and mirror it globally.

    ``DetectionPipeline`` emits anomaly-head fallback and SceneGuard block
    events on the ``system_degradation`` topic. The global degradation bar,
    however, is driven by ``GlobalDegradationManager`` on the ``degradation``
    topic. This bridge keeps both surfaces consistent while preserving the
    original event.
    """
    if topic == "system_degradation":
        component = payload.get("component")
        category = _COMPONENT_TO_CATEGORY.get(component) if isinstance(component, str) else None
        if category is not None and degradation_manager is not None:
            camera_id = str(payload.get("camera_id") or "") or None
            event_type = payload.get("type")
            try:
                if event_type in {"entered", "blocked"}:
                    degradation_manager.report(
                        category=category,
                        camera_id=camera_id,
                    )
                elif event_type in {"recovered", "resolved"}:
                    degradation_manager.resolve_by_category(
                        category=category,
                        camera_id=camera_id,
                    )
            except Exception as exc:
                logger.warning(
                    "dashboard.degradation_bridge_failed",
                    topic=topic,
                    component=component,
                    camera_id=camera_id,
                    event_type=event_type,
                    error=str(exc),
                )

    broadcast = getattr(ws_manager, "broadcast", None)
    if callable(broadcast):
        broadcast(topic, payload)
