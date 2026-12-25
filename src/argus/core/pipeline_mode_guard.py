"""Context managers for safely switching pipeline operating modes.

Used by capture jobs (痛点 1) and training tasks (痛点 3) to put the
camera(s) into COLLECTION/TRAINING for the duration of the work, with a
hard guarantee that the previous mode is restored on exit — including
when the wrapped block raises.

Without this guard a crashing capture/training task would leave the
pipeline stuck in COLLECTION forever (the watchdog in pipeline.py is
the second line of defence, this is the first).
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass, field
import itertools
import threading
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import structlog

from argus.core.pipeline import PipelineMode

if TYPE_CHECKING:
    from argus.capture.manager import CameraManager

logger = structlog.get_logger()


@dataclass
class _CameraGuardStack:
    """Tracks overlapping mode guard acquisitions for one camera."""

    base_mode: PipelineMode
    entries: list[tuple[int, PipelineMode]] = field(default_factory=list)


_GUARD_LOCK = threading.Lock()
_GUARD_TOKENS = itertools.count(1)
_GUARD_STACKS: WeakKeyDictionary[object, dict[str, _CameraGuardStack]] = WeakKeyDictionary()


def _manager_stacks(manager: object) -> dict[str, _CameraGuardStack]:
    stacks = _GUARD_STACKS.get(manager)
    if stacks is None:
        stacks = {}
        _GUARD_STACKS[manager] = stacks
    return stacks


def _acquire_camera_mode(
    manager: object,
    camera_id: str,
    target_mode: PipelineMode,
    fallback_mode: PipelineMode,
) -> tuple[bool, int | None, PipelineMode | None]:
    """Acquire a refcounted mode entry for ``camera_id``."""
    with _GUARD_LOCK:
        stacks = _manager_stacks(manager)
        stack = stacks.get(camera_id)
        previous_mode: PipelineMode | None = None
        if stack is not None:
            previous_mode = stack.entries[-1][1] if stack.entries else stack.base_mode
        else:
            previous_value = manager.get_pipeline_mode(camera_id)
            if previous_value is not None:
                try:
                    previous_mode = PipelineMode(previous_value)
                except ValueError:
                    previous_mode = fallback_mode
        ok = manager.set_pipeline_mode(camera_id, target_mode)
        if ok is False:
            return False, None, previous_mode
        token = next(_GUARD_TOKENS)
        if stack is None:
            stack = _CameraGuardStack(base_mode=previous_mode or fallback_mode)
            stacks[camera_id] = stack
        stack.entries.append((token, target_mode))
        return True, token, previous_mode


def _release_camera_mode(
    manager: object,
    camera_id: str,
    token: int,
    fallback_mode: PipelineMode,
) -> PipelineMode:
    """Release one mode guard token and restore the next active or base mode."""
    with _GUARD_LOCK:
        stacks = _GUARD_STACKS.get(manager)
        stack = stacks.get(camera_id) if stacks is not None else None
        if stack is not None:
            stack.entries = [(t, m) for t, m in stack.entries if t != token]
            if stack.entries:
                restore_to = stack.entries[-1][1]
            else:
                restore_to = stack.base_mode
                assert stacks is not None
                stacks.pop(camera_id, None)
        else:
            restore_to = fallback_mode
        manager.set_pipeline_mode(camera_id, restore_to)
        return restore_to


class PipelineModeGuard(AbstractContextManager["PipelineModeGuard"]):
    """Per-camera refcounted mode guard."""

    def __init__(
        self,
        camera_manager: "CameraManager",
        camera_id: str,
        target_mode: PipelineMode,
        fallback_mode: PipelineMode = PipelineMode.ACTIVE,
        reason: str = "",
    ) -> None:
        self._manager = camera_manager
        self._camera_id = camera_id
        self._target = target_mode
        self._fallback = fallback_mode
        self._reason = reason
        self._previous_mode: PipelineMode | None = None
        self._token: int | None = None
        self._entered = False

    def __enter__(self) -> "PipelineModeGuard":
        ok, token, previous_mode = _acquire_camera_mode(
            self._manager,
            self._camera_id,
            self._target,
            self._fallback,
        )
        self._previous_mode = previous_mode
        self._token = token
        self._entered = ok
        if ok:
            logger.info(
                "pipeline.mode_guard_enter",
                camera_id=self._camera_id,
                mode=self._target.value,
                previous=self._previous_mode.value if self._previous_mode else None,
                reason=self._reason,
            )
        else:
            logger.warning(
                "pipeline.mode_guard_enter_failed",
                camera_id=self._camera_id,
                target=self._target.value,
                reason=self._reason or "camera_not_found_or_no_pipeline",
            )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._entered or self._token is None:
            return
        restore_fallback = self._previous_mode or self._fallback
        try:
            restored = _release_camera_mode(
                self._manager,
                self._camera_id,
                self._token,
                restore_fallback,
            )
        except Exception as e:  # noqa: BLE001
            logger.error(
                "pipeline.mode_guard_restore_error",
                camera_id=self._camera_id,
                target=restore_fallback.value,
                error=str(e),
            )
        else:
            logger.info(
                "pipeline.mode_guard_exit",
                camera_id=self._camera_id,
                restored=restored.value,
                exception=exc_type.__name__ if exc_type else None,
            )
        finally:
            self._token = None
            self._entered = False


class GlobalPipelineModeGuard(AbstractContextManager["GlobalPipelineModeGuard"]):
    """Switch every camera into a target mode (training shares one GPU)."""

    def __init__(
        self,
        camera_manager: "CameraManager",
        target_mode: PipelineMode,
        fallback_mode: PipelineMode = PipelineMode.ACTIVE,
        reason: str = "",
    ) -> None:
        self._manager = camera_manager
        self._target = target_mode
        self._fallback = fallback_mode
        self._reason = reason
        self._previous: dict[str, PipelineMode] = {}
        self._tokens: dict[str, int] = {}
        self._entered = False

    def __enter__(self) -> "GlobalPipelineModeGuard":
        switched: list[tuple[str, int, PipelineMode]] = []
        try:
            for cid in self._manager.list_camera_ids():
                if self._manager.get_pipeline_mode(cid) is None:
                    continue
                ok, token, prev = _acquire_camera_mode(
                    self._manager,
                    cid,
                    self._target,
                    self._fallback,
                )
                if ok and token is not None:
                    resolved_prev = prev or self._fallback
                    self._previous[cid] = resolved_prev
                    self._tokens[cid] = token
                    switched.append((cid, token, resolved_prev))
        except BaseException:
            for cid, token, prev in reversed(switched):
                try:
                    _release_camera_mode(self._manager, cid, token, prev)
                except Exception as e:  # noqa: BLE001
                    logger.error(
                        "pipeline.global_mode_guard_rollback_error",
                        camera_id=cid,
                        error=str(e),
                    )
            self._previous.clear()
            self._tokens.clear()
            raise
        self._entered = True
        logger.info(
            "pipeline.global_mode_guard_enter",
            mode=self._target.value,
            cameras=list(self._previous.keys()),
            reason=self._reason,
        )
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._entered:
            return
        for cid, prev in self._previous.items():
            token = self._tokens.get(cid)
            if token is None:
                continue
            try:
                _release_camera_mode(self._manager, cid, token, prev)
            except Exception as e:  # noqa: BLE001
                logger.error(
                    "pipeline.global_mode_guard_restore_error",
                    camera_id=cid,
                    error=str(e),
                )
        logger.info(
            "pipeline.global_mode_guard_exit",
            restored=len(self._previous),
            exception=exc_type.__name__ if exc_type else None,
        )
        self._tokens.clear()
        self._entered = False
