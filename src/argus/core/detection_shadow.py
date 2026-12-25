"""Per-camera diagnostic observers, isolated from grading and candidate identity."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from argus.anomaly.reflection_shadow import ReflectionShadow
from argus.capture.camera import FrameData
from argus.config.schema import DetectionShadowConfig
from argus.core.diagnostics import FrameDiagnostics, StageResult
from argus.prefilter.fast_motion import FastMotionResult
from argus.prefilter.trajectory_shadow import TrajectoryShadow


def _record(diag: FrameDiagnostics, name: str, start: float, result: dict) -> None:
    state = result["state"]
    skipped = state not in ("reviewed", "not_observed")
    diag.stages.append(StageResult(
        stage_name=name,
        duration_ms=(time.perf_counter() - start) * 1000,
        skipped=skipped,
        skip_reason=state if skipped else "",
        metadata={"mode": "shadow", **result},
    ))


class DetectionShadow:
    """Own only review history and immutable references. No access to alerts."""

    def __init__(self, config: DetectionShadowConfig, reference_dir: Path):
        self.config = config
        self._reference_dir = reference_dir
        self._trajectory = TrajectoryShadow() if config.trajectory else None
        self._stream = None
        self._reflection: ReflectionShadow | None = None
        self._binding: dict[str, str] = {}
        self._reference_state = "missing_scene_reference"

    def bind(
        self,
        reference: np.ndarray | None,
        scene_sha256: str | None,
        *,
        replay_image: np.ndarray | None = None,
        replay_image_sha256: str | None = None,
    ) -> None:
        """Bind at scene installation only. Never load or learn a background per frame."""
        self._reflection = None
        self._binding = {}
        self._reference_state = "missing_scene_reference"
        if not self.config.reflection or reference is None or not scene_sha256:
            return
        pin = self.config.reflection_reference
        if pin is not None and pin.scene_sha256 != scene_sha256:
            self._reference_state = "scene_reference_mismatch"
            return
        try:
            if replay_image is not None:
                if not replay_image_sha256 or (pin and replay_image_sha256 != pin.image_sha256):
                    self._reference_state = "image_hash_mismatch"
                    return
                alternate, digest = replay_image, replay_image_sha256
            elif pin is None:
                self._reference_state = "missing_alternate_reference"
                return
            else:
                # No caller-controlled path or file name in camera configuration.
                digest = pin.image_sha256
                path = self._reference_dir / f"{digest}.png"
                if not path.is_file() or path.is_symlink():
                    self._reference_state = "missing_alternate_reference"
                    return
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != digest:
                    self._reference_state = "image_hash_mismatch"
                    return
                alternate = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if alternate is None:
                    self._reference_state = "invalid_alternate_reference"
                    return
            self._reflection = ReflectionShadow(
                reference, alternate, max_pixels=self.config.reflection_max_pixels,
            )
            self._binding = {"scene_sha256": scene_sha256, "image_sha256": digest}
            self._reference_state = "ready"
        except Exception:
            # An unreadable image must not invalidate a trusted scene or disclose paths.
            self._reference_state = "invalid_alternate_reference"

    def reset(self) -> None:
        if self._trajectory is not None:
            self._trajectory.reset()
        self._stream = None

    def fast(
        self, diag: FrameDiagnostics, frame: FrameData, result: FastMotionResult | None,
        *, reason: str = "",
    ) -> None:
        if self._trajectory is None:
            return
        start = time.perf_counter()
        try:
            if result is None or result.review_candidates is None or result.suppression_reason:
                self.reset()
                state = reason or (result and result.suppression_reason) or "not_compared"
                observation = {"state": state, "proposals": []}
            else:
                identity = frame.identity
                stream = (
                    getattr(identity, "source_runtime", None),
                    getattr(identity, "stream_id", None),
                    getattr(identity, "source_session_id", None),
                    getattr(identity, "source_epoch", 0),
                    frame.frame.shape,
                )
                if self._stream != stream:
                    self.reset()
                    self._stream = stream
                observation = self._trajectory.observe(
                    result.review_candidates,
                    frame_id=frame.frame_number, timestamp=frame.timestamp,
                )
        except Exception:
            self.reset()
            observation = {"state": "observer_error", "proposals": []}
        _record(diag, "trajectory_shadow", start, observation)

    def static(
        self, diag: FrameDiagnostics, frame: np.ndarray, candidates: list,
        *, reason: str = "",
    ) -> None:
        if not self.config.reflection:
            return
        start = time.perf_counter()
        try:
            if reason or self._reflection is None:
                observation = {"state": reason or self._reference_state, "candidates": []}
            else:
                observation = self._reflection.observe(frame, candidates)
        except Exception:
            observation = {"state": "observer_error", "candidates": []}
        _record(diag, "reflection_shadow", start, {
            **self._binding, "reference_state": self._reference_state, **observation,
        })
