"""Per-source, asynchronous surface overlays. Never changes source frames or alarms."""

from __future__ import annotations

import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor

import structlog

from argus.prefilter.glass_regions import GlassRegions
from argus.prefilter.pane_detection import consensus, find_glass_candidates, occluded_panes

logger = structlog.get_logger()
_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="surface-preview")


class SurfaceTracker:
    """Sample three startup frames, then periodically re-acquire the current view."""

    def __init__(
        self, camera_id: str, *, enabled=True, confirmed: GlassRegions | None = None, executor=None
    ):
        if confirmed is not None and confirmed.camera_id != camera_id:
            raise ValueError("surface map belongs to a different camera")
        self.camera_id = camera_id
        self.enabled = enabled
        self.confirmed = confirmed
        self._executor = executor or _WORKER
        self._lock = threading.RLock()
        self._generation = 0
        self._token = None
        self._size = None
        self._pending = None
        self._samples = []
        self._next = 0.0
        self._map = None
        self._carried = []
        self._last_refresh = None
        self._state = "collecting"
        self._closed = False

    def close(self) -> None:
        """Invalidate pending work and release cached state when source stops."""
        with self._lock:
            self._closed = True
            self._generation += 1
            pending = self._pending
            self._pending = None
            self._samples.clear()
            self._map = None
            self._carried.clear()
            self._last_refresh = None
            self._token = None
            self._size = None
            self._state = "collecting"
        if pending is not None:
            pending.cancel()

    def observe(self, data, *, now=None):
        if not self.enabled and not self.confirmed:
            return
        identity = data.identity
        if identity is None or data.camera_id != self.camera_id:
            return
        token = (identity.source_session_id, identity.source_epoch)
        frame = data.frame
        if frame is None or frame.ndim != 3 or min(frame.shape[:2]) < 64:
            return
        size = frame.shape[1::-1]
        t = time.monotonic() if now is None else now
        with self._lock:
            if self._closed:
                return
            if token != self._token or size != self._size:
                self._token, self._size = token, size
                self._generation += 1
                self._samples.clear()
                self._next = 0
                self._map = None
                self._carried.clear()
                self._last_refresh = None
                self._state = "collecting"
            if self.confirmed is not None:
                rw, rh = self.confirmed.reference_size
                if size[0] * rh == size[1] * rw:
                    self._map = self.confirmed
                    self._state = "confirmed"
                else:
                    self._state = "unavailable"
                return
            if t < self._next or self._pending is not None:
                return
            self._next = t + 0.5
            generation = self._generation
            # The frame hub owns the immutable frame. At most one sample
            # per camera is in flight, even on a busy multi-camera system.
            self._pending = self._executor.submit(find_glass_candidates, frame)
            self._pending.add_done_callback(lambda f: self._complete(f, generation, t))

    def _complete(self, future, generation, timestamp):
        with self._lock:
            if self._pending is future:
                self._pending = None
            if self._closed or generation != self._generation:
                return
            try:
                self._samples.append(future.result())
                if len(self._samples) < 3:
                    return
                current = consensus(self.camera_id, self._size, self._samples)
                # Only compare raw detections, never the carried preview.
                fresh = self._last_refresh is not None and 0 < timestamp - self._last_refresh < 30
                self._carried = occluded_panes(self._map, current) if fresh else []
                self._map = current
                self._last_refresh = timestamp
                self._state = "candidate" if self._map is not None else "empty"
            except CancelledError:
                return
            except Exception:
                self._map = None
                self._carried.clear()
                self._last_refresh = None
                self._state = "unavailable"
                logger.warning("surface.preview_failed", camera_id=self.camera_id, exc_info=True)
            self._samples.clear()
            self._next = timestamp + 15

    def snapshot(self, token):
        with self._lock:
            state = self._state
            if not self.enabled and self.confirmed is None:
                state = "disabled"
            elif token is None or token != self._token:
                state = "collecting"
            valid = state in ("confirmed", "candidate")
            regions = (
                [{"material": "glass", **r.model_dump(mode="json")} for r in self._map.regions]
                if valid and self._map
                else []
            )
            if state == "candidate":
                regions.extend(
                    dict(
                        material="glass",
                        id=f"prior-{r.id}",
                        polygon=r.model_dump(mode="json")["polygon"],
                        carried=True,
                    )
                    for r in self._carried
                )
            return dict(
                camera_id=self.camera_id,
                state=state,
                reference_size=list(self._size) if self._size and token == self._token else None,
                regions=regions,
            )
