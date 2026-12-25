"""Single camera capture with reconnection resilience."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from threading import Event
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from argus.capture.frame_buffer import LatestFrameBuffer

import cv2
import numpy as np
import structlog

from argus.core.frame_identity import FrameIdentity, build_frame_identity

logger = structlog.get_logger()

_BACKEND_NAMES = {
    getattr(cv2, "CAP_DSHOW", -1): "dshow",
    getattr(cv2, "CAP_MSMF", -1): "msmf",
    getattr(cv2, "CAP_FFMPEG", -1): "ffmpeg",
    getattr(cv2, "CAP_V4L2", -1): "v4l2",
}


@dataclass
class FrameData:
    """A captured frame with metadata."""

    frame: np.ndarray
    camera_id: str
    timestamp: float  # monotonic time
    frame_number: int
    resolution: tuple[int, int]  # (width, height)
    is_nir: bool = False  # True when frame was captured under NIR strobe
    identity: FrameIdentity | None = None


@dataclass
class CameraState:
    """Tracks camera connection state."""

    connected: bool = False
    last_frame_time: float = 0.0
    total_frames: int = 0
    reconnect_count: int = 0
    error: str | None = None
    backend: str | None = None
    requested_pixel_format: str | None = None
    pixel_format: str | None = None
    requested_resolution: tuple[int, int] | None = None
    actual_resolution: tuple[int, int] | None = None
    requested_fps: float | None = None
    reported_fps: float | None = None
    actual_fps: float | None = None
    degraded: bool = False
    degradation_reason: str | None = None


class CameraCapture:
    """Captures frames from a single camera source with auto-reconnection.

    Supports RTSP streams, USB cameras (by device index), and video files.
    Handles disconnections gracefully with exponential backoff reconnection.
    """

    def __init__(
        self,
        camera_id: str,
        source: str,
        protocol: str = "rtsp",
        fps_target: int = 5,
        resolution: tuple[int, int] = (1920, 1080),
        reconnect_delay: float = 5.0,
        max_reconnect_attempts: int = -1,
        usb_backend: str = "auto",
        usb_pixel_format: str = "auto",
        usb_min_runtime_fps: float = 0.0,
        source_declared: str | None = None,
        source_runtime: str | None = None,
        stream_id: str | None = None,
    ):
        self.camera_id = camera_id
        self.source = source
        self.protocol = protocol
        self.fps_target = fps_target
        self.resolution = resolution
        self.reconnect_delay = reconnect_delay
        self.max_reconnect_attempts = max_reconnect_attempts
        self.usb_backend = usb_backend
        self.usb_pixel_format = usb_pixel_format
        self.usb_min_runtime_fps = usb_min_runtime_fps
        self._source_declared = source_declared or source
        self._source_runtime = source_runtime or source
        self._stream_id = stream_id

        self._cap: cv2.VideoCapture | None = None
        self._cap_lock = threading.RLock()
        self._active_readers = 0
        self._release_pending = False
        self._state = CameraState()
        self._stop_event = Event()
        self._frame_interval = 1.0 / fps_target if fps_target > 0 else 0
        self._frame_count = 0

        # Non-blocking reconnection state
        self._reconnecting = False
        self._reconnect_lock = threading.Lock()
        self._reconnect_thread: threading.Thread | None = None

        # Async capture thread buffer (initialised by start_capture_thread)
        self._frame_buffer: LatestFrameBuffer | None = None
        self._capture_thread: threading.Thread | None = None

    @property
    def state(self) -> CameraState:
        return self._state

    def configure_frame_identity(
        self,
        *,
        source_declared: str | None = None,
        source_runtime: str | None = None,
        stream_id: str | None = None,
    ) -> None:
        """Update frame identity source context for injected captures."""
        if source_declared is not None:
            self._source_declared = source_declared
        if source_runtime is not None:
            self._source_runtime = source_runtime
        self._stream_id = stream_id

    def _usb_backend_candidates(self) -> list[tuple[int | None, str]]:
        """Return preferred OpenCV backends for USB cameras."""
        preferred = (self.usb_backend or "auto").strip().lower()
        backend_map = {
            "dshow": (getattr(cv2, "CAP_DSHOW", None), "dshow"),
            "msmf": (getattr(cv2, "CAP_MSMF", None), "msmf"),
            "ffmpeg": (getattr(cv2, "CAP_FFMPEG", None), "ffmpeg"),
            "v4l2": (getattr(cv2, "CAP_V4L2", None), "v4l2"),
            "default": (None, "default"),
        }
        if preferred in backend_map and preferred != "auto":
            backend, name = backend_map[preferred]
            if backend is not None or preferred == "default":
                return [(backend, name)]

        if sys.platform.startswith("win"):
            candidates = []
            if hasattr(cv2, "CAP_DSHOW"):
                candidates.append((cv2.CAP_DSHOW, "dshow"))
            if hasattr(cv2, "CAP_MSMF"):
                candidates.append((cv2.CAP_MSMF, "msmf"))
            candidates.append((None, "default"))
            return candidates
        candidates = []
        if hasattr(cv2, "CAP_V4L2"):
            candidates.append((cv2.CAP_V4L2, "v4l2"))
        candidates.append((None, "default"))
        return candidates

    @staticmethod
    def _normalise_fourcc(pixel_format: str | None) -> str | None:
        fmt = (pixel_format or "").strip().lower()
        if fmt in {"", "auto"}:
            return None
        if fmt in {"mjpeg", "mjpg"}:
            return "MJPG"
        if fmt in {"yuy2", "yuyv422"}:
            return "YUY2"
        if len(fmt) == 4:
            return fmt.upper()
        return None

    @staticmethod
    def _decode_fourcc(value: float | int) -> str | None:
        try:
            raw = int(value)
            chars = [chr((raw >> 8 * i) & 0xFF) for i in range(4)]
            text = "".join(chars).strip("\x00").strip()
            return text or None
        except Exception:
            return None

    def _capture_get(self, prop: int) -> float | None:
        cap = self._cap
        if cap is None or not hasattr(cap, "get"):
            return None
        try:
            return float(cap.get(prop))
        except Exception:
            return None

    def _measure_usb_read_fps(
        self,
        *,
        warmup_seconds: float = 0.5,
        sample_seconds: float = 2.0,
    ) -> float | None:
        """Measure decoded USB read FPS instead of trusting advertised FPS."""
        cap = self._cap
        if cap is None or not hasattr(cap, "read"):
            return None
        if sample_seconds <= 0:
            return None

        try:
            warmup_deadline = time.perf_counter() + max(0.0, warmup_seconds)
            while time.perf_counter() < warmup_deadline and not self._stop_event.is_set():
                cap.read()

            frames = 0
            start = time.perf_counter()
            deadline = start + sample_seconds
            while time.perf_counter() < deadline and not self._stop_event.is_set():
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames += 1
            elapsed = time.perf_counter() - start
            if elapsed <= 0 or frames <= 0:
                return None
            return frames / elapsed
        except Exception:
            logger.debug(
                "camera.usb_fps_measure_failed",
                camera_id=self.camera_id,
                exc_info=True,
            )
            return None

    def _refresh_runtime_state(self, backend_name: str | None) -> None:
        width = self._capture_get(cv2.CAP_PROP_FRAME_WIDTH)
        height = self._capture_get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = self._capture_get(cv2.CAP_PROP_FPS)
        fourcc = self._capture_get(cv2.CAP_PROP_FOURCC)

        self._state.backend = backend_name
        self._state.requested_resolution = tuple(self.resolution)
        self._state.requested_fps = float(self.fps_target)
        self._state.requested_pixel_format = self._normalise_fourcc(self.usb_pixel_format)
        if width and height:
            self._state.actual_resolution = (int(round(width)), int(round(height)))
        else:
            self._state.actual_resolution = None
        reported_fps = fps if fps and fps > 0 else None
        self._state.reported_fps = reported_fps
        measured_fps = (
            self._measure_usb_read_fps()
            if self.protocol == "usb" and self.usb_min_runtime_fps > 0
            else None
        )
        self._state.actual_fps = measured_fps or reported_fps
        self._state.pixel_format = self._decode_fourcc(fourcc) if fourcc is not None else None

        self._state.degraded = False
        self._state.degradation_reason = None
        if self.protocol == "usb":
            reasons: list[str] = []
            actual_resolution = self._state.actual_resolution
            if actual_resolution is not None and actual_resolution != tuple(self.resolution):
                reasons.append(
                    f"resolution {actual_resolution[0]}x{actual_resolution[1]} "
                    f"below requested {self.resolution[0]}x{self.resolution[1]}"
                )
            actual_fps = self._state.actual_fps
            if self.usb_min_runtime_fps > 0 and actual_fps is not None and actual_fps < self.usb_min_runtime_fps:
                reasons.append(
                    f"fps {actual_fps:.1f} below required {self.usb_min_runtime_fps:.1f}"
                )
            requested_format = self._state.requested_pixel_format
            actual_format = self._state.pixel_format
            if requested_format and actual_format and actual_format.upper() != requested_format:
                reasons.append(f"pixel format {actual_format} != requested {requested_format}")
            if reasons:
                self._state.degraded = True
                self._state.degradation_reason = "; ".join(reasons)

    def runtime_status(self) -> dict:
        """Return capture mode/status metadata for dashboard diagnostics."""
        return {
            "backend": self._state.backend,
            "requested_pixel_format": self._state.requested_pixel_format,
            "pixel_format": self._state.pixel_format,
            "requested_resolution": self._state.requested_resolution,
            "actual_resolution": self._state.actual_resolution,
            "requested_fps": self._state.requested_fps,
            "reported_fps": self._state.reported_fps,
            "actual_fps": self._state.actual_fps,
            "degraded": self._state.degraded,
            "degradation_reason": self._state.degradation_reason,
        }

    def _open_capture(self) -> tuple[cv2.VideoCapture | None, str | None]:
        """Open a VideoCapture with protocol-appropriate backend fallbacks."""
        if self.protocol == "usb":
            source_text = str(self.source).strip()
            usb_source: int | str = (
                int(source_text) if source_text.isdigit() else source_text
            )
            for backend, backend_name in self._usb_backend_candidates():
                cap = (
                    cv2.VideoCapture(usb_source)
                    if backend is None
                    else cv2.VideoCapture(usb_source, backend)
                )
                if cap is not None and cap.isOpened():
                    return cap, backend_name
                if cap is not None:
                    cap.release()
                logger.warning(
                    "camera.backend_open_failed",
                    camera_id=self.camera_id,
                    source=self.source,
                    backend=backend_name,
                )
            return None, None

        if self.protocol == "file":
            return cv2.VideoCapture(self.source), "default"

        timeout_params: list[int] = []
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            timeout_params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000])
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            timeout_params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000])
        if timeout_params:
            try:
                return cv2.VideoCapture(self.source, cv2.CAP_FFMPEG, timeout_params), "ffmpeg"
            except TypeError:
                pass
        return cv2.VideoCapture(self.source, cv2.CAP_FFMPEG), "ffmpeg"

    def connect(self) -> bool:
        """Establish connection to the camera source."""
        cap: cv2.VideoCapture | None = None
        try:
            if self._stop_event.is_set():
                return False
            cap, backend_name = self._open_capture()

            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                self._state.connected = False
                self._state.error = f"Failed to open source: {self.source}"
                logger.error(
                    "camera.connect_failed",
                    camera_id=self.camera_id,
                    source=self.source,
                    protocol=self.protocol,
                )
                return False

            # Set timeouts to prevent frozen streams from blocking threads
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000)
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000)

            # Minimise internal OpenCV buffer to reduce stale-frame accumulation
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if self.protocol == "usb":
                fourcc = self._normalise_fourcc(self.usb_pixel_format)
                if fourcc:
                    cap.set(
                        cv2.CAP_PROP_FOURCC,
                        cv2.VideoWriter_fourcc(*fourcc),
                    )

            # Set resolution for live sources
            if self.protocol != "file":
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
                if self.protocol == "usb":
                    cap.set(cv2.CAP_PROP_FPS, float(self.fps_target))

            with self._cap_lock:
                if self._stop_event.is_set():
                    cap.release()
                    self._state.connected = False
                    return False
                old_cap = self._cap
                self._cap = cap
                self._release_pending = False
                if old_cap is not None and old_cap is not cap and self._active_readers == 0:
                    old_cap.release()

            self._refresh_runtime_state(backend_name)

            with self._cap_lock:
                if self._stop_event.is_set() or self._cap is not cap:
                    if self._cap is cap and self._active_readers == 0:
                        self._release_locked()
                    return False
                self._state.connected = True
                self._state.error = None
            logger.info(
                "camera.connected",
                camera_id=self.camera_id,
                source=self.source,
                protocol=self.protocol,
                backend=backend_name,
            )
            return True

        except Exception as e:
            if cap is not None and self._cap is not cap:
                try:
                    cap.release()
                except Exception:
                    pass
            self._state.connected = False
            self._state.error = str(e)
            logger.error("camera.connect_error", camera_id=self.camera_id, error=str(e))
            return False

    def read(self) -> FrameData | None:
        """Read a single frame from the camera.

        Returns None if the frame should be skipped (fps decimation)
        or if the camera is disconnected.
        """
        if self._cap is None or not self._state.connected or self._stop_event.is_set():
            return None

        # FPS throttle: sleep until next frame interval to avoid busy-read loop.
        # This MUST happen before _cap.read() — decoding frames only to discard
        # them wastes CPU, especially for video files at 25-30fps with a low
        # fps_target (e.g. 5).
        now = time.monotonic()
        if self._frame_interval > 0:
            elapsed = now - self._state.last_frame_time
            remaining = self._frame_interval - elapsed
            if remaining > 0:
                if self._stop_event.wait(remaining):
                    return None
                now = time.monotonic()

        with self._cap_lock:
            cap = self._cap
            if cap is None or not self._state.connected or self._stop_event.is_set():
                return None
            self._active_readers += 1

        try:
            ret, frame = cap.read()
            # CRIT-05: Copy immediately to decouple from VideoCapture's internal buffer
            if ret and frame is not None:
                frame = frame.copy()
            if not ret or frame is None:
                # For video files: loop back to beginning instead of disconnecting
                if self.protocol == "file" and not self._stop_event.is_set():
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        frame = frame.copy()
                        logger.debug("camera.file_loop", camera_id=self.camera_id)
                        # Fall through to normal processing
                    else:
                        self._state.connected = False
                        self._state.error = "Read failed"
                        return None
                else:
                    self._state.connected = False
                    self._state.error = "Read failed"
                    return None
        finally:
            with self._cap_lock:
                self._active_readers -= 1
                if self._active_readers == 0 and self._release_pending:
                    self._release_locked()

        capture_monotonic_ts = time.monotonic()
        capture_wall_ts = time.time()
        self._frame_count += 1

        self._state.last_frame_time = capture_monotonic_ts
        self._state.total_frames += 1

        h, w = frame.shape[:2]
        frame_number = self._state.total_frames
        return FrameData(
            frame=frame,
            camera_id=self.camera_id,
            timestamp=capture_monotonic_ts,
            frame_number=frame_number,
            resolution=(w, h),
            identity=build_frame_identity(
                camera_id=self.camera_id,
                source_declared=str(self._source_declared),
                source_runtime=str(self._source_runtime),
                stream_id=self._stream_id,
                frame_index=frame_number,
                capture_wall_ts=capture_wall_ts,
                capture_monotonic_ts=capture_monotonic_ts,
            ),
        )

    # ------------------------------------------------------------------
    # Async capture thread (Frigate-inspired latest-frame pattern)
    # ------------------------------------------------------------------

    def start_capture_thread(self) -> None:
        """Start a dedicated capture thread that keeps the latest frame ready.

        The capture thread continuously reads from the video source and
        overwrites a :class:`LatestFrameBuffer`.  The detection pipeline
        calls :meth:`read_latest` to get the most recent frame without
        blocking on the network or accumulating stale frames.
        """
        from argus.capture.frame_buffer import LatestFrameBuffer

        if self._frame_buffer is not None:
            return  # already started
        self._frame_buffer = LatestFrameBuffer()
        t = threading.Thread(
            target=self._capture_loop,
            name=f"capture-{self.camera_id}",
            daemon=True,
        )
        self._capture_thread = t
        t.start()
        logger.info("camera.capture_thread_started", camera_id=self.camera_id)

    def _capture_loop(self) -> None:
        """Background loop: read frames and store the latest one."""
        while not self._stop_event.is_set():
            frame_data = self.read()
            if frame_data is not None:
                self._frame_buffer.put(frame_data)
            else:
                # Camera disconnected or FPS throttle — brief yield
                self._stop_event.wait(0.01)

    def read_latest(self) -> FrameData | None:
        """Return the most recently captured frame.

        Requires :meth:`start_capture_thread` to have been called.
        Falls back to :meth:`read` if no capture thread is running.
        """
        if self._frame_buffer is None:
            return self.read()
        return self._frame_buffer.get(timeout=5.0)

    def request_reconnect(self) -> None:
        """Request a non-blocking reconnection attempt.

        Spawns a background thread to handle exponential backoff reconnection
        so the calling thread (e.g. the detection pipeline) is not blocked.
        """
        owner = getattr(self, "_reconnect_handler", None)
        if owner is not None:
            owner()
            return
        with self._reconnect_lock:
            if self._reconnecting or self._stop_event.is_set():
                return  # already trying or stopping
            self._reconnecting = True
            thread = threading.Thread(
                target=self._reconnect_background,
                name=f"reconnect-{self.camera_id}",
                daemon=True,
            )
            self._reconnect_thread = thread
        thread.start()

    def set_reconnect_handler(self, handler) -> None:
        """Delegate reconnect to the source owner instead of opening a rival reader."""
        self._reconnect_handler = handler

    def request_stop(self) -> None:
        """Interrupt throttling without releasing an adapter inside a native read."""
        self._stop_event.set()

    def _reconnect_background(self) -> None:
        """Background reconnection with exponential backoff."""
        try:
            self.release()
            delay = self.reconnect_delay
            attempt = 0

            while not self._stop_event.is_set():
                if self.max_reconnect_attempts >= 0 and attempt >= self.max_reconnect_attempts:
                    logger.error(
                        "camera.reconnect_exhausted",
                        camera_id=self.camera_id,
                        attempts=attempt,
                    )
                    break

                attempt += 1
                self._state.reconnect_count += 1
                logger.info(
                    "camera.reconnecting",
                    camera_id=self.camera_id,
                    attempt=attempt,
                    delay=delay,
                )

                self._stop_event.wait(delay)
                if self._stop_event.is_set():
                    break

                if self.connect():
                    if self._stop_event.is_set():
                        self.release()
                        break
                    logger.info(
                        "camera.reconnected",
                        camera_id=self.camera_id,
                        attempts=attempt,
                    )
                    break

                # Exponential backoff, max 60 seconds
                delay = min(delay * 2, 60.0)
        finally:
            if self._stop_event.is_set():
                self.release()
            with self._reconnect_lock:
                self._reconnecting = False
                if self._reconnect_thread is threading.current_thread():
                    self._reconnect_thread = None

    def reconnect(self) -> bool:
        """Attempt to reconnect with exponential backoff (blocking).

        Note: For non-blocking reconnection from pipeline threads,
        use ``request_reconnect()`` instead.
        """
        self.release()

        attempt = 0
        delay = self.reconnect_delay

        while not self._stop_event.is_set():
            if self.max_reconnect_attempts >= 0 and attempt >= self.max_reconnect_attempts:
                logger.error(
                    "camera.reconnect_exhausted",
                    camera_id=self.camera_id,
                    attempts=attempt,
                )
                return False

            attempt += 1
            self._state.reconnect_count += 1
            logger.info(
                "camera.reconnecting",
                camera_id=self.camera_id,
                attempt=attempt,
                delay=delay,
            )

            self._stop_event.wait(delay)
            if self._stop_event.is_set():
                return False

            if self.connect():
                return True

            # Exponential backoff, max 60 seconds
            delay = min(delay * 2, 60.0)

        return False

    def _release_locked(self) -> None:
        """Release capture handle; caller must hold ``_cap_lock`` with 0 readers."""
        self._release_pending = False
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._state.connected = False

    def release(self) -> None:
        """Release the camera resource, deferring if a native read is in flight."""
        with self._cap_lock:
            self._state.connected = False
            if self._active_readers > 0:
                self._release_pending = True
                return
            self._release_locked()

    def stop(self) -> None:
        """Signal the camera to stop (used to break reconnection loops)."""
        self._stop_event.set()
        for attr in ("_capture_thread", "_reconnect_thread"):
            thread = getattr(self, attr, None)
            if (
                thread is not None
                and thread.is_alive()
                and thread is not threading.current_thread()
            ):
                thread.join(timeout=5.0)
            if thread is None or not thread.is_alive():
                setattr(self, attr, None)
        self.release()

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.stop()
