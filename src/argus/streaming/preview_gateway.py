"""Dashboard preview gateway for camera snapshots and browser streams."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import sys
import uuid
import time
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlparse

import cv2
import structlog
from fastapi import Request
from fastapi.responses import Response, StreamingResponse

from argus.core.frame_identity import FrameIdentity

logger = structlog.get_logger()

SourceProbe = Callable[[str | int, float, str | None], dict[str, Any]]


@dataclass(frozen=True, slots=True)
class Go2RTCProxyTarget:
    """Validated loopback target used by the authenticated stream proxy."""

    camera_id: str
    stream_name: str
    api_port: int


def _camera_attr(camera: Any, name: str, default: Any = None) -> Any:
    if isinstance(camera, dict):
        return camera.get(name, default)
    return getattr(camera, name, default)


def _manager_running(manager: Any) -> bool:
    return bool(getattr(manager, "running", False))


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    host = host.strip("[]").lower()
    return host == "localhost" or host == "::1" or host.startswith("127.")


def _encode_jpeg(frame: Any, quality: int) -> bytes | None:
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return None
    return buffer.tobytes()


def _frame_identity_overlay_enabled(state: Any) -> bool:
    config = getattr(state, "config", None)
    debug = getattr(config, "debug", None)
    if debug is not None and hasattr(debug, "frame_identity_overlay"):
        return bool(getattr(debug, "frame_identity_overlay", False))
    dashboard = getattr(config, "dashboard", None)
    return bool(getattr(dashboard, "frame_identity_overlay", False))


def _draw_frame_identity_overlay(frame: Any, identity: FrameIdentity | None) -> Any:
    if identity is None:
        return frame
    lines = [
        f"cam={identity.camera_id}",
        f"frame={identity.frame_index}",
        f"src={identity.runtime_source_hash}",
        f"cap={identity.capture_wall_ts:.3f}",
        f"pipe={identity.pipeline_ingest_ts:.3f}"
        if identity.pipeline_ingest_ts is not None
        else "pipe=-",
    ]
    overlay = frame.copy()
    x, y = 12, 24
    line_h = 22
    width = max(260, max(len(line) for line in lines) * 10)
    height = line_h * len(lines) + 12
    cv2.rectangle(overlay, (6, 6), (6 + width, 6 + height), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
    for idx, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x, y + idx * line_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return frame


def _frame_identity_headers(identity: FrameIdentity | None) -> dict[str, str]:
    if identity is None:
        return {}
    headers = {
        "X-Argus-Camera-Id": identity.camera_id,
        "X-Argus-Frame-Index": str(identity.frame_index),
        "X-Argus-Capture-Ts": f"{identity.capture_wall_ts:.6f}",
        "X-Argus-Runtime-Source-Hash": identity.runtime_source_hash,
    }
    if identity.pipeline_ingest_ts is not None:
        headers["X-Argus-Pipeline-Ts"] = f"{identity.pipeline_ingest_ts:.6f}"
    if identity.snapshot_id:
        headers["X-Argus-Snapshot-Id"] = identity.snapshot_id
    if identity.stream_id:
        headers["X-Argus-Stream-Id"] = identity.stream_id
    return headers


def _usb_probe_backend() -> int | None:
    """Select the platform-appropriate OpenCV backend for USB device probing."""
    if sys.platform.startswith("win"):
        return getattr(cv2, "CAP_DSHOW", None)
    return getattr(cv2, "CAP_V4L2", None)


def _open_probe_capture(
    source: str | int,
    protocol: str | None,
    timeout_ms: int,
):
    """Open a VideoCapture for probing with platform backend and timeout params."""
    usb_backend = _usb_probe_backend()
    timeout_params: list[int] = []
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        timeout_params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms])
    if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
        timeout_params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms])

    def _open_usb(usb_src: str | int):
        if usb_backend is not None:
            return cv2.VideoCapture(usb_src, usb_backend)
        return cv2.VideoCapture(usb_src)

    if protocol == "usb":
        if isinstance(source, int):
            usb_source: str | int = source
        else:
            text = str(source).strip()
            usb_source = int(text) if text.isdigit() else text
        return _open_usb(usb_source)

    if protocol == "rtsp":
        ffmpeg_backend = getattr(cv2, "CAP_FFMPEG", None)
        if ffmpeg_backend is not None and timeout_params:
            try:
                return cv2.VideoCapture(str(source), ffmpeg_backend, timeout_params)
            except TypeError:
                pass
        return cv2.VideoCapture(str(source))

    if protocol in {"file", "event"}:
        return cv2.VideoCapture(str(source))

    if isinstance(source, int):
        return _open_usb(source)

    source_text = str(source).strip()
    if source_text.isdigit():
        return _open_usb(int(source_text))
    if source_text.startswith("/dev/video"):
        return _open_usb(source_text)
    return cv2.VideoCapture(str(source))


_GVCP_PORT = 3956
# GigE Vision Control Protocol DISCOVERY_CMD (flags=0x01, cmd=0x0002, len=0, req_id=1)
_GVCP_DISCOVERY_CMD = b"\x42\x01\x00\x02\x00\x00\x00\x01"
_GVCP_DISCOVERY_ACK_CMD = b"\x00\x03"


def _probe_gige_blocking(
    source: str | int,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Validate GigE camera IPv4 address and probe reachability without cv2.VideoCapture."""
    import threading

    start = time.monotonic()
    raw = str(source).strip()
    try:
        ip = str(ipaddress.IPv4Address(raw))
    except ValueError:
        return {
            "ok": False,
            "protocol": "gige",
            "error": "invalid_gige_ip",
            "detail": "GigE 摄像头地址必须是有效的 IPv4 地址",
            "latency_ms": round((time.monotonic() - start) * 1000, 1),
        }

    from argus.capture import gige_capture as _gige_mod

    mvs_available = bool(getattr(_gige_mod, "_MVS_AVAILABLE", False))
    result: dict[str, Any] = {
        "ok": False,
        "protocol": "gige",
        "mvs_sdk_available": mvs_available,
    }

    def _worker() -> None:
        if mvs_available:
            try:
                device_list = _gige_mod.MV_CC_DEVICE_INFO_LIST()
                ret = _gige_mod.MvCamera.MV_CC_EnumDevices(
                    _gige_mod._TLTYPE_GIGE, device_list,
                )
                if ret != 0:
                    result["error"] = f"mvs_enum_failed:0x{ret:08x}"
                    return
                target_ip = _gige_mod._ip_to_int(ip)
                for idx in range(device_list.nDeviceNum):
                    dev = _gige_mod.cast(
                        device_list.pDeviceInfo[idx],
                        _gige_mod.POINTER(_gige_mod.MV_CC_DEVICE_INFO),
                    ).contents
                    if dev.nTLayerType == _gige_mod._TLTYPE_GIGE:
                        gige_info = _gige_mod.cast(
                            _gige_mod.byref(dev.SpecialInfo),
                            _gige_mod.POINTER(_gige_mod.MV_GIGE_DEVICE_INFO),
                        ).contents
                        if gige_info.nCurrentIp == target_ip:
                            result["ok"] = True
                            result["source"] = "mvs_enum"
                            return
                result["error"] = "gige_device_not_found"
                result["detail"] = f"未在 GigE 网络中发现设备 {ip}"
                return
            except Exception as exc:  # noqa: BLE001
                result["error"] = f"{type(exc).__name__}: {exc}"
                return

        # Without MVS SDK, send a bounded GVCP UDP discovery probe to port 3956.
        probe_timeout = min(max(float(timeout), 0.2), 1.5)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.settimeout(probe_timeout)
            sock.sendto(_GVCP_DISCOVERY_CMD, (ip, _GVCP_PORT))
            payload, _addr = sock.recvfrom(1024)
            if len(payload) >= 8 and payload[2:4] == _GVCP_DISCOVERY_ACK_CMD:
                result["ok"] = True
                result["source"] = "gvcp_discovery"
                result["detail"] = "GigE 设备响应 GVCP 探测（本机未安装 MVS SDK）"
            else:
                result["error"] = "gige_unexpected_response"
                result["detail"] = f"GigE 设备 {ip}:{_GVCP_PORT} 返回非 GVCP 响应"
        except (socket.timeout, TimeoutError):
            result["error"] = "gige_unreachable"
            result["detail"] = f"GigE 设备 {ip}:{_GVCP_PORT} 无响应（且本机未安装 MVS SDK）"
        except OSError as exc:
            result["error"] = "gige_unreachable"
            result["detail"] = f"GigE 设备 {ip}:{_GVCP_PORT} 不可达: {exc}"
        finally:
            sock.close()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        result.setdefault("error", "timeout")
    result["latency_ms"] = round((time.monotonic() - start) * 1000, 1)
    return result


def probe_source_blocking(
    source: str | int,
    timeout: float = 5.0,
    protocol: str | None = None,
) -> dict[str, Any]:
    """Open a video source with a hard timeout and grab one frame."""
    import threading

    if protocol == "gige":
        return _probe_gige_blocking(source, timeout=timeout)

    result: dict[str, Any] = {"ok": False}
    start = time.monotonic()
    timeout_ms = max(500, int(timeout * 1000))

    def _worker() -> None:
        cap = None
        try:
            cap = _open_probe_capture(source, protocol, timeout_ms)
            if not cap.isOpened():
                result["error"] = "open_failed"
                return
            ok, frame = cap.read()
            if not ok or frame is None:
                result["error"] = "no_frame"
                return
            result["ok"] = True
            result["resolution"] = [int(frame.shape[1]), int(frame.shape[0])]
        except Exception as exc:  # noqa: BLE001
            result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if cap is not None:
                cap.release()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        result.setdefault("error", "timeout")
    result["latency_ms"] = round((time.monotonic() - start) * 1000, 1)
    return result


class PreviewGateway:
    """Central access point for dashboard camera preview surfaces."""

    def __init__(
        self,
        state: Any,
        *,
        stream_executor: Executor | None = None,
        stream_semaphore: asyncio.Semaphore | None = None,
        max_stream_duration: float = 30 * 60,
        source_probe: SourceProbe = probe_source_blocking,
    ) -> None:
        self._state = state
        self._stream_executor = stream_executor
        self._stream_semaphore = stream_semaphore
        self._max_stream_duration = max_stream_duration
        self._source_probe = source_probe

    @classmethod
    def for_request(cls, request: Request, **kwargs: Any) -> PreviewGateway:
        return cls(request.app.state, **kwargs)

    def find_camera_config(self, camera_id: str) -> Any | None:
        """Find the persisted/original camera config for API responses."""
        app_config = getattr(self._state, "config", None)
        if app_config is not None:
            config = next(
                (
                    c
                    for c in getattr(app_config, "cameras", [])
                    if getattr(c, "camera_id", None) == camera_id
                ),
                None,
            )
            if config is not None:
                return config

        camera_manager = self.camera_manager
        if camera_manager is not None:
            get_config = getattr(camera_manager, "get_camera_config", None)
            if callable(get_config):
                config = get_config(camera_id)
                if config is not None and getattr(config, "camera_id", None) == camera_id:
                    return config
            config = next(
                (
                    c
                    for c in getattr(camera_manager, "_cameras", [])
                    if getattr(c, "camera_id", None) == camera_id
                ),
                None,
            )
            if config is not None:
                return config
        return None

    @property
    def camera_manager(self) -> Any | None:
        return getattr(self._state, "camera_manager", None)

    def stream_manager(self) -> Any | None:
        registry = self._stream_registry()
        if registry is not None:
            manager = getattr(registry, "manager", None)
            if manager is not None:
                return manager
        return getattr(self._state, "go2rtc", None)

    def stream_manager_running(self) -> bool:
        return _manager_running(self.stream_manager())

    def snapshot_response(self, camera_id: str, *, raw: bool = False) -> Response:
        """Return the latest camera frame as a raw JPEG response.

        When *raw* is True, prefer the unmasked raw frame (falling back to the
        latest processed/source frame when unavailable) so tools like
        ZoneEditor never render a post-mask blacked-out background.
        """
        camera_manager = self.camera_manager
        if camera_manager is None:
            return Response(status_code=503)

        frame = None
        identity = None
        if raw:
            get_raw_with_identity = getattr(
                camera_manager, "get_raw_frame_with_identity", None,
            )
            if callable(get_raw_with_identity):
                frame, identity = get_raw_with_identity(camera_id)
            else:
                get_raw = getattr(camera_manager, "get_raw_frame", None)
                if callable(get_raw):
                    frame = get_raw(camera_id)
                    get_identity = getattr(
                        camera_manager, "get_latest_frame_identity", None,
                    )
                    if callable(get_identity):
                        identity = get_identity(camera_id)

        if frame is None:
            get_latest = getattr(
                camera_manager, "get_latest_frame_with_identity", None,
            )
            if callable(get_latest):
                frame, identity = get_latest(camera_id)
            else:
                get_latest_frame = getattr(camera_manager, "get_latest_frame", None)
                if not callable(get_latest_frame):
                    return Response(status_code=503)
                frame = get_latest_frame(camera_id)
                identity = None
                get_identity = getattr(
                    camera_manager, "get_latest_frame_identity", None,
                )
                if callable(get_identity):
                    identity = get_identity(camera_id)
        if frame is None:
            return Response(status_code=404)

        snapshot_id = uuid.uuid4().hex
        record_snapshot = getattr(camera_manager, "record_snapshot_access", None)
        if callable(record_snapshot):
            recorded = record_snapshot(camera_id, snapshot_id)
            if recorded is not None:
                identity = recorded
        elif identity is not None:
            identity = identity.with_updates(snapshot_id=snapshot_id)

        if _frame_identity_overlay_enabled(self._state):
            frame = _draw_frame_identity_overlay(frame, identity)

        jpeg = _encode_jpeg(frame, 70)
        if jpeg is None:
            return Response(status_code=503)
        headers = {
            "Cache-Control": "no-cache, no-store",
            **_frame_identity_headers(identity),
        }
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers=headers,
        )

    def latest_frame_stream_response(self, request: Request, camera_id: str) -> Response:
        """Return an MJPEG stream of the latest frames for a camera."""
        camera_manager = self.camera_manager
        if camera_manager is None:
            return Response(status_code=503)

        def _grab() -> bytes | None:
            frame = camera_manager.get_latest_frame(camera_id)
            if frame is None:
                return None
            record_preview = getattr(camera_manager, "record_preview_stream_access", None)
            if callable(record_preview):
                record_preview(camera_id)
            return _encode_jpeg(frame, 60)

        return self._mjpeg_response(request, _grab)

    def heatmap_stream_response(self, request: Request, camera_id: str) -> Response:
        """Return an MJPEG stream with anomaly heatmap overlay."""
        camera_manager = self.camera_manager
        if camera_manager is None:
            return Response(status_code=503)

        def _grab() -> bytes | None:
            import numpy as np

            frame = camera_manager.get_latest_frame(camera_id)
            if frame is None:
                return None
            anomaly_map = camera_manager.get_latest_anomaly_map(camera_id)
            if anomaly_map is not None:
                h, w = frame.shape[:2]
                heatmap = cv2.resize(anomaly_map, (w, h))
                heatmap_u8 = np.clip(heatmap * 255, 0, 255).astype(np.uint8)
                heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
                mask = heatmap > 0.3
                if mask.any():
                    mask_3ch = np.stack([mask] * 3, axis=-1)
                    frame = np.where(
                        mask_3ch,
                        cv2.addWeighted(frame, 0.6, heatmap_color, 0.4, 0),
                        frame,
                    )
            return _encode_jpeg(frame, 60)

        return self._mjpeg_response(request, _grab)

    def streaming_info(self, request: Request, camera: Any) -> dict[str, Any]:
        """Return same-origin browser streaming URLs for a camera.

        The go2rtc API port is deliberately never exposed to browsers.  Both
        WebRTC and MSE signalling flow through ``/ws/stream`` where the normal
        Argus session and camera-read RBAC checks are applied.
        """
        camera_id = str(_camera_attr(camera, "camera_id", ""))
        fallback = f"/api/cameras/{camera_id}/stream"
        target = self.resolve_proxy_target(camera)
        if target is None:
            return {
                "camera_id": camera_id,
                "go2rtc": False,
                "fallback": fallback,
            }
        return self._same_origin_streaming_info(request, camera_id, fallback)

    def resolve_proxy_target(self, camera: Any) -> Go2RTCProxyTarget | None:
        """Resolve a camera to a server-side-only go2rtc proxy target."""
        camera_id = str(_camera_attr(camera, "camera_id", ""))
        resolution = self.ensure_stream_registered(camera)
        if resolution is not None and getattr(resolution, "go2rtc_managed", False):
            manager = self.stream_manager()
            api_port = getattr(manager, "api_port", None)
            if api_port is None:
                return None
            return Go2RTCProxyTarget(
                camera_id=camera_id,
                stream_name=str(getattr(resolution, "stream_name", None) or camera_id),
                api_port=int(api_port),
            )
        return self._external_go2rtc_proxy_target(camera, camera_id)

    def ensure_stream_registered(self, camera: Any) -> Any | None:
        """Register a camera stream through StreamRegistry or legacy go2rtc."""
        registry = self._stream_registry()
        if registry is not None:
            manager = getattr(registry, "manager", None)
            if manager is None:
                manager = getattr(self._state, "go2rtc", None)
            if not _manager_running(manager):
                return None
            ensure_registered = getattr(registry, "ensure_registered", None)
            if callable(ensure_registered):
                try:
                    return ensure_registered(camera, start_if_needed=False)
                except Exception:
                    logger.warning("preview.registry_register_failed", exc_info=True)
                    return None

        go2rtc = getattr(self._state, "go2rtc", None)
        if go2rtc is None or not _manager_running(go2rtc):
            return None

        from argus.streaming.go2rtc_manager import register_go2rtc_stream

        try:
            return register_go2rtc_stream(go2rtc, camera)
        except Exception:
            logger.warning("preview.go2rtc_register_failed", exc_info=True)
            return None

    def list_registered_streams(self) -> tuple[bool, dict[str, Any]]:
        manager = self.stream_manager()
        if manager is None or not _manager_running(manager):
            return False, {}
        list_streams = getattr(manager, "list_streams", None)
        if not callable(list_streams):
            return False, {}
        try:
            return True, list_streams()
        except Exception:
            logger.warning("preview.list_streams_failed", exc_info=True)
            return False, {}

    def probe_running_camera_connection(self, camera_id: str) -> dict[str, Any] | None:
        """Probe a running camera using its latest pipeline frame."""
        camera_manager = self.camera_manager
        if camera_manager is None:
            return None
        get_status = getattr(camera_manager, "get_status", None)
        if not callable(get_status):
            return None
        try:
            status = next(
                (
                    s
                    for s in get_status()
                    if getattr(s, "camera_id", None) == camera_id
                    and getattr(s, "running", False)
                ),
                None,
            )
        except Exception:
            return None
        if status is None:
            return None

        frame = None
        get_latest_frame = getattr(camera_manager, "get_latest_frame", None)
        if callable(get_latest_frame):
            frame = get_latest_frame(camera_id)
        if frame is not None:
            return {
                "ok": True,
                "latency_ms": 0.0,
                "resolution": [int(frame.shape[1]), int(frame.shape[0])],
                "source": "running_pipeline",
            }
        connected = bool(getattr(status, "connected", False))
        return {
            "ok": connected,
            "latency_ms": 0.0,
            "error": None if connected else "no_latest_frame",
            "source": "running_pipeline",
        }

    async def probe_source(
        self,
        source: str | int,
        timeout: float = 5.0,
        protocol: str | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self._source_probe, source, timeout, protocol)

    def _mjpeg_response(
        self,
        request: Request,
        grab_fn: Callable[[], bytes | None],
    ) -> Response:
        if self._stream_executor is None or self._stream_semaphore is None:
            return Response(status_code=503, content="Streaming resources unavailable")
        if self._stream_semaphore.locked():
            return Response(status_code=503, content="Too many active streams")

        async def _generate():
            loop = asyncio.get_running_loop()
            async with self._stream_semaphore:
                start = time.monotonic()
                try:
                    while True:
                        if await request.is_disconnected():
                            break
                        if time.monotonic() - start > self._max_stream_duration:
                            break
                        jpeg = await loop.run_in_executor(self._stream_executor, grab_fn)
                        if jpeg is not None:
                            yield (
                                b"--frame\r\n"
                                b"Content-Type: image/jpeg\r\n\r\n"
                                + jpeg
                                + b"\r\n"
                            )
                        await asyncio.sleep(0.2)
                except asyncio.CancelledError:
                    pass

        return StreamingResponse(
            _generate(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    def _stream_registry(self) -> Any | None:
        return getattr(self._state, "stream_registry", None)

    def _external_go2rtc_proxy_target(
        self,
        camera: Any,
        camera_id: str,
    ) -> Go2RTCProxyTarget | None:
        """Resolve an already-running local go2rtc stream for proxying.

        Some deployments run go2rtc outside Argus because the generated
        ``ffmpeg:device`` source is not compatible with the host ffmpeg.  If the
        camera source already points at the local go2rtc RTSP listener, the
        server may proxy its signalling without exposing the go2rtc API port.
        """
        dashboard = getattr(getattr(self._state, "config", None), "dashboard", None)
        api_port = int(getattr(dashboard, "go2rtc_api_port", 1984))
        rtsp_port = int(getattr(dashboard, "go2rtc_rtsp_port", 8554))

        source = str(_camera_attr(camera, "source", "") or "")
        parsed = urlparse(source)
        if parsed.scheme.lower() != "rtsp":
            return None
        if not _is_loopback_host(parsed.hostname):
            return None
        if parsed.port is not None and parsed.port != rtsp_port:
            return None

        stream_name = (
            _camera_attr(camera, "stream_name", None)
            or parsed.path.strip("/")
            or camera_id
        )
        if not stream_name:
            return None
        return Go2RTCProxyTarget(
            camera_id=camera_id,
            stream_name=str(stream_name),
            api_port=api_port,
        )

    @staticmethod
    def _same_origin_streaming_info(
        request: Request,
        camera_id: str,
        fallback: str,
    ) -> dict[str, Any]:
        ws_scheme = "wss" if request.url.scheme == "https" else "ws"
        host = request.headers.get("host", "").strip() or request.url.netloc
        camera_path = quote(camera_id, safe="")
        ws_base = f"{ws_scheme}://{host}/ws/stream/{camera_path}"
        return {
            "camera_id": camera_id,
            "go2rtc": True,
            "webrtc_ws": f"{ws_base}?mode=webrtc",
            "mse_ws": f"{ws_base}?mode=mse",
            "fallback": fallback,
        }
