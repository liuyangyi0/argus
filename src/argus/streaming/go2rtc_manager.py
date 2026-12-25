"""go2rtc process lifecycle manager and HTTP API client.

go2rtc is a standalone streaming proxy that converts RTSP camera feeds
into browser-friendly formats (WebRTC, MSE, HLS, MJPEG) with hardware
codec pass-through and sub-second latency.

This module manages go2rtc as a child process and provides a thin Python
client for its REST API so that Argus can dynamically register / remove
camera streams at runtime.

Ref: https://github.com/AlexxIT/go2rtc
"""

from __future__ import annotations

import atexit
import json
import platform
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
import structlog

logger = structlog.get_logger()


@dataclass(frozen=True)
class CameraSourceResolution:
    """Resolved camera source split between persisted config and runtime input."""

    camera_id: str
    original_source: str
    original_protocol: str
    runtime_source: str
    runtime_protocol: str
    stream_name: str
    go2rtc_managed: bool

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

_DEFAULT_API_PORT = 1984
_DEFAULT_RTSP_PORT = 8554
_DEFAULT_WEBRTC_PORT = 8555
_HEALTH_POLL_INTERVAL = 0.5  # seconds
_HEALTH_POLL_TIMEOUT = 10  # seconds


def _normalise_usb_pixel_format(pixel_format: str | None) -> str | None:
    if not pixel_format:
        return None
    fmt = pixel_format.strip().lower()
    if fmt in {"auto", ""}:
        return None
    if fmt in {"mjpeg", "mjpg"}:
        return "mjpeg"
    if fmt in {"yuy2", "yuyv422"}:
        return "yuyv422"
    return fmt


def usb_to_go2rtc_source(
    device_index: str | int,
    *,
    device_name: str | None = None,
    device_id: str | None = None,
    resolution: tuple[int, int] | list[int] | None = None,
    fps: int | float | None = None,
    pixel_format: str | None = None,
    video_codec: str = "h264",
) -> str:
    """Convert a USB camera device index to a go2rtc ffmpeg source URL.

    go2rtc supports USB cameras via its built-in FFmpeg integration:
      ``ffmpeg:device?video=<index>&video_size=<WxH>&framerate=<fps>#video=h264``

    This avoids the legacy MJPEG fallback path (which creates long-lived
    HTTP connections that exhaust the browser's per-origin connection limit).

    Ref: https://github.com/AlexxIT/go2rtc/issues/159
    """
    source_text = str(device_index)
    if platform.system() != "Windows":
        if source_text.startswith("/dev/"):
            selector = source_text
        elif source_text.isdigit():
            selector = f"/dev/video{source_text}"
        else:
            selector = source_text
    else:
        selector = device_id or device_name or device_index
    try:
        video_value: str | int = int(selector)
    except (TypeError, ValueError):
        video_value = str(selector)

    query: dict[str, str | int] = {"video": video_value}
    fmt = _normalise_usb_pixel_format(pixel_format)
    if fmt:
        query["input_format"] = fmt
    if resolution is not None:
        width, height = int(resolution[0]), int(resolution[1])
        if width > 0 and height > 0:
            query["video_size"] = f"{width}x{height}"
    if fps is not None:
        fps_value = float(fps)
        if fps_value > 0:
            query["framerate"] = int(fps_value) if fps_value.is_integer() else fps_value

    return f"ffmpeg:device?{urlencode(query)}#video={video_codec}"


def gige_to_go2rtc_source(script_path: str) -> str:
    """Convert a GigE camera capture script path to a go2rtc exec source.

    The script captures from the GigE camera (via GStreamer aravissrc or
    Hikrobot MVS SDK), encodes to H.264, and pushes back to go2rtc via
    RTSP using the ``{output}`` placeholder URL.

    exec sources with ``{output}`` use go2rtc's RTSP pushback mode:
    go2rtc passes a temporary RTSP URL as ``$1`` to the script, and the
    script pushes encoded video back to that URL.
    """
    return (
        f"exec:{script_path} {{output}}"
        f"#killsignal=sigkill#video=h264#starttimeout=30"
    )


def _find_go2rtc_binary() -> Path | None:
    """Locate the go2rtc binary on the system.

    Search order:
    1. ``bin/go2rtc`` relative to the project root
    2. ``go2rtc`` on ``$PATH``
    """
    # Project-local binary
    project_root = Path(__file__).resolve().parents[3]  # src/argus/streaming -> project root
    suffix = ".exe" if platform.system() == "Windows" else ""
    local_bin = project_root / "bin" / f"go2rtc{suffix}"
    if local_bin.is_file():
        return local_bin

    # System PATH
    found = shutil.which(f"go2rtc{suffix}")
    if found:
        return Path(found)

    return None


class Go2RTCManager:
    """Manages the go2rtc child process and exposes its REST API.

    Parameters
    ----------
    api_port:
        HTTP API / WebRTC signalling port (default 1984).
    rtsp_port:
        RTSP listener port (default 8554).
    webrtc_port:
        WebRTC ICE/UDP port (default 8555).
    webrtc_listen_host:
        IPv4 binding for WebRTC ICE media.  API and RTSP remain loopback-only.
    binary_path:
        Explicit path to the go2rtc executable.  When *None* the manager
        searches ``bin/`` and ``$PATH``.
    config_dir:
        Directory where the generated ``go2rtc.yaml`` will be written.
        Defaults to a temporary directory.
    """

    def __init__(
        self,
        *,
        api_port: int = _DEFAULT_API_PORT,
        rtsp_port: int = _DEFAULT_RTSP_PORT,
        webrtc_port: int = _DEFAULT_WEBRTC_PORT,
        webrtc_listen_host: str = "0.0.0.0",
        binary_path: str | Path | None = None,
        config_dir: str | Path | None = None,
        replace_stale_process: bool = False,
    ) -> None:
        self.api_port = api_port
        self.rtsp_port = rtsp_port
        self.webrtc_port = webrtc_port
        self.webrtc_listen_host = webrtc_listen_host
        self._base_url = f"http://127.0.0.1:{api_port}"

        if binary_path:
            self._binary = Path(binary_path)
        else:
            self._binary = _find_go2rtc_binary()

        if config_dir:
            self._config_dir = Path(config_dir)
        else:
            self._config_dir = Path(tempfile.mkdtemp(prefix="go2rtc_"))
        self._config_dir.mkdir(parents=True, exist_ok=True)

        self._process: subprocess.Popen | None = None
        self._stdout_thread: threading.Thread | None = None
        self._auto_config_dir = config_dir is None  # track for cleanup
        self._replace_stale_process = replace_stale_process
        self._http_lock = threading.RLock()
        self._http = httpx.Client(base_url=self._base_url, timeout=5.0)

        # Safety net: ensure cleanup even on unexpected interpreter shutdown
        atexit.register(self.close)

    def _get_http_lock(self) -> threading.RLock:
        lock = getattr(self, "_http_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._http_lock = lock
        return lock

    # ------------------------------------------------------------------
    # Config generation
    # ------------------------------------------------------------------

    def _write_config(self, streams: dict[str, str | list[str]] | None = None) -> Path:
        """Write a minimal ``go2rtc.json`` and return its path."""
        cfg: dict[str, Any] = {
            "api": {
                "listen": f"127.0.0.1:{self.api_port}",
                "origin": "http://127.0.0.1",
            },
            "rtsp": {
                "listen": f"127.0.0.1:{self.rtsp_port}",
            },
            "webrtc": {
                "listen": f"{self.webrtc_listen_host}:{self.webrtc_port}",
            },
        }
        if streams:
            # go2rtc expects stream sources as arrays in JSON config.
            cfg["streams"] = {
                k: v if isinstance(v, list) else [v]
                for k, v in streams.items()
            }

        self._config_dir.mkdir(parents=True, exist_ok=True)
        config_path = self._config_dir / "go2rtc.json"
        config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        logger.info(
            "go2rtc.config_written",
            path=str(config_path),
            stream_count=len(streams or {}),
        )
        return config_path

    # ------------------------------------------------------------------
    # Process lifecycle
    # ------------------------------------------------------------------

    def _kill_stale_process(self) -> None:
        """Kill any orphaned go2rtc still occupying our API port."""
        try:
            with self._get_http_lock():
                resp = self._http.get("/api", timeout=2)
            if not self._replace_stale_process:
                raise RuntimeError(
                    "go2rtc API port "
                    f"{self.api_port} is already in use; refusing to terminate "
                    "an unowned process"
                )
            if resp.status_code == 200:
                logger.warning("go2rtc.killing_stale", port=self.api_port)
                # Try graceful exit via API first
                try:
                    with self._get_http_lock():
                        self._http.post("/api/exit", timeout=2)
                except Exception:
                    logger.debug("go2rtc.graceful_exit_failed", exc_info=True)
                time.sleep(1)
                # If still alive, find and kill by port (Windows)
                if platform.system() == "Windows":
                    try:
                        result = subprocess.run(
                            ["netstat", "-ano"],
                            capture_output=True, text=True, timeout=5,
                        )
                        port_suffix = f":{self.api_port}"
                        for line in result.stdout.splitlines():
                            parts = line.split()
                            if (
                                len(parts) >= 5
                                and "LISTENING" in parts
                                and parts[1].endswith(port_suffix)
                                and parts[-1].isdigit()
                            ):
                                pid = parts[-1]
                                subprocess.run(
                                    ["taskkill", "/F", "/PID", pid],
                                    capture_output=True, timeout=5,
                                )
                                logger.info("go2rtc.stale_killed", pid=pid)
                                break
                    except Exception as exc:
                        logger.warning("go2rtc.stale_kill_failed", error=str(exc))
                else:
                    # Unix: use fuser or lsof
                    try:
                        subprocess.run(
                            ["fuser", "-k", f"{self.api_port}/tcp"],
                            capture_output=True, timeout=5,
                        )
                    except Exception:
                        logger.debug("go2rtc.unix_fuser_kill_failed", exc_info=True)
                time.sleep(0.5)
            else:
                raise RuntimeError(
                    f"port {self.api_port} is occupied by an unknown HTTP service"
                )
        except (httpx.ConnectError, httpx.ReadTimeout, httpx.ConnectTimeout, httpx.TimeoutException):
            pass  # No stale process — port is free

    def start(self, initial_streams: dict[str, str] | None = None) -> None:
        """Start the go2rtc process.

        Parameters
        ----------
        initial_streams:
            Mapping of ``{stream_name: source_url}`` to pre-register.
            Example: ``{"cam_01": "rtsp://192.0.2.10:554/stream1"}``
        """
        if self._process and self._process.poll() is None:
            logger.warning("go2rtc.already_running", pid=self._process.pid)
            return

        # Re-create HTTP client and config dir if closed (e.g. after close() or crash)
        with self._get_http_lock():
            if self._http.is_closed:
                self._http = httpx.Client(base_url=self._base_url, timeout=5.0)
                self._closed = False
        self._config_dir.mkdir(parents=True, exist_ok=True)

        # Kill orphaned go2rtc from a previous run that wasn't cleaned up
        self._kill_stale_process()

        if self._binary is None:
            logger.error(
                "go2rtc.binary_not_found",
                hint="Download from https://github.com/AlexxIT/go2rtc/releases "
                     "and place in bin/ or add to PATH",
            )
            raise FileNotFoundError(
                "go2rtc binary not found.  Download from "
                "https://github.com/AlexxIT/go2rtc/releases and place in bin/"
            )

        config_path = self._write_config(initial_streams)

        cmd = [str(self._binary), "-config", str(config_path)]
        logger.info("go2rtc.starting", cmd=cmd)

        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            # Drain stdout in a background thread to prevent pipe buffer deadlock
            self._stdout_thread = threading.Thread(
                target=self._drain_stdout, daemon=True, name="go2rtc-stdout",
            )
            self._stdout_thread.start()

            # Wait for the API and RTSP listener to become reachable. Any
            # failure must reap the exact child we just spawned.
            self._wait_for_ready()
        except BaseException:
            logger.error("go2rtc.start_cleanup", pid=self._process.pid, exc_info=True)
            self.stop()
            raise
        logger.info("go2rtc.started", pid=self._process.pid, api_port=self.api_port)

    def stop(self) -> None:
        """Stop the go2rtc process gracefully."""
        proc = self._process
        if proc is not None:
            if proc.poll() is not None:
                logger.info("go2rtc.already_stopped", returncode=proc.returncode)
            else:
                logger.info("go2rtc.stopping", pid=proc.pid)
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    logger.warning("go2rtc.force_kill", pid=proc.pid)
                    proc.kill()
                    proc.wait(timeout=3)
                logger.info("go2rtc.stopped")

            stdout = getattr(proc, "stdout", None)
            if stdout is not None and hasattr(stdout, "close"):
                try:
                    stdout.close()
                except Exception:
                    logger.debug("go2rtc.stdout_close_failed", exc_info=True)
            self._process = None

        stdout_thread = self._stdout_thread
        if (
            stdout_thread is not None
            and stdout_thread.is_alive()
            and stdout_thread is not threading.current_thread()
        ):
            stdout_thread.join(timeout=2.0)
        self._stdout_thread = None

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def _wait_for_ready(self) -> None:
        """Poll the health endpoint until go2rtc is responsive."""
        deadline = time.monotonic() + _HEALTH_POLL_TIMEOUT
        while time.monotonic() < deadline:
            proc = getattr(self, "_process", None)
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(
                    f"go2rtc exited prematurely with code {proc.returncode}"
                )
            try:
                with self._get_http_lock():
                    resp = self._http.get("/api")
                if resp.status_code == 200:
                    break
            except (
                httpx.ConnectError,
                httpx.ConnectTimeout,
                httpx.ReadTimeout,
                httpx.RemoteProtocolError,
                httpx.TimeoutException,
            ):
                pass
            time.sleep(_HEALTH_POLL_INTERVAL)
        else:
            raise TimeoutError(
                f"go2rtc API did not become ready within {_HEALTH_POLL_TIMEOUT}s"
            )

        self._wait_for_tcp_listener(
            "rtsp",
            self.rtsp_port,
            deadline,
            process=getattr(self, "_process", None),
        )

    @staticmethod
    def _wait_for_tcp_listener(
        label: str,
        port: int,
        deadline: float,
        *,
        process: subprocess.Popen | None = None,
    ) -> None:
        """Wait until a local go2rtc TCP listener is accepting connections."""
        if port <= 0:
            return

        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if process is not None and process.poll() is not None:
                raise RuntimeError(
                    f"go2rtc exited prematurely with code {process.returncode}"
                )
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                    return
            except OSError as exc:
                last_error = exc
                time.sleep(_HEALTH_POLL_INTERVAL)

        suffix = f": {last_error}" if last_error else ""
        raise TimeoutError(
            f"go2rtc {label} listener on port {port} did not become ready "
            f"within {_HEALTH_POLL_TIMEOUT}s{suffix}"
        )

    # ------------------------------------------------------------------
    # Stream management via REST API
    # ------------------------------------------------------------------

    def register_camera(
        self, camera_id: str, source: str, protocol: str,
    ) -> str | None:
        """Register a camera and return the RTSP re-stream URL.

        Handles protocol dispatch (RTSP pass-through, USB→ffmpeg conversion).
        Returns the ``rtsp://`` URL that the pipeline should read from,
        or ``None`` if the protocol is unsupported or registration fails.
        """
        if protocol == "rtsp":
            go2rtc_source = source
        elif protocol == "usb":
            go2rtc_source = usb_to_go2rtc_source(source)
        elif protocol == "gige":
            # GigE exec sources are pre-registered in the initial config
            # file (go2rtc rejects exec sources added via REST API).
            return f"rtsp://127.0.0.1:{self.rtsp_port}/{camera_id}"
        else:
            return None
        try:
            self.add_stream(camera_id, go2rtc_source)
        except Exception:
            logger.warning("go2rtc.register_failed", camera_id=camera_id)
            return None
        return f"rtsp://127.0.0.1:{self.rtsp_port}/{camera_id}"

    def add_stream(self, name: str, source: str) -> None:
        """Register a new stream source (e.g. RTSP URL).

        Parameters
        ----------
        name:
            Logical stream name (usually ``camera_id``).
        source:
            Source URL, e.g. ``rtsp://192.0.2.10:554/stream1``.
        """
        with self._get_http_lock():
            resp = self._http.put(
                "/api/streams",
                params={"name": name, "src": source},
            )
        resp.raise_for_status()
        logger.info("go2rtc.stream_added", name=name, source=source)

    def remove_stream(self, name: str) -> None:
        """Remove a stream by name."""
        with self._get_http_lock():
            resp = self._http.delete("/api/streams", params={"name": name})
        resp.raise_for_status()
        logger.info("go2rtc.stream_removed", name=name)

    def list_streams(self) -> dict[str, Any]:
        """Return all registered streams and their state."""
        with self._get_http_lock():
            resp = self._http.get("/api/streams")
        resp.raise_for_status()
        return resp.json()

    # ------------------------------------------------------------------
    # URL helpers for the frontend
    # ------------------------------------------------------------------

    def webrtc_url(self, stream_name: str) -> str:
        """Return the WebRTC signalling URL for a stream."""
        return f"{self._base_url}/api/ws?src={stream_name}"

    def mse_url(self, stream_name: str) -> str:
        """Return the MSE (Media Source Extensions) URL for a stream."""
        return f"{self._base_url}/api/ws?src={stream_name}&mode=mse"

    def hls_url(self, stream_name: str) -> str:
        """Return the HLS playlist URL for a stream."""
        return f"{self._base_url}/api/stream.m3u8?src={stream_name}"

    def mjpeg_url(self, stream_name: str) -> str:
        """Return the MJPEG fallback URL for a stream."""
        return f"{self._base_url}/api/frame.jpeg?src={stream_name}"

    def stream_html_url(self, stream_name: str) -> str:
        """Return the built-in player page URL (embeddable via iframe)."""
        return f"{self._base_url}/stream.html?src={stream_name}"

    # ------------------------------------------------------------------
    # Sync cameras from Argus config
    # ------------------------------------------------------------------

    def sync_cameras(self, cameras: list[dict[str, Any]]) -> None:
        """Register cameras from the Argus configuration with go2rtc.

        RTSP cameras are registered directly.  USB cameras are converted to
        go2rtc's ``ffmpeg:device`` source format.  Other protocols (e.g.
        ``file``) are skipped.

        Parameters
        ----------
        cameras:
            List of camera config dicts, each having at least
            ``camera_id``, ``source``, and ``protocol`` keys.
        """
        current = self.list_streams()
        registered = set(current.keys()) if current else set()

        for cam in cameras:
            cam_id = cam["camera_id"]
            if cam_id in registered:
                registered.discard(cam_id)
                continue
            self.register_camera(cam_id, cam["source"], cam.get("protocol", "rtsp"))

        # Remove stale streams that are no longer in the config
        for stale in registered:
            try:
                self.remove_stream(stale)
            except Exception:
                logger.warning("go2rtc.remove_stale_failed", name=stale)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _drain_stdout(self) -> None:
        """Read go2rtc stdout until EOF, forwarding lines to the logger."""
        proc = self._process
        stdout = getattr(proc, "stdout", None) if proc is not None else None
        if stdout is None:
            return
        try:
            for line in stdout:
                logger.debug("go2rtc.output", line=line.rstrip())
        except (ValueError, OSError):
            pass  # stdout closed

    _closed = False

    def close(self) -> None:
        """Stop the process and release HTTP resources (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self.stop()
        try:
            with self._get_http_lock():
                self._http.close()
        except Exception:
            logger.debug("go2rtc.http_client_close_failed", exc_info=True)
        # Clean up auto-created temp config directory
        if self._auto_config_dir and self._config_dir.exists():
            shutil.rmtree(self._config_dir, ignore_errors=True)
        # Unregister atexit handler to avoid double-cleanup
        try:
            atexit.unregister(self.close)
        except Exception:
            logger.debug("go2rtc.atexit_unregister_failed", exc_info=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            logger.debug("go2rtc.destructor_close_failed", exc_info=True)


# ---------------------------------------------------------------------------
# Camera source resolution
# ---------------------------------------------------------------------------


def _camera_attr(camera: Any, name: str, default: Any = None) -> Any:
    if isinstance(camera, dict):
        return camera.get(name, default)
    return getattr(camera, name, default)


def _gige_capture_script(camera: Any) -> str | None:
    gige = _camera_attr(camera, "gige")
    if isinstance(gige, dict):
        return gige.get("capture_script")
    return getattr(gige, "capture_script", None)


def _source_resolution(
    *,
    camera_id: str,
    source: str,
    protocol: str,
    rtsp_url: str | None,
) -> CameraSourceResolution:
    runtime_source = source
    runtime_protocol = protocol
    if protocol == "usb" and rtsp_url:
        runtime_source = rtsp_url
        runtime_protocol = "rtsp"

    return CameraSourceResolution(
        camera_id=camera_id,
        original_source=source,
        original_protocol=protocol,
        runtime_source=runtime_source,
        runtime_protocol=runtime_protocol,
        stream_name=camera_id,
        go2rtc_managed=rtsp_url is not None and protocol in {"rtsp", "usb", "gige"},
    )


def register_go2rtc_stream(
    manager: Go2RTCManager,
    camera: Any,
) -> CameraSourceResolution | None:
    """Register one camera stream without mutating the persisted config object."""
    registry = _manager_stream_registry(manager)
    return registry.ensure_registered(camera, start_if_needed=False)


def _gige_initial_streams(cameras: list) -> dict[str, str]:
    """Collect GigE exec sources that must be present in go2rtc's config file."""
    initial_streams: dict[str, str] = {}
    for cam in cameras:
        cam_id = str(_camera_attr(cam, "camera_id", "") or "")
        protocol = str(_camera_attr(cam, "protocol", None) or "rtsp")
        if not cam_id or protocol != "gige":
            continue
        script = _gige_capture_script(cam)
        if script:
            initial_streams[cam_id] = gige_to_go2rtc_source(script)
    return initial_streams


def _manager_stream_registry(manager: Go2RTCManager):
    """Return the manager-scoped desired stream registry."""
    from argus.streaming.stream_registry import StreamRegistry

    namespace = getattr(manager, "__dict__", None)
    registry = (
        namespace.get("_stream_registry")
        if isinstance(namespace, dict)
        else getattr(manager, "_stream_registry", None)
    )
    if not isinstance(registry, StreamRegistry):
        registry = StreamRegistry(manager)
        setattr(manager, "_stream_registry", registry)
    return registry


def register_go2rtc_streams(
    manager: Go2RTCManager,
    cameras: list,
) -> dict[str, CameraSourceResolution]:
    """Start go2rtc if needed and register camera streams without mutation."""
    registry = _manager_stream_registry(manager)
    registry.declare_plan(cameras)
    return registry.reconcile(start_if_needed=True)


def runtime_camera_config(camera: Any, resolution: CameraSourceResolution) -> Any:
    """Return a runtime camera config copy using the resolved capture source."""
    from argus.streaming.stream_registry import runtime_camera_config as _runtime_config

    return _runtime_config(camera, resolution)


def start_and_register_cameras(
    manager: Go2RTCManager,
    cameras: list,
) -> dict[str, CameraSourceResolution]:
    """Compatibility wrapper for the shared go2rtc bootstrap sequence.

    This no longer mutates ``CameraConfig.source`` or ``CameraConfig.protocol``.
    Call ``runtime_camera_config()`` with the returned resolution when a
    pipeline needs a go2rtc runtime source.
    """
    return register_go2rtc_streams(manager, cameras)
