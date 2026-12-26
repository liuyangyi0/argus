"""Regression tests for capture/streaming Phase 2 functional fixes (#22, #24)."""

from __future__ import annotations

import socket
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from argus.capture.manager import CameraManager, CameraStatus
from argus.config.loader import load_config, save_config
from argus.config.schema import AlertConfig, ArgusConfig, AuthConfig, CameraConfig, ZoneConfig
from argus.core.frame_identity import build_frame_identity
from argus.core.health import HealthMonitor
from argus.core.pipeline import PipelineMode
from argus.dashboard.app import create_app
from argus.dashboard.auth import create_session_token, hash_password
from argus.dashboard.routes import cameras as cameras_route
from argus.storage.database import Database
from argus.streaming import preview_gateway as gateway_mod


@pytest.fixture
def db(tmp_path: Path):
    database = Database(database_url=f"sqlite:///{(tmp_path / 'cap_stream.db').as_posix()}")
    database.initialize()
    yield database
    database.close()


def _make_manager(cameras: list[CameraConfig], **kwargs) -> CameraManager:
    return CameraManager(cameras=cameras, alert_config=AlertConfig(), **kwargs)


def _make_app(
    tmp_path: Path,
    db: Database,
    *,
    cameras: list[CameraConfig],
    camera_manager: object | None = None,
    config_path: Path | None = None,
    audit_logger: object | None = None,
):
    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir(exist_ok=True)
    baselines_dir = tmp_path / "baselines"
    baselines_dir.mkdir(exist_ok=True)
    models_dir = tmp_path / "models"
    models_dir.mkdir(exist_ok=True)

    config = ArgusConfig(
        node_id="cap-stream-node",
        cameras=cameras,
        auth=AuthConfig(enabled=True, api_token="cap-stream-token-123456"),
    )
    config.storage.alerts_dir = alerts_dir
    config.storage.baselines_dir = baselines_dir
    config.storage.models_dir = models_dir

    if config_path is not None:
        save_config(config, config_path)

    app = create_app(
        config=config,
        camera_manager=camera_manager,
        database=db,
        alerts_dir=str(alerts_dir),
    )
    if config_path is not None:
        app.state.config_path = config_path
    if audit_logger is not None:
        app.state.audit_logger = audit_logger
    return app, config


def _client_as(app, db: Database, username: str, role: str) -> TestClient:
    if db.get_user(username) is None:
        db.create_user(
            username=username,
            password_hash=hash_password("TestPass123!"),
            role=role,
            display_name=username,
        )
    token = create_session_token(
        username=username,
        role=role,
        secret=app.state.session_secret,
    )
    client = TestClient(app)
    client.cookies.set("argus_session", token)
    return client


def _decode_jpeg_mean(payload: bytes) -> float:
    arr = np.frombuffer(payload, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert img is not None
    return float(img.mean())


# ── #22: Zones on stopped / source_only cameras & unmasked raw snapshots ──


class TestZonesStoppedAndSourceOnly:
    def test_zones_crud_on_stopped_camera_persists_yaml(
        self, tmp_path: Path, db: Database,
    ):
        config_path = tmp_path / "argus.yaml"
        cam = CameraConfig(
            camera_id="cam_stopped",
            name="Stopped Cam",
            source="rtsp://192.0.2.10:554/stream",
            protocol="rtsp",
        )
        mgr = _make_manager([cam])
        app, _ = _make_app(
            tmp_path,
            db,
            cameras=[cam],
            camera_manager=mgr,
            config_path=config_path,
        )

        # Unauthenticated GET /api/zones/{camera_id} is blocked
        anon = TestClient(app)
        assert anon.get("/api/zones/cam_stopped").status_code in (401, 403)

        eng = _client_as(app, db, "eng_zone_stopped", "engineer")

        # Initial GET succeeds on stopped camera
        r_get = eng.get("/api/zones/cam_stopped")
        assert r_get.status_code == 200
        assert r_get.json()["data"]["zones"] == []

        # POST creates zone on stopped camera and persists to YAML
        r_post = eng.post(
            "/api/zones",
            json={
                "camera_id": "cam_stopped",
                "zone_id": "z_deck",
                "name": "Deck Area",
                "polygon": [[10, 10], [200, 10], [200, 200]],
                "zone_type": "include",
                "priority": "critical",
                "anomaly_threshold": 0.65,
            },
        )
        assert r_post.status_code == 200
        assert r_post.json()["data"]["zone_id"] == "z_deck"

        reloaded = load_config(config_path)
        assert len(reloaded.cameras[0].zones) == 1
        assert reloaded.cameras[0].zones[0].zone_id == "z_deck"
        assert reloaded.cameras[0].zones[0].name == "Deck Area"

        # GET reflects newly added zone
        r_get2 = eng.get("/api/zones/cam_stopped")
        assert r_get2.status_code == 200
        assert [z["zone_id"] for z in r_get2.json()["data"]["zones"]] == ["z_deck"]

        # PUT updates polygon while preserving name when omitted, persists to YAML
        r_put = eng.put(
            "/api/zones/cam_stopped",
            json=[
                {
                    "zone_id": "z_deck",
                    "zone_type": "exclude",
                    "vertices": [
                        {"x": 0, "y": 0},
                        {"x": 100, "y": 0},
                        {"x": 100, "y": 100},
                    ],
                },
            ],
        )
        assert r_put.status_code == 200
        reloaded2 = load_config(config_path)
        assert reloaded2.cameras[0].zones[0].name == "Deck Area"
        assert reloaded2.cameras[0].zones[0].zone_type == "exclude"

        # DELETE removes zone from stopped camera and YAML
        r_del = eng.delete("/api/zones/cam_stopped/z_deck")
        assert r_del.status_code == 200
        reloaded3 = load_config(config_path)
        assert reloaded3.cameras[0].zones == []

        # Unknown camera returns 404 across GET / POST / PUT / DELETE
        assert eng.get("/api/zones/cam_unknown").status_code == 404
        assert eng.post(
            "/api/zones",
            json={
                "camera_id": "cam_unknown",
                "zone_id": "z1",
                "name": "Missing",
                "polygon": [[0, 0], [10, 0], [10, 10]],
            },
        ).status_code == 404
        assert eng.put("/api/zones/cam_unknown", json=[]).status_code == 404
        assert eng.delete("/api/zones/cam_unknown/z1").status_code == 404

    def test_manager_zones_support_stopped_source_only_and_live_pipeline(self):
        cam_stopped = CameraConfig(camera_id="cam_stopped", name="S", source="0", protocol="usb")
        cam_src = CameraConfig(camera_id="cam_src", name="Src", source="1", protocol="usb")
        cam_live = CameraConfig(camera_id="cam_live", name="Live", source="2", protocol="usb")
        mgr = _make_manager([cam_stopped, cam_src, cam_live])

        # Source-only camera has an entry in _sources, no _pipelines
        mgr._sources["cam_src"] = SimpleNamespace(
            state=SimpleNamespace(running=True, connected=True),
        )

        # Running pipeline camera receives live push
        pushed: list[list[ZoneConfig]] = []

        class _LivePipeline:
            def __init__(self, cfg: CameraConfig):
                self.camera_config = cfg.model_copy(deep=True)

            def update_zones(self, zones: list[ZoneConfig]) -> None:
                self.camera_config.zones = list(zones)
                pushed.append(list(zones))

        live_pipe = _LivePipeline(cam_live)
        mgr._pipelines["cam_live"] = live_pipe

        zone = ZoneConfig(zone_id="z1", name="Zone 1", polygon=[(0, 0), (10, 0), (10, 10)])

        assert mgr.update_camera_zones("cam_stopped", [zone]) is True
        assert [z.zone_id for z in mgr.get_camera_zones_snapshot("cam_stopped")] == ["z1"]

        assert mgr.update_camera_zones("cam_src", [zone]) is True
        assert [z.zone_id for z in mgr.get_camera_zones_snapshot("cam_src")] == ["z1"]

        assert mgr.update_camera_zones("cam_live", [zone]) is True
        assert len(pushed) == 1
        assert [z.zone_id for z in pushed[0]] == ["z1"]
        assert [z.zone_id for z in cam_live.zones] == ["z1"]

        assert mgr.get_camera_zones_snapshot("cam_nope") is None
        assert mgr.update_camera_zones("cam_nope", [zone]) is False


class TestRawUnmaskedSnapshot:
    def test_camera_snapshot_raw_query_returns_unmasked_and_falls_back(
        self, tmp_path: Path, db: Database,
    ):
        masked_frame = np.zeros((32, 32, 3), dtype=np.uint8)
        raw_frame = np.full((32, 32, 3), 240, dtype=np.uint8)
        raw_state = {"frame": raw_frame}
        identity = build_frame_identity(
            camera_id="cam_01",
            source_declared="0",
            source_runtime="0",
            stream_id=None,
            frame_index=7,
            capture_wall_ts=1700000000.0,
        )

        class _SnapshotMgr:
            def get_latest_frame_with_identity(self, camera_id: str):
                if camera_id != "cam_01":
                    return None, None
                return masked_frame, identity

            def get_raw_frame_with_identity(self, camera_id: str):
                if camera_id != "cam_01":
                    return None, None
                return raw_state["frame"], identity

            def get_raw_frame(self, camera_id: str):
                return raw_state["frame"] if camera_id == "cam_01" else None

            def get_latest_frame(self, camera_id: str):
                return masked_frame if camera_id == "cam_01" else None

        cam = CameraConfig(camera_id="cam_01", name="Cam 1", source="0", protocol="usb")
        app, _ = _make_app(tmp_path, db, cameras=[cam], camera_manager=_SnapshotMgr())
        viewer = _client_as(app, db, "viewer_snap", "viewer")

        # Default snapshot returns processed/masked frame
        r_masked = viewer.get("/api/cameras/cam_01/snapshot")
        assert r_masked.status_code == 200
        assert _decode_jpeg_mean(r_masked.content) < 15.0

        # ?raw=1 returns unmasked raw frame
        r_raw = viewer.get("/api/cameras/cam_01/snapshot?raw=1")
        assert r_raw.status_code == 200
        assert _decode_jpeg_mean(r_raw.content) > 220.0

        # /api/zones/snapshot/cam_01 also returns unmasked raw frame (and is not shadowed by GET /api/zones/{camera_id})
        r_zone_snap = viewer.get("/api/zones/snapshot/cam_01")
        assert r_zone_snap.status_code == 200
        assert r_zone_snap.headers["content-type"].startswith("image/jpeg")
        assert _decode_jpeg_mean(r_zone_snap.content) > 220.0

        # When raw frame is None, ?raw=1 falls back gracefully to latest frame
        raw_state["frame"] = None
        r_fallback = viewer.get("/api/cameras/cam_01/snapshot?raw=1")
        assert r_fallback.status_code == 200
        assert _decode_jpeg_mean(r_fallback.content) < 15.0

    def test_camera_manager_get_raw_frame_with_identity_supports_pipeline_and_source(self):
        cam = CameraConfig(camera_id="cam_01", name="Cam 1", source="0", protocol="usb")
        mgr = _make_manager([cam])
        raw_img = np.full((16, 16, 3), 200, dtype=np.uint8)
        ident = build_frame_identity(
            camera_id="cam_01",
            source_declared="0",
            source_runtime="0",
            stream_id=None,
            frame_index=12,
            capture_wall_ts=1700000010.0,
        )

        # Pipeline exposing get_latest_raw_frame fallback
        mgr._pipelines["cam_01"] = SimpleNamespace(
            get_latest_raw_frame=lambda: raw_img,
            get_latest_frame_identity=lambda: ident,
        )
        frame, out_ident = mgr.get_raw_frame_with_identity("cam_01")
        assert frame is raw_img
        assert out_ident == ident

        # Active source takes precedence with raw capture frame
        src_img = np.full((16, 16, 3), 180, dtype=np.uint8)
        src_ident = build_frame_identity(
            camera_id="cam_01",
            source_declared="0",
            source_runtime="0",
            stream_id=None,
            frame_index=13,
            capture_wall_ts=1700000011.0,
        )
        mgr._sources["cam_01"] = SimpleNamespace(
            latest_frame=SimpleNamespace(frame=src_img, identity=src_ident),
        )
        frame2, out_ident2 = mgr.get_raw_frame_with_identity("cam_01")
        assert frame2 is src_img
        assert out_ident2 == src_ident


# ── #24: Linux /dev/videoN USB discovery, draft probe, GigE probe, WS wall, mode & audit ──


class TestUsbDevicesAndDraftProbe:
    def test_usb_devices_handles_linux_dev_video_and_skips_in_use(
        self, tmp_path: Path, db: Database, monkeypatch,
    ):
        cams = [
            CameraConfig(camera_id="cam_linux", name="Linux USB", source="/dev/video0", protocol="usb"),
            CameraConfig(camera_id="cam_idx", name="Index USB", source="2", protocol="usb"),
        ]
        mgr = _make_manager(cams)
        app, _ = _make_app(tmp_path, db, cameras=cams, camera_manager=mgr)
        eng = _client_as(app, db, "eng_usb", "engineer")

        probed_indices: list[int] = []

        class _FakeCap:
            def __init__(self, idx: int):
                self._idx = idx
                self._opened = idx == 1

            def isOpened(self) -> bool:
                return self._opened

            def get(self, prop: int) -> float:
                if prop == cv2.CAP_PROP_FRAME_WIDTH:
                    return 640.0
                if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                    return 480.0
                return 0.0

            def release(self) -> None:
                return None

        def _fake_capture(idx, *_args, **_kwargs):
            probed_indices.append(int(idx))
            return _FakeCap(int(idx))

        monkeypatch.setattr(cameras_route.cv2, "VideoCapture", _fake_capture)

        resp = eng.get("/api/cameras/usb-devices")
        assert resp.status_code == 200
        assert 0 not in probed_indices
        assert 2 not in probed_indices
        assert 1 in probed_indices
        devices = resp.json()["data"]["devices"]
        assert devices == [{"index": 1, "name": "USB Camera 1", "width": 640, "height": 480}]

    def test_draft_probe_rejects_redacted_url_without_camera_id(
        self, tmp_path: Path, db: Database, monkeypatch,
    ):
        cam = CameraConfig(
            camera_id="cam_rtsp",
            name="RTSP",
            source="rtsp://admin:SecretPass@192.0.2.20:554/stream",
            protocol="rtsp",
        )
        app, _ = _make_app(tmp_path, db, cameras=[cam], camera_manager=_make_manager([cam]))
        eng = _client_as(app, db, "eng_redacted", "engineer")

        called = []

        def _should_not_run(*args, **kwargs):
            called.append((args, kwargs))
            return {"ok": True}

        monkeypatch.setattr(cameras_route, "_probe_source_blocking", _should_not_run)

        resp = eng.post(
            "/api/cameras/test-connection-draft",
            json={
                "source": "rtsp://***:***@192.0.2.20:554/stream",
                "protocol": "rtsp",
            },
        )
        assert resp.status_code == 400
        assert called == []

    def test_draft_probe_reuses_running_usb_camera_capture(
        self, tmp_path: Path, db: Database, monkeypatch,
    ):
        cam = CameraConfig(
            camera_id="cam_usb",
            name="USB Cam",
            source="/dev/video0",
            protocol="usb",
        )
        live_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        class _RunningUsbMgr:
            def __init__(self):
                self._cameras = [cam]

            def get_camera_config(self, camera_id: str):
                return cam if camera_id == "cam_usb" else None

            def get_status(self):
                return [CameraStatus(camera_id="cam_usb", name="USB Cam", connected=True, running=True)]

            def get_latest_frame(self, camera_id: str):
                return live_frame if camera_id == "cam_usb" else None

        app, _ = _make_app(tmp_path, db, cameras=[cam], camera_manager=_RunningUsbMgr())
        eng = _client_as(app, db, "eng_usb_draft", "engineer")

        probe_calls: list[tuple] = []

        def _fake_probe(source, timeout=5.0, protocol=None):
            probe_calls.append((source, protocol))
            return {"ok": True, "resolution": [320, 240], "latency_ms": 1.0}

        monkeypatch.setattr(cameras_route, "_probe_source_blocking", _fake_probe)

        # Same USB device via "/dev/video0" reuses running pipeline
        r1 = eng.post(
            "/api/cameras/test-connection-draft",
            json={"source": "/dev/video0", "protocol": "usb", "camera_id": "cam_usb"},
        )
        assert r1.status_code == 200
        assert r1.json()["data"]["ok"] is True
        assert r1.json()["data"]["source"] == "running_pipeline"
        assert r1.json()["data"]["resolution"] == [640, 480]
        assert probe_calls == []

        # Equivalent index "0" also reuses running pipeline
        r2 = eng.post(
            "/api/cameras/test-connection-draft",
            json={"source": "0", "protocol": "usb", "camera_id": "cam_usb"},
        )
        assert r2.status_code == 200
        assert r2.json()["data"]["source"] == "running_pipeline"
        assert probe_calls == []

        # Switching to a different USB index still probes
        r3 = eng.post(
            "/api/cameras/test-connection-draft",
            json={"source": "1", "protocol": "usb", "camera_id": "cam_usb"},
        )
        assert r3.status_code == 200
        assert probe_calls == [("1", "usb")]


class TestGigEProbe:
    def test_gige_probe_invalid_ip_never_calls_cv2(
        self, tmp_path: Path, db: Database, monkeypatch,
    ):
        def _fail_cv2(*_args, **_kwargs):
            raise AssertionError("cv2.VideoCapture must never be called for GigE")

        monkeypatch.setattr(gateway_mod.cv2, "VideoCapture", _fail_cv2)

        res = gateway_mod.probe_source_blocking("not-a-valid-ip", timeout=1.0, protocol="gige")
        assert res["ok"] is False
        assert res["protocol"] == "gige"
        assert res["error"] == "invalid_gige_ip"

        cam = CameraConfig(camera_id="cam_gige", name="GigE", source="192.0.2.50", protocol="gige")
        app, _ = _make_app(tmp_path, db, cameras=[cam], camera_manager=_make_manager([cam]))
        eng = _client_as(app, db, "eng_gige", "engineer")
        resp = eng.post(
            "/api/cameras/test-connection-draft",
            json={"source": "bad-gige-host", "protocol": "gige"},
        )
        assert resp.status_code == 200
        assert resp.json()["data"]["ok"] is False
        assert resp.json()["data"]["error"] == "invalid_gige_ip"

    def test_gige_probe_gvcp_discovery_ack_and_unreachable_without_cv2(self, monkeypatch):
        from argus.capture import gige_capture

        monkeypatch.setattr(gige_capture, "_MVS_AVAILABLE", False)

        def _fail_cv2(*_args, **_kwargs):
            raise AssertionError("cv2.VideoCapture must never be called for GigE")

        monkeypatch.setattr(gateway_mod.cv2, "VideoCapture", _fail_cv2)

        sent_packets: list[tuple[bytes, tuple[str, int]]] = []
        mode = {"behavior": "ack"}

        class _FakeUdpSocket:
            def settimeout(self, _timeout: float) -> None:
                return None

            def sendto(self, data: bytes, addr: tuple[str, int]) -> int:
                sent_packets.append((data, addr))
                return len(data)

            def recvfrom(self, _bufsize: int):
                if mode["behavior"] == "ack":
                    return b"\x00\x00\x00\x03\x00\x00\x00\x01", ("192.0.2.55", 3956)
                raise socket.timeout("timed out")

            def close(self) -> None:
                return None

        monkeypatch.setattr(gateway_mod.socket, "socket", lambda *_a, **_kw: _FakeUdpSocket())

        ok_res = gateway_mod.probe_source_blocking("192.0.2.55", timeout=0.5, protocol="gige")
        assert ok_res["ok"] is True
        assert ok_res["source"] == "gvcp_discovery"
        assert sent_packets[-1][1] == ("192.0.2.55", 3956)

        mode["behavior"] = "timeout"
        fail_res = gateway_mod.probe_source_blocking("192.0.2.55", timeout=0.5, protocol="gige")
        assert fail_res["ok"] is False
        assert fail_res["error"] == "gige_unreachable"


class TestWallBroadcastModeAndAudit:
    def test_ws_wall_broadcast_source_only_online_and_clears_stale_degradation(self):
        cam = CameraConfig(camera_id="cam_wall", name="Wall Cam", source="0", protocol="usb")
        health_monitor = HealthMonitor()
        health_monitor.update_camera(
            "cam_wall",
            connected=False,
            frames_captured=0,
            error="stale previous error",
        )
        events: list[tuple[str, dict]] = []
        mgr = _make_manager(
            [cam],
            health_monitor=health_monitor,
            on_status_change=lambda ch, payload: events.append((ch, payload)),
        )

        # Simulate source_only connected camera
        mgr._sources["cam_wall"] = SimpleNamespace(
            state=SimpleNamespace(running=True, connected=True),
            runtime_status=lambda: {"actual_fps": 12.5, "degraded": False},
        )
        mgr._broadcast_wall_update()
        wall_events = [payload for ch, payload in events if ch == "wall"]
        assert len(wall_events) == 1
        tile = wall_events[-1]["cameras"][0]
        assert tile["status"] == "online"
        assert tile["running"] is True
        assert tile["source_connected"] is True
        assert tile["fps"] == 12.5

        # Stop source and set backpressure count; offline broadcast must clear stale flags
        mgr._sources.clear()
        mgr._pending_frames["cam_wall"] = mgr._max_pending
        mgr._broadcast_wall_update()
        tile_off = [payload for ch, payload in events if ch == "wall"][-1]["cameras"][0]
        assert tile_off["status"] == "offline"
        assert tile_off["running"] is False
        assert tile_off["source_connected"] is False
        assert tile_off["degradation"] is None
        assert tile_off["capture_status"] is None
        assert tile_off["backpressured"] is False

    def test_camera_mode_source_only_409_and_protected_mode_force_guard(
        self, tmp_path: Path, db: Database,
    ):
        cams = [
            CameraConfig(camera_id="cam_src", name="Src", source="0", protocol="usb"),
            CameraConfig(camera_id="cam_stopped", name="Stop", source="1", protocol="usb"),
            CameraConfig(camera_id="cam_train", name="Train", source="2", protocol="usb"),
        ]
        set_calls: list[tuple[str, PipelineMode]] = []
        modes: dict[str, str | None] = {
            "cam_src": None,
            "cam_stopped": None,
            "cam_train": "collection",
        }

        class _ModeMgr:
            def get_pipeline_mode(self, camera_id: str):
                return modes.get(camera_id)

            def get_camera_status_payload(self, camera_id: str):
                if camera_id == "cam_src":
                    return {"camera_id": camera_id, "lifecycle": {"state": "source_only"}}
                if camera_id == "cam_stopped":
                    return {"camera_id": camera_id, "lifecycle": {"state": "stopped"}}
                return {"camera_id": camera_id, "lifecycle": {"state": "running"}}

            def get_source_runtime_status(self, camera_id: str):
                if camera_id == "cam_src":
                    return {"state": "running", "running": True, "connected": True}
                return {"state": "stopped", "running": False, "connected": False}

            def set_pipeline_mode(self, camera_id: str, mode: PipelineMode) -> bool:
                set_calls.append((camera_id, mode))
                modes[camera_id] = mode.value
                return True

        app, _ = _make_app(tmp_path, db, cameras=cams, camera_manager=_ModeMgr())
        op = _client_as(app, db, "op_mode", "operator")

        # source_only camera returns 409 (not 404)
        r_src = op.post("/api/cameras/cam_src/mode", json={"mode": "learning"})
        assert r_src.status_code == 409

        # stopped camera still returns 404
        r_stop = op.post("/api/cameras/cam_stopped/mode", json={"mode": "learning"})
        assert r_stop.status_code == 404

        # collection mode rejects switching without force=true
        r_guard = op.post("/api/cameras/cam_train/mode", json={"mode": "active"})
        assert r_guard.status_code == 409
        assert set_calls == []

        # idempotent same-mode request succeeds without force
        r_same = op.post("/api/cameras/cam_train/mode", json={"mode": "collection"})
        assert r_same.status_code == 200
        assert len(set_calls) == 1

        # explicit force=true overrides protected collection mode
        r_force = op.post("/api/cameras/cam_train/mode?force=true", json={"mode": "active"})
        assert r_force.status_code == 200
        assert r_force.json()["data"]["previous_mode"] == "collection"
        assert r_force.json()["data"]["pipeline_mode"] == "active"
        assert set_calls[-1] == ("cam_train", PipelineMode.ACTIVE)

        # training mode also guarded unless force=true
        modes["cam_train"] = "training"
        assert op.post("/api/cameras/cam_train/mode", json={"mode": "maintenance"}).status_code == 409
        assert op.post("/api/cameras/cam_train/mode?force=true", json={"mode": "maintenance"}).status_code == 200

    def test_camera_mutations_record_audit_with_authenticated_user(
        self, tmp_path: Path, db: Database,
    ):
        audit_entries: list[dict] = []

        class _AuditRecorder:
            def log(self, **kwargs):
                audit_entries.append(kwargs)

        class _LifecycleMgr:
            def __init__(self):
                self._cameras: list[CameraConfig] = []
                self._modes: dict[str, str] = {}

            def get_camera_config(self, camera_id: str):
                return next((c for c in self._cameras if c.camera_id == camera_id), None)

            def add_camera_config(self, cfg: CameraConfig):
                self._cameras.append(cfg)

            def remove_camera_config(self, camera_id: str):
                self._cameras = [c for c in self._cameras if c.camera_id != camera_id]

            def start_camera(self, camera_id: str) -> bool:
                self._modes[camera_id] = "active"
                return True

            def stop_camera(self, camera_id: str) -> None:
                self._modes.pop(camera_id, None)

            def get_status(self):
                return [
                    CameraStatus(
                        camera_id=c.camera_id,
                        name=c.name,
                        connected=c.camera_id in self._modes,
                        running=c.camera_id in self._modes,
                    )
                    for c in self._cameras
                ]

            def get_camera_status_payload(self, camera_id: str):
                running = camera_id in self._modes
                return {
                    "camera_id": camera_id,
                    "name": "Audited",
                    "connected": running,
                    "running": running,
                    "pipeline_mode": self._modes.get(camera_id),
                    "lifecycle": {
                        "state": "running" if running else "stopped",
                        "generation": 1,
                        "reason": None,
                        "starting": False,
                        "stopping": False,
                        "cleanup_pending": False,
                    },
                }

            def get_pipeline_mode(self, camera_id: str):
                return self._modes.get(camera_id)

            def set_pipeline_mode(self, camera_id: str, mode: PipelineMode) -> bool:
                if camera_id not in self._modes:
                    return False
                self._modes[camera_id] = mode.value
                return True

        app, _ = _make_app(
            tmp_path,
            db,
            cameras=[],
            camera_manager=_LifecycleMgr(),
            config_path=tmp_path / "audit_cfg.yaml",
            audit_logger=_AuditRecorder(),
        )
        admin = _client_as(app, db, "alice_admin", "admin")

        assert admin.post(
            "/api/cameras",
            data={
                "camera_id": "cam_audit",
                "name": "Audit Cam",
                "source": "rtsp://192.0.2.99:554/stream",
                "protocol": "rtsp",
            },
        ).status_code == 200
        assert admin.put(
            "/api/cameras/cam_audit",
            data={"name": "Audit Cam Updated"},
        ).status_code == 200
        assert admin.post("/api/cameras/cam_audit/start").status_code == 200
        assert admin.post(
            "/api/cameras/cam_audit/mode",
            json={"mode": "maintenance"},
        ).status_code == 200
        assert admin.post("/api/cameras/cam_audit/stop").status_code == 200
        assert admin.delete("/api/cameras/cam_audit").status_code == 200

        actions = [entry["action"] for entry in audit_entries]
        assert actions == [
            "add_camera",
            "update_camera",
            "start_camera",
            "change_camera_mode",
            "stop_camera",
            "delete_camera",
        ]
        assert all(entry["user"] == "alice_admin" for entry in audit_entries)
        assert all(entry["target_type"] == "camera" for entry in audit_entries)
        assert all(entry["target_id"] == "cam_audit" for entry in audit_entries)
