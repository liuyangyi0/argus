"""Regression tests for swarm capture-storage P0 and P1 audit fixes."""

from __future__ import annotations

import json
import logging
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import structlog

from argus.config.schema import AlertConfig, CameraConfig, SceneGuardConfig


# ---------------------------------------------------------------------------
# P0-3: StreamRegistry RTSP source scheme defense-in-depth
# ---------------------------------------------------------------------------


class TestStreamRegistryRtspValidation:
    @pytest.mark.parametrize(
        "bad_source",
        [
            "exec:calc",
            "ffmpeg:device?video=0",
            "pipe:0",
            "http://169.254.169.254/latest/meta-data",
            "https://example.com/stream",
            "file:///etc/passwd",
            "rtsp://192.0.2.10/live\r\nexec:id",
            "rtsp://192.0.2.10/live extra",
            "rtsp:///missing-host",
            "   ",
        ],
    )
    def test_rtsp_rejects_disallowed_schemes_and_control_chars(self, bad_source: str):
        from argus.streaming.stream_registry import StreamDeclaration, StreamRegistry

        manager = MagicMock()
        manager.running = True
        manager.rtsp_port = 8554
        registry = StreamRegistry(manager)

        with pytest.raises(ValueError):
            StreamDeclaration(camera_id="cam_1", source=bad_source, protocol="rtsp")

        with pytest.raises(ValueError):
            registry.declare_camera(
                camera_id="cam_1", source=bad_source, protocol="rtsp",
            )

        with pytest.raises(ValueError):
            registry.ensure_registered(
                camera_id="cam_1", source=bad_source, protocol="rtsp",
            )

        manager.register_camera.assert_not_called()

    def test_rtsp_rejects_injected_go2rtc_stream_override(self):
        from argus.streaming.stream_registry import StreamRegistry

        manager = MagicMock()
        manager.running = True
        registry = StreamRegistry(manager)
        cam = SimpleNamespace(
            camera_id="cam_1",
            source="rtsp://192.0.2.10/live",
            protocol="rtsp",
            go2rtc_stream=SimpleNamespace(name="cam_1", source="exec:touch /tmp/pwn"),
        )
        with pytest.raises(ValueError):
            registry.ensure_registered(cam)
        manager.register_camera.assert_not_called()

    def test_valid_rtsp_rtsps_usb_and_gige_still_allowed(self):
        from argus.streaming.stream_registry import StreamRegistry

        manager = MagicMock()
        manager.running = True
        manager.rtsp_port = 8554
        manager.register_camera.side_effect = (
            lambda name, _src, _proto: f"rtsp://127.0.0.1:8554/{name}"
        )
        registry = StreamRegistry(manager)

        res1 = registry.ensure_registered(
            camera_id="cam_rtsp", source="rtsp://192.0.2.10:554/s1", protocol="rtsp",
        )
        res2 = registry.ensure_registered(
            camera_id="cam_rtsps", source="rtsps://cam.local/live", protocol="rtsp",
        )
        usb_cam = SimpleNamespace(
            camera_id="cam_usb",
            source="/dev/video0",
            protocol="usb",
            resolution=(1280, 720),
            fps_target=30,
            usb=SimpleNamespace(go2rtc_source="ffmpeg:device?video=/dev/video0"),
        )
        res3 = registry.ensure_registered(usb_cam)

        assert res1 is not None and res1.go2rtc_managed is True
        assert res2 is not None and res2.go2rtc_managed is True
        assert res3 is not None and res3.go2rtc_managed is True
        assert res3.runtime_protocol == "rtsp"


# ---------------------------------------------------------------------------
# P0-5: BaselineLifecycle wiring in baseline_job.py and __main__.py
# ---------------------------------------------------------------------------


class TestBaselineLifecycleWiring:
    def test_baseline_job_passes_lifecycle_to_baseline_manager(self, tmp_path):
        from argus.anomaly.baseline import BaselineManager
        from argus.anomaly.baseline_lifecycle import BaselineLifecycle
        from argus.capture.baseline_job import (
            BaselineCaptureJobConfig,
            run_baseline_capture_job,
        )
        from argus.storage.database import Database
        from argus.storage.models import BaselineState

        db = Database(database_url=f"sqlite:///{tmp_path / 'bl.db'}")
        db.initialize()
        try:
            lifecycle = BaselineLifecycle(db)
            cam_mgr = MagicMock()
            cam_mgr.is_anomaly_locked.return_value = False
            rng = np.random.default_rng(7)
            cam_mgr.get_raw_frame.side_effect = lambda _cid: rng.integers(
                40, 220, (128, 128, 3), dtype=np.uint8,
            )

            job_cfg = BaselineCaptureJobConfig(
                camera_id="cam_01",
                storage_path=str(tmp_path / "baselines"),
                target_frames=4,
                duration_hours=0.1,
                sampling_strategy="uniform",
                post_capture_review=False,
            )
            pause_ev = threading.Event()
            pause_ev.set()
            abort_ev = threading.Event()

            seen_lifecycles: list[object] = []
            orig_init = BaselineManager.__init__

            def spy_init(self, baselines_dir, lifecycle=None):
                seen_lifecycles.append(lifecycle)
                orig_init(self, baselines_dir, lifecycle=lifecycle)

            with (
                patch("argus.capture.baseline_job.time.sleep"),
                patch.object(BaselineManager, "__init__", spy_init),
            ):
                result = run_baseline_capture_job(
                    lambda _p, _m: None,
                    job_config=job_cfg,
                    camera_manager=cam_mgr,
                    pause_event=pause_ev,
                    abort_event=abort_ev,
                    lifecycle=lifecycle,
                )

            assert seen_lifecycles == [lifecycle]
            assert result["collected_frames"] == 4
            ver_name = Path(result["output_dir"]).name
            rec = lifecycle.get_version("cam_01", "default", ver_name)
            assert rec is not None
            assert rec.state == BaselineState.DRAFT
            assert rec.image_count == 4
        finally:
            db.close()

    def test_main_runtime_wires_baseline_lifecycle_in_no_dashboard_mode(self, tmp_path):
        from argus.__main__ import _run_runtime
        from argus.anomaly.baseline_lifecycle import BaselineLifecycle
        from argus.config.schema import ArgusConfig
        from argus.runtime.compute_ownership import ComputeOwnership

        cfg = ArgusConfig()
        cfg.storage.database_url = f"sqlite:///{tmp_path / 'argus.db'}"
        cfg.storage.baselines_dir = str(tmp_path / "baselines")
        cfg.storage.models_dir = str(tmp_path / "models")
        cfg.storage.exports_dir = str(tmp_path / "exports")
        cfg.storage.alerts_dir = str(tmp_path / "alerts")
        cfg.storage.inference_records_dir = str(tmp_path / "records")
        cfg.dashboard.go2rtc_enabled = False
        cfg.retraining.enabled = True

        cam = CameraConfig(
            camera_id="cam_01",
            name="Cam 1",
            source=str(tmp_path / "demo.mp4"),
            protocol="file",
            scene_guard=SceneGuardConfig(enabled=False),
        )
        cfg.cameras = [cam]

        args = SimpleNamespace(
            config="configs/default.yaml",
            camera=None,
            verbose=False,
            no_dashboard=True,
            dev_video=False,
            dev_video_path=tmp_path / "demo.avi",
            dev_video_motion="settle",
            dev_fast_training=True,
        )

        ownership = ComputeOwnership(path=tmp_path / "compute.lock")
        startup_owner = object()
        assert ownership.acquire(startup_owner)
        resources: dict[str, object] = {
            "compute_ownership": ownership,
            "startup_compute_owner": startup_owner,
        }
        health_ref: list = []
        captured_retrain: dict[str, object] = {}

        fake_mgr = MagicMock()
        fake_mgr.start_all.return_value = ["cam_01"]
        fake_mgr.is_running = False

        def capture_retrain(**kwargs):
            captured_retrain.update(kwargs)

        try:
            with (
                patch("argus.__main__.CameraManager", return_value=fake_mgr),
                patch("argus.__main__.TaskScheduler", return_value=MagicMock()),
                patch("argus.__main__.create_maintenance_tasks"),
                patch("argus.__main__._register_training_job_processing"),
                patch("argus.__main__.create_retraining_task", side_effect=capture_retrain),
                patch("argus.__main__.create_backbone_retraining_task"),
                patch("argus.__main__._log_gpu_environment"),
                patch("argus.__main__.signal.signal"),
                patch("argus.__main__.AlertRecordingStore") as mock_rec_store,
            ):
                mock_rec_store.return_value.repair_all.return_value = 0
                _run_runtime(args, cfg, [cam], resources, health_ref)
        finally:
            from argus.__main__ import _shutdown_subsystems

            _shutdown_subsystems(**resources)

        bl_lifecycle = captured_retrain.get("baseline_lifecycle")
        bl_manager = captured_retrain.get("baseline_manager")
        fb_manager = captured_retrain.get("feedback_manager")
        assert isinstance(bl_lifecycle, BaselineLifecycle)
        assert bl_manager is not None
        assert bl_manager._lifecycle is bl_lifecycle
        assert fb_manager is not None
        assert getattr(fb_manager, "_lifecycle", None) is bl_lifecycle
        assert bl_lifecycle._audit is not None


# ---------------------------------------------------------------------------
# P1 #1 & P1 #3: CameraManager USB fail-closed + _last_frame_counts reset
# ---------------------------------------------------------------------------


class TestCameraManagerFixes:
    def test_usb_source_resolver_failure_fails_closed(self):
        from argus.capture.manager import CameraManager

        usb_cam = CameraConfig(
            camera_id="usb_01",
            name="USB 01",
            source="0",
            protocol="usb",
            scene_guard=SceneGuardConfig(enabled=False),
        )

        def broken_resolver(_cfg):
            raise RuntimeError("go2rtc crashed")

        mgr = CameraManager([usb_cam], AlertConfig(), source_resolver=broken_resolver)

        with pytest.raises(RuntimeError, match="failed closed"):
            mgr._resolve_source_config(usb_cam)

        with (
            patch("argus.capture.manager.DetectionPipeline") as mock_pipeline,
            patch("argus.capture.manager.create_source_capture") as mock_capture,
        ):
            assert mgr.start_camera("usb_01") is False
            assert mgr.start_source("usb_01") is False
            mock_pipeline.assert_not_called()
            mock_capture.assert_not_called()

    def test_usb_source_resolver_returning_none_or_usb_fails_closed(self):
        from argus.capture.manager import CameraManager

        usb_cam = CameraConfig(
            camera_id="usb_02",
            name="USB 02",
            source="/dev/video0",
            protocol="usb",
            scene_guard=SceneGuardConfig(enabled=False),
        )

        mgr_none = CameraManager([usb_cam], AlertConfig(), source_resolver=lambda _c: None)
        with pytest.raises(RuntimeError, match="no managed runtime source"):
            mgr_none._resolve_source_config(usb_cam)

        mgr_raw = CameraManager([usb_cam], AlertConfig(), source_resolver=lambda c: c)
        with pytest.raises(RuntimeError, match="refusing fail-open"):
            mgr_raw._resolve_source_config(usb_cam)

    def test_non_usb_source_resolver_exception_falls_back(self):
        from argus.capture.manager import CameraManager

        rtsp_cam = CameraConfig(
            camera_id="rtsp_01",
            name="RTSP 01",
            source="rtsp://192.0.2.10/stream",
            protocol="rtsp",
            scene_guard=SceneGuardConfig(enabled=False),
        )

        def broken_resolver(_cfg):
            raise RuntimeError("transient")

        mgr = CameraManager([rtsp_cam], AlertConfig(), source_resolver=broken_resolver)
        assert mgr._resolve_source_config(rtsp_cam) is rtsp_cam

    def test_camera_loop_resets_stale_last_frame_counts_on_restart(self):
        from argus.capture.manager import CameraManager

        cam = CameraConfig(
            camera_id="cam_restart",
            name="Cam Restart",
            source="demo.mp4",
            protocol="file",
            watchdog_timeout=5.0,
            scene_guard=SceneGuardConfig(enabled=False),
        )
        mgr = CameraManager([cam], AlertConfig())
        # Simulate stale frame count left over from a previous run of this camera.
        mgr._last_frame_counts["cam_restart"] = 5000

        pipeline = MagicMock()
        pipeline.stats = SimpleNamespace(
            frames_captured=0,
            frames_dropped_backpressure=0,
        )
        pipeline._camera = MagicMock()
        pipeline._camera.state = SimpleNamespace(connected=True)
        pipeline.get_latest_anomaly_map.return_value = None

        runner = MagicMock()
        runner.pipeline = pipeline
        runner.run_once_outcome = None

        iterations = 0

        def run_once_side_effect():
            nonlocal iterations
            iterations += 1
            pipeline.stats.frames_captured = iterations
            if iterations >= 3:
                mgr._stop_event.set()
            return None

        runner.run_once.side_effect = run_once_side_effect
        mgr._runners["cam_restart"] = runner
        mgr._legacy_task_enabled["cam_restart"] = True

        mgr._camera_loop("cam_restart", runner)

        assert mgr._last_frame_counts["cam_restart"] == 3
        pipeline._camera.reconnect.assert_not_called()


# ---------------------------------------------------------------------------
# P1 #2: Release evidence root containment, tree caps, and sanitized errors
# ---------------------------------------------------------------------------


class TestReleaseEvidenceHardening:
    def test_allowed_roots_rejects_paths_outside_root(self, tmp_path):
        from argus.storage.release_evidence import build_release_evidence_from_sources

        allowed = tmp_path / "allowed"
        allowed.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        secret_file = outside / "secret.txt"
        secret_file.write_text("top-secret", encoding="utf-8")

        sources = {
            "regression_report_path": str(secret_file),
            "config_path": str(secret_file),
            "scene_profile_path": str(outside),
            "baseline_path": str(outside),
            "corpus_path": str(outside),
            "soak_report_path": str(secret_file),
            "soak_telemetry_path": str(secret_file),
        }

        with pytest.raises(ValueError, match="allowed release evidence root"):
            build_release_evidence_from_sources(
                sources,
                model_version_id="v1",
                camera_id="cam_01",
                registry_model_hash="a" * 64,
                registry_data_hash="b" * 16,
                runtime_artifact_digest="c" * 64,
                operator_id="op",
                operator_approved=True,
                approved_at="2026-07-14T00:00:00+00:00",
                allowed_roots=[allowed],
            )

        # Also verify non-existent outside paths fail with containment error (no existence oracle)
        nonexistent_sources = {k: str(outside / "does_not_exist") for k in sources}
        with pytest.raises(ValueError, match="allowed release evidence root"):
            build_release_evidence_from_sources(
                nonexistent_sources,
                model_version_id="v1",
                camera_id="cam_01",
                registry_model_hash="a" * 64,
                registry_data_hash="b" * 16,
                runtime_artifact_digest="c" * 64,
                operator_id="op",
                operator_approved=True,
                approved_at="2026-07-14T00:00:00+00:00",
                allowed_roots=[allowed],
            )

    def test_evidence_artifact_sha256_enforces_file_and_byte_caps(self, tmp_path):
        from argus.storage.release_evidence import evidence_artifact_sha256

        tree = tmp_path / "tree"
        tree.mkdir()
        for i in range(4):
            (tree / f"f{i}.txt").write_bytes(b"abcd")

        with pytest.raises(ValueError, match="maximum file count"):
            evidence_artifact_sha256(tree, max_files=3)

        with pytest.raises(ValueError, match="maximum total size"):
            evidence_artifact_sha256(tree, max_total_bytes=10)

        single = tmp_path / "big.bin"
        single.write_bytes(b"x" * 20)
        with pytest.raises(ValueError, match="maximum size"):
            evidence_artifact_sha256(single, max_total_bytes=10)

    def test_json_and_yaml_parse_errors_do_not_leak_file_contents(self, tmp_path):
        from argus.storage.release_evidence import (
            _read_json_mapping,
            _validate_regression_corpus,
        )

        sentinel = "TOP_SECRET_CREDENTIAL_XYZ_98765"

        bad_json = tmp_path / "bad.json"
        bad_json.write_text(f"{sentinel}\nnot json", encoding="utf-8")
        with pytest.raises(ValueError) as json_exc:
            _read_json_mapping(bad_json, label="bad_json")
        assert sentinel not in str(json_exc.value)

        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "manifest.yaml").write_text(
            f"clips: [\n  {sentinel}: : :\n", encoding="utf-8",
        )
        with pytest.raises(ValueError) as yaml_exc:
            _validate_regression_corpus(corpus, {}, camera_id="cam_01")
        assert sentinel not in str(yaml_exc.value)

    def test_model_release_service_rejects_outside_evidence_roots(self, tmp_path):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        from argus.storage.model_release_service import (
            ModelReleaseService,
            RuntimeReleasePreparation,
        )
        from argus.storage.models import Base, ModelRecord
        from argus.storage.release_pipeline import ReleasePipeline

        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        sessions = sessionmaker(bind=engine)
        model_file = tmp_path / "model.pt"
        model_file.write_bytes(b"weights")
        allowed_dir = tmp_path / "allowed_evidence"
        allowed_dir.mkdir()
        outside_dir = tmp_path / "outside_secret"
        outside_dir.mkdir()
        secret = outside_dir / "leak.txt"
        secret.write_text("SECRET_CONTENT", encoding="utf-8")

        try:
            with sessions() as session:
                session.add(
                    ModelRecord(
                        model_version_id="m-v1",
                        camera_id="cam_01",
                        model_type="patchcore",
                        model_hash="a" * 64,
                        data_hash="b" * 16,
                        stage="canary",
                        component_type="full",
                        model_path=str(model_file),
                    )
                )
                session.commit()

            service = ModelReleaseService(
                sessions,
                ReleasePipeline(sessions, min_shadow_days=0, min_canary_days=0),
                runtime_prepare=lambda _p: RuntimeReleasePreparation(False, error="unused"),
                evidence_allowed_roots=[allowed_dir],
            )
            sources = {
                "regression_report_path": str(secret),
                "config_path": str(secret),
                "scene_profile_path": str(outside_dir),
                "baseline_path": str(outside_dir),
                "corpus_path": str(outside_dir),
                "soak_report_path": str(secret),
                "soak_telemetry_path": str(secret),
            }
            op, _ = service.submit_transition(
                model_version_id="m-v1",
                target_stage="production",
                requested_by="operator",
                release_evidence_sources=sources,
            )
            failed, _ = service.execute_operation(op.operation_id)
            assert failed.status == "failed"
            assert "allowed release evidence root" in (failed.error or "")
        finally:
            engine.dispose()


# ---------------------------------------------------------------------------
# P1 #4: CameraCapture & GigECapture stop/release/reconnect concurrency
# ---------------------------------------------------------------------------


class TestCaptureConcurrencySafety:
    def test_camera_capture_stop_defers_release_until_active_read_finishes(self):
        from argus.capture.camera import CameraCapture

        cap_entered = threading.Event()
        allow_read_finish = threading.Event()
        released = threading.Event()

        class BlockingCap:
            def read(self):
                cap_entered.set()
                allow_read_finish.wait(timeout=5.0)
                return True, np.zeros((16, 16, 3), dtype=np.uint8)

            def release(self):
                released.set()

        cam = CameraCapture("cam_sync", "rtsp://192.0.2.1/live", fps_target=0)
        cam._cap = BlockingCap()
        cam._state.connected = True

        reader_done = threading.Event()

        def reader():
            cam.read()
            reader_done.set()

        t = threading.Thread(target=reader)
        t.start()
        assert cap_entered.wait(timeout=2.0)

        cam.stop()
        # Native cap.release() must NOT run while BlockingCap.read() is in flight.
        assert not released.is_set()

        allow_read_finish.set()
        assert reader_done.wait(timeout=2.0)
        t.join(timeout=2.0)
        assert released.is_set()
        assert cam._cap is None

    def test_camera_capture_connect_racing_stop_releases_new_handle(self):
        from argus.capture.camera import CameraCapture

        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True

        cam = CameraCapture("cam_race", "rtsp://192.0.2.1/live")

        def open_and_trigger_stop():
            cam._stop_event.set()
            return fake_cap, "ffmpeg"

        with patch.object(cam, "_open_capture", side_effect=open_and_trigger_stop):
            assert cam.connect() is False

        fake_cap.release.assert_called_once()
        assert cam._cap is None

    def test_camera_capture_stop_joins_reconnect_thread(self):
        from argus.capture.camera import CameraCapture

        cam = CameraCapture("cam_reconn", "rtsp://192.0.2.1/live", reconnect_delay=60.0)
        cam.request_reconnect()
        thread = cam._reconnect_thread
        assert thread is not None

        cam.stop()
        assert not thread.is_alive()
        assert cam._reconnect_thread is None

    def test_gige_capture_read_snapshots_cam_and_defers_destroy(self):
        from argus.capture.gige_capture import GigECapture

        in_get = threading.Event()
        allow_get_finish = threading.Event()
        events: list[str] = []

        class FakeCam:
            def MV_CC_GetImageBuffer(self, _frame_out, _timeout):
                in_get.set()
                allow_get_finish.wait(timeout=5.0)
                return 0

            def MV_CC_FreeImageBuffer(self, _frame_out):
                events.append("free")
                return 0

            def MV_CC_StopGrabbing(self):
                events.append("stop_grab")
                return 0

            def MV_CC_CloseDevice(self):
                events.append("close")
                return 0

            def MV_CC_DestroyHandle(self):
                events.append("destroy")
                return 0

        cam = GigECapture("gige_01", "192.0.2.20", fps_target=0, resolution=(4, 4))
        cam._cam = FakeCam()
        cam._state.connected = True
        cam._frame_out = SimpleNamespace(
            stFrameInfo=SimpleNamespace(nWidth=0, nHeight=0, nFrameLen=0),
            pBufAddr=0,
        )

        read_errors: list[BaseException] = []

        def reader():
            try:
                cam.read()
            except BaseException as exc:
                read_errors.append(exc)

        t = threading.Thread(target=reader)
        t.start()
        assert in_get.wait(timeout=2.0)

        cam.stop()
        # Handle must NOT be destroyed while MV_CC_GetImageBuffer is still active.
        assert "destroy" not in events

        allow_get_finish.set()
        t.join(timeout=2.0)
        assert not read_errors
        assert events[0] == "free"
        assert "destroy" in events
        assert events.index("free") < events.index("destroy")
        assert cam._cam is None


# ---------------------------------------------------------------------------
# P1 #5: Structlog -> RotatingFileHandler routing
# ---------------------------------------------------------------------------


class TestStructlogFileLogging:
    def test_structlog_events_reach_rotating_file_in_text_and_json_modes(self, tmp_path):
        from argus.config.schema import LoggingConfig
        from argus.runtime.logging_setup import setup_file_logging

        root_logger = logging.getLogger()
        saved_handlers = list(root_logger.handlers)
        saved_level = root_logger.level
        saved_cfg = structlog.get_config()

        # Bind a logger BEFORE setup_file_logging (simulates module-level loggers).
        prebound_logger = structlog.get_logger("test.prebound")
        try:
            for fmt in ("console", "json"):
                log_dir = tmp_path / f"logs_{fmt}"
                cfg = SimpleNamespace(
                    logging=LoggingConfig(
                        log_dir=str(log_dir),
                        log_format=fmt,
                        max_file_size_mb=1,
                        backup_count=2,
                    )
                )
                setup_file_logging(cfg, logging.INFO)
                # Calling twice must not duplicate managed handlers.
                setup_file_logging(cfg, logging.INFO)
                managed = [
                    h for h in root_logger.handlers if getattr(h, "_argus_managed", False)
                ]
                assert len(managed) == 2

                prebound_logger.info("swarm.log_probe", mode=fmt, count=42)
                for h in managed:
                    h.flush()

                log_file = log_dir / "argus.log"
                assert log_file.is_file()
                text = log_file.read_text(encoding="utf-8")
                assert "swarm.log_probe" in text
                if fmt == "json":
                    parsed = [json.loads(line) for line in text.splitlines() if line.strip()]
                    assert any(row.get("event") == "swarm.log_probe" and row.get("count") == 42 for row in parsed)
        finally:
            for h in list(root_logger.handlers):
                if getattr(h, "_argus_managed", False):
                    root_logger.removeHandler(h)
                    h.close()
            root_logger.handlers = saved_handlers
            root_logger.setLevel(saved_level)
            structlog.configure(**saved_cfg)


# ---------------------------------------------------------------------------
# P1 #6: post_review camera_id validation, no .ckpt -> OpenVINO, model.pt support
# ---------------------------------------------------------------------------


class TestPostReviewFixes:
    @pytest.mark.parametrize("bad_id", ["*", "../other", "cam/01", "cam?1", "cam[0]", ""])
    def test_post_review_rejects_glob_and_traversal_camera_ids(self, tmp_path, bad_id: str):
        from argus.capture.post_review import _find_model, post_capture_review

        exports = tmp_path / "exports"
        (exports / "cam_01" / "v1").mkdir(parents=True)
        (exports / "cam_01" / "v1" / "model.xml").write_text("xml")

        with pytest.raises(ValueError):
            _find_model(bad_id, tmp_path / "models", exports)

        res = post_capture_review(tmp_path, bad_id, tmp_path / "models", exports)
        assert res.get("skipped") is True

    def test_find_model_ignores_ckpt_and_picks_model_pt(self, tmp_path):
        from argus.anomaly.detector import AnomalibDetector, AnomalyResult
        from argus.capture.post_review import _find_model, post_capture_review

        models = tmp_path / "models"
        exports = tmp_path / "exports"
        (models / "cam_01" / "v1").mkdir(parents=True)
        (models / "cam_01" / "v1" / "model.ckpt").write_bytes(b"lightning-ckpt")

        assert _find_model("cam_01", models, exports) is None

        pt_path = models / "cam_01" / "v1" / "model.pt"
        pt_path.write_bytes(b"exported-pt")
        assert _find_model("cam_01", models, exports) == pt_path

        version_dir = tmp_path / "baseline_v001"
        version_dir.mkdir()
        for i in range(4):
            img = np.full((32, 32, 3), 80 + i * 20, dtype=np.uint8)
            cv2.imwrite(str(version_dir / f"baseline_{i:05d}.png"), img)

        results = iter(
            [
                AnomalyResult(anomaly_score=0.1, anomaly_map=None, is_anomalous=False, threshold=0.7),
                AnomalyResult(anomaly_score=0.2, anomaly_map=None, is_anomalous=False, threshold=0.7),
                AnomalyResult(
                    anomaly_score=0.0,
                    anomaly_map=None,
                    is_anomalous=False,
                    threshold=0.7,
                    detection_failed=True,
                ),
                AnomalyResult(anomaly_score=0.95, anomaly_map=None, is_anomalous=True, threshold=0.7),
            ]
        )

        # Patch only load() and predict() on the real AnomalibDetector class so
        # __init__(), zero-arg load(), and AnomalyResult.anomaly_score /
        # detection_failed contracts are exercised directly.
        with (
            patch.object(AnomalibDetector, "load", autospec=True, return_value=True) as mock_load,
            patch.object(
                AnomalibDetector,
                "predict",
                autospec=True,
                side_effect=lambda _self, _img: next(results),
            ),
        ):
            result = post_capture_review(
                version_dir, "cam_01", models, exports, flag_percentile=0.9,
            )

        mock_load.assert_called_once()
        assert result.get("skipped") is not True
        assert result["total_frames"] == 4
        assert result["scored_frames"] == 3
        assert result["skipped_frames"] == 1
        assert result["flagged_count"] == 1
        assert result["flagged_frames"][0]["filename"] == "baseline_00003.png"


# ---------------------------------------------------------------------------
# P1 #7: ActiveSampler no global thread mutation + ScheduledSampler day rollover
# ---------------------------------------------------------------------------


class TestSamplerFixes:
    def test_active_sampler_does_not_mutate_global_torch_or_faiss_threads(self, monkeypatch):
        from argus.capture.samplers import ActiveSampler

        fake_torch = MagicMock()
        fake_faiss = MagicMock()
        fake_faiss.IndexFlatIP.return_value = MagicMock()
        fake_timm = MagicMock()
        fake_model = MagicMock()
        fake_model.pretrained_cfg = {"input_size": (3, 224, 224)}
        fake_timm.create_model.return_value = fake_model

        monkeypatch.setattr(
            "argus.capture.samplers.get_active_sampler_unavailable_reason",
            lambda: None,
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "faiss", fake_faiss)
        monkeypatch.setitem(sys.modules, "timm", fake_timm)

        sampler = ActiveSampler(cpu_threads=1)
        sampler._ensure_model()

        fake_torch.set_num_threads.assert_not_called()
        fake_faiss.omp_set_num_threads.assert_not_called()

    def test_samplers_validate_positive_parameters(self):
        from argus.capture.samplers import ScheduledSampler, UniformSampler

        with pytest.raises(ValueError):
            UniformSampler(duration_hours=1.0, target_frames=0)
        with pytest.raises(ValueError):
            UniformSampler(duration_hours=0.0, target_frames=10)
        with pytest.raises(ValueError):
            ScheduledSampler({"morning": (8, 10)}, frames_per_period=0)

    def test_scheduled_sampler_resets_quota_across_days_not_mid_overnight(self):
        from argus.capture.samplers import ScheduledSampler

        frame = np.zeros((16, 16, 3), dtype=np.uint8)
        sampler = ScheduledSampler(
            schedule_periods={"morning": (8, 10), "night": (22, 2)},
            frames_per_period=1,
        )

        with patch("argus.capture.samplers.datetime") as mock_dt:
            # Day 1 morning: accept 1, then reject
            mock_dt.now.return_value = datetime(2026, 7, 1, 8, 30)
            ok, _ = sampler.should_accept(frame)
            assert ok is True
            sampler.on_frame_saved(frame, 0)
            ok2, meta2 = sampler.should_accept(frame)
            assert ok2 is False and meta2["reason"] == "quota_full"

            # Day 2 morning: quota resets for the new day
            mock_dt.now.return_value = datetime(2026, 7, 2, 8, 15)
            ok3, _ = sampler.should_accept(frame)
            assert ok3 is True

            # Day 1 overnight 23:30: accept 1
            mock_dt.now.return_value = datetime(2026, 7, 1, 23, 30)
            ok_n1, _ = sampler.should_accept(frame)
            assert ok_n1 is True
            sampler.on_frame_saved(frame, 1)

            # Day 2 00:30 (still same overnight window): stays quota_full
            mock_dt.now.return_value = datetime(2026, 7, 2, 0, 30)
            ok_n2, meta_n2 = sampler.should_accept(frame)
            assert ok_n2 is False and meta_n2["reason"] == "quota_full"

            # Day 2 23:00 (next night's window): resets and accepts
            mock_dt.now.return_value = datetime(2026, 7, 2, 23, 0)
            ok_n3, _ = sampler.should_accept(frame)
            assert ok_n3 is True


# ---------------------------------------------------------------------------
# P1 #8: TaskExecutionManager.mutate_if_stopped checks _prepared leases
# ---------------------------------------------------------------------------


class TestTaskExecutionMutateGuard:
    def test_mutate_if_stopped_blocks_while_prepared_lease_held(self, tmp_path):
        from argus.capture.task_execution_manager import (
            TaskExecutionError,
            TaskExecutionManager,
        )

        mgr = TaskExecutionManager(MagicMock(), MagicMock(), models_root=tmp_path)
        mgr._prepared["task-1"] = SimpleNamespace(lease_held=True)
        called = False

        def mutation():
            nonlocal called
            called = True
            return "mutated"

        with pytest.raises(TaskExecutionError) as exc_info:
            mgr.mutate_if_stopped("task-1", mutation)

        assert exc_info.value.code == "BUSY"
        assert called is False

        # Once prepared lease is released, mutation succeeds
        mgr._prepared["task-1"] = SimpleNamespace(lease_held=False)
        assert mgr.mutate_if_stopped("task-1", mutation) == "mutated"
        assert called is True


# ---------------------------------------------------------------------------
# P1 #9: AlertRecordingStore repair_all skips recording/pre.mp4 + locks readers
# ---------------------------------------------------------------------------


class TestAlertRecordingLockingAndRepair:
    def test_repair_all_skips_in_progress_pre_mp4_and_repairs_completed(self, tmp_path):
        from argus.storage.alert_recording import AlertRecordingStore

        store = AlertRecordingStore(archive_dir=tmp_path)

        # In-progress recording (pre.mp4) must NOT be touched by repair_all.
        rec_dir = tmp_path / "2026-07-01" / "cam_01" / "alert_active"
        rec_dir.mkdir(parents=True)
        (rec_dir / "pre.mp4").write_bytes(b"pre-video")
        (rec_dir / "metadata.json").write_text(
            json.dumps({"status": "recording", "fps": 15}), encoding="utf-8",
        )

        # Completed recording (recording.mp4) SHOULD be repaired.
        done_dir = tmp_path / "2026-07-01" / "cam_01" / "alert_done"
        done_dir.mkdir(parents=True)
        (done_dir / "recording.mp4").write_bytes(b"done-video")
        (done_dir / "metadata.json").write_text(
            json.dumps({"status": "complete", "fps": 15}), encoding="utf-8",
        )

        repaired_paths: list[Path] = []

        def fake_repair(path, _fps, _crf, _preset):
            repaired_paths.append(Path(path))
            return True

        with patch("argus.storage.alert_recording.repair_video_timestamps", side_effect=fake_repair):
            count = store.repair_all()

        assert count == 1
        assert repaired_paths == [done_dir / "recording.mp4"]
        done_meta = json.loads((done_dir / "metadata.json").read_text(encoding="utf-8"))
        active_meta = json.loads((rec_dir / "metadata.json").read_text(encoding="utf-8"))
        assert done_meta.get("pts_repaired") is True
        assert active_meta.get("pts_repaired") is None

    def test_readers_wait_for_alert_lock(self, tmp_path):
        from argus.storage.alert_recording import AlertRecordingStore, _alert_lock

        store = AlertRecordingStore(archive_dir=tmp_path)
        rec_dir = tmp_path / "2026-07-01" / "cam_01" / "alert_locked"
        (rec_dir / "heatmaps").mkdir(parents=True)
        (rec_dir / "recording.mp4").write_bytes(b"mp4")
        (rec_dir / "heatmaps" / "000000.jpg").write_bytes(b"jpg-bytes")

        reader_finished = threading.Event()
        result_holder: list[bytes | None] = []

        with _alert_lock(tmp_path, "alert_locked"):
            t = threading.Thread(
                target=lambda: (
                    result_holder.append(store.load_heatmap_frame("alert_locked", 0)),
                    reader_finished.set(),
                )
            )
            t.start()
            time.sleep(0.05)
            # Reader must stay blocked while lock is held.
            assert not reader_finished.is_set()

        assert reader_finished.wait(timeout=2.0)
        t.join(timeout=2.0)
        assert result_holder == [b"jpg-bytes"]


# ---------------------------------------------------------------------------
# P1 #10: BackupManager skips rotation on DB error & avoids same-second clash
# ---------------------------------------------------------------------------


class TestBackupManagerFixes:
    def _create_sqlite_db(self, db_path: Path) -> None:
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
            conn.execute("INSERT INTO t (v) VALUES ('ok')")
            conn.commit()
        finally:
            conn.close()

    def test_failed_db_backup_skips_rotation_and_removes_partial_dir(self, tmp_path):
        from argus.storage.backup import BackupManager

        db_path = tmp_path / "argus.db"
        self._create_sqlite_db(db_path)
        backup_dir = tmp_path / "backups"
        mgr = BackupManager(
            database_url=f"sqlite:///{db_path}",
            backup_dir=backup_dir,
            max_backups=2,
        )

        # Create 2 healthy backups at max_backups limit.
        b1 = mgr.create_backup()
        b2 = mgr.create_backup()
        assert b1["ok"] is True and b2["ok"] is True
        healthy_names = {b["name"] for b in mgr.list_backups()}
        assert len(healthy_names) == 2

        # Trigger SQLite failure on the 3rd backup.
        with patch("argus.storage.backup.sqlite3.connect", side_effect=sqlite3.OperationalError("disk full")):
            failed = mgr.create_backup()

        assert failed["ok"] is False
        assert "db_error" in failed
        assert not Path(failed["path"]).exists()
        # Both healthy backups must still exist (no destructive rotation!).
        assert {b["name"] for b in mgr.list_backups()} == healthy_names

    def test_same_second_backups_get_unique_names_and_remain_restorable(self, tmp_path):
        from argus.storage.backup import BackupManager

        db_path = tmp_path / "argus.db"
        self._create_sqlite_db(db_path)
        backup_dir = tmp_path / "backups"
        mgr = BackupManager(
            database_url=f"sqlite:///{db_path}",
            backup_dir=backup_dir,
            max_backups=5,
        )

        fixed_now = datetime(2026, 7, 14, 12, 30, 45, tzinfo=timezone.utc)
        with patch("argus.storage.backup.datetime") as mock_dt:
            mock_dt.now.return_value = fixed_now
            mock_dt.strptime = datetime.strptime
            r1 = mgr.create_backup()
            r2 = mgr.create_backup()

        assert r1["name"] == "argus_backup_20260714_123045"
        assert r2["name"] == "argus_backup_20260714_123045_001"
        assert Path(r1["path"]).is_dir() and Path(r2["path"]).is_dir()

        listed = mgr.list_backups()
        assert {b["name"] for b in listed} == {r1["name"], r2["name"]}
        assert all(b["created"] == "2026-07-14 12:30:45" for b in listed)
        assert mgr.restore_database(r2["name"]) is True
        assert mgr.delete_backup(r2["name"]) is True
