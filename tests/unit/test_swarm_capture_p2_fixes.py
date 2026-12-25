"""Regression tests for swarm capture-storage Phase 3 P2 audit fixes."""

from __future__ import annotations

import json
import os
import stat
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest

from argus.config.schema import ArgusConfig, CameraConfig, SceneGuardConfig


# ---------------------------------------------------------------------------
# P2 #1: baseline_job bounded pause_event.wait() against abort & deadline
# ---------------------------------------------------------------------------


class TestBaselineJobPauseBounds:
    def test_paused_job_aborts_promptly_without_unpausing(self, tmp_path):
        from argus.capture.baseline_job import (
            BaselineCaptureJobConfig,
            run_baseline_capture_job,
        )
        from argus.dashboard.tasks import TaskAbortedError

        cam_mgr = MagicMock()
        cam_mgr.is_anomaly_locked.return_value = False
        job_cfg = BaselineCaptureJobConfig(
            camera_id="cam_pause_abort",
            storage_path=str(tmp_path / "baselines"),
            target_frames=5,
            duration_hours=1.0,
            sampling_strategy="uniform",
            post_capture_review=False,
        )
        pause_ev = threading.Event()  # cleared => paused
        abort_ev = threading.Event()

        def trigger_abort():
            time.sleep(0.05)
            abort_ev.set()

        t = threading.Thread(target=trigger_abort, daemon=True)
        t.start()
        start = time.monotonic()
        with pytest.raises(TaskAbortedError):
            run_baseline_capture_job(
                lambda _p, _m: None,
                job_config=job_cfg,
                camera_manager=cam_mgr,
                pause_event=pause_ev,
                abort_event=abort_ev,
            )
        elapsed = time.monotonic() - start
        t.join(timeout=1.0)
        assert elapsed < 1.5

    def test_paused_job_exits_promptly_when_deadline_expires(self, tmp_path):
        from argus.capture.baseline_job import (
            BaselineCaptureJobConfig,
            run_baseline_capture_job,
        )

        cam_mgr = MagicMock()
        cam_mgr.is_anomaly_locked.return_value = False
        job_cfg = BaselineCaptureJobConfig(
            camera_id="cam_pause_deadline",
            storage_path=str(tmp_path / "baselines"),
            target_frames=5,
            duration_hours=0.12 / 3600.0,  # ~120ms deadline
            sampling_strategy="uniform",
            post_capture_review=False,
        )
        pause_ev = threading.Event()  # cleared => paused
        abort_ev = threading.Event()

        start = time.monotonic()
        with pytest.raises(RuntimeError, match="采集失败"):
            run_baseline_capture_job(
                lambda _p, _m: None,
                job_config=job_cfg,
                camera_manager=cam_mgr,
                pause_event=pause_ev,
                abort_event=abort_ev,
            )
        elapsed = time.monotonic() - start
        assert elapsed < 1.5


# ---------------------------------------------------------------------------
# P2 #2: stream_registry & go2rtc_manager cleanup, remove_runtime, HTTP lock
# ---------------------------------------------------------------------------


class TestStreamRegistryAndGo2RTCP2:
    def test_undeclare_initial_config_stream_honors_remove_runtime_false(self):
        from argus.streaming.stream_registry import StreamRegistry

        manager = MagicMock()
        manager.running = True
        manager.rtsp_port = 8554
        registry = StreamRegistry(manager)

        gige_cam = SimpleNamespace(
            camera_id="gige_01",
            source="192.0.2.50",
            protocol="gige",
            capture_script="scripts/gige.sh",
        )
        registry.reconcile([gige_cam])
        manager.stop.reset_mock()
        manager.start.reset_mock()

        removed = registry.undeclare_camera("gige_01", remove_runtime=False)
        assert removed is True
        manager.stop.assert_not_called()
        manager.start.assert_not_called()
        manager.remove_stream.assert_not_called()

    def test_restart_failure_clears_stale_initial_and_registered_state(self):
        from argus.streaming.stream_registry import StreamRegistry

        manager = MagicMock()
        manager.running = True
        manager.rtsp_port = 8554
        registry = StreamRegistry(manager)

        gige_1 = SimpleNamespace(
            camera_id="gige_01",
            source="192.0.2.50",
            protocol="gige",
            capture_script="scripts/gige1.sh",
        )
        registry.reconcile([gige_1])
        assert "gige_01" in registry._initial_config_streams
        assert "gige_01" in registry._registered
        assert "gige_01" in registry.resolutions

        gige_2 = SimpleNamespace(
            camera_id="gige_02",
            source="192.0.2.51",
            protocol="gige",
            capture_script="scripts/gige2.sh",
        )
        manager.start.side_effect = RuntimeError("port in use")

        with pytest.raises(RuntimeError, match="port in use"):
            registry.reconcile([gige_2])

        assert registry._initial_config_streams == {}
        assert registry._registered == {}
        assert registry.resolutions == {}

    def test_go2rtc_wait_for_ready_retries_transient_http_errors_and_serializes_http(self, tmp_path):
        from argus.streaming.go2rtc_manager import Go2RTCManager

        mgr = Go2RTCManager(config_dir=tmp_path, binary_path=tmp_path / "go2rtc")
        try:
            responses = iter(
                [
                    httpx.ReadTimeout("timeout"),
                    httpx.RemoteProtocolError("reset"),
                    SimpleNamespace(status_code=200),
                ]
            )
            fake_http = MagicMock()
            fake_http.get.side_effect = lambda _path: (
                (_ for _ in ()).throw(val)
                if isinstance((val := next(responses)), BaseException)
                else val
            )
            mgr._http = fake_http

            with (
                patch("argus.streaming.go2rtc_manager.time.sleep"),
                patch.object(mgr, "_wait_for_tcp_listener"),
            ):
                mgr._wait_for_ready()

            assert fake_http.get.call_count == 3

            # Verify concurrent HTTP calls serialize through _http_lock
            in_flight = 0
            overlap_seen = False

            def slow_get(_path):
                nonlocal in_flight, overlap_seen
                in_flight += 1
                if in_flight > 1:
                    overlap_seen = True
                time.sleep(0.03)
                in_flight -= 1
                resp = MagicMock()
                resp.json.return_value = {}
                return resp

            fake_http.get.side_effect = slow_get
            threads = [threading.Thread(target=mgr.list_streams) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=2.0)
            assert overlap_seen is False
        finally:
            mgr.close()


# ---------------------------------------------------------------------------
# P2 #3: __main__.py compute ownership transfer release + headless recording
# ---------------------------------------------------------------------------


class TestMainRuntimeP2:
    def _base_config(self, tmp_path: Path) -> ArgusConfig:
        cfg = ArgusConfig()
        cfg.storage.database_url = f"sqlite:///{tmp_path / 'argus.db'}"
        cfg.storage.baselines_dir = str(tmp_path / "baselines")
        cfg.storage.models_dir = str(tmp_path / "models")
        cfg.storage.exports_dir = str(tmp_path / "exports")
        cfg.storage.alerts_dir = str(tmp_path / "alerts")
        cfg.storage.inference_records_dir = str(tmp_path / "records")
        cfg.dashboard.go2rtc_enabled = False
        cfg.retraining.enabled = False
        return cfg

    def test_transfer_failure_releases_startup_compute_ownership(self, tmp_path):
        from argus.__main__ import _run_runtime, _shutdown_subsystems
        from argus.runtime.compute_ownership import ComputeOwnership

        cfg = self._base_config(tmp_path)
        cam = CameraConfig(
            camera_id="cam_01", name="Cam 1", source=str(tmp_path / "a.mp4"),
            protocol="file", scene_guard=SceneGuardConfig(enabled=False),
        )
        cfg.cameras = [cam]
        args = SimpleNamespace(
            config="configs/default.yaml", camera=None, verbose=False,
            no_dashboard=True, dev_video=False, dev_video_path=tmp_path / "d.avi",
            dev_video_motion="settle", dev_fast_training=True,
        )

        ownership = ComputeOwnership(path=tmp_path / "compute.lock")
        startup_owner = object()
        assert ownership.acquire(startup_owner)
        resources: dict[str, object] = {
            "compute_ownership": ownership,
            "startup_compute_owner": startup_owner,
        }
        health_ref: list = []

        try:
            with (
                patch("argus.__main__.CameraManager", return_value=MagicMock()),
                patch("argus.__main__.AlertRecordingStore") as mock_rec,
                patch.object(ownership, "transfer", return_value=False),
            ):
                mock_rec.return_value.repair_all.return_value = 0
                with pytest.raises(RuntimeError, match="could not be transferred"):
                    _run_runtime(args, cfg, [cam], resources, health_ref)
        finally:
            _shutdown_subsystems(**resources)

        # Ownership must be released so a fresh owner can immediately acquire it.
        fresh_owner = object()
        assert ownership.acquire(fresh_owner) is True
        assert ownership.release(fresh_owner) is True

    def test_no_dashboard_starts_continuous_recording_for_filtered_cameras_only(self, tmp_path):
        from argus.__main__ import _run_runtime, _shutdown_subsystems
        from argus.runtime.compute_ownership import ComputeOwnership

        cfg = self._base_config(tmp_path)
        cfg.continuous_recording.enabled = True
        cfg.continuous_recording.output_dir = str(tmp_path / "continuous")
        cam_a = CameraConfig(
            camera_id="cam_a", name="Cam A", source=str(tmp_path / "a.mp4"),
            protocol="file", scene_guard=SceneGuardConfig(enabled=False),
        )
        cam_b = CameraConfig(
            camera_id="cam_b", name="Cam B", source=str(tmp_path / "b.mp4"),
            protocol="file", scene_guard=SceneGuardConfig(enabled=False),
        )
        cfg.cameras = [cam_a, cam_b]
        args = SimpleNamespace(
            config="configs/default.yaml", camera="cam_a", verbose=False,
            no_dashboard=True, dev_video=False, dev_video_path=tmp_path / "d.avi",
            dev_video_motion="settle", dev_fast_training=True,
        )

        ownership = ComputeOwnership(path=tmp_path / "compute2.lock")
        startup_owner = object()
        assert ownership.acquire(startup_owner)
        resources: dict[str, object] = {
            "compute_ownership": ownership,
            "startup_compute_owner": startup_owner,
        }
        health_ref: list = []
        fake_mgr = MagicMock()
        fake_mgr.start_all.return_value = ["cam_a"]
        fake_mgr.is_running = False
        mock_rec_mgr = MagicMock()
        mock_ret_mgr = MagicMock()

        try:
            with (
                patch("argus.__main__.CameraManager", return_value=fake_mgr),
                patch("argus.__main__.TaskScheduler", return_value=MagicMock()),
                patch("argus.__main__.create_maintenance_tasks"),
                patch("argus.__main__._register_training_job_processing"),
                patch("argus.__main__._log_gpu_environment"),
                patch("argus.__main__.signal.signal"),
                patch("argus.__main__.AlertRecordingStore") as mock_alert_rec,
                patch(
                    "argus.storage.continuous_recorder.ContinuousRecordingManager",
                    return_value=mock_rec_mgr,
                ),
                patch(
                    "argus.storage.retention.RetentionManager",
                    return_value=mock_ret_mgr,
                ),
            ):
                mock_alert_rec.return_value.repair_all.return_value = 0
                _run_runtime(args, cfg, [cam_a], resources, health_ref)
        finally:
            _shutdown_subsystems(**resources)

        mock_rec_mgr.start_camera.assert_called_once_with("cam_a", cam_a.resolution)
        assert fake_mgr._continuous_recording_mgr is mock_rec_mgr
        mock_ret_mgr.start.assert_called_once()
        mock_rec_mgr.stop_all.assert_called_once()
        mock_ret_mgr.stop.assert_called_once()


# ---------------------------------------------------------------------------
# P2 #4: runtime/task_training.py serialized PipeConnection + broken pipe guard
# ---------------------------------------------------------------------------


class TestTaskTrainingChildPipeSafety:
    def test_training_child_guards_broken_pipe_on_error_and_serializes_access(self):
        from argus.runtime.task_training import _training_child

        in_use = 0
        overlap = False
        closed = False

        class FakeConn:
            def poll(self, timeout=0.0):
                nonlocal in_use, overlap
                in_use += 1
                if in_use > 1:
                    overlap = True
                time.sleep(min(timeout, 0.01))
                in_use -= 1
                return False

            def recv(self):
                raise EOFError

            def send(self, _payload):
                nonlocal in_use, overlap
                in_use += 1
                if in_use > 1:
                    overlap = True
                in_use -= 1
                raise BrokenPipeError("parent closed pipe")

            def close(self):
                nonlocal closed
                closed = True

        conn = FakeConn()
        with (
            patch("argus.runtime.task_training._training_child_authorized", return_value=True),
            patch(
                "argus.core.task_training.execute_training_plan",
                side_effect=RuntimeError("boom"),
            ),
        ):
            # Must not raise BrokenPipeError or call os._exit(2) when main finishes.
            _training_child(conn, {"execution_id": "exec-1"})

        assert closed is True
        assert overlap is False


# ---------------------------------------------------------------------------
# P2 #5: continuous_recorder traversal, naive/aware datetimes, FFmpeg backoff
# ---------------------------------------------------------------------------


class TestContinuousRecorderP2:
    @pytest.mark.parametrize("bad_id", ["../escape", "cam/01", "cam\\01", "..", "", "cam:1"])
    def test_rejects_path_traversal_camera_id(self, tmp_path, bad_id: str):
        from argus.storage.continuous_recorder import (
            ContinuousRecorder,
            ContinuousRecordingManager,
        )

        with pytest.raises(ValueError):
            ContinuousRecorder(bad_id, tmp_path)

        mgr = ContinuousRecordingManager(tmp_path)
        with pytest.raises(ValueError):
            mgr.start_camera(bad_id)
        with pytest.raises(ValueError):
            mgr.get_segments(bad_id)

    def test_get_segments_normalizes_naive_and_aware_datetimes(self, tmp_path):
        from argus.storage.continuous_recorder import ContinuousRecordingManager

        seg_dir = tmp_path / "2026-07-01" / "cam_01"
        seg_dir.mkdir(parents=True)
        mp4 = seg_dir / "cam_01_10_00_00_abcdef.mp4"
        mp4.write_bytes(b"fake-mp4")

        mgr = ContinuousRecordingManager(tmp_path)
        now_naive = datetime.now(timezone.utc).replace(tzinfo=None)
        segs = mgr.get_segments(
            "cam_01",
            start=now_naive - timedelta(hours=1),
            end=now_naive + timedelta(hours=1),
        )
        assert len(segs) == 1
        assert segs[0].segment_path == mp4

    def test_persistent_open_failure_uses_bounded_backoff(self, tmp_path):
        from argus.storage.continuous_recorder import ContinuousRecorder

        rec = ContinuousRecorder("cam_backoff", tmp_path, resolution=(64, 64))
        fake_writer = MagicMock()
        fake_writer.isOpened.return_value = False

        with (
            patch.object(rec, "_open_ffmpeg_writer", return_value=None) as mock_ff,
            patch("argus.storage.continuous_recorder.cv2.VideoWriter", return_value=fake_writer),
        ):
            for i in range(10):
                rec._ensure_segment(1000.0 + i * 0.05)

        # Backoff must prevent per-frame spawn storms (only 1 open attempt inside 1s window).
        assert mock_ff.call_count == 1
        assert rec._consecutive_open_failures == 1
        assert rec._next_open_retry_ts > time.monotonic()


# ---------------------------------------------------------------------------
# P2 #6: inference_store per-record error isolation during shutdown drain
# ---------------------------------------------------------------------------


class TestInferenceStoreShutdownDrain:
    def test_shutdown_drain_continues_past_failing_record(self, tmp_path):
        from argus.storage.inference_store import InferenceRecordStore

        store = InferenceRecordStore(base_dir=tmp_path)

        class BadRecord:
            camera_id = "cam_01"
            frame_id = "bad_frame"

            def to_dict(self):
                raise RuntimeError("corrupt record")

        class GoodRecord:
            camera_id = "cam_01"

            def __init__(self, fid: str):
                self.frame_id = fid

            def to_dict(self):
                return {"frame_id": self.frame_id, "ok": True}

        store.submit(BadRecord())
        store.submit(GoodRecord("good_1"))
        store.submit(BadRecord())
        store.submit(GoodRecord("good_2"))

        # Signal stop immediately so _writer_loop goes straight to shutdown drain.
        store._stop.set()
        store._writer_loop()

        written = sorted(p.name for p in tmp_path.rglob("*.json"))
        assert written == ["good_1.json", "good_2.json"]


# ---------------------------------------------------------------------------
# P2 #7 & #8: scene_workflow snapshot symlink resilience + trusted-root symlink checks
# ---------------------------------------------------------------------------


class TestSymlinkRootAnchoringAndSnapshotResilience:
    def test_scene_workflow_snapshot_skips_symlinked_reference_and_allows_symlinked_host_parent(
        self, tmp_path, monkeypatch,
    ):
        from argus.storage.scene_workflow import SceneWorkflowService

        host_parent = tmp_path / "host_mount"
        baselines_dir = host_parent / "baselines"
        profiles_dir = host_parent / "profiles"
        cam_dir = baselines_dir / "cam_01" / "default" / "v001"
        cam_dir.mkdir(parents=True)
        profiles_dir.mkdir(parents=True)

        good_img = cam_dir / "good.png"
        good_img.write_bytes(b"png-good")
        bad_img = cam_dir / "bad_link.png"
        bad_img.write_bytes(b"png-link")

        orig_lstat = Path.lstat

        def simulated_lstat(path_self, *args, **kwargs):
            # Host ancestor above baselines_dir reports as symlink (e.g. /opt/argus),
            # AND bad_img inside baselines_dir reports as symlink.
            if path_self == host_parent or path_self == bad_img:
                return SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0)
            return orig_lstat(path_self, *args, **kwargs)

        monkeypatch.setattr(Path, "lstat", simulated_lstat)

        svc = SceneWorkflowService(
            baselines_dir=baselines_dir,
            profiles_dir=profiles_dir,
            database=None,
            registry=None,
        )
        snap = svc.snapshot("cam_01")

        # Symlinked host ancestor did NOT break snapshot, good.png was kept,
        # and bad_link.png was skipped into issues rather than crashing 500.
        assert [r["path"] for r in snap["references"]] == ["default/v001/good.png"]
        assert any(issue.get("reference") == "bad_link.png" for issue in snap["issues"])

    def test_analysis_tasks_trusted_artifact_ignores_symlinked_host_parent(
        self, tmp_path, monkeypatch,
    ):
        from argus.storage.analysis_tasks import (
            AnalysisTaskService,
            AnalysisTaskValidationError,
        )
        from argus.storage.database import Database

        host_parent = tmp_path / "host_vol"
        models_root = host_parent / "models"
        models_root.mkdir(parents=True)
        good_onnx = models_root / "det.onnx"
        good_onnx.write_bytes(b"onnx-bytes")
        bad_onnx = models_root / "link.onnx"
        bad_onnx.write_bytes(b"onnx-link")

        db = Database(database_url="sqlite:///:memory:")
        db.initialize()
        try:
            svc = AnalysisTaskService(db, models_root=models_root)
            orig_lstat = Path.lstat
            orig_is_symlink = Path.is_symlink

            def fake_lstat(path_self, *args, **kwargs):
                if path_self in (host_parent, bad_onnx):
                    return SimpleNamespace(st_mode=stat.S_IFLNK | 0o777, st_file_attributes=0)
                return orig_lstat(path_self, *args, **kwargs)

            def fake_is_symlink(path_self):
                if path_self in (host_parent, bad_onnx):
                    return True
                return orig_is_symlink(path_self)

            monkeypatch.setattr(Path, "lstat", fake_lstat)
            monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)

            resolved, digest = svc._trusted_artifact("det.onnx")
            assert resolved == good_onnx.resolve()
            assert len(digest) == 64

            with pytest.raises(AnalysisTaskValidationError, match="links"):
                svc._trusted_artifact("link.onnx")
        finally:
            db.close()

    def test_release_evidence_has_symlink_component_stops_at_trusted_root(
        self, tmp_path, monkeypatch,
    ):
        from argus.storage.release_evidence import _has_symlink_component

        host_parent = tmp_path / "opt_link"
        trusted_root = host_parent / "evidence"
        nested = trusted_root / "sub"
        nested.mkdir(parents=True)
        good = nested / "report.json"
        good.write_text("{}", encoding="utf-8")
        bad = nested / "link.json"
        bad.write_text("{}", encoding="utf-8")

        orig_is_symlink = Path.is_symlink

        def fake_is_symlink(path_self):
            if path_self in (host_parent, bad):
                return True
            return orig_is_symlink(path_self)

        monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)

        assert _has_symlink_component(good, stop_at=trusted_root) is False
        assert _has_symlink_component(bad, stop_at=trusted_root) is True


# ---------------------------------------------------------------------------
# P2 #9: task_workflows.py Win64 explicit ctypes WinDLL prototypes
# ---------------------------------------------------------------------------


class TestTaskWorkflowsProcessAliveWin64:
    @pytest.mark.skipif(os.name != "nt", reason="Windows-specific Win64 ctypes check")
    def test_win32_kernel32_has_explicit_win64_prototypes(self):
        import ctypes
        from ctypes import wintypes

        from argus.storage.task_workflows import _get_win32_kernel32, _process_alive

        kernel = _get_win32_kernel32()
        assert kernel.OpenProcess.restype == wintypes.HANDLE
        assert kernel.OpenProcess.argtypes == [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        assert kernel.GetExitCodeProcess.restype == wintypes.BOOL
        assert kernel.GetExitCodeProcess.argtypes == [
            wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD),
        ]
        assert kernel.CloseHandle.restype == wintypes.BOOL
        assert kernel.CloseHandle.argtypes == [wintypes.HANDLE]

        assert _process_alive(os.getpid()) is True
        # Extremely unlikely PID: OpenProcess fails with ERROR_INVALID_PARAMETER (87) -> False
        assert _process_alive(2_000_000_000) is False


# ---------------------------------------------------------------------------
# P2 #10: task_events.py exponential failure backoff on failing head outbox row
# ---------------------------------------------------------------------------


class TestTaskEventsOutboxBackoff:
    def test_outbox_failure_applies_exponential_backoff_and_resets_on_success(self, tmp_path):
        from argus.storage.database import Database
        from argus.storage.models import OutboxEvent
        from argus.storage.task_events import TaskEventService

        db = Database(database_url="sqlite:///:memory:")
        db.initialize()
        try:
            with db.get_session() as session:
                session.add(
                    OutboxEvent(
                        event_id="evt-1",
                        topic="task_events",
                        event_type="task_event_created",
                        resource_id="evt-1",
                        payload_json=json.dumps({
                            "event_id": "evt-1",
                            "task_id": "t1",
                            "camera_id": "cam1",
                            "revision": 1,
                        }),
                        status="pending",
                    )
                )
                session.commit()

            should_accept = False
            broadcaster_calls = 0

            def broadcaster(_topic, _payload, **_kw):
                nonlocal broadcaster_calls
                broadcaster_calls += 1
                return should_accept

            svc = TaskEventService(
                db, task_service=MagicMock(), evidence_root=tmp_path, broadcaster=broadcaster,
            )

            # Rapid repeated _deliver_outbox calls must be throttled after the first failure.
            for _ in range(5):
                svc._deliver_outbox()
            assert broadcaster_calls == 1
            assert svc._outbox_backoff_s == 0.5

            # Simulate backoff window expiring -> second attempt doubles backoff to 1.0s.
            svc._outbox_next_attempt_at = 0.0
            svc._deliver_outbox()
            assert broadcaster_calls == 2
            assert svc._outbox_backoff_s == 1.0

            # Once broadcaster recovers and backoff expires, delivery succeeds & resets backoff.
            should_accept = True
            svc._outbox_next_attempt_at = 0.0
            svc._deliver_outbox()
            assert broadcaster_calls == 3
            assert svc._outbox_backoff_s == 0.0
            assert svc._outbox_next_attempt_at == 0.0
        finally:
            db.close()


# ---------------------------------------------------------------------------
# P2 #11: frame_filter.py dedup TOCTOU race eliminated
# ---------------------------------------------------------------------------


class TestFrameFilterDedupAtomicity:
    def test_concurrent_identical_frames_only_accept_one(self):
        from argus.capture.frame_filter import FilterConfig, FrameFilter

        ff = FrameFilter(
            FilterConfig(
                enable_blur_filter=False,
                enable_exposure_filter=False,
                enable_person_filter=False,
                enable_entropy_filter=False,
                enable_dedup_filter=True,
                dedup_ssim_threshold=0.98,
            )
        )
        rng = np.random.default_rng(123)
        seed_frame = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        candidate = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        assert ff.evaluate(seed_frame).accepted is True

        barrier = threading.Barrier(2)
        first_round_entered = 0
        count_lock = threading.Lock()
        real_ssim = FrameFilter._compute_ssim

        def synced_ssim(img1, img2):
            nonlocal first_round_entered
            with count_lock:
                should_sync = first_round_entered < 2
                if should_sync:
                    first_round_entered += 1
            if should_sync:
                barrier.wait(timeout=2.0)
            return real_ssim(img1, img2)

        results = []
        with patch.object(FrameFilter, "_compute_ssim", side_effect=synced_ssim):
            threads = [
                threading.Thread(target=lambda: results.append(ff.evaluate(candidate)))
                for _ in range(2)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)

        assert len(results) == 2
        accepted = [r for r in results if r.accepted]
        rejected = [r for r in results if not r.accepted]
        assert len(accepted) == 1
        assert len(rejected) == 1
        assert rejected[0].reason == "duplicate"


# ---------------------------------------------------------------------------
# P2 #12: model_release_service.py unified rollback evidence builder
# ---------------------------------------------------------------------------


class TestModelReleaseServiceRollbackAlignment:
    def test_rollback_readiness_and_execute_share_build_rollback_evidence(
        self, tmp_path, monkeypatch,
    ):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        from argus.storage.model_release_service import (
            ModelReleaseService,
            RuntimeReleaseCommit,
            RuntimeReleaseIdentity,
            RuntimeReleasePreparation,
        )
        from argus.storage.models import (
            Base,
            ModelRecord,
            ModelReleaseOperation,
            ModelVersionEvent,
        )
        from argus.storage.release_evidence import ReleaseEvidenceValidation
        from argus.storage.release_pipeline import ReleasePipeline

        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        sessions = sessionmaker(bind=engine)
        artifact = tmp_path / "model.pt"
        artifact.write_bytes(b"weights")

        valid_ev = ReleaseEvidenceValidation(
            True, (), '{"ok":true}', "1" * 64,
        )
        sources = {"regression_report_path": str(tmp_path / "rep.json")}

        try:
            with sessions() as session:
                for ver, stage, active, rev in (
                    ("target", "retired", False, 2),
                    ("current", "production", True, 1),
                ):
                    session.add(
                        ModelRecord(
                            model_version_id=ver,
                            camera_id="cam_01",
                            model_type="patchcore",
                            model_hash="a" * 64,
                            data_hash="b" * 16,
                            model_path=str(artifact),
                            stage=stage,
                            is_active=active,
                            release_revision=rev,
                            release_evidence_json=valid_ev.canonical_json,
                            release_evidence_sha256=valid_ev.sha256,
                        )
                    )
                session.add(
                    ModelReleaseOperation(
                        operation_id="hist-1",
                        model_version_id="target",
                        camera_id="cam_01",
                        from_stage="canary",
                        target_stage="production",
                        status="applied",
                        expected_revision=0,
                        applied_revision=1,
                        requested_by="orig-op",
                        requested_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                        desired_state_json=json.dumps({"release_evidence_sources": sources}),
                    )
                )
                session.add(
                    ModelVersionEvent(
                        camera_id="cam_01",
                        from_version="target",
                        to_version="target",
                        from_stage="canary",
                        to_stage="production",
                        triggered_by="orig-op",
                    )
                )
                session.commit()

            class Tx:
                def commit(self):
                    return RuntimeReleaseCommit(True, state={"ok": True})

                def abort(self):
                    return RuntimeReleaseCommit(True)

                def finalize(self):
                    return RuntimeReleaseCommit(True)

            service = ModelReleaseService(
                sessions,
                ReleasePipeline(sessions),
                runtime_prepare=lambda plan: RuntimeReleasePreparation(
                    True,
                    identity=RuntimeReleaseIdentity(
                        camera_id=plan.camera_id,
                        model_version_id=plan.model_version_id,
                        target_stage=plan.target_stage,
                        runtime_artifact_sha256=plan.runtime_artifact_sha256,
                    ),
                    transaction=Tx(),
                ),
            )

            monkeypatch.setattr(
                "argus.storage.model_registry.validate_persisted_release_evidence",
                lambda _rec: valid_ev,
            )
            monkeypatch.setattr(
                "argus.storage.release_pipeline.validate_release_evidence",
                lambda *_a, **_kw: valid_ev,
            )
            monkeypatch.setattr(
                "argus.storage.release_evidence.build_release_evidence_from_sources",
                lambda _s, **kw: {"operator": kw["operator_id"], "approved_at": kw["approved_at"]},
            )

            spy_calls: list[str] = []
            orig_helper = service._build_rollback_evidence

            def spy_helper(model, context, operator_id, approved_time):
                spy_calls.append(operator_id)
                return orig_helper(model, context, operator_id, approved_time)

            monkeypatch.setattr(service, "_build_rollback_evidence", spy_helper)

            readiness = service.rollback_readiness("target")
            assert readiness["expected_revision"] == 2
            assert spy_calls == ["orig-op"]

            op, _ = service.submit_rollback(
                model_version_id="target",
                source_model_version_id="current",
                source_release_revision=1,
                expected_revision=2,
                requested_by="new-reviewer",
                reason="restore validated model",
                idempotency_key="rb-align-1",
            )
            applied, _ = service.execute_operation(op.operation_id)
            assert applied.status == "applied"
            assert spy_calls == ["orig-op", "new-reviewer"]
        finally:
            engine.dispose()
