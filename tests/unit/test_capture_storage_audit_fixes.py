"""Regression tests for Capture, Streaming, Storage, Scheduler, Corroboration & Bootstrap fixes."""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from argus.alerts.grader import Alert
from argus.capture.camera import CameraCapture, CameraState, FrameData
from argus.capture.frame_buffer import LatestFrameBuffer
from argus.capture.gige_capture import GigECapture, _MAX_RAW_BUF_BYTES
from argus.capture.manager import CameraManager
from argus.capture.quality import CaptureStats
from argus.capture.surface_tracker import SurfaceTracker
from argus.config.schema import (
    AlertConfig,
    AlertSeverity,
    AnomalyConfig,
    CameraConfig,
    CameraOverlapConfig,
    CrossCameraConfig,
    MOG2Config,
    PersonFilterConfig,
    SceneGuardConfig,
    SimplexConfig,
)
from argus.core.alert_ring_buffer import (
    FrameSnapshot,
    RecordingStatus,
    SolidifiedRecording,
)
from argus.core.correlation import CameraOverlapPair, CrossCameraCorrelator
from argus.core.frame_identity import build_frame_identity
from argus.core.inference_queue import InferenceQueue
from argus.core.scheduler import (
    _resolve_dataset_selection_for_retrain,
    create_backbone_retraining_task,
)
from argus.core.video_encoder import (
    Mp4Encoder,
    concat_mp4,
    repair_video_timestamps,
)
from argus.storage.alert_recording import AlertRecordingStore, _validate_id
from argus.storage.backup import BackupManager
from argus.storage.continuous_recorder import (
    ContinuousRecorder,
    ContinuousRecordingManager,
    _FFmpegWriter,
)
from argus.storage.database import Database
from argus.storage.inference_buffer import InferenceBuffer
from argus.storage.inference_store import InferenceRecordStore
from argus.storage.models import (
    AlertRecord,
    Base,
    InferenceRecord,
    ModelRecord,
    ModelVersionEvent,
    ShadowInferenceLog,
)
from argus.storage.release_pipeline import ReleasePipeline, StageTransitionError
from argus.storage.retention import RetentionManager, _ARCHIVE_COMPLETE_MARKER
from argus.streaming import go2rtc_manager as go2rtc_mod
from argus.streaming import preview_gateway
from argus.streaming.go2rtc_manager import Go2RTCManager
from argus.streaming.preview_gateway import probe_source_blocking
from argus.streaming.stream_registry import StreamRegistry


def _make_jpeg(width: int = 64, height: int = 48, value: int = 120) -> bytes:
    frame = np.full((height, width, 3), value, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert ok
    return buf.tobytes()


def _make_recording(
    alert_id: str = "ALT-AUDIT-001",
    camera_id: str = "cam_01",
    frame_count: int = 3,
    status: RecordingStatus = RecordingStatus.RECORDING,
) -> SolidifiedRecording:
    ts = time.time()
    frames = [
        FrameSnapshot(
            timestamp=ts + i,
            frame_jpeg=_make_jpeg(value=50 + i * 30),
            anomaly_score=0.2 + i * 0.1,
            simplex_score=None,
            cusum_evidence={"cam_01:default": 0.4},
            yolo_persons=[],
            frame_number=i,
        )
        for i in range(frame_count)
    ]
    return SolidifiedRecording(
        alert_id=alert_id,
        camera_id=camera_id,
        severity="high",
        trigger_timestamp=ts,
        trigger_frame_index=frame_count - 1,
        frames=frames,
        fps=10,
        status=status,
    )


# ---------------------------------------------------------------------------
# 1. AlertRecordingStore & Mp4Encoder fixes
# ---------------------------------------------------------------------------


class TestAlertRecordingAndEncoderFixes:
    @pytest.mark.parametrize(
        "bad_id",
        ["", ".", "..", "../escape", "a/b", "a\\b", "bad\x00id"],
    )
    def test_validate_id_rejects_traversal_and_separators(self, bad_id, tmp_path):
        with pytest.raises(ValueError):
            _validate_id(bad_id)

        store = AlertRecordingStore(archive_dir=str(tmp_path))
        assert store._find_recording_dir(bad_id) is None
        assert store.delete_recording(bad_id) is False

        outside_marker = tmp_path / "keep_me.txt"
        outside_marker.write_text("safe", encoding="utf-8")
        assert outside_marker.exists()

        rec = _make_recording(alert_id=bad_id)
        with pytest.raises(ValueError):
            store.save(rec)

    def test_reindex_moov_breaks_on_zero_box_size_no_infinite_loop(self, tmp_path):
        store = AlertRecordingStore(archive_dir=str(tmp_path))
        rec_dir = tmp_path / "2026-01-01" / "cam_01" / "ALT-CORRUPT-MP4"
        rec_dir.mkdir(parents=True)
        # ftyp box size = 16, followed by a 'free' box with box_size = 0
        malformed = (
            (16).to_bytes(4, "big")
            + b"ftyp"
            + b"\x00" * 8
            + (0).to_bytes(4, "big")
            + b"free"
            + b"\x00" * 32
        )
        mp4 = rec_dir / "recording.mp4"
        mp4.write_bytes(malformed)

        # Must terminate promptly rather than looping forever on box_size == 0
        count = store.reindex_moov()
        assert count == 0

    def test_append_post_frames_preserves_pre_mp4_when_json_fails(self, tmp_path):
        store = AlertRecordingStore(archive_dir=str(tmp_path))
        rec_path, _ = store.save(_make_recording(alert_id="ALT-ATOMIC-POST"))
        rec_dir = Path(rec_path)
        assert (rec_dir / "pre.mp4").is_file()

        bad_post = [
            FrameSnapshot(
                timestamp=time.time(),
                frame_jpeg=_make_jpeg(),
                anomaly_score=float("nan"),  # disallowed by strict JSON
                simplex_score=None,
                cusum_evidence={},
                yolo_persons=[],
                frame_number=10,
            )
        ]

        with pytest.raises(ValueError):
            store.append_post_frames("ALT-ATOMIC-POST", bad_post)

        # pre.mp4 must remain intact and no temp post.mp4 / recording.mp4 left behind
        assert (rec_dir / "pre.mp4").is_file()
        assert not (rec_dir / "post.mp4").exists()
        assert not (rec_dir / "recording.mp4").exists()
        assert store.load_metadata("ALT-ATOMIC-POST")["status"] == "recording"

    def test_append_post_frames_rolls_back_on_metadata_write_failure(
        self, tmp_path, monkeypatch,
    ):
        store = AlertRecordingStore(archive_dir=str(tmp_path))
        rec_path, _ = store.save(_make_recording(alert_id="ALT-META-FAIL"))
        rec_dir = Path(rec_path)
        orig_signals = (rec_dir / "signals.json").read_text(encoding="utf-8")

        from argus.storage import alert_recording as ar_mod

        real_atomic_write = ar_mod._atomic_write_text

        def fail_on_metadata(path: Path, content: str) -> None:
            if path.name == "metadata.json":
                raise OSError("disk full on metadata")
            real_atomic_write(path, content)

        monkeypatch.setattr(ar_mod, "_atomic_write_text", fail_on_metadata)

        post = [
            FrameSnapshot(
                timestamp=time.time(),
                frame_jpeg=_make_jpeg(value=200),
                anomaly_score=0.5,
                simplex_score=None,
                cusum_evidence={},
                yolo_persons=[],
                frame_number=3,
            )
        ]
        with pytest.raises(OSError, match="disk full on metadata"):
            store.append_post_frames("ALT-META-FAIL", post)

        assert (rec_dir / "pre.mp4").is_file()
        assert not (rec_dir / "post.mp4").exists()
        assert not (rec_dir / "recording.mp4").exists()
        assert (rec_dir / "signals.json").read_text(encoding="utf-8") == orig_signals

    def test_mp4_encoder_context_manager_and_nonzero_exit_raises(
        self, tmp_path, monkeypatch,
    ):
        released = []

        class FailingWriter:
            returncode = 1

            def write(self, _frame):
                pass

            def isOpened(self):
                return True

            def release(self):
                released.append(True)

        monkeypatch.setattr(
            "argus.core.video_encoder._create_video_writer",
            lambda *_a, **_kw: FailingWriter(),
        )

        # Exception inside `with` still releases writer
        with pytest.raises(RuntimeError, match="boom"):
            with Mp4Encoder(tmp_path / "ctx.mp4", fps=10, width=64, height=48):
                raise RuntimeError("boom")
        assert len(released) == 1

        # Non-zero FFmpeg exit code raises in finalize()
        out_path = tmp_path / "fail.mp4"
        out_path.write_bytes(b"")
        with Mp4Encoder(out_path, fps=10, width=64, height=48) as enc:
            with pytest.raises(RuntimeError, match="exit code 1"):
                enc.finalize()
        assert not out_path.exists()

    def test_mp4_encoder_finalize_raises_on_empty_output(self, tmp_path, monkeypatch):
        class EmptyWriter:
            returncode = 0

            def write(self, _frame):
                pass

            def isOpened(self):
                return True

            def release(self):
                pass

        monkeypatch.setattr(
            "argus.core.video_encoder._create_video_writer",
            lambda *_a, **_kw: EmptyWriter(),
        )
        out_path = tmp_path / "empty.mp4"
        with Mp4Encoder(out_path, fps=10, width=64, height=48) as enc:
            with pytest.raises(RuntimeError, match="missing or empty"):
                enc.finalize()

    def test_concat_mp4_closes_in_pre_when_post_open_fails(self, tmp_path, monkeypatch):
        closed = []

        class FakeContainer:
            def close(self):
                closed.append(True)

        calls = 0

        def fake_av_open(_path):
            nonlocal calls
            calls += 1
            if calls == 1:
                return FakeContainer()
            raise OSError("corrupt post.mp4")

        monkeypatch.setattr("argus.core.video_encoder.av.open", fake_av_open)
        with pytest.raises(OSError, match="corrupt post.mp4"):
            concat_mp4(tmp_path / "pre.mp4", tmp_path / "post.mp4", tmp_path / "out.mp4")
        assert closed == [True]

    def test_repair_video_timestamps_guards_nonpositive_fps(self, tmp_path):
        fake = tmp_path / "video.mp4"
        fake.write_bytes(b"not-needed")
        assert repair_video_timestamps(fake, fps=0) is False
        assert repair_video_timestamps(fake, fps=-5) is False

    def test_cleanup_old_skips_already_archived_and_path_cache_bounded(self, tmp_path):
        store = AlertRecordingStore(archive_dir=str(tmp_path))
        store._PATH_CACHE_MAX_SIZE = 3
        for i in range(6):
            store._cache_put(f"alert-{i}", tmp_path / f"alert-{i}")
        assert len(store._path_cache) == 3
        assert "alert-0" not in store._path_cache
        assert "alert-5" in store._path_cache

        rec_path, _ = store.save(_make_recording(alert_id="ALT-OLD-SKIP"))
        date_dir = Path(rec_path).parent.parent
        date_dir.rename(date_dir.parent / "2020-01-01")

        assert store.cleanup_old(max_age_days=1) == 1
        # Second pass must skip status == "archived"
        assert store.cleanup_old(max_age_days=1) == 0


# ---------------------------------------------------------------------------
# 2. BackupManager fixes
# ---------------------------------------------------------------------------


class TestBackupManagerFixes:
    @pytest.mark.parametrize("bad_name", [".", "..", "../other", "a/b", "a\\b", "backup-2026"])
    def test_rejects_invalid_backup_names_and_never_wipes_dir(self, tmp_path, bad_name):
        db_path = tmp_path / "argus.db"
        backup_dir = tmp_path / "backups"
        mgr = BackupManager(database_url=f"sqlite:///{db_path}", backup_dir=backup_dir)
        sentinel = backup_dir / "keep.txt"
        sentinel.write_text("important", encoding="utf-8")

        assert mgr.delete_backup(bad_name) is False
        assert mgr.restore_database(bad_name) is False
        assert backup_dir.exists()
        assert sentinel.exists()

    def test_wal_restore_uses_sqlite_backup_without_wal_corruption(self, tmp_path):
        db_path = tmp_path / "argus.db"
        backup_dir = tmp_path / "backups"

        # Create WAL-mode DB with initial state
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, val TEXT)")
        conn.execute("INSERT INTO items (val) VALUES ('before_backup')")
        conn.commit()

        mgr = BackupManager(database_url=f"sqlite:///{db_path}", backup_dir=backup_dir)
        res = mgr.create_backup()
        backup_name = Path(res["path"]).name

        # Write post-backup data into WAL without checkpointing
        conn.execute("INSERT INTO items (val) VALUES ('after_backup_wal')")
        conn.commit()
        assert [r[0] for r in conn.execute("SELECT val FROM items").fetchall()] == [
            "before_backup",
            "after_backup_wal",
        ]

        # Restore while WAL sidecar is present
        assert mgr.restore_database(backup_name) is True

        # Verify restored DB is intact and does NOT replay stale WAL data
        rows = [r[0] for r in conn.execute("SELECT val FROM items").fetchall()]
        integrity = conn.execute("PRAGMA quick_check").fetchone()[0]
        conn.close()
        assert integrity == "ok"
        assert rows == ["before_backup"]


# ---------------------------------------------------------------------------
# 3. GigECapture fixes
# ---------------------------------------------------------------------------


class TestGigECaptureFixes:
    def test_dynamic_buffer_growth_and_bounds_validation(self):
        cap = GigECapture(camera_id="gige_1", source="192.0.2.10", resolution=(4, 4), fps_target=0)
        cap._state.connected = True
        assert cap._raw_buf.nbytes == 4 * 4 * 4

        # Construct a 16x16 Mono8 source buffer (256 bytes > initial 64-byte _raw_buf)
        src_pixels = np.full((16, 16), 77, dtype=np.uint8)
        frame_info = SimpleNamespace(nWidth=16, nHeight=16, nFrameLen=256)
        frame_out = SimpleNamespace(stFrameInfo=frame_info, pBufAddr=src_pixels.ctypes.data)
        cap._frame_out = frame_out

        freed = []

        class FakeCam:
            def MV_CC_GetImageBuffer(self, _out, _timeout):
                return 0

            def MV_CC_FreeImageBuffer(self, _out):
                freed.append(True)

        cap._cam = FakeCam()
        frame = cap.read()
        assert frame is not None
        assert frame.resolution == (16, 16)
        assert frame.frame.shape == (16, 16, 3)
        assert int(frame.frame[0, 0, 0]) == 77
        assert cap._raw_buf.nbytes >= 256
        assert len(freed) == 1

        # Truncated frame (buf_size < w * h) must be rejected cleanly
        frame_info.nFrameLen = 10
        assert cap.read() is None
        assert len(freed) == 2

        # Oversized frame (> 64 MB cap) must be rejected cleanly
        frame_info.nWidth = 10000
        frame_info.nHeight = 10000
        frame_info.nFrameLen = _MAX_RAW_BUF_BYTES + 1
        assert cap.read() is None
        assert len(freed) == 3

    def test_throttle_wakes_immediately_on_stop(self):
        cap = GigECapture(camera_id="gige_1", source="192.0.2.10", resolution=(4, 4), fps_target=1)
        cap._state.connected = True
        cap._state.last_frame_time = time.monotonic()
        cap._cam = MagicMock()

        t0 = time.monotonic()
        threading.Timer(0.05, cap.request_stop).start()
        assert cap.read() is None
        assert time.monotonic() - t0 < 0.5


# ---------------------------------------------------------------------------
# 4. InferenceBuffer & InferenceRecordStore fixes
# ---------------------------------------------------------------------------


class TestInferenceBufferFixes:
    def test_overflow_during_flush_never_drops_newer_unflushed_records(self, tmp_path):
        db = Database(database_url=f"sqlite:///{tmp_path / 'buf.db'}")
        db.initialize()
        try:
            buf = InferenceBuffer(db, flush_seconds=3600, max_size=3)
            for i in range(3):
                buf.append(
                    InferenceRecord(
                        camera_id="cam_01",
                        zone_id="default",
                        frame_number=i,
                        timestamp=float(i),
                        anomaly_score=0.1 * i,
                        was_alert=False,
                    )
                )

            real_save = db.save_inference_batch

            def save_while_overflowing(batch):
                # Append 2 new records while DB save is running, causing r0 and r1
                # to be evicted from the deque before _flush() removes its batch.
                for j in (10, 11):
                    buf.append(
                        InferenceRecord(
                            camera_id="cam_01",
                            zone_id="default",
                            frame_number=j,
                            timestamp=float(j),
                            anomaly_score=0.5,
                            was_alert=False,
                        )
                    )
                return real_save(batch)

            with patch.object(db, "save_inference_batch", side_effect=save_while_overflowing):
                buf._flush()

            # Both newly appended records (10, 11) MUST still be in the buffer!
            assert buf.pending_count == 2
            buf._flush()
            assert buf.pending_count == 0
            assert db.get_inference_stats("cam_01")["total_frames"] == 5
        finally:
            db.close()

    def test_retry_after_transient_db_error_inserts_fresh_orm_instances(self, tmp_path):
        db = Database(database_url=f"sqlite:///{tmp_path / 'retry.db'}")
        db.initialize()
        try:
            buf = InferenceBuffer(db, flush_seconds=3600, max_size=10)
            buf.append(
                InferenceRecord(
                    camera_id="cam_01",
                    zone_id="default",
                    frame_number=1,
                    timestamp=1.0,
                    anomaly_score=0.4,
                    was_alert=False,
                )
            )
            attempts = 0
            real_save = db.save_inference_batch

            def fail_once(records):
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    # Attach records to a session then roll back to simulate dirty ORM state
                    with db.get_session() as session:
                        session.add_all(records)
                        session.rollback()
                    raise RuntimeError("transient lock")
                return real_save(records)

            with patch.object(db, "save_inference_batch", side_effect=fail_once):
                buf._flush()
                assert buf.pending_count == 1
                buf._flush()
                assert buf.pending_count == 0
            assert db.get_inference_stats("cam_01")["total_frames"] == 1
        finally:
            db.close()

    def test_worker_threads_are_daemon(self, tmp_path):
        db = Database(database_url=f"sqlite:///{tmp_path / 'daemon.db'}")
        db.initialize()
        buf = InferenceBuffer(db, flush_seconds=3600, max_size=10)
        store = InferenceRecordStore(tmp_path / "records")
        try:
            buf.start()
            store.start()
            assert buf._thread is not None and buf._thread.daemon is True
            assert store._thread is not None and store._thread.daemon is True
        finally:
            buf.stop()
            store.stop()
            db.close()


# ---------------------------------------------------------------------------
# 5. TaskScheduler naive vs aware datetime fixes
# ---------------------------------------------------------------------------


class TestSchedulerNaiveDatetimeFixes:
    def test_backbone_retraining_handles_naive_sqlite_created_at(self):
        scheduler = MagicMock()
        config = SimpleNamespace(
            retraining=SimpleNamespace(
                enabled=True,
                backbone_retrain_interval_days=7,
                backbone_type="dinov2",
            )
        )
        database = MagicMock()
        # Naive datetime (as returned by SQLite)
        database.get_active_backbone.return_value = SimpleNamespace(
            created_at=datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=10)
        )
        database.list_training_jobs.return_value = []

        create_backbone_retraining_task(scheduler, config, database)
        check_fn = scheduler.add_interval_task.call_args[0][1]
        check_fn()
        database.save_training_job.assert_called_once()

    def test_resolve_dataset_selection_handles_naive_trained_at_with_lookback(self):
        database = MagicMock()
        database.get_training_history.return_value = [
            SimpleNamespace(
                status="COMPLETE",
                trained_at=datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=2),
            )
        ]
        lifecycle = MagicMock()
        lifecycle.get_eligible_versions.return_value = [SimpleNamespace(version="v2")]

        selection = _resolve_dataset_selection_for_retrain(
            strategy="since_last_train",
            camera_id="cam_01",
            zone_id="default",
            baseline_lifecycle=lifecycle,
            database=database,
            lookback_days=30,
        )
        assert selection is not None
        assert len(selection.items) == 1
        passed_since = lifecycle.get_eligible_versions.call_args.kwargs["since"]
        assert passed_since.tzinfo == timezone.utc


# ---------------------------------------------------------------------------
# 6. CrossCameraCorrelator & CameraManager correlation fixes
# ---------------------------------------------------------------------------


class TestCorrelationFixes:
    def test_singular_homography_does_not_crash(self):
        singular = CameraOverlapPair(
            camera_a="cam_a",
            camera_b="cam_b",
            homography=[[1, 0, 0], [0, 0, 0], [0, 0, 0]],
        )
        correlator = CrossCameraCorrelator([singular])
        assert correlator.check("cam_a", (10, 10), time.time()).status == "no_partner"
        correlator.update_pairs([singular])
        assert correlator.check("cam_a", (10, 10), time.time()).status == "no_partner"

    def test_nonfinite_projection_and_status_distinction(self):
        # Projective matrix with bottom row [0, 0, 0] -> w=0 -> NaN/Inf on transform
        # Use an invertible H that maps (1, 0) to infinity: w = 1 - x => H[2] = [-1, 0, 1]
        pair = CameraOverlapPair(
            camera_a="cam_a",
            camera_b="cam_b",
            homography=[[1, 0, 0], [0, 1, 0], [-1, 0, 1]],
        )
        correlator = CrossCameraCorrelator([pair])
        now = time.time()

        # No partner map yet -> partner_unavailable
        res_unavail = correlator.check("cam_a", (0, 0), now)
        assert res_unavail.corroborated is False
        assert res_unavail.status == "partner_unavailable"

        # Add clean map -> at (1, 0), homogeneous divisor is 0 -> nonfinite -> outside_overlap
        correlator.update("cam_b", np.zeros((100, 100), dtype=np.float32), now)
        res_inf = correlator.check("cam_a", (1, 0), now)
        assert res_inf.corroborated is False
        assert res_inf.status == "outside_overlap"

        # In-bounds clean observation -> partner_observed_normal
        res_normal = correlator.check("cam_a", (0, 0), now)
        assert res_normal.corroborated is False
        assert res_normal.status == "partner_observed_normal"

    def test_frame_coordinate_scaling_between_different_map_and_frame_sizes(self):
        # Identity homography in 1280x720 camera space
        pair = CameraOverlapPair(
            camera_a="cam_a",
            camera_b="cam_b",
            homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        )
        correlator = CrossCameraCorrelator([pair], corroboration_threshold=0.5)

        # cam_a anomaly map is 256x256 with peak at center (128, 128) -> (640, 360) in 1280x720
        cam_a_map = np.zeros((256, 256), dtype=np.float32)
        cam_a_map[128, 128] = 0.95
        peak_in_frame = CameraManager._anomaly_peak_location(cam_a_map, frame_size=(1280, 720))
        assert 635 <= peak_in_frame[0] <= 645
        assert 355 <= peak_in_frame[1] <= 365

        # cam_b anomaly map is 128x128 (scaled from 1280x720) with hot pixel at center (64, 64)
        cam_b_map = np.zeros((128, 128), dtype=np.float32)
        cam_b_map[64, 64] = 0.9
        now = time.time()
        correlator.update("cam_b", cam_b_map, now, frame_size=(1280, 720))

        result = correlator.check("cam_a", peak_in_frame, now)
        assert result.corroborated is True
        assert result.status == "corroborated"
        assert result.partner_score_at_location == pytest.approx(0.9)

    def test_alert_handler_prefers_alert_heatmap_over_latest_map(self, monkeypatch):
        class FakeCap:
            def __init__(self, cfg):
                self.camera_id = cfg.camera_id
                self.source = cfg.source
                self.protocol = cfg.protocol
                self.state = CameraState()
                self._stop = threading.Event()

            def connect(self):
                self.state.connected = True
                return True

            def read(self):
                self._stop.wait(0.05)
                return None

            def request_stop(self):
                self._stop.set()

            def stop(self):
                self.request_stop()
                self.state.connected = False

        monkeypatch.setattr(
            "argus.capture.manager.create_source_capture",
            lambda cfg, *, source_declared, stream_id=None: FakeCap(cfg),
        )
        monkeypatch.setattr("argus.person.detector.get_shared_yolo", lambda *_a: MagicMock())

        captured_handlers: dict[str, object] = {}
        cam_a = CameraConfig(
            camera_id="cam_a",
            name="A",
            source="synthetic",
            protocol="file",
            resolution=(100, 100),
            scene_guard=SceneGuardConfig(enabled=False),
            mog2=MOG2Config(history=50, heartbeat_frames=10, enable_stabilization=False),
            person_filter=PersonFilterConfig(model_name="yolo11n.pt"),
            anomaly=AnomalyConfig(threshold=0.5),
            simplex=SimplexConfig(enabled=False),
        )
        cam_b = cam_a.model_copy(update={"camera_id": "cam_b", "name": "B"})
        cross = CrossCameraConfig(
            enabled=True,
            overlap_pairs=[
                CameraOverlapConfig(
                    camera_a="cam_a",
                    camera_b="cam_b",
                    homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                ),
            ],
            corroboration_threshold=0.3,
        )
        manager = CameraManager([cam_a, cam_b], AlertConfig(), cross_camera_config=cross)

        def fake_pipeline(*_a, **kw):
            cfg = kw["camera_config"]
            captured_handlers[cfg.camera_id] = kw["on_alert"]
            inst = MagicMock()
            inst.camera_config = cfg
            inst.initialize.return_value = True
            inst.reconcile_auxiliary_desired.return_value = True
            inst.stats = MagicMock(frames_captured=0)
            inst._camera.state.connected = True
            inst.run_once.return_value = None
            # Latest anomaly map peaks at (5, 5) — different from alert.heatmap!
            latest = np.zeros((100, 100), dtype=np.float32)
            latest[5, 5] = 0.99
            inst.get_latest_anomaly_map.return_value = latest

            def _id():
                src = manager.get_camera_source(cfg.camera_id)
                tok = src.source_token if src else None
                return (
                    SimpleNamespace(source_session_id=tok[0], source_epoch=tok[1])
                    if tok
                    else None
                )

            inst.get_latest_frame_identity.side_effect = _id
            return inst

        mock_pipeline_cls = MagicMock(side_effect=fake_pipeline)
        mock_pipeline_cls._find_model.return_value = None
        monkeypatch.setattr("argus.capture.manager.DetectionPipeline", mock_pipeline_cls)
        observed_locations: list[tuple[int, int]] = []
        mock_corr = MagicMock()
        mock_corr.check.side_effect = lambda **kw: (
            observed_locations.append(kw["anomaly_location"])
            or SimpleNamespace(
                corroborated=True,
                partner_camera="cam_b",
                partner_score_at_location=0.9,
                status="corroborated",
            )
        )
        manager._correlator = mock_corr

        manager.start_all()
        try:
            alert_hm = np.zeros((100, 100), dtype=np.float32)
            alert_hm[80, 70] = 0.95  # peak at x=70, y=80
            alert = Alert(
                alert_id="ALT-HM",
                camera_id="cam_a",
                zone_id="default",
                severity=AlertSeverity.HIGH,
                anomaly_score=0.95,
                timestamp=0.0,
                frame_number=1,
                heatmap=alert_hm,
            )
            assert captured_handlers["cam_a"](alert) is True
            assert observed_locations == [(70, 80)]
        finally:
            manager.stop_all()


# ---------------------------------------------------------------------------
# 7. SurfaceTracker lifecycle & lock-free on_frame
# ---------------------------------------------------------------------------


class TestSurfaceTrackerAndLockContentionFixes:
    def test_close_cancels_pending_and_handles_cancelled_error_cleanly(self):
        jobs: list[Future] = []
        executor = MagicMock()

        def submit(_fn, _frame):
            fut: Future = Future()
            jobs.append(fut)
            return fut

        executor.submit.side_effect = submit
        tracker = SurfaceTracker("cam_01", executor=executor)
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        identity = build_frame_identity(
            camera_id="cam_01",
            source_declared="demo",
            source_runtime="demo",
            stream_id=None,
            frame_index=1,
            source_session_id="s1",
            source_epoch=1,
        )
        data = FrameData(img, "cam_01", 0.0, 1, (128, 128), identity=identity)
        tracker.observe(data, now=0.0)
        assert len(jobs) == 1

        tracker.close()
        assert jobs[0].cancelled() is True
        # Subsequent observe after close is ignored
        tracker.observe(data, now=1.0)
        assert len(jobs) == 1

    def test_error_resets_last_refresh(self):
        jobs: list[Future] = []
        executor = MagicMock()
        executor.submit.side_effect = lambda _fn, _fr: (jobs.append(Future()) or jobs[-1])

        tracker = SurfaceTracker("cam_01", executor=executor)
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        identity = build_frame_identity(
            camera_id="cam_01",
            source_declared="demo",
            source_runtime="demo",
            stream_id=None,
            frame_index=1,
            source_session_id="s1",
            source_epoch=1,
        )
        data = FrameData(img, "cam_01", 0.0, 1, (128, 128), identity=identity)
        for t in (0.0, 1.0, 2.0):
            tracker.observe(data, now=t)
            jobs[-1].set_result([])
        assert tracker._last_refresh == 2.0

        tracker.observe(data, now=20.0)
        jobs[-1].set_exception(RuntimeError("detector boom"))
        assert tracker._last_refresh is None
        assert tracker.snapshot(("s1", 1))["state"] == "unavailable"

    def test_on_frame_is_lock_free_and_stop_closes_surface_tracker(self, monkeypatch):
        class FakeCap:
            def __init__(self, cfg):
                self.camera_id = cfg.camera_id
                self.source = cfg.source
                self.protocol = cfg.protocol
                self.state = CameraState()
                self._stop = threading.Event()

            def connect(self):
                self.state.connected = True
                return True

            def read(self):
                self._stop.wait(0.05)
                return None

            def request_stop(self):
                self._stop.set()

            def stop(self):
                self.request_stop()
                self.state.connected = False

        monkeypatch.setattr(
            "argus.capture.manager.create_source_capture",
            lambda cfg, *, source_declared, stream_id=None: FakeCap(cfg),
        )
        cam_cfg = CameraConfig(
            camera_id="cam_lf",
            name="LF",
            source="synthetic",
            protocol="file",
            scene_guard=SceneGuardConfig(enabled=False),
            mog2=MOG2Config(history=50, heartbeat_frames=10, enable_stabilization=False),
            person_filter=PersonFilterConfig(model_name="yolo11n.pt"),
            anomaly=AnomalyConfig(threshold=0.5),
            simplex=SimplexConfig(enabled=False),
        )
        manager = CameraManager([cam_cfg], AlertConfig())
        assert manager.start_source("cam_lf") is True
        source = manager.get_camera_source("cam_lf")
        assert source is not None
        tracker = source.surface_tracker

        # Holding manager._lock must NOT block source._on_frame
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        frame = FrameData(
            img,
            "cam_lf",
            0.0,
            1,
            (128, 128),
            identity=build_frame_identity(
                camera_id="cam_lf",
                source_declared="synthetic",
                source_runtime="synthetic",
                stream_id=None,
                frame_index=1,
                source_session_id=source.source_token[0],
                source_epoch=source.source_token[1],
            ),
        )
        done = threading.Event()

        def call_on_frame():
            source._on_frame(frame)
            done.set()

        with manager._lock:
            t = threading.Thread(target=call_on_frame)
            t.start()
            assert done.wait(timeout=2.0), "on_frame blocked on CameraManager._lock!"
            t.join(timeout=2.0)

        manager.stop_camera("cam_lf")
        assert tracker._closed is True
        manager.stop_all()


# ---------------------------------------------------------------------------
# 8. Database per-connection PRAGMAs & fail-closed corrupt DB
# ---------------------------------------------------------------------------


class TestDatabasePragmaAndIntegrityFixes:
    def test_pragmas_applied_on_every_new_pooled_connection(self, tmp_path):
        db = Database(database_url=f"sqlite:///{tmp_path / 'pragmas.db'}")
        db.initialize()
        try:
            # Hold two distinct raw connections simultaneously from the pool
            with db._engine.connect() as c1, db._engine.connect() as c2:
                for conn in (c1, c2):
                    assert conn.execute(text("PRAGMA busy_timeout")).scalar() == 5000
                    assert conn.execute(text("PRAGMA synchronous")).scalar() == 1  # NORMAL
                    assert conn.execute(text("PRAGMA cache_size")).scalar() == -64000
                    assert conn.execute(text("PRAGMA temp_store")).scalar() == 2  # MEMORY
        finally:
            db.close()

    def test_corrupt_quick_check_fails_closed(self, tmp_path, monkeypatch):
        db_path = tmp_path / "corrupt.db"
        db = Database(database_url=f"sqlite:///{db_path}")

        from sqlalchemy.engine import Connection

        real_execute = Connection.execute

        def fake_execute(self, statement, *args, **kwargs):
            if "PRAGMA quick_check" in str(statement):
                return SimpleNamespace(scalar=lambda: "row 1 missing from index")
            return real_execute(self, statement, *args, **kwargs)

        monkeypatch.setattr(Connection, "execute", fake_execute)
        with pytest.raises(RuntimeError, match="integrity check failed"):
            db.initialize()


# ---------------------------------------------------------------------------
# 9. ContinuousRecorder reliability fixes
# ---------------------------------------------------------------------------


class TestContinuousRecorderFixes:
    def test_ffmpeg_writer_release_waits_after_kill(self):
        writer = object.__new__(_FFmpegWriter)
        events = []

        class SlowProc:
            stdin = MagicMock()

            def wait(self, timeout=None):
                events.append(("wait", timeout))
                if len(events) == 1:
                    import subprocess
                    raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=timeout)
                return -9

            def kill(self):
                events.append(("kill", None))

        writer._proc = SlowProc()
        writer.release()
        assert events == [("wait", 10), ("kill", None), ("wait", 5)]

    def test_dead_writer_recovers_and_unique_segment_names(self, tmp_path, monkeypatch):
        opened_paths: list[Path] = []

        class ToggleWriter:
            def __init__(self, opened: bool = True):
                self._opened = opened

            def isOpened(self):
                return self._opened

            def write(self, _frame):
                pass

            def release(self):
                self._opened = False

        writers: list[ToggleWriter] = []

        def fake_open_ffmpeg(self, seg_path: Path):
            opened_paths.append(seg_path)
            w = ToggleWriter(True)
            writers.append(w)
            return w

        monkeypatch.setattr(ContinuousRecorder, "_open_ffmpeg_writer", fake_open_ffmpeg)

        rec = ContinuousRecorder(camera_id="cam_01", output_dir=tmp_path, encoding_fps=5)
        rec._ensure_segment(100.0)
        assert len(opened_paths) == 1

        # Simulate FFmpeg dying unexpectedly
        writers[0]._opened = False
        rec._ensure_segment(101.0)
        assert len(opened_paths) == 2
        assert opened_paths[0] != opened_paths[1]
        rec._close_segment()

    def test_recording_loop_survives_open_error_and_clears_flag_in_finally(
        self, tmp_path, monkeypatch,
    ):
        calls = 0

        def flaky_open(self, _ts):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("temporary disk error")
            self._writer = MagicMock(isOpened=MagicMock(return_value=True))
            self._segment_start_ts = _ts

        monkeypatch.setattr(ContinuousRecorder, "_open_segment", flaky_open)
        rec = ContinuousRecorder(camera_id="cam_01", output_dir=tmp_path)
        rec.start()
        try:
            frame = np.zeros((16, 16, 3), dtype=np.uint8)
            rec.push_frame(frame, 1.0)
            rec.push_frame(frame, 2.0)
            deadline = time.monotonic() + 3.0
            while calls < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert calls >= 2
            assert rec._thread is not None and rec._thread.is_alive()
        finally:
            rec.stop()
        assert rec.is_recording is False

    def test_storage_stats_uses_relative_to_safely(self, tmp_path):
        # Parent directory name intentionally repeats output_dir name ("recordings")
        root = tmp_path / "recordings" / "nested" / "recordings"
        seg_dir = root / "2026-01-01" / "cam_alpha"
        seg_dir.mkdir(parents=True)
        (seg_dir / "cam_alpha_12_00_00_abc123.mp4").write_bytes(b"12345")

        mgr = ContinuousRecordingManager(output_dir=root)
        stats = mgr.get_storage_stats()
        assert stats["total_segments"] == 1
        assert stats["total_bytes"] == 5
        assert stats["per_camera_bytes"] == {"cam_alpha": 5}


# ---------------------------------------------------------------------------
# 10. RetentionManager archive-before-delete fixes
# ---------------------------------------------------------------------------


class TestRetentionManagerArchiveSafetyFixes:
    def test_archive_runs_before_local_cleanup_and_requires_marker(self, tmp_path):
        local_dir = tmp_path / "local"
        archive_dir = tmp_path / "archive"
        old_cam = local_dir / "2020-01-01" / "cam_01"
        old_cam.mkdir(parents=True)
        (old_cam / "seg1.mp4").write_bytes(b"video-data")

        mgr = RetentionManager(
            continuous_recording_dir=local_dir,
            alert_recording_dir=tmp_path / "alerts",
            local_retention_days=1,
            archive_enabled=True,
            archive_path=archive_dir,
            archive_retention_days=36500,  # keep archive
        )

        # Simulate partial archive directory WITHOUT .archived_complete marker
        (archive_dir / "2020-01-01" / "cam_01").mkdir(parents=True)
        (archive_dir / "2020-01-01" / "cam_01" / "earlier.mp4").write_bytes(b"old")

        # _cleanup_local() alone MUST NOT delete local_dir/2020-01-01 without marker
        assert mgr._cleanup_local() == 0
        assert (old_cam / "seg1.mp4").is_file()

        # Full run_cleanup() merges into existing archive dir, writes marker, then deletes local
        stats = mgr.run_cleanup()
        assert stats["archived"] == 1
        assert stats["local_deleted"] == 1
        assert not (local_dir / "2020-01-01").exists()
        assert (archive_dir / "2020-01-01" / _ARCHIVE_COMPLETE_MARKER).is_file()
        assert (archive_dir / "2020-01-01" / "cam_01" / "earlier.mp4").is_file()
        assert (archive_dir / "2020-01-01" / "cam_01" / "seg1.mp4").is_file()
        # No accidental cam_01/cam_01 nesting
        assert not (archive_dir / "2020-01-01" / "cam_01" / "cam_01").exists()


# ---------------------------------------------------------------------------
# 11. ReleasePipeline shadow gate & demotion fixes
# ---------------------------------------------------------------------------


class TestReleasePipelineFixes:
    @pytest.fixture()
    def session_factory(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        return sessionmaker(bind=engine)

    def test_missing_metrics_return_none_and_fail_shadow_gates_closed(self, session_factory):
        pipeline = ReleasePipeline(
            session_factory,
            min_shadow_days=0,
            min_canary_days=0,
            min_shadow_samples=2,
            max_shadow_alert_rate_delta=0.2,
            max_shadow_score_divergence=0.1,
            max_shadow_latency_ms=100.0,
        )
        now = datetime.now(timezone.utc)
        with session_factory() as session:
            session.add(
                ModelRecord(
                    model_version_id="v-shadow-null",
                    camera_id="cam-01",
                    model_type="dinomaly2",
                    model_hash="h1",
                    data_hash="d1",
                    stage="shadow",
                )
            )
            session.add(
                ModelVersionEvent(
                    timestamp=now - timedelta(hours=2),
                    camera_id="cam-01",
                    from_version="v-shadow-null",
                    to_version="v-shadow-null",
                    from_stage="candidate",
                    to_stage="shadow",
                    triggered_by="eng",
                )
            )
            # Logs with production_score=None and latency_ms=None
            for i in range(3):
                session.add(
                    ShadowInferenceLog(
                        timestamp=now - timedelta(minutes=10 - i),
                        camera_id="cam-01",
                        shadow_version_id="v-shadow-null",
                        production_version_id="prod-v1",
                        shadow_score=0.3,
                        production_score=None,
                        shadow_would_alert=False,
                        production_alerted=False,
                        latency_ms=None,
                    )
                )
            session.commit()

        stats = pipeline.get_shadow_stats("v-shadow-null", camera_id="cam-01")
        assert stats["avg_score_divergence"] is None
        assert stats["avg_shadow_latency_ms"] is None

        report = pipeline.get_shadow_gate_report("v-shadow-null", camera_id="cam-01")
        assert report["ready_for_canary"] is False
        by_name = {c["name"]: c for c in report["checks"]}
        assert by_name["max_shadow_score_divergence"]["passed"] is False
        assert by_name["max_shadow_latency_ms"]["passed"] is False

        with pytest.raises(StageTransitionError, match="unavailable"):
            pipeline.transition(
                "v-shadow-null", "canary", "eng", canary_camera_id="cam-01", now=now,
            )

    def test_shadow_gate_report_aligns_window_with_latest_shadow_entry(self, session_factory):
        pipeline = ReleasePipeline(
            session_factory,
            min_shadow_days=0,
            min_canary_days=0,
            min_shadow_samples=2,
            max_shadow_alert_rate_delta=0.5,
            max_shadow_score_divergence=0.5,
            max_shadow_latency_ms=500.0,
        )
        now = datetime.now(timezone.utc)
        with session_factory() as session:
            session.add(
                ModelRecord(
                    model_version_id="v-reentered",
                    camera_id="cam-01",
                    model_type="dinomaly2",
                    model_hash="h1",
                    data_hash="d1",
                    stage="shadow",
                )
            )
            # Stale log from 2 days ago BEFORE re-entry into shadow
            session.add(
                ShadowInferenceLog(
                    timestamp=now - timedelta(days=2),
                    camera_id="cam-01",
                    shadow_version_id="v-reentered",
                    production_version_id="prod-v1",
                    shadow_score=0.2,
                    production_score=0.2,
                    shadow_would_alert=False,
                    production_alerted=False,
                    latency_ms=50.0,
                )
            )
            # Latest shadow entry was 1 hour ago
            session.add(
                ModelVersionEvent(
                    timestamp=now - timedelta(hours=1),
                    camera_id="cam-01",
                    from_version="v-reentered",
                    to_version="v-reentered",
                    from_stage="canary",
                    to_stage="shadow",
                    triggered_by="eng",
                )
            )
            # Only 1 sample since latest shadow entry
            session.add(
                ShadowInferenceLog(
                    timestamp=now - timedelta(minutes=10),
                    camera_id="cam-01",
                    shadow_version_id="v-reentered",
                    production_version_id="prod-v1",
                    shadow_score=0.2,
                    production_score=0.2,
                    shadow_would_alert=False,
                    production_alerted=False,
                    latency_ms=50.0,
                )
            )
            session.commit()

        report = pipeline.get_shadow_gate_report("v-reentered", camera_id="cam-01")
        sample_check = next(c for c in report["checks"] if c["name"] == "min_shadow_samples")
        # Must count only the 1 sample after latest to_stage="shadow" event, not the stale one
        assert sample_check["value"] == 1
        assert report["ready_for_canary"] is False

    def test_canary_demotion_to_shadow_clears_canary_camera_id(self, session_factory):
        pipeline = ReleasePipeline(session_factory, min_shadow_days=0, min_canary_days=0)
        with session_factory() as session:
            session.add(
                ModelRecord(
                    model_version_id="v-canary",
                    camera_id="cam-01",
                    model_type="dinomaly2",
                    model_hash="h1",
                    data_hash="d1",
                    stage="canary",
                    canary_camera_id="cam-01",
                )
            )
            session.commit()

        demoted = pipeline.transition("v-canary", "shadow", "eng", "rollback canary")
        assert demoted.stage == "shadow"
        assert demoted.canary_camera_id is None


# ---------------------------------------------------------------------------
# 12. CameraManager degradation publisher persistence & __main__ shutdown
# ---------------------------------------------------------------------------


class TestDegradationPublisherAndShutdownFixes:
    def test_degradation_publisher_persists_across_start_and_restart(self, monkeypatch):
        class FakeCap:
            def __init__(self, cfg):
                self.camera_id = cfg.camera_id
                self.source = cfg.source
                self.protocol = cfg.protocol
                self.state = CameraState()
                self._stop = threading.Event()

            def connect(self):
                self.state.connected = True
                return True

            def read(self):
                self._stop.wait(0.05)
                return None

            def request_stop(self):
                self._stop.set()

            def stop(self):
                self.request_stop()
                self.state.connected = False

        monkeypatch.setattr(
            "argus.capture.manager.create_source_capture",
            lambda cfg, *, source_declared, stream_id=None: FakeCap(cfg),
        )
        monkeypatch.setattr("argus.person.detector.get_shared_yolo", lambda *_a: MagicMock())

        order: list[str] = []

        def fake_pipeline(*_a, **_kw):
            inst = MagicMock()
            inst.stats = MagicMock(frames_captured=0)
            inst._camera.state.connected = True
            inst.run_once.return_value = None
            inst.get_latest_anomaly_map.return_value = None
            inst.reconcile_auxiliary_desired.return_value = True
            inst.set_degradation_publisher.side_effect = lambda pub: order.append(f"pub:{pub}")
            inst.initialize.side_effect = lambda: (order.append("init") or True)
            return inst

        mock_pipeline_cls = MagicMock(side_effect=fake_pipeline)
        mock_pipeline_cls._find_model.return_value = None
        monkeypatch.setattr("argus.capture.manager.DetectionPipeline", mock_pipeline_cls)
        cam_cfg = CameraConfig(
            camera_id="cam_deg",
            name="Deg",
            source="synthetic",
            protocol="file",
            scene_guard=SceneGuardConfig(enabled=False),
            mog2=MOG2Config(history=50, heartbeat_frames=10, enable_stabilization=False),
            person_filter=PersonFilterConfig(model_name="yolo11n.pt"),
            anomaly=AnomalyConfig(threshold=0.5),
            simplex=SimplexConfig(enabled=False),
        )
        manager = CameraManager([cam_cfg], AlertConfig())
        publisher = lambda topic, payload: None  # noqa: E731
        manager.set_degradation_publisher(publisher)

        assert manager.start_camera("cam_deg") is True
        try:
            # Publisher must be attached BEFORE initialize()!
            assert order[:2] == [f"pub:{publisher}", "init"]
            assert manager.restart_camera("cam_deg") is True
            assert order[2:4] == [f"pub:{publisher}", "init"]
        finally:
            manager.stop_all()

    def test_main_shutdown_stops_cameras_before_go2rtc_even_without_dashboard(self):
        from argus.__main__ import _shutdown_subsystems

        seq: list[str] = []
        scheduler = MagicMock(stop=MagicMock(side_effect=lambda: seq.append("scheduler")))
        manager = MagicMock(
            stop_all=MagicMock(side_effect=lambda: seq.append("manager")),
            close_compute_ownership=MagicMock(return_value=True),
        )
        go2rtc = MagicMock(close=MagicMock(side_effect=lambda: seq.append("go2rtc")))
        recording_manager = MagicMock(stop_all=MagicMock(side_effect=lambda: seq.append("rec")))
        retention_manager = MagicMock(stop=MagicMock(side_effect=lambda: seq.append("ret")))
        record_store = MagicMock(stop=MagicMock(side_effect=lambda: seq.append("rstore")))
        inference_buffer = MagicMock(stop=MagicMock(side_effect=lambda: seq.append("ibuf")))
        dispatcher = MagicMock(close=MagicMock(side_effect=lambda: seq.append("disp")))
        db = MagicMock(close=MagicMock(side_effect=lambda: seq.append("db")))

        # app=None simulates --no-dashboard mode
        _shutdown_subsystems(
            app=None,
            scheduler=scheduler,
            manager=manager,
            go2rtc=go2rtc,
            recording_manager=recording_manager,
            retention_manager=retention_manager,
            record_store=record_store,
            inference_buffer=inference_buffer,
            dispatcher=dispatcher,
            db=db,
        )

        assert seq.index("manager") < seq.index("go2rtc")
        assert seq.index("ibuf") < seq.index("db")
        assert set(seq) == {
            "scheduler", "manager", "go2rtc", "rec", "ret", "rstore", "ibuf", "disp", "db",
        }


# ---------------------------------------------------------------------------
# 13. Streaming, CameraCapture, Go2RTC, StreamRegistry & InferenceQueue fixes
# ---------------------------------------------------------------------------


class TestStreamingAndCapturePlatformFixes:
    def test_probe_source_linux_uses_v4l2_and_accepts_dev_video_path(self, monkeypatch):
        monkeypatch.setattr(preview_gateway.sys, "platform", "linux")
        calls = []

        class FakeCap:
            def __init__(self, src, backend=None):
                calls.append((src, backend))

            def isOpened(self):
                return True

            def read(self):
                return True, np.zeros((16, 16, 3), dtype=np.uint8)

            def release(self):
                pass

        monkeypatch.setattr(preview_gateway.cv2, "VideoCapture", FakeCap)
        res = probe_source_blocking("/dev/video0", protocol="usb")
        assert res["ok"] is True
        assert calls == [("/dev/video0", preview_gateway.cv2.CAP_V4L2)]

    def test_camera_capture_accepts_dev_video_path_and_joins_capture_thread(self, monkeypatch):
        monkeypatch.setattr("argus.capture.camera.sys.platform", "linux")
        opened = []

        class FakeCap:
            def __init__(self, src, backend=None, *_rest):
                opened.append((src, backend))
                self.released = False

            def isOpened(self):
                return True

            def set(self, *_a):
                return True

            def get(self, *_a):
                return 0

            def read(self):
                return False, None

            def release(self):
                self.released = True

        monkeypatch.setattr("argus.capture.camera.cv2.VideoCapture", FakeCap)
        cam = CameraCapture(camera_id="usb_linux", source="/dev/video0", protocol="usb")
        assert cam.connect() is True
        assert opened == [("/dev/video0", cv2.CAP_V4L2)]

        cam.start_capture_thread()
        thread = cam._capture_thread
        assert thread is not None and thread.is_alive()
        cam.stop()
        assert not thread.is_alive()

    def test_go2rtc_netstat_exact_port_boundary_and_fast_crash_detection(
        self, tmp_path, monkeypatch,
    ):
        mgr = Go2RTCManager(
            binary_path=tmp_path / "go2rtc",
            config_dir=tmp_path / "cfg",
            api_port=1984,
            replace_stale_process=True,
        )
        try:
            mgr._http = MagicMock(
                get=MagicMock(return_value=SimpleNamespace(status_code=200)),
                post=MagicMock(),
            )
            monkeypatch.setattr(go2rtc_mod.platform, "system", lambda: "Windows")
            monkeypatch.setattr(go2rtc_mod.time, "sleep", lambda _s: None)

            killed_pids: list[str] = []

            def fake_run(cmd, **_kw):
                if cmd[0] == "netstat":
                    return SimpleNamespace(
                        stdout=(
                            "  TCP    127.0.0.1:19840        0.0.0.0:0              LISTENING       9999\n"
                            "  TCP    127.0.0.1:1984         0.0.0.0:0              LISTENING       1234\n"
                        )
                    )
                if cmd[0] == "taskkill":
                    killed_pids.append(cmd[-1])
                    return SimpleNamespace(returncode=0)
                return SimpleNamespace(returncode=0)

            monkeypatch.setattr(go2rtc_mod.subprocess, "run", fake_run)
            mgr._kill_stale_process()
            # Must kill PID 1234 (:1984), NEVER PID 9999 (:19840)!
            assert killed_pids == ["1234"]

            # _wait_for_ready fails immediately if process exited prematurely
            mgr._process = SimpleNamespace(poll=lambda: 1, returncode=1)
            with pytest.raises(RuntimeError, match="exited prematurely"):
                mgr._wait_for_ready()
        finally:
            mgr._process = None
            mgr.close()

    def test_stream_registry_thread_safety(self):
        class FakeMgr:
            running = True
            rtsp_port = 8554

            def register_camera(self, name, _src, _proto):
                return f"rtsp://127.0.0.1:8554/{name}"

            def remove_stream(self, _name):
                pass

        registry = StreamRegistry(FakeMgr())
        errors: list[Exception] = []

        def worker(idx: int):
            try:
                for step in range(20):
                    cam = SimpleNamespace(
                        camera_id=f"cam_{idx}_{step % 3}",
                        source=f"rtsp://example.invalid/{idx}/{step}",
                        protocol="rtsp",
                    )
                    registry.ensure_registered(cam)
                    _ = registry.resolutions
                    registry.undeclare_camera(cam.camera_id)
            except Exception as exc:
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(worker, range(4)))
        assert errors == []

    def test_inference_queue_rejects_after_stop_and_serializes_overflow(self):
        in_flight = 0
        max_concurrent = 0
        probe_lock = threading.Lock()

        def tracked_predict(frame):
            nonlocal in_flight, max_concurrent
            with probe_lock:
                in_flight += 1
                max_concurrent = max(max_concurrent, in_flight)
            time.sleep(0.01)
            with probe_lock:
                in_flight -= 1
            return float(frame.mean())

        q = InferenceQueue(tracked_predict, max_batch_size=1, max_wait_ms=5)
        q.start()
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        futures = [q.submit("cam_1", frame) for _ in range(70)]
        q.stop()

        assert any(f.done() for f in futures)
        assert max_concurrent <= 1

        # Submissions after stop fail cleanly instead of hanging forever
        after_stop = q.submit("cam_1", frame)
        with pytest.raises(RuntimeError, match="not running"):
            after_stop.result(timeout=1.0)

        # Verify cancelling a future concurrently does not crash worker
        q.start()
        try:
            f = q.submit("cam_1", frame)
            f.cancel()
            assert q.submit("cam_1", frame).result(timeout=2.0) == 0.0
        finally:
            q.stop()


# ---------------------------------------------------------------------------
# 14. P2 fixes: LatestFrameBuffer, AlertRecord.to_dict, CaptureStats
# ---------------------------------------------------------------------------


class TestP2Fixes:
    def test_latest_frame_buffer_clears_event_inside_lock(self):
        buf = LatestFrameBuffer()
        f1 = FrameData(np.zeros((4, 4, 3), dtype=np.uint8), "c", 1.0, 1, (4, 4))
        f2 = FrameData(np.zeros((4, 4, 3), dtype=np.uint8), "c", 2.0, 2, (4, 4))
        buf.put(f1)
        got1 = buf.get(timeout=0.5)
        assert got1 is f1
        assert buf._new_frame.is_set() is False
        buf.put(f2)
        assert buf.get(timeout=0.5) is f2

    def test_alert_record_to_dict_handles_corrupt_trajectory_points(self):
        rec = AlertRecord(
            alert_id="ALT-BAD-TRAJ",
            timestamp=datetime.now(timezone.utc),
            camera_id="cam_01",
            zone_id="default",
            severity="low",
            anomaly_score=0.5,
            trajectory_points="{not valid json",
        )
        data = rec.to_dict()
        assert data["trajectory_points"] is None

    def test_capture_stats_records_encoder_error(self):
        stats = CaptureStats()
        stats.record_rejection("encoder_error")
        stats.record_rejection("encoder")
        assert stats.rejected_encoder == 2
        assert stats.total_rejected == 2
