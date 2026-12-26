"""FrameHub and manager snapshots only, no device, model or worker thread."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from argus.capture.camera import CameraState, FrameData
from argus.capture.manager import CameraManager, CameraStatus
from argus.capture.source_runtime import CameraSourceRuntime, SourceCaptureView
from argus.core.analysis_task_contracts import legacy_task_id
from argus.core.frame_identity import build_frame_identity
from argus.core.pipeline import PipelineStats


@pytest.fixture
def setup_view():
    runtime = CameraSourceRuntime("cam", lambda: pytest.fail("unexpected device open"))
    runtime._capture = SimpleNamespace(state=CameraState(connected=True))
    runtime._state = "running"
    runtime.hub.activate("session", 1)
    view = SourceCaptureView(runtime, legacy_task_id("cam"), timeout=0)
    pipeline = SimpleNamespace(
        _camera=view, stats=PipelineStats(), get_capture_status=view.runtime_status,
        reconfirm_task_session=Mock(),
    )
    manager = CameraManager.__new__(CameraManager)
    manager._lock = threading.Lock()
    manager._bp_lock = threading.Lock()
    manager._cameras = [SimpleNamespace(camera_id="cam", name="Test")]
    manager._threads = {}
    manager._pipelines = {"cam": pipeline}
    manager._sources = {"cam": runtime}
    manager._frames_dropped = {"cam": 0}
    manager._pending_frames = {}
    manager._max_pending = 2
    manager._health_monitor = None
    manager.get_pipeline_mode = lambda _: None
    manager._broadcast_camera_and_wall = Mock()
    return runtime.hub, view, manager


def publish(hub, *numbers):
    session, epoch = hub.source_token
    for i in numbers:
        identity = build_frame_identity(
            camera_id="cam", source_declared="mock", source_runtime="mock",
            stream_id=None, frame_index=i, source_session_id=session, source_epoch=epoch,
        )
        assert hub.publish(FrameData(
            np.zeros((2, 2, 3), np.uint8), "cam", identity.capture_monotonic_ts,
            i, (2, 2), identity=identity,
        ))


def test_slow_legacy_subscription_reports_its_own_four_overwrites(setup_view):
    hub, view, manager = setup_view
    peer = hub.subscribe("peer", mode="ordered_window", capacity=6)
    publish(hub, 1)
    assert view.read().frame_number == 1
    publish(hub, 2, 3, 4, 5, 6)
    assert view.read().identity.frame_index == 6
    assert peer.status.dropped_frames == 0
    assert manager.get_backpressure_stats()["cam"]["dropped"] == 4
    manager._frames_dropped["cam"] = 17
    bp = manager.get_backpressure_stats()["cam"]
    assert bp["skipped_polls"] == 17
    assert bp["dropped"] == 4
    assert bp["subscription"]["delivered_frames"] == 2
    assert bp["subscription"]["queued"] == 0
    payload = manager.get_camera_status_payload("cam")
    assert payload["stats"]["frames_dropped"] == 4
    assert payload["capture_status"]["subscription"] == bp["subscription"]
    assert "subscription" not in view.runtime_status()


def test_epoch_change_and_large_sequence_gaps_are_not_overwrites(setup_view):
    hub, view, manager = setup_view
    publish(hub, 10, 11)
    hub.invalidate()
    hub.activate("session", 2)
    assert view.read() is None
    publish(hub, 1)
    assert view.read().identity.source_epoch == 2
    publish(hub, 9000)
    assert view.read().frame_number == 9000
    stats = manager.get_backpressure_stats()["cam"]["subscription"]
    assert stats["generation"] == 1
    assert stats["dropped_frames"] == 1
    assert stats["delivered_frames"] == 2


def test_direct_live_status_uses_subscription_without_mutating_capture_metadata(setup_view):
    hub, view, manager = setup_view
    publish(hub, 1, 2, 3)
    status = CameraStatus("cam", "Test", stats=PipelineStats(), capture_status=view.runtime_status())
    payload = manager.serialize_camera_status(status)
    assert payload["stats"]["frames_dropped"] == 2
    assert payload["capture_status"]["subscription"]["queued"] == 1
    assert "subscription" not in status.capture_status


def test_repeated_close_and_reconnect_carry_totals_once(setup_view):
    hub, view, manager = setup_view
    publish(hub, 1, 2, 3)
    assert view.read().frame_number == 3
    original = view.subscription_stats()
    view.stop()
    view.disconnect()
    assert view.subscription_stats()["closed"]
    publish(hub, 4, 5)
    assert view.connect() and view.connect()
    publish(hub, 6, 7)
    assert view.read().frame_number == 7
    stats = manager.get_backpressure_stats()["cam"]["subscription"]
    assert stats["view_id"] == original["view_id"]
    assert stats["generation"] == 2
    assert stats["dropped_frames"] == 3
    assert stats["delivered_frames"] == 2


def test_replaced_view_resets_totals_and_preserves_prior_snapshot(setup_view):
    hub, old, manager = setup_view
    publish(hub, 1, 2, 3)
    snapshot = manager.get_status()[0]
    old.stop()
    new = SourceCaptureView(manager._sources["cam"], legacy_task_id("cam"))
    manager._pipelines["cam"]._camera = new
    with pytest.raises(ValueError, match="already registered"):
        old.connect()
    assert old.subscription_stats()["generation"] == 1
    assert new.subscription_stats()["view_id"] != old.subscription_stats()["view_id"]
    assert manager.get_camera_status_payload("cam")["stats"]["frames_dropped"] == 0
    assert manager.serialize_camera_status(snapshot)["stats"]["frames_dropped"] == 2


def test_paused_overwrites_stay_separate_across_resubscription(setup_view):
    hub, view, manager = setup_view
    publish(hub, 1, 2)
    task = legacy_task_id("cam")
    assert manager.set_analysis_task_enabled(task, False)
    publish(hub, 3, 4)
    assert manager.set_analysis_task_enabled(task, False)
    view.stop()
    assert view.connect()
    publish(hub, 5, 6)
    assert manager.get_backpressure_stats()["cam"]["dropped"] == 1
    assert manager.set_analysis_task_enabled(task, True)
    assert view.read().frame_number == 6
    publish(hub, 7, 8)
    stats = manager.get_camera_status_payload("cam")["capture_status"]["subscription"]
    assert not stats["paused"]
    assert stats["dropped_frames"] == 2
    assert stats["paused_dropped_frames"] == 3


def test_unmanaged_adapter_keeps_legacy_backpressure_fallback(setup_view):
    _, _, manager = setup_view
    manager._pipelines["cam"]._camera = SimpleNamespace(state=CameraState())
    manager._frames_dropped["cam"] = 9
    assert manager.get_backpressure_stats()["cam"]["dropped"] == 9
    assert manager.get_camera_status_payload("cam")["stats"]["frames_dropped"] == 9
