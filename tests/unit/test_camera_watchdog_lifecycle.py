"""One deterministic watchdog sweep. No camera, model or background thread."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from argus.capture.manager import CameraManager


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keep the watchdog heartbeat out of the live data directory
    runtime = CameraManager.__new__(CameraManager)
    runtime._lock = threading.Lock()
    runtime._ensure_lifecycle_state()
    runtime._stop_event = threading.Event()
    runtime._watchdog_stop = threading.Event()
    runtime._watchdog_stop.wait = Mock(side_effect=[False, True])
    runtime._correlator = None
    runtime._cameras = [
        SimpleNamespace(
            camera_id=name,
            degradation=SimpleNamespace(watchdog_check_interval_seconds=15),
        )
        for name in ("first", "second")
    ]
    runtime._threads = {c.camera_id: threading.Thread() for c in runtime._cameras}
    runtime._camera_generations = {name: 1 for name in runtime._threads}
    runtime._pipelines = {name: Mock() for name in runtime._threads}
    runtime._runners = {}
    runtime._broadcast_camera_and_wall = Mock()
    runtime._start_camera = Mock(return_value=True)
    return runtime


def test_current_dead_threads_restart_after_confirmed_cleanup(manager):
    first, second = manager._cameras
    second_pipeline = manager._pipelines["second"]
    manager._watchdog_loop()
    second_pipeline.shutdown.assert_called_once_with()
    assert manager._start_camera.call_args_list == [
        call(first, expected_generation=2), call(second, expected_generation=2),
    ]


def test_explicit_stop_during_sweep_prevents_unwanted_restart(manager):
    # While retiring the first reader, the user stops the second. Its ID
    # is still present in the snapshot from the beginning of this sweep.
    manager._pipelines["first"].shutdown.side_effect = lambda: manager.stop_camera("second")
    manager._watchdog_loop()
    manager._start_camera.assert_called_once_with(manager._cameras[0], expected_generation=2)
    assert manager._camera_generations["second"] == 2


def test_explicit_restart_during_sweep_preserves_new_thread(manager):
    new_thread, new_pipeline = Mock(), Mock()
    new_thread.is_alive.return_value = True

    def user_restart():
        manager.stop_camera("second")
        with manager._lock:
            manager._camera_generations["second"] += 1
            manager._threads["second"] = new_thread
            manager._pipelines["second"] = new_pipeline

    manager._pipelines["first"].shutdown.side_effect = user_restart
    manager._watchdog_loop()
    new_pipeline.shutdown.assert_not_called()
    new_thread.join.assert_not_called()
    assert manager._threads["second"] is new_thread
    assert manager._camera_generations["second"] == 3
    manager._start_camera.assert_called_once_with(manager._cameras[0], expected_generation=2)


@pytest.mark.parametrize("changed", ["generation", "thread", "stop_in_progress"])
def test_cleanup_claim_rechecks_each_ownership_signal(manager, changed):
    second_pipeline = manager._pipelines["second"]

    def supersede():
        with manager._lock:
            if changed == "generation":
                manager._camera_generations["second"] += 1
            elif changed == "thread":
                manager._threads["second"] = threading.Thread()
            else:
                manager._stopping_cameras.add("second")

    manager._pipelines["first"].shutdown.side_effect = supersede
    manager._watchdog_loop()
    second_pipeline.shutdown.assert_not_called()
    assert manager._camera_generations["second"] == (2 if changed == "generation" else 1)
    manager._start_camera.assert_called_once_with(manager._cameras[0], expected_generation=2)


@pytest.mark.parametrize("stop", ["_watchdog_stop", "_stop_event"])
def test_shutdown_while_retiring_first_camera_cancels_remaining_sweep(manager, stop):
    second_pipeline = manager._pipelines["second"]
    manager._pipelines["first"].shutdown.side_effect = getattr(manager, stop).set
    manager._watchdog_loop()
    manager._start_camera.assert_not_called()
    second_pipeline.shutdown.assert_not_called()


def test_failed_cleanup_blocks_restart_but_preserves_other_recovery(manager):
    manager._pipelines["first"].shutdown.side_effect = RuntimeError("busy")
    manager._watchdog_loop()
    assert "first" in manager._retiring_cameras
    manager._start_camera.assert_called_once_with(manager._cameras[1], expected_generation=2)
