"""Mock readers only. Never open a device, stream or GPU model."""

import errno
import queue
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from argus.capture.camera import CameraState, FrameData
from argus.capture.source_runtime import CameraSourceRuntime


class Reader:
    camera_id = "cam"
    protocol = "mock"
    source = "mock"
    reconnect_delay = 0.01
    max_reconnect_attempts = 2

    def __init__(self):
        self.state = CameraState()
        self.input = queue.Queue()
        self.closed = 0
        self.allow_stop = True

    def connect(self):
        self.state.connected = True
        return True

    def read(self):
        try:
            value = self.input.get(timeout=0.01)
        except queue.Empty:
            return None
        if isinstance(value, Exception):
            raise value
        return FrameData(np.zeros((2, 2, 3), np.uint8), "cam", time.monotonic(), value, (2, 2))

    def stop(self):
        self.closed += 1
        self.state.connected = False
        return self.allow_stop


@pytest.fixture
def source():
    readers = []

    def factory():
        if readers:
            assert readers[-1].closed == 1
        reader = Reader()
        readers.append(reader)
        return reader

    runtime = CameraSourceRuntime("cam", factory)
    try:
        yield runtime, readers
    finally:
        for reader in readers:
            reader.allow_stop = True
        assert runtime.stop()


def wait_until(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline, "reader transition timed out"
        time.sleep(0.005)


def opencv_error(code):
    error = cv2.error("decode error")
    error.code = code
    return error


@pytest.mark.parametrize("error", [
    OSError("read interrupted"), OSError(errno.EIO, "I/O error"), TimeoutError(),
    ConnectionResetError(), EOFError(), opencv_error(cv2.Error.StsError),
    opencv_error(cv2.Error.StsParseError),
])
def test_transient_read_exception_replaces_reader_and_keeps_subscription(source, error):
    runtime, readers = source
    assert runtime.start()
    sub = runtime.subscribe("live")
    readers[0].input.put(1)
    assert sub.get(2).frame_number == 1
    old = runtime.source_token
    readers[0].input.put(error)
    wait_until(lambda: runtime.state.source_epoch == 2)
    assert readers[0].closed == 1
    assert runtime.latest_frame is None
    assert not runtime.commit_if_current(old, lambda: pytest.fail("stale frame"))
    readers[1].input.put(2)
    frame = sub.get(2)
    assert frame.frame_number == 2
    assert frame.identity.source_session_id == old[0]
    assert frame.identity.source_epoch == old[1] + 1
    assert runtime.state.reconnect_count == 1
    assert runtime.state.reconnect_attempts == 0
    assert runtime.state.error is None
    assert runtime.state.reconnect_delay_seconds == Reader.reconnect_delay


def test_repeated_open_success_before_read_cannot_bypass_retry_cap(source):
    runtime, readers = source
    delays = []
    runtime._wait_for_reconnect = lambda delay: delays.append(delay) or False
    assert runtime.start()
    for index in range(3):
        wait_until(lambda: len(readers) > index)
        readers[index].input.put(OSError("no data"))
    wait_until(lambda: not runtime.state.running)
    assert runtime.state.state == "failed"
    assert runtime.state.cleanup_pending
    assert runtime.state.reconnect_count == 2
    assert delays == [0.01, 0.02]
    assert len(readers) == 3
    assert all(r.closed == 1 for r in readers)
    assert runtime.source_token is None
    assert not runtime.request_reconnect()


def test_disabled_retries_do_not_reopen_after_read_exception(source, monkeypatch):
    runtime, readers = source
    monkeypatch.setattr(Reader, "max_reconnect_attempts", 0)
    assert runtime.start()
    readers[0].input.put(OSError("read interrupted"))
    wait_until(lambda: not runtime.state.running)
    assert runtime.state.state == "failed"
    assert runtime.state.reconnect_count == runtime.state.reconnect_attempts == 0
    assert len(readers) == 1 and readers[0].closed == 1


def test_stop_wins_over_exception_from_in_flight_read(source, monkeypatch):
    runtime, readers = source
    reading, cancelled = threading.Event(), threading.Event()

    def delayed_read(_reader):
        reading.set()
        assert cancelled.wait(3)
        raise OSError("device closed while reading")

    monkeypatch.setattr(Reader, "read", delayed_read)
    monkeypatch.setattr(Reader, "request_stop", lambda _: cancelled.set(), raising=False)
    assert runtime.start()
    assert reading.wait(2)
    runtime.request_stop()
    assert not runtime.request_reconnect()
    wait_until(lambda: not runtime.state.running)
    assert runtime.state.state == "stopping"
    assert runtime.state.error is None
    assert runtime.stop()
    assert runtime.state.reconnect_count == 0
    assert len(readers) == 1 and readers[0].closed == 1


def test_stop_during_read_backoff_does_not_reopen(source):
    runtime, readers = source
    waiting = threading.Event()

    def pause(_delay):
        waiting.set()
        return runtime._stop_event.wait(3)

    runtime._wait_for_reconnect = pause
    assert runtime.start()
    readers[0].input.put(ConnectionError())
    assert waiting.wait(2)
    assert runtime.source_token is None
    assert runtime.stop()
    assert len(readers) == 1 and readers[0].closed == 1
    assert runtime.state.state == "stopped"
    assert not runtime.request_reconnect()


def test_failed_read_cleanup_blocks_replacement(source):
    runtime, readers = source
    assert runtime.start()
    readers[0].allow_stop = False
    readers[0].input.put(OSError("device lost"))
    wait_until(lambda: not runtime.state.running)
    assert runtime.state.cleanup_pending
    assert runtime.state.state == "cleanup_pending"
    assert len(readers) == 1 and readers[0].closed == 1
    assert not runtime.request_reconnect()


@pytest.mark.parametrize("error", [
    ValueError("bad data"), PermissionError("access denied"), OSError(errno.EINVAL, "invalid"),
    opencv_error(cv2.Error.StsNoMem), opencv_error(cv2.Error.StsAssert),
])
def test_non_transient_errors_remain_visible_without_reopening(source, error):
    runtime, readers = source
    assert runtime.start()
    readers[0].input.put(error)
    wait_until(lambda: not runtime.state.running)
    assert runtime.state.state == "failed"
    assert runtime.state.error.startswith("source reader failed")
    assert runtime.state.reconnect_count == 0
    assert len(readers) == 1


def test_manager_reports_rejected_reconnect_after_terminal_failure(source):
    from argus.capture.manager import CameraManager

    runtime, readers = source
    manager = SimpleNamespace(_sources={"cam": runtime})
    assert runtime.start()
    assert CameraManager.reconnect_camera(manager, "cam")
    wait_until(lambda: runtime.state.source_epoch == 2)
    readers[1].input.put(ValueError("fatal"))
    wait_until(lambda: not runtime.state.running)
    assert not CameraManager.reconnect_camera(manager, "cam")
