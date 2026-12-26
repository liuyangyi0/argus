"""Exercise the PERF6 inference protocol with real spawn, pipes and synthetic BGR."""

from __future__ import annotations

import multiprocessing as mp
import os
import time

import numpy as np
import pytest

from scripts.perf6_process import InferenceProcess

_SHAPE = (4, 5, 3)


def _peer(tag, control, data, slot, fault):
    """Spawn entry point independent of model libraries and recorded media."""
    if fault == "init":
        control.send(("error", "initialization failed"))
        return
    pid = os.getpid()
    pressure = data is None
    assert pressure == (slot is None)
    control.send(("ready", dict(pid=pid, tag=tag, method=mp.get_start_method())))
    command, *clocks = control.recv()
    assert command == "start"
    count = 0
    if pressure:
        assert control.recv() == ("stop",)
    else:
        while (request := data.recv()) is not None:
            i, ts = request
            frame = slot.read(i)
            if fault == "stall":
                # Bounded in case the parent fails to reap the process.
                control.poll(10)
                return
            if fault == "worker":
                control.send(("error", "inference failed"))
                data.close()
                return
            count += 1
            row = dict(i=i, pts=ts, pid=pid, pixels=frame.tobytes())
            if fault in ("i", "pts", "pid"):
                row[fault] += 1
            data.send(row)
    done = dict(
        slow_frames=count + int(fault == "count"),
        cpu_s=0.0 if fault == "cpu" else 0.125,
        clocks=clocks,
    )
    control.send(("done", done))
    if fault == "exit":
        raise SystemExit(7)


def _link(fault=None, *, pressure=False):
    return InferenceProcess(
        _peer, "test-run", pressure=pressure, args=(fault,), shape=_SHAPE, timeout=30
    )


def _start(link):
    clocks = [time.perf_counter(), time.monotonic(), time.time()]
    link.start(*clocks)
    return clocks


def _assert_reaped(link):
    assert all(child.pid != link.pid for child in mp.active_children())
    assert link._control.closed
    if link._data is not None:
        assert link._data.closed


@pytest.mark.parametrize("pressure", [True, False])
def test_spawn_handshake_frames_and_completion(pressure):
    link = _link(pressure=pressure)
    image = np.arange(60, dtype=np.uint8).reshape(_SHAPE)
    with link as worker:
        assert worker is link and worker.pid != os.getpid()
        assert worker.ready == {"pid": link.pid, "tag": "test-run", "method": "spawn"}
        with pytest.raises(RuntimeError, match="requires a running office"):
            link.infer(0, 0.0, image)
        with pytest.raises(RuntimeError, match="not running"):
            link.finish()
        clocks = _start(link)
        with pytest.raises(RuntimeError, match="not ready"):
            _start(link)
        if pressure:
            with pytest.raises(RuntimeError, match="requires a running office"):
                link.infer(1, 0.1, image)
        else:
            for i, arr in ((2, image), (121, image[::-1])):
                row = link.infer(i, i / 60, arr)
                assert row["pixels"] == arr.tobytes()
                assert (row["i"], row["pts"], row["pid"]) == (i, i / 60, link.pid)
        before_finish = time.perf_counter()
        done = link.finish()
        assert before_finish <= link.completed_at <= time.perf_counter()
        assert done["clocks"] == clocks
        stats = link.isolation
        assert stats["fast_pid"] == os.getpid() and stats["ai_pid"] == link.pid
        assert stats["mode"] == ("pressure" if pressure else "office")
        assert stats["transfers"] == (0 if pressure else 2)
        assert stats["cpu_s"] == done["cpu_s"] == 0.125
        with pytest.raises(RuntimeError, match="not running"):
            link.finish()
    _assert_reaped(link)
    with pytest.raises(RuntimeError, match="cannot be reused"):
        with link:
            pytest.fail("reopened a closed worker")


@pytest.mark.parametrize("seconds", [0, -1, float("inf"), float("nan")])
def test_bad_timeout_rejected_before_spawn(seconds):
    with pytest.raises(ValueError, match="timeout"):
        InferenceProcess(_peer, "bad", pressure=True, timeout=seconds)


def test_initialization_failure_closes_child_and_both_pipes():
    link = _link("init")
    with pytest.raises(RuntimeError, match="initialization failed"):
        with link:
            pytest.fail("accepted failed worker")
    _assert_reaped(link)


@pytest.mark.parametrize(
    "fault, error, match",
    [
        ("i", RuntimeError, "identity mismatch"),
        ("pts", RuntimeError, "identity mismatch"),
        ("pid", RuntimeError, "identity mismatch"),
        ("worker", RuntimeError, "inference failed"),
        ("stall", TimeoutError, "frame 2 timed out"),
    ],
)
def test_worker_frame_failure_propagates_and_reaps_child(fault, error, match):
    link = _link(fault)
    with pytest.raises(error, match=match):
        with link:
            _start(link)
            if fault == "stall":
                # Only shorten the reply timeout after spawn has completed.
                link._timeout = 0.1
            link.infer(2, 0.05, np.zeros(_SHAPE, np.uint8))
    _assert_reaped(link)


@pytest.mark.parametrize(
    "fault, error, match",
    [
        ("count", RuntimeError, "transfer totals disagree"),
        ("cpu", ValueError, "processing time"),
        ("exit", RuntimeError, "failed to exit normally"),
        ("abandon", RuntimeError, "before successful completion"),
    ],
)
def test_incomplete_or_invalid_completion_fails_closed(fault, error, match):
    link = _link(fault, pressure=fault != "count")
    with pytest.raises(error, match=match):
        with link:
            _start(link)
            if fault != "abandon":
                link.finish()
    _assert_reaped(link)
