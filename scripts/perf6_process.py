"""Spawn-only, single-consumer AI link for isolated PERF6 replays.

The ordered detector never waits for an inference. Only the separate
dispatcher calls infer() after the PTS scheduler has selected an image.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
from contextlib import ExitStack

if __package__:
    from .perf6_frames import SharedFrame
else:
    from perf6_frames import SharedFrame


class InferenceProcess:
    """One process per recording. Require a completed handshake and an orderly exit."""

    def __init__(self, target, tag, *, pressure: bool, args=(), timeout=180,
                 shape=(1080, 1920, 3)):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid timeout")
        self._timeout = timeout
        self._stack = ExitStack()
        self._state = "new"
        self._transfers = 0
        ctx = mp.get_context("spawn")
        self._slot = None if pressure else SharedFrame(ctx, shape)
        self._data = None
        with ExitStack() as child, ExitStack() as parent:
            self._control, control = ctx.Pipe()
            parent.callback(self._control.close)
            child.callback(control.close)
            data = None
            if not pressure:
                self._data, data = ctx.Pipe()
                parent.callback(self._data.close)
                child.callback(data.close)
            self._process = ctx.Process(
                target=target, name="perf6-ai", args=(tag, control, data, self._slot, *args),
            )
            self._process.start()
            self.pid = self._process.pid
            parent.callback(self._shutdown)
            self._stack = parent.pop_all()

    def _shutdown(self):
        process = self._process
        if process.is_alive():
            process.terminate()
            process.join(5)
        if process.is_alive():
            process.kill()
            process.join(5)
        if process.is_alive():
            raise RuntimeError("AI process did not exit")
        process.close()

    def __enter__(self):
        if self._state != "new":
            raise RuntimeError("AI link cannot be reused")
        try:
            self.ready = self._message("ready")
            self._state = "ready"
            return self
        except BaseException:
            self._stack.close()
            raise

    def __exit__(self, exc_type, exc, tb):
        self._stack.close()
        if exc_type is None and self._state != "done":
            raise RuntimeError("AI link exited before successful completion")
        self._state = "closed"

    def _message(self, expected):
        if not self._control.poll(self._timeout):
            raise TimeoutError(f"AI timed out waiting for {expected}")
        kind, body = self._control.recv()
        if kind != expected or not isinstance(body, dict):
            raise RuntimeError(f"unexpected AI message {kind}: {body}")
        return body

    def start(self, t0, m0, w0):
        if self._state != "ready":
            raise RuntimeError("AI process is not ready")
        self._control.send(("start", t0, m0, w0))
        self._state = "running"

    def infer(self, i, ts, arr):
        if self._state != "running" or self._data is None:
            raise RuntimeError("frame delivery requires a running office replay")
        self._slot.write(i, arr)
        self._data.send((i, ts))
        if not self._data.poll(self._timeout):
            raise TimeoutError(f"AI frame {i} timed out")
        try:
            row = self._data.recv()
        except EOFError:
            if self._control.poll(1):
                self._message("frame")
            raise
        if not isinstance(row, dict) or (row.get("i"), row.get("pts"), row.get("pid")) != (
            i, ts, self.pid,
        ):
            raise RuntimeError("AI response identity mismatch")
        self._transfers += 1
        return row

    def finish(self):
        if self._state != "running":
            raise RuntimeError("AI process is not running")
        if self._data is None:
            self._control.send(("stop",))
        else:
            self._data.send(None)
        done = self._message("done")
        self.completed_at = time.perf_counter()
        self._process.join(self._timeout)
        if self._process.exitcode != 0:
            raise RuntimeError(f"AI process failed to exit normally: {self._process.exitcode}")
        if self._data is not None and self._transfers != done.get("slow_frames"):
            raise RuntimeError("AI transfer totals disagree")
        cpu = done["cpu_s"]
        if not math.isfinite(cpu) or cpu <= 0:
            raise ValueError("invalid AI processing time")
        self.isolation = dict(fast_pid=os.getpid(), ai_pid=self.pid, cpu_s=cpu,
                              mode="pressure" if self._data is None else "office",
                              transfers=self._transfers)
        self._state = "done"
        return done
