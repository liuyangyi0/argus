"""Bounded, source-clock sampling for the independent PERF5 slow worker."""

from __future__ import annotations

import math
from collections import deque
from threading import Condition
from typing import Any


_NS = 1_000_000_000


def _ticks_ns(seconds: float) -> int:
    # Normalize decimal PTS before division (e.g. 0.3 / 0.1 is below 3).
    if type(seconds) not in (float, int) or not 0 <= seconds < math.inf:
        raise ValueError("expected finite, nonnegative seconds")
    value = seconds * _NS
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("time outside supported range")
    return round(value)


class PtsScheduler:
    """Select the first eligible input in each zero-anchored media interval.

    Offer only inputs routed to slow processing, in source order. The producer
    never waits for inference. A full FIFO rejects the new tick and counts an
    overflow rather than sampling a later frame based on consumer timing.

    The caller retains responsibility for keeping frame data immutable.
    At most capacity queued frames and one potential EOF frame are retained.
    """

    def __init__(
        self, period_s: float = 2.0, capacity: int = 2, skip_initial: bool = False,
    ) -> None:
        self._period_ns = _ticks_ns(period_s)
        if not self._period_ns:
            raise ValueError("period must be positive at nanosecond precision")
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if type(skip_initial) is not bool:
            raise ValueError("skip_initial must be a boolean")
        self._capacity = capacity
        self._skip_initial = skip_initial
        self._tick = 0 if skip_initial else -1
        self._last_index = -1
        self._last_pts = -1.0
        self._ready = Condition()
        self._queue: deque[tuple[int, float, Any]] = deque()
        self._tail: tuple[int, float, Any] | None = None
        self._closed = False
        self._offered = self._selected = self._overflow = self._missing_ticks = 0
        self._taken = self._peak_pending = self._drained_last = 0

    def offer(self, i: int, ts: float, arr: Any) -> bool:
        """Return True only when this input enters the FIFO on its own tick."""
        tick = _ticks_ns(ts) // self._period_ns
        with self._ready:
            if self._closed:
                raise RuntimeError("scheduler closed")
            if type(i) is not int or i <= self._last_index or ts <= self._last_pts:
                raise ValueError("expected increasing frame indices and PTS")
            self._last_index, self._last_pts = i, ts
            self._offered += 1
            self._tail = (i, ts, arr)
            if tick == self._tick:
                return False
            self._missing_ticks += tick - self._tick - 1
            self._tick = tick
            if len(self._queue) == self._capacity:
                self._overflow += 1
                return False
            self._queue.append(self._tail)
            self._tail = None
            self._selected += 1
            self._peak_pending = max(self._peak_pending, len(self._queue))
            self._ready.notify()
            return True

    def take(self) -> tuple[int, float, Any] | None:
        """Wait for work, returning None once closed and completely drained."""
        with self._ready:
            while not self._queue and not self._closed:
                self._ready.wait()
            if not self._queue:
                return None
            self._taken += 1
            return self._queue.popleft()

    def close(self, *, drain_last: bool = False) -> None:
        """Wake the worker, optionally appending the last unselected frame once."""
        if type(drain_last) is not bool:
            raise ValueError("drain_last must be a boolean")
        with self._ready:
            if self._closed:
                return
            self._closed = True
            if drain_last and self._tail is not None:
                # A separate final slot avoids blocking the fast worker or
                # evicting an earlier scheduled sample even at full capacity.
                self._queue.append(self._tail)
                self._drained_last = 1
                self._peak_pending = max(self._peak_pending, len(self._queue))
            self._tail = None
            self._ready.notify_all()

    def stats(self) -> dict[str, int | float | bool]:
        """Report tick admission and optional EOF drain separately."""
        with self._ready:
            return {
                "period_s": self._period_ns / _NS,
                "skip_initial": self._skip_initial,
                "capacity": self._capacity,
                "closed": self._closed,
                "offered": self._offered,
                "selected": self._selected,
                "skipped": self._offered - self._selected - self._overflow,
                "overflow": self._overflow,
                "missing_ticks": self._missing_ticks,
                "drained_last": self._drained_last,
                "taken": self._taken,
                "pending": len(self._queue),
                "peak_pending": self._peak_pending,
            }
