"""One BGR frame in shared memory for the isolated PERF6 AI worker.

Pass the slot to a spawned child at process creation. The parent writes a
selected frame, sends its source index via the control pipe, then waits for
completion before reusing the slot. The child reads once per message. All
shared resources follow the lifetime of the multiprocessing objects.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np


def _validate_index(i: int) -> None:
    if type(i) is not int or not 0 <= i < 2**63:
        raise ValueError("expected a nonnegative signed 64-bit frame index")


class SharedFrame:
    """Single producer, single consumer. Source indices may skip frames."""

    def __init__(self, context, shape: tuple[int, int, int] = (1080, 1920, 3)):
        if (
            not isinstance(shape, tuple)
            or len(shape) != 3
            or any(type(n) is not int or n <= 0 for n in shape)
            or shape[2] != 3
        ):
            raise ValueError("expected a positive (height, width, 3) shape")
        self._shape = shape
        self._pixels = context.RawArray("B", math.prod(shape))
        self._indices = context.RawArray("q", [-1, -1])  # published, consumed
        self._lock = context.Lock()

    @contextmanager
    def _access(self):
        # The pipe protocol serializes transfers. Never hang on a crashed peer.
        if not self._lock.acquire(False):
            raise RuntimeError("concurrent access to the PERF6 frame slot")
        try:
            yield
        finally:
            self._lock.release()

    def _view(self) -> np.ndarray:
        # Construct in the calling process. Storing an ndarray on the instance
        # would pickle its bytes into private memory during Windows spawn.
        return np.frombuffer(self._pixels, dtype=np.uint8).reshape(self._shape)

    def write(self, i: int, arr: np.ndarray) -> None:
        """Publish exactly one frame, refusing to overwrite an unread frame."""
        _validate_index(i)
        if not isinstance(arr, np.ndarray) or arr.shape != self._shape or arr.dtype != np.uint8:
            raise ValueError(f"expected a uint8 BGR frame of shape {self._shape}")
        with self._access():
            published, consumed = self._indices
            if published != consumed:
                raise RuntimeError(f"frame {published} has not been read")
            if i <= published:
                raise ValueError("frame indices must strictly increase")
            np.copyto(self._view(), arr, casting="no")
            self._indices[0] = i

    def read(self, i: int) -> np.ndarray:
        """Consume the requested index and return an independently owned copy."""
        _validate_index(i)
        with self._access():
            published, consumed = self._indices
            if published == consumed:
                raise RuntimeError("no unread frame")
            if published != i:
                raise RuntimeError(f"expected frame {i}, found {published}")
            frame = self._view().copy()
            self._indices[1] = i
            return frame
