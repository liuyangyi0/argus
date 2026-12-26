"""Move two stateless INTER_AREA operations to the isolated split workers.

Apply last, after refine.bind and the other PERF5 adapters. All detector state
and timing wrappers remain on the ordered consumer. Each future owns its own
planes, so a later input completing early cannot evict an earlier result.
"""

from __future__ import annotations

from time import perf_counter
from types import CellType, FunctionType, MethodType
from typing import NamedTuple

import cv2
import numpy as np


class _Planes(NamedTuple):
    prepared: tuple
    aligner: object
    shape: tuple
    width: int
    motion: np.ndarray | None
    temporal: np.ndarray
    motion_ms: float
    temporal_ms: float


def _aligned(fast, p):
    if (not isinstance(p, tuple) or len(p) < 8 or p[2] is None or p[3] is None
            or fast._aligner is None or not fast._aligner._reference_pinned
            or fast._aligner._ref_small is not p[2]
            or fast._scene_guard_reference_edges is not p[4]):
        return None
    gray = p[3][0]
    if (not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8
            or not gray.size or p[0].shape[:2] != gray.shape or p[1].shape != gray.shape):
        return None
    return gray


def _prepare(fast, prepare, grid):
    def eager(arr):
        p = prepare(arr)
        gray = _aligned(fast, p)
        if gray is None or p[0] is not arr:
            return p
        h, w = gray.shape
        width = fast._fast_motion._process_width
        scale = min(1.0, width / max(w, 1))
        motion = None
        t = perf_counter()
        if scale < 1.0:
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            motion = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        mid = perf_counter()
        if motion is not None and motion.shape[::-1] == grid:
            # The two histories must never alias, even on equal target grids.
            temporal = motion.copy()
        else:
            temporal = cv2.resize(gray, grid, interpolation=cv2.INTER_AREA)
        return (*p, _Planes(p, fast._aligner, gray.shape, width, motion, temporal,
                            1000 * (mid - t), 1000 * (perf_counter() - mid)))

    return eager


class _Resize:
    """Private OpenCV namespace used only by a cloned bound detector method."""

    def __init__(self, fast, lane):
        self.fast = fast
        self.lane = lane

    def __getattr__(self, key):
        return getattr(cv2, key)

    def resize(self, src, dsize, *args, **kwargs):
        fast = self.fast
        p = getattr(fast, "_prepared", None)
        if (not args and kwargs == {"interpolation": cv2.INTER_AREA}
                and isinstance(p, tuple) and p and isinstance(p[-1], _Planes)):
            entry = p[-1]
            if (entry.aligner is fast._aligner and entry.width == fast._fast_motion._process_width
                    and src is _aligned(fast, p) and src.shape == entry.shape
                    and all(p[i] is entry.prepared[i] for i in range(5))):
                plane = getattr(entry, self.lane)
                if plane is not None and plane.shape[::-1] == dsize:
                    fast._split_stage[self.lane + "_resize_cached"] = getattr(
                        entry, self.lane + "_ms",
                    )
                    return plane
        return cv2.resize(src, dsize, *args, **kwargs)


def _bind(fast, owner, attr, captured, lane):
    # stage2.step captures detector.process as 'raw'. refine.remember captures
    # stage3's grayscale observe as 'foreground'. Rebuild those wrappers with
    # just that one private cell changed. Never modify a cell shared elsewhere.
    wrapper = getattr(owner, attr)
    if not isinstance(wrapper, FunctionType) or captured not in wrapper.__code__.co_freevars:
        raise ValueError(f"expected the split {lane} wrapper")
    cells = list(wrapper.__closure__)
    index = wrapper.__code__.co_freevars.index(captured)
    bound = cells[index].cell_contents
    if not isinstance(bound, MethodType) or bound.__self__ is not owner:
        raise ValueError(f"unexpected {lane} owner")
    fn = bound.__func__
    if (fn.__name__ != attr or fn.__globals__.get("cv2") is not cv2
            or "resize" not in fn.__code__.co_names
            or (lane == "temporal" and "cvtColor" in fn.__code__.co_names)):
        raise ValueError(f"unexpected {lane} detector")
    namespace = dict(fn.__globals__, cv2=_Resize(fast, lane))
    clone = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
    clone.__kwdefaults__ = fn.__kwdefaults__
    cells[index] = CellType(MethodType(clone, owner))
    rebound = FunctionType(wrapper.__code__, wrapper.__globals__, wrapper.__name__,
                           wrapper.__defaults__, tuple(cells))
    rebound.__kwdefaults__ = wrapper.__kwdefaults__
    return rebound, namespace


def install(fast, prepare):
    """Return a worker function compatible with the existing ordered FIFO."""
    detector = fast._fast_motion
    temporal = fast._fast_recovery.temporal
    process, _ = _bind(fast, detector, "process", "raw", "motion")
    observe, namespace = _bind(fast, temporal, "observe", "foreground", "temporal")
    eager = _prepare(fast, prepare, namespace["_GRID"])
    detector.process = process
    temporal.observe = observe
    return eager
