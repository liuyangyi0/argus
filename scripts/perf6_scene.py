"""Asynchronous same-frame geometry for the isolated, fixed-reference PERF6 lab.

Install after perf5_orb (and instead of perf5_features). The ordinary pipeline
still selects every check. A predicted check may compute early, but cannot
advance the ordered guard's state machine until that exact frame is requested.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
from threading import BoundedSemaphore, get_native_id
from time import perf_counter
from types import FunctionType, MethodType, SimpleNamespace
from typing import NamedTuple

import cv2
import numpy as np


class _Hint(NamedTuple):
    index: int
    frame: np.ndarray
    job: Future | None


def _raw(*args, **kwargs):
    """Intercept the original evaluate() at its single stateful boundary."""
    return args, kwargs


def _private_evaluator(guard):
    original = guard.evaluate
    if not isinstance(original, MethodType) or original.__self__ is not guard:
        raise ValueError("expected PERF5 CUDA ORB before any feature wrappers")
    fn = original.__func__
    cv = fn.__globals__.get("cv2")
    matcher = getattr(cv, "matcher", None)
    if (matcher is None or not hasattr(matcher, "_fast")
            or not {"_result", "BFMatcher"}.issubset(fn.__code__.co_names)):
        raise ValueError("expected the validated PERF5 ORB matcher")
    # The dedicated worker owns ORB and all submissions to the already
    # verified stream. Its timing sink must never point at a concurrent frame.
    sink = SimpleNamespace()
    private_matcher = copy(matcher)
    private_matcher._fast = sink
    namespace = dict(fn.__globals__, cv2=type(cv)(private_matcher))
    clone = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
    clone.__kwdefaults__ = fn.__kwdefaults__
    worker = copy(guard)
    worker._detector, norm = guard._create_detector(guard.config)
    if norm != guard._norm or worker._detector is guard._detector:
        raise ValueError("expected a private ORB detector")
    worker._result = _raw
    worker.evaluate = MethodType(clone, worker)

    def measure(image, aligned):
        start = perf_counter()
        sink._split_stage = {"scene_tid": get_native_id()}
        args, kwargs = worker.evaluate(image, return_aligned=aligned)
        sink._split_stage["scene_compute_ms"] = 1000 * (perf_counter() - start)
        return image, args, kwargs, sink._split_stage

    return measure


def install(fast, prepare, stack, *, initializer=None):
    """Return prepare(BGR, source_index). Use a separate ExitStack per replay."""
    guard = fast._scene_guard
    config = guard.config
    edges = fast._scene_guard_reference_edges
    interval = fast.camera_config.scene_guard.check_interval_frames
    if (config.feature_type != "ORB" or guard._norm != cv2.NORM_HAMMING
            or not guard.has_reference or edges is None or interval < 1):
        raise ValueError("expected an initialized fixed-reference ORB guard")
    fields = ("config", "_detector", "_reference_frame", "_reference_descriptors",
              "_reference_keypoints", "_reference_scale")
    expected = tuple(getattr(guard, name) for name in fields)
    measure = _private_evaluator(guard)
    pool = stack.enter_context(ThreadPoolExecutor(
        1, initializer=initializer, thread_name_prefix="perf6-scene",
    ))
    slots = BoundedSemaphore(max(1, min(3, config.consecutive_matches)))
    next_index = None

    def require_reference():
        if (guard is not fast._scene_guard or edges is not fast._scene_guard_reference_edges
                or any(getattr(guard, k) is not v for k, v in zip(fields, expected, strict=True))):
            raise RuntimeError("PERF6 fixed reference changed, restart the isolated replay")

    def eager(arr, i):
        job = None
        if ((0 <= i < config.consecutive_matches or i == next_index)
                and slots.acquire(blocking=False)):
            try:
                job = pool.submit(measure, arr.copy(), False)
            except BaseException:
                slots.release()
                raise
            job.add_done_callback(lambda _: slots.release())
        payload = prepare(arr)
        return (*payload[:8], _Hint(i, arr, job), *payload[8:])

    def checked(frame, *, return_aligned=None):
        nonlocal next_index
        require_reference()
        start = perf_counter()
        p = getattr(fast, "_prepared", None)
        hint = p[8] if isinstance(p, tuple) and len(p) > 8 else None
        aligned = config.return_aligned_frame if return_aligned is None else bool(return_aligned)
        job = None
        index = None
        if (isinstance(hint, _Hint) and p[0] is frame is hint.frame and p[4] is edges):
            index = hint.index
            next_index = hint.index + interval
            if not aligned:
                job = hint.job
        # Unpredicted checks and stale frames also use the same single worker.
        # Never use a prior frame, bypass a triggered guard, or silently fall
        # back to OpenCV matching if a CUDA submission fails.
        cached = False
        if job is not None:
            image, args, kwargs, stages = job.result()
            cached = (frame.shape == image.shape and frame.dtype == image.dtype
                      and cv2.norm(frame, image, cv2.NORM_INF) == 0)
        if not cached:
            _, args, kwargs, stages = pool.submit(measure, frame, aligned).result()
        require_reference()
        fast._split_stage.update(stages, scene_prefetched=cached, scene_index=index,
                                 scene_owner_tid=get_native_id(),
                                 scene_wait_ms=1000 * (perf_counter() - start))
        return guard._result(*args, **kwargs)

    stack.callback(setattr, guard, "evaluate", guard.evaluate)
    guard.evaluate = checked
    return eager
