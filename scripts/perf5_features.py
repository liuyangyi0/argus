"""Speculative ORB extraction for the isolated PERF5 fixed-camera replay.

Install after perf5_orb and perf5_resize. Workers call prepare(arr, source_index)
and the consumer assigns the resulting tuple to fast._prepared as usual. The
guard still chooses which frames to inspect, performs all quality checks, and
owns matching, geometry and debounce. An incorrect prediction can waste work
but cannot supply another frame's features or skip an actual check.
"""

from __future__ import annotations

import threading
from time import perf_counter
from typing import NamedTuple

import cv2
import numpy as np


class _Features(NamedTuple):
    original: np.ndarray
    gray: np.ndarray
    keypoints: list
    descriptors: np.ndarray | None
    elapsed_ms: float


class _Hint(NamedTuple):
    index: int
    frame: np.ndarray
    features: _Features | None


def _same_pixels(left, right):
    return (isinstance(left, np.ndarray) and left.shape == right.shape
            and left.dtype == right.dtype and cv2.norm(left, right, cv2.NORM_INF) == 0)


def install(fast, prepare):
    """Bind one guard and return its indexed worker function."""
    guard = fast._scene_guard
    config = guard.config
    detector = guard._detector
    reference = guard._reference_frame
    descriptors = guard._reference_descriptors
    edges = fast._scene_guard_reference_edges
    evaluate = guard.evaluate
    extract = guard._extract_features
    interval = fast.camera_config.scene_guard.check_interval_frames
    if (config.feature_type != "ORB" or guard._norm != cv2.NORM_HAMMING
            or reference is None or descriptors is None or edges is None
            or interval < 1 or getattr(evaluate, "_perf5_features", False)):
        raise ValueError("expected an initialized PERF5 ORB guard and positive check interval")

    local = threading.local()
    next_index = None

    def current():
        return (fast._scene_guard is guard and guard.config is config
                and guard._detector is detector and guard._reference_frame is reference
                and guard._reference_descriptors is descriptors
                and fast._scene_guard_reference_edges is edges)

    def speculate(arr, full_gray):
        t = perf_counter()
        if not hasattr(local, "orb"):
            local.orb, norm = guard._create_detector(config)
            if norm != cv2.NORM_HAMMING or local.orb is detector:
                raise ValueError("expected a private ORB extractor")
        original = arr.copy()
        gray, _ = guard._resize_for_processing(full_gray)
        if np.shares_memory(gray, full_gray):
            gray = gray.copy()
        keypoints, desc = local.orb.detectAndCompute(gray, None)
        return _Features(original, gray, list(keypoints), desc, (perf_counter() - t) * 1000)

    def eager(arr, i):
        p = prepare(arr)
        features = None
        if ((0 <= i < config.consecutive_matches or i == next_index)
                and p[0] is arr and p[4] is edges and current()):
            try:
                features = speculate(arr, p[1])
            except cv2.error:
                # Only speculative work is optional. An error in the guard's
                # actual extraction still follows the original failure path.
                pass
        return (*p[:8], _Hint(i, arr, features), *p[8:])

    def checked(frame, *, return_aligned=None):
        nonlocal next_index
        payload = getattr(fast, "_prepared", None)
        hint = payload[8] if isinstance(payload, tuple) and len(payload) > 8 else None
        previous = getattr(local, "active", None)
        local.active = None
        try:
            if (isinstance(hint, _Hint) and frame is payload[0] is hint.frame
                    and payload[4] is edges and current()):
                next_index = hint.index + interval
                local.active = hint
            return evaluate(frame, return_aligned=return_aligned)
        finally:
            local.active = previous

    def cached(gray):
        hint = getattr(local, "active", None)
        if hint is not None and hint.features is not None and current():
            value = hint.features
            if _same_pixels(hint.frame, value.original) and _same_pixels(gray, value.gray):
                fast._split_stage["orb_features_cached"] = value.elapsed_ms
                return value.keypoints, value.descriptors
        return extract(gray)

    checked._perf5_features = True
    guard.evaluate = checked
    guard._extract_features = cached
    return eager
