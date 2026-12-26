"""Opt-in exact ORB matching on a dedicated CUDA stream for isolated PERF5 replays.

The scene guard remains the sole owner of the check clock, reference, geometry
and verdict. Only its k=2 search on 256-bit ORB descriptors is replaced.
"""

from __future__ import annotations

import time
from types import FunctionType, MethodType

import cv2
import numpy as np


def _orb(value):
    return (isinstance(value, np.ndarray) and value.dtype == np.uint8
            and value.ndim == 2 and value.shape[1] == 32)


def _two_nearest(torch, query, train):
    """Return [first index, second index, first distance, second distance]."""
    def signed_bits(descriptors):
        bits = np.unpackbits(descriptors, axis=1)
        return torch.as_tensor(bits, device="cuda", dtype=torch.float32).mul_(2).sub_(1)

    # All products are +/-1. Every partial sum is an exactly representable
    # integer of magnitude <= 256. Larger dots correspond to fewer bit flips.
    scores = signed_bits(query) @ signed_bits(train).T
    best, first = scores.max(dim=1)
    # max returns the first tied index, as does the OpenCV brute-force matcher.
    scores.scatter_(1, first[:, None], -float("inf"))
    runner_up, second = scores.max(dim=1)
    return torch.stack((first.float(), second.float(), (256 - best) / 2,
                        (256 - runner_up) / 2), dim=1).int().cpu().numpy()


def _matches(pairs):
    return [(cv2.DMatch(i, a, 0, float(u)), cv2.DMatch(i, b, 0, float(v)))
            for i, (a, b, u, v) in enumerate(pairs.tolist())]


def _reference_result(query, train):
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(query, train, k=2)
    return np.array([(a.trainIdx, b.trainIdx, int(a.distance), int(b.distance))
                     for a, b in pairs], dtype=np.int32)


class _CudaPairs:
    def __init__(self, fast):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("PERF5 ORB requires CUDA")
        self._torch = torch
        self._stream = torch.cuda.Stream(priority=-1)
        self._fast = fast

    def search(self, query, train):
        if not (_orb(query) and _orb(train) and len(query) and len(train) >= 2):
            raise ValueError("expected non-empty ORB descriptors and at least two references")
        torch = self._torch
        with torch.inference_mode(), torch.cuda.stream(self._stream):
            return _two_nearest(torch, query, train)

    def verify(self, reference):
        rng = np.random.default_rng(587)
        query = rng.integers(0, 256, (257, 32), dtype=np.uint8)
        checked = 0
        for a, b in ((query, np.repeat(query, 3, axis=0)),
                     (query, np.zeros((3, 32), dtype=np.uint8)),
                     (reference.copy(), reference)):
            result = self.search(a, b)
            if not np.array_equal(result, _reference_result(a, b)):
                raise RuntimeError("OpenCV and CUDA ORB indices or distances differ")
            checked += len(a)
        return checked

    def knnMatch(self, query, train, k):
        if k != 2:
            raise ValueError("PERF5 ORB supports two nearest neighbors")
        start = time.perf_counter()
        result = _matches(self.search(query, train))
        self._fast._split_stage.update(orb_rows=len(result),
                                       orb_cuda_ms=(time.perf_counter() - start) * 1000)
        return result


class _GuardCv:
    def __init__(self, matcher):
        self.matcher = matcher

    def __getattr__(self, name):
        return getattr(cv2, name)

    def BFMatcher(self, norm, crossCheck=False):
        if norm != cv2.NORM_HAMMING or crossCheck:
            raise ValueError("unexpected matcher in PERF5")
        return self.matcher


def install(fast):
    """Validate the real scene reference before binding this single offline guard."""
    guard = fast._scene_guard
    fn = guard.evaluate.__func__
    if (guard.config.feature_type != "ORB" or guard._norm != cv2.NORM_HAMMING
            or fn.__globals__.get("cv2") is not cv2 or "BFMatcher" not in fn.__code__.co_names):
        raise ValueError("PERF5 expects an unmodified ORB scene guard")
    if not _orb(guard._reference_descriptors) or len(guard._reference_descriptors) < 2:
        raise ValueError("PERF5 requires an initialized ORB reference")
    matcher = _CudaPairs(fast)
    checked = matcher.verify(guard._reference_descriptors)
    bound = FunctionType(fn.__code__, dict(fn.__globals__, cv2=_GuardCv(matcher)),
                         fn.__name__, fn.__defaults__, fn.__closure__)
    bound.__kwdefaults__ = fn.__kwdefaults__
    guard.evaluate = MethodType(bound, guard)
    return checked
