"""Exercise PERF5's actual matcher and scene guard without importing PyTorch."""

import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from argus.preprocessing.scene_guard import SceneGuard, SceneState
from scripts import perf5_orb as orb


class _Tensor(np.ndarray):
    """Small NumPy adapter for the tensor operations in _two_nearest."""

    def mul_(self, value):
        self *= value
        return self

    def sub_(self, value):
        self -= value
        return self

    def max(self, dim):
        indices = np.asarray(self).argmax(axis=dim).view(_Tensor)
        return self[np.arange(len(self)), indices], indices

    def scatter_(self, dim, indices, value):
        np.put_along_axis(self, indices, value, axis=dim)
        return self

    def float(self):
        return self.astype(np.float32)

    def int(self):
        return self.astype(np.int32)

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


@pytest.fixture
def backend(monkeypatch):
    stream = object()
    active = []

    @contextmanager
    def use_stream(selected):
        assert selected is stream
        active.append(selected)
        try:
            yield
        finally:
            active.pop()

    def tensor(bits, device, dtype):
        assert active == [stream] and device == "cuda" and dtype is np.float32
        return np.asarray(bits, dtype=dtype).view(_Tensor)

    cuda = SimpleNamespace(is_available=lambda: True, Stream=lambda priority: stream,
                           stream=use_stream)
    shim = SimpleNamespace(cuda=cuda, inference_mode=nullcontext, float32=np.float32,
                           as_tensor=tensor,
                           stack=lambda values, dim: np.stack(values, axis=dim).view(_Tensor))
    monkeypatch.setitem(sys.modules, "torch", shim)
    yield shim
    assert not active


def _pairs(matches):
    return [[(m.queryIdx, m.trainIdx, m.imgIdx, m.distance) for m in row] for row in matches]


def test_two_nearest_matches_opencv_including_ties_and_extremes(backend):
    fast = SimpleNamespace(_split_stage={"guard": 5})
    matcher = orb._CudaPairs(fast)
    rng = np.random.default_rng(10)
    q = rng.integers(0, 256, size=(25, 32), dtype=np.uint8)
    q[0], q[1] = 0, 255
    train = rng.integers(0, 256, size=(55, 32), dtype=np.uint8)
    train[[3, 22, 47]] = q[2]
    for references in (q[:2], train, np.zeros((3, 32), dtype=np.uint8)):
        before = references.copy()
        expected = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(q, references, k=2)
        actual = matcher.knnMatch(q, references, k=2)
        assert _pairs(actual) == _pairs(expected)
        np.testing.assert_array_equal(references, before)
        assert fast._split_stage["orb_rows"] == len(q)
        assert fast._split_stage["orb_cuda_ms"] >= 0
        assert fast._split_stage["guard"] == 5


@pytest.mark.parametrize("bad", [
    None, np.zeros((3, 32)), np.zeros((3, 31), np.uint8), np.zeros((0, 32), np.uint8),
    np.zeros(32, np.uint8), np.zeros((1, 1, 32), np.uint8),
])
def test_rejects_invalid_descriptors_without_reporting_work(backend, bad):
    fast = SimpleNamespace(_split_stage={})
    matcher = orb._CudaPairs(fast)
    valid = np.zeros((2, 32), np.uint8)
    for query, train in ((bad, valid), (valid, bad), (valid, valid[:1])):
        with pytest.raises(ValueError):
            matcher.knnMatch(query, train, k=2)
    assert not fast._split_stage


def test_rejects_unsupported_matching_contracts(backend):
    matcher = orb._CudaPairs(SimpleNamespace())
    proxy = orb._GuardCv(matcher)
    with pytest.raises(ValueError):
        proxy.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    with pytest.raises(ValueError):
        proxy.BFMatcher(cv2.NORM_L2)
    with pytest.raises(ValueError):
        matcher.knnMatch(None, None, k=1)


@pytest.fixture
def scene():
    reference = np.random.default_rng(123).integers(0, 256, (256, 320), dtype=np.uint8)
    return reference, SceneGuard(reference, max_features=150, consecutive_matches=2)


def test_install_only_binds_one_guard_and_preserves_geometry_and_recovery(backend, scene):
    reference, guard = scene
    other = SceneGuard(reference, config=guard.config)
    fast = SimpleNamespace(_scene_guard=guard, _split_stage={})
    original = cv2.BFMatcher
    assert orb.install(fast) >= len(guard._reference_descriptors)
    assert cv2.BFMatcher is original and other.evaluate.__func__ is SceneGuard.evaluate
    assert SceneGuard.evaluate.__globals__["cv2"] is cv2
    assert fast._split_stage == {}
    with pytest.raises(ValueError):
        orb.install(fast)

    flipped = np.ascontiguousarray(reference[::-1])
    for current in (reference, flipped):
        if current is flipped:
            guard.set_reference(current)
            other.set_reference(current)
        for expected_state in (SceneState.CALIBRATING, SceneState.STABLE):
            fast._split_stage.clear()
            expected = other.evaluate(current)
            assert not fast._split_stage
            actual = guard.evaluate(current)
            assert actual.state == expected.state == expected_state
            assert actual.metrics.to_dict() == expected.metrics.to_dict()
            assert actual.metrics.raw_matches == fast._split_stage["orb_rows"] > 0
            np.testing.assert_array_equal(actual.homography, expected.homography)
        guard.require_reconfirmation()
        assert not guard.evaluate(current).usable
    guard.clear_reference()
    fast._split_stage.clear()
    assert not guard.evaluate(reference).usable and not fast._split_stage


def test_cuda_unavailable_leaves_guard_untouched(backend, scene):
    _, guard = scene
    backend.cuda.is_available = lambda: False
    with pytest.raises(RuntimeError, match="CUDA"):
        orb.install(SimpleNamespace(_scene_guard=guard))
    assert guard.evaluate.__func__ is SceneGuard.evaluate


@pytest.mark.parametrize("reference", [
    None, np.zeros((1, 32), np.uint8), np.zeros((2, 32), np.float32),
])
def test_invalid_reference_fails_before_importing_torch(monkeypatch, reference):
    monkeypatch.setitem(sys.modules, "torch", None)
    guard = SceneGuard()
    guard._reference_descriptors = reference
    with pytest.raises(ValueError, match="reference"):
        orb.install(SimpleNamespace(_scene_guard=guard))
    assert guard.evaluate.__func__ is SceneGuard.evaluate


def test_matching_failure_never_falls_back_to_opencv(backend, scene, monkeypatch):
    reference, guard = scene
    fast = SimpleNamespace(_scene_guard=guard, _split_stage={})
    orb.install(fast)

    def unavailable(*args):
        raise RuntimeError("lost device")

    monkeypatch.setattr(orb, "_two_nearest", unavailable)
    with pytest.raises(RuntimeError, match="lost device"):
        guard.evaluate(reference)
    assert not fast._split_stage
    assert guard.state == SceneState.CALIBRATING


def test_incorrect_distance_blocks_installation(backend, scene, monkeypatch):
    _, guard = scene
    original = orb._two_nearest

    def corrupted(*args):
        pairs = original(*args)
        pairs[0, 2] += 1
        return pairs

    monkeypatch.setattr(orb, "_two_nearest", corrupted)
    with pytest.raises(RuntimeError, match="differ"):
        orb.install(SimpleNamespace(_scene_guard=guard))
    assert guard.evaluate.__func__ is SceneGuard.evaluate
