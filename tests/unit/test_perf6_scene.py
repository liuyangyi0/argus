"""Exercise real geometry and guard transitions, with an offline stand-in for CUDA."""

from contextlib import ExitStack
from dataclasses import replace
from threading import Event, get_ident, get_native_id
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from argus.preprocessing.scene_guard import SceneGuard, SceneState
from scripts import perf5_orb, perf6_scene


def _frame():
    return np.random.default_rng(2607).integers(0, 256, (180, 320, 3), np.uint8)


def _setup():
    guard = SceneGuard(_frame(), process_width=216, max_features=220)
    fast = SimpleNamespace(
        _scene_guard=guard, _scene_guard_reference_edges=object(), _split_stage={},
        camera_config=SimpleNamespace(scene_guard=SimpleNamespace(check_interval_frames=60)),
    )
    tail = object()

    def prepare(arr):
        return (arr, None, None, None, fast._scene_guard_reference_edges, 1, 2, 3, tail)

    return fast, prepare


@pytest.fixture
def fake_gpu(monkeypatch):
    calls = []

    class FakePairs:
        def __init__(self, fast):
            self._fast = fast

        def verify(self, desc):
            return len(desc)

        def knnMatch(self, a, b, k):
            calls.append((get_ident(), self._fast, self._fast._split_stage))
            self._fast._split_stage.update(orb_rows=len(a), orb_cuda_ms=0.25)
            return cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a, b, k=k)

    monkeypatch.setattr(perf5_orb, "_CudaPairs", FakePairs)
    return calls


def _check(fast, p, arr=None, *, aligned=False):
    fast._prepared, fast._split_stage = p, {}
    image = p[0] if arr is None else arr
    return fast._scene_guard.evaluate(image, return_aligned=aligned)


def _equal(actual, expected):
    assert actual.state == expected.state and actual.raw_state == expected.raw_state
    assert actual.metrics == expected.metrics and actual.reason == expected.reason
    np.testing.assert_array_equal(actual.homography, expected.homography)
    np.testing.assert_array_equal(actual.aligned_frame, expected.aligned_frame)


def test_precise_frame_and_guard_order_despite_out_of_order_preparations(fake_gpu):
    fast, prepare = _setup()
    guard = fast._scene_guard
    reference = SceneGuard(_frame(), config=guard.config)
    perf5_orb.install(fast)
    installed = guard.evaluate
    owner = get_ident()
    initialized, commits, native_ids = [], [], []
    original_result = guard._result

    def on_start():
        initialized.append(get_ident())
        native_ids.append(get_native_id())

    def result(*args, **kwargs):
        commits.append(get_ident())
        return original_result(*args, **kwargs)

    guard._result = result
    with ExitStack() as stack:
        eager = perf6_scene.install(fast, prepare, stack, initializer=on_start)
        batch = {i: eager(np.roll(_frame(), i, axis=1), i) for i in (1, 2, 0)}
        for p in batch.values():
            p[8].job.result(timeout=15)
            assert p[-1] is prepare(p[0])[-1]
            assert p[5:8] == (1, 2, 3)
        assert guard.state == SceneState.CALIBRATING and not commits
        assert not fast._split_stage
        for i in (0, 1, 2):
            p = batch[i]
            _equal(_check(fast, p), reference.evaluate(p[0]))
            assert fast._split_stage["scene_prefetched"] is True
            assert fast._split_stage["scene_compute_ms"] > 0
            assert fast._split_stage["orb_cuda_ms"] == 0.25
            assert fast._split_stage["scene_wait_ms"] >= 0
            assert fast._split_stage["scene_index"] == i
            assert fast._split_stage["scene_tid"] == native_ids[0] != get_native_id()
            assert fast._split_stage["scene_owner_tid"] == get_native_id()
        assert guard.state in {SceneState.STABLE, SceneState.ALIGNABLE}
        assert eager(_frame(), 61)[8].job is None
        for i, expected in ((62, True), (63, False), (123, True)):
            p = eager(np.roll(_frame(), 1, axis=0), i)
            _equal(_check(fast, p), reference.evaluate(p[0]))
            assert fast._split_stage["scene_prefetched"] is expected
            assert fast._split_stage["scene_index"] == i
            assert fast._split_stage["scene_tid"] == native_ids[0] != get_native_id()
            assert fast._split_stage["scene_owner_tid"] == get_native_id()
        assert commits == [owner] * 6
        assert len(fake_gpu) == 6 and len(initialized) == 1
        assert all(thread == initialized[0] != owner and sink is not fast for thread, sink, _ in fake_gpu)
        assert len({id(s) for _, _, s in fake_gpu}) == len(fake_gpu)
    assert guard.evaluate is installed
    with pytest.raises(RuntimeError, match="shutdown"):
        eager(_frame(), 0)


def test_blocked_frame_interrupts_recovery_even_with_pending_speculation(fake_gpu):
    fast, prepare = _setup()
    guard = fast._scene_guard
    perf5_orb.install(fast)
    with ExitStack() as stack:
        eager = perf6_scene.install(fast, prepare, stack)
        frames = [_frame() for _ in range(6)]
        frames[2][:] = 0
        expected = [SceneState.CALIBRATING] * 2 + [SceneState.BLOCKED] + [
            SceneState.CALIBRATING, SceneState.CALIBRATING, SceneState.STABLE,
        ]
        for i, arr in enumerate(frames):
            result = _check(fast, eager(arr, i))
            assert result.state == expected[i]
            if 2 <= i < 5:
                assert guard.state == SceneState.BLOCKED
            if i == 2:
                assert "orb_cuda_ms" not in fast._split_stage
    assert len(fake_gpu) == 5


@pytest.mark.parametrize("mismatch", ["identity", "pixels", "edges", "truncated", "aligned", "size"])
def test_never_reuses_unrelated_evidence(fake_gpu, mismatch):
    fast, prepare = _setup()
    baseline = SceneGuard(_frame(), config=fast._scene_guard.config)
    perf5_orb.install(fast)
    with ExitStack() as stack:
        eager = perf6_scene.install(fast, prepare, stack)
        arr = _frame()
        p = eager(arr, 0)
        p[8].job.result(timeout=15)
        if mismatch == "identity":
            arr = arr.copy()
        if mismatch == "pixels":
            arr[:] = 0
        if mismatch == "edges":
            p = (*p[:4], object(), *p[5:])
        if mismatch == "truncated":
            p = p[:8]
        if mismatch == "size":
            arr = arr[:80]
        aligned = mismatch == "aligned"
        _equal(_check(fast, p, arr, aligned=aligned), baseline.evaluate(arr, return_aligned=aligned))
        assert fast._split_stage["scene_prefetched"] is False
        expected = 0 if mismatch in {"pixels", "aligned"} else None
        assert fast._split_stage["scene_index"] == expected


@pytest.mark.parametrize("field", ["_reference_frame", "_reference_descriptors", "_reference_keypoints",
                                   "_reference_scale", "config", "_detector", "edges", "guard"])
def test_fixed_reference_mismatch_stops_before_debounce(fake_gpu, field):
    fast, prepare = _setup()
    guard = fast._scene_guard
    perf5_orb.install(fast)
    with ExitStack() as stack:
        eager = perf6_scene.install(fast, prepare, stack)
        p = eager(_frame(), 0)
        if field == "edges":
            fast._scene_guard_reference_edges = object()
        elif field == "guard":
            fast._scene_guard = object()
        else:
            setattr(guard, field, object())
        with pytest.raises(RuntimeError, match="reference changed"):
            guard.evaluate(p[0])
        assert guard._safe_streak == 0


def test_unused_and_ordinary_frames_do_not_wait_for_busy_worker(fake_gpu):
    fast, prepare = _setup()
    perf5_orb.install(fast)
    busy, release = Event(), Event()

    def initialize():
        busy.set()
        if not release.wait(10):
            raise RuntimeError("unexpected stall")

    with ExitStack() as stack:
        eager = perf6_scene.install(fast, prepare, stack, initializer=initialize)
        try:
            p = eager(_frame(), 0)
            assert busy.wait(10)
            assert not p[8].job.done()
            assert eager(_frame(), 1)[8].job is not None
            assert eager(_frame(), 2)[8].job is not None
            assert eager(_frame(), 0)[8].job is None
            assert eager(_frame(), 31)[8].job is None
        finally:
            release.set()
    assert len(fake_gpu) == 3
    assert fast._scene_guard._safe_streak == 0
    assert fast._split_stage == {}


@pytest.mark.parametrize("i", [0, 12])
def test_worker_failures_on_required_frames_are_fatal(fake_gpu, i):
    fast, prepare = _setup()
    guard = fast._scene_guard
    perf5_orb.install(fast)
    matcher = guard.evaluate.__func__.__globals__["cv2"].matcher
    matcher.knnMatch = Mock(side_effect=RuntimeError("CUDA failed"))
    with ExitStack() as stack:
        eager = perf6_scene.install(fast, prepare, stack)
        with pytest.raises(RuntimeError, match="CUDA failed"):
            _check(fast, eager(_frame(), i))
        assert not fake_gpu and guard._safe_streak == 0


@pytest.mark.parametrize("invalid", ["cpu", "sift", "cleared", "double", "interval"])
def test_reject_unsupported_installation(fake_gpu, invalid):
    fast, prepare = _setup()
    guard = fast._scene_guard
    with ExitStack() as stack:
        if invalid != "cpu":
            perf5_orb.install(fast)
        if invalid == "sift":
            guard.config = replace(guard.config, feature_type="SIFT")
        if invalid == "cleared":
            guard.clear_reference()
        if invalid == "double":
            perf6_scene.install(fast, prepare, stack)
        if invalid == "interval":
            fast.camera_config.scene_guard.check_interval_frames = 0
        with pytest.raises(ValueError, match="ORB"):
            perf6_scene.install(fast, prepare, stack)
