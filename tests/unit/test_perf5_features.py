"""Same-frame speculative ORB features without a GPU, models or recordings."""

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from argus.preprocessing.scene_guard import SceneGuard, SceneState
from scripts import perf5_features, perf5_resize


def _frame():
    return np.random.default_rng(716).integers(0, 256, (180, 320, 3), np.uint8)


def _setup(width=240, interval=60):
    guard = SceneGuard(_frame(), process_width=width, max_features=160)
    fast = SimpleNamespace(
        _scene_guard=guard, _scene_guard_reference_edges=object(), _split_stage={},
        camera_config=SimpleNamespace(scene_guard=SimpleNamespace(check_interval_frames=interval)),
    )
    guard._extract_features = Mock(wraps=guard._extract_features)
    guard.evaluate = Mock(spec=guard.evaluate, wraps=guard.evaluate)

    def prepare(arr):
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        p = (arr, gray, object(), (gray, (0., 0.)), fast._scene_guard_reference_edges, 0., None, 0.)
        return (*p, perf5_resize._Planes(p, object(), gray.shape, 320, None, gray, 0., 0.))

    return fast, prepare


def _consume(fast, payload, frame=None):
    fast._prepared = payload
    fast._split_stage = {}
    arr = payload[0] if frame is None else frame
    return fast._scene_guard.evaluate(arr, return_aligned=False)


@pytest.mark.parametrize("width", [240, 320, 960])
def test_actual_scene_decisions_and_features_are_identical(width):
    fast, prepare = _setup(width)
    guard = fast._scene_guard
    baseline = SceneGuard(_frame(), config=guard.config)
    evaluate, extract = guard.evaluate, guard._extract_features
    eager = perf5_features.install(fast, prepare)
    for i in (0, 1, 2, 62):
        arr = np.roll(_frame(), min(i, 2), axis=1)
        payload = eager(arr, i)
        assert isinstance(payload[-1], perf5_resize._Planes)
        assert all(a is b for a, b in zip(payload[:8], payload[-1].prepared, strict=True))
        val = payload[8].features
        points, desc = baseline._extract_features(val.gray)
        assert [p.pt for p in points] == [p.pt for p in val.keypoints]
        np.testing.assert_array_equal(desc, val.descriptors)
        expected = baseline.evaluate(arr, return_aligned=False)
        actual = _consume(fast, payload)
        assert actual.metrics == expected.metrics
        assert actual.state == expected.state and actual.raw_state == expected.raw_state
        np.testing.assert_array_equal(actual.homography, expected.homography)
        assert fast._split_stage["orb_features_cached"] >= 0
    assert evaluate.call_count == 4
    extract.assert_not_called()


def test_predictions_follow_actual_checks_including_unexpected_ones():
    fast, prepare = _setup(interval=10)
    extract = fast._scene_guard._extract_features
    eager = perf5_features.install(fast, prepare)
    cold = [eager(_frame(), i) for i in range(5)]
    assert [p[8].features is not None for p in cold] == [True, True, True, False, False]
    assert fast._scene_guard.state == SceneState.CALIBRATING
    for i in range(3):
        _consume(fast, cold[i])
    assert eager(_frame(), 12)[8].features is not None
    extract.assert_not_called()
    _consume(fast, cold[4])
    assert extract.call_count == 1 and not fast._split_stage
    assert eager(_frame(), 12)[8].features is None
    _consume(fast, eager(_frame(), 14))
    assert "orb_features_cached" in fast._split_stage


def test_quality_gate_still_blocks_before_features_and_cache_is_scoped():
    fast, prepare = _setup()
    guard = fast._scene_guard
    extract = guard._extract_features
    eager = perf5_features.install(fast, prepare)
    p = eager(np.zeros_like(_frame()), 0)
    result = _consume(fast, p)
    assert result.raw_state == SceneState.BLOCKED
    assert not fast._split_stage and extract.call_count == 0
    guard._extract_features(p[8].features.gray)
    assert extract.call_count == 1


@pytest.mark.parametrize("change", [
    "frame_identity", "payload_identity", "same_gray", "gray_input", "edges", "payload_edges",
    "config", "reference", "reference_descriptors", "detector", "new_guard", "truncated",
])
def test_any_mismatch_runs_original_extraction(change):
    fast, prepare = _setup()
    guard = fast._scene_guard
    extract = guard._extract_features
    eager = perf5_features.install(fast, prepare)
    arr = _frame()
    p = eager(arr, 0)
    if change == "frame_identity":
        arr = arr.copy()
    if change == "payload_identity":
        arr = arr.copy()
        p = (arr, *p[1:])
    if change == "same_gray":
        y, x = np.argwhere((arr[:, :, 0] < 255) & (arr[:, :, 0] > 0))[0]
        before = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        arr[y, x, 0] += 1
        if cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)[y, x] != before[y, x]:
            arr[y, x, 0] -= 2
        np.testing.assert_array_equal(before, cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY))
    if change == "gray_input":
        p[8].features.gray[0, 0] ^= 1
    if change == "edges":
        fast._scene_guard_reference_edges = object()
    if change == "payload_edges":
        p = (*p[:4], object(), *p[5:])
    if change == "config":
        guard.config = replace(guard.config)
    if change == "reference":
        guard._reference_frame = guard._reference_frame.copy()
    if change == "reference_descriptors":
        guard._reference_descriptors = guard._reference_descriptors.copy()
    if change == "detector":
        guard._detector = guard._create_detector(guard.config)[0]
    if change == "new_guard":
        fast._scene_guard = SceneGuard()
    if change == "truncated":
        p = p[:8]
    fast._prepared = p
    guard.evaluate(arr)
    assert not fast._split_stage and extract.call_count == 1


def test_workers_have_private_extractors_and_own_results():
    fast, prepare = _setup()
    guard = fast._scene_guard
    barrier = threading.Barrier(3, timeout=10)
    extractors = []
    create = guard._create_detector

    def per_worker(config):
        orb, norm = create(config)
        extractors.append(orb)
        barrier.wait()
        return orb, norm

    guard._create_detector = per_worker
    eager = perf5_features.install(fast, prepare)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(eager, np.roll(_frame(), i, axis=1), i) for i in (2, 1, 0)]
        for f in reversed(futures):
            p = f.result()
            _consume(fast, p)
            assert "orb_features_cached" in fast._split_stage
    assert len({id(guard._detector), *(id(d) for d in extractors)}) == 4


def test_unused_prediction_failure_falls_back_and_real_error_propagates():
    fast, prepare = _setup()
    guard = fast._scene_guard
    guard._create_detector = Mock(side_effect=cv2.error("prediction"))
    extract = guard._extract_features
    eager = perf5_features.install(fast, prepare)
    p = eager(_frame(), 0)
    assert p[8].features is None
    _consume(fast, p)
    assert extract.call_count == 1 and not fast._split_stage
    extract.side_effect = RuntimeError("guard failure")
    with pytest.raises(RuntimeError, match="guard failure"):
        _consume(fast, p)


@pytest.mark.parametrize("invalid", ["repeated", "sift", "no_reference", "interval"])
def test_rejects_unsupported_guard(invalid):
    fast, prepare = _setup()
    guard = fast._scene_guard
    if invalid == "repeated":
        perf5_features.install(fast, prepare)
    if invalid == "sift":
        guard.config = replace(guard.config, feature_type="SIFT")
    if invalid == "no_reference":
        guard.clear_reference()
    if invalid == "interval":
        fast.camera_config.scene_guard.check_interval_frames = 0
    with pytest.raises(ValueError, match="ORB guard"):
        perf5_features.install(fast, prepare)
