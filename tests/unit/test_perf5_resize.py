"""Exercise the split binding without a video file, scene approval or a GPU."""

import inspect
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from argus.prefilter import temporal_projectile
from argus.prefilter.fast_motion import FastMotionDetector
from argus.prefilter.fast_recovery import FastTrajectoryRecovery
from scripts import perf5_motion, perf5_resize


def _pipeline(width=320):
    det = FastMotionDetector(process_width=width)
    det.enable_candidate_review(.5)
    det.enable_scale_normalization()
    rec = FastTrajectoryRecovery(18)
    fast = SimpleNamespace(
        _fast_motion=det, _fast_recovery=rec, _scene_guard_reference_edges=object(),
        _aligner=SimpleNamespace(_ref_small=object(), _reference_pinned=True),
        _split_stage={},
    )
    # Same two closure boundaries as stage2.step and refine.remember. As in
    # stage3.temporal_gray, the caller already supplies the aligned gray image.
    raw = det.process

    def step(*args, **kw):
        result = raw(*args, **kw)
        fast._split_stage["motion"] = True
        fast._split_candidates = len(result.candidates)
        return result

    det.process = step
    source = textwrap.dedent(inspect.getsource(type(rec.temporal).observe))
    source = source.replace("gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)", "gray = frame")
    env = dict(vars(temporal_projectile))
    exec(compile(source, "<test stage3>", "exec"), env)
    foreground = MethodType(env["observe"], rec.temporal)

    def remember(*args, **kw):
        rec.current_foreground = foreground(*args, **kw)
        return rec.current_foreground

    rec.temporal.observe = remember
    perf5_motion.install(fast)

    def prepare(arr):
        gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        aligned = (np.roll(gray, 1, axis=1), (1, 0))
        return (arr, gray, fast._aligner._ref_small, aligned,
                fast._scene_guard_reference_edges, 0., None, 0.)

    return fast, prepare


def _consume(fast, payload, i=0, gray=None):
    fast._prepared = payload
    fast._split_stage = {}
    if gray is None:
        gray = payload[3][0]
    result = fast._fast_motion.process(gray, timestamp=i / 30)
    paths = fast._fast_recovery.observe(gray, result.review_candidates or [],
                                        index=i, timestamp=i / 30)
    assert fast._split_stage["motion"]
    assert fast._split_candidates == len(result.candidates)
    return result, paths


def _cached(fast):
    return {name for name in fast._split_stage if name.endswith("_resize_cached")}


@pytest.mark.parametrize("width,expected_calls", [(320, 2), (480, 1), (960, 1)])
def test_each_target_resized_once_and_never_aliased(width, expected_calls):
    fast, prepare = _pipeline(width)
    original_extract = fast._fast_motion._extract_candidates
    eager = perf5_resize.install(fast, prepare)
    arr = np.zeros((540, 960, 3), np.uint8)
    with patch.object(cv2, "resize", wraps=cv2.resize) as resize:
        payload = eager(arr)
        assert resize.call_count == expected_calls
        _consume(fast, payload)
        assert resize.call_count == expected_calls
    assert fast._fast_motion._extract_candidates is original_extract
    assert not np.shares_memory(fast._fast_motion._prev_gray, fast._fast_recovery.temporal.images[-1])
    assert "temporal_resize_cached" in _cached(fast)
    assert ("motion_resize_cached" in _cached(fast)) == (width < 960)


@pytest.mark.parametrize("change", [
    "reference", "edges", "unpinned", "aligner", "input", "gray", "size", "width", "plain",
])
def test_changed_inputs_rerun_native_resizes(change):
    fast, prepare = _pipeline()
    eager = perf5_resize.install(fast, prepare)
    arr = np.zeros((420, 640, 3), np.uint8)
    payload = eager(arr)
    gray = payload[3][0]
    if change == "reference":
        fast._aligner._ref_small = object()
    elif change == "edges":
        fast._scene_guard_reference_edges = object()
    elif change == "unpinned":
        fast._aligner._reference_pinned = False
    elif change == "aligner":
        fast._aligner = SimpleNamespace(**vars(fast._aligner))
    elif change == "input":
        payload = (arr.copy(), *payload[1:])
    elif change == "gray":
        gray = gray.copy()
    elif change == "size":
        gray = gray[:-1]
    elif change == "width":
        fast._fast_motion._process_width = 310
    elif change == "plain":
        payload = payload[:-1]
    with patch.object(cv2, "resize", wraps=cv2.resize) as resize:
        _consume(fast, payload, gray=gray)
        assert resize.call_count == 2
    assert not _cached(fast)


def test_unpinned_does_no_eager_work():
    fast, prepare = _pipeline()
    fast._aligner._reference_pinned = False
    eager = perf5_resize.install(fast, prepare)
    with patch.object(cv2, "resize", wraps=cv2.resize) as resize:
        payload = eager(np.zeros((480, 640, 3), np.uint8))
        assert len(payload) == 8
        resize.assert_not_called()


def test_out_of_order_futures_match_sequential_masks_tracks_and_temporal_history():
    before, direct = _pipeline()
    after, prepare = _pipeline()
    release_first = threading.Event()
    frames = []
    for i in range(24):
        shape = (485, 722) if i < 12 else (360, 576)
        arr = np.zeros((*shape, 3), np.uint8)
        arr[60:86, 20*i:20*i+12] = 170
        arr[240:248, 20*i:20*i+16] = 75
        frames.append(arr)

    def reversed_start(arr):
        if arr is frames[0]:
            assert release_first.wait(10)
        return prepare(arr)

    eager = perf5_resize.install(after, reversed_start)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(eager, frame) for frame in frames]
        jobs[1].result(timeout=10)
        assert not jobs[0].done()
        release_first.set()
        for i, (job, frame) in enumerate(zip(jobs, frames, strict=True)):
            expected, old_paths = _consume(before, direct(frame), i)
            actual, paths = _consume(after, job.result(), i)
            assert paths == old_paths
            assert after._fast_recovery.current_foreground == before._fast_recovery.current_foreground
            assert _cached(after) == {"motion_resize_cached", "temporal_resize_cached"}
            np.testing.assert_array_equal(actual.anomaly_map, expected.anomaly_map)
            expected.anomaly_map = actual.anomaly_map = None
            assert expected == actual
            assert after._fast_motion._track_histories == before._fast_motion._track_histories
            np.testing.assert_array_equal(after._fast_motion._background,
                                          before._fast_motion._background)
            np.testing.assert_array_equal(after._fast_recovery.temporal.images,
                                          before._fast_recovery.temporal.images)


def test_incompatible_temporal_wrapper_rejected_without_partial_binding():
    fast, prepare = _pipeline()
    original = fast._fast_motion.process
    fast._fast_recovery.temporal.observe = lambda: None
    with pytest.raises(ValueError, match="temporal"):
        perf5_resize.install(fast, prepare)
    assert fast._fast_motion.process is original
