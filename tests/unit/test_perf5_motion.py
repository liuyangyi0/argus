"""Pixel and tracking equivalence for the optional PERF5 fast-motion binding."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from argus.prefilter.fast_motion import FastMotionDetector
from scripts.perf5_motion import _rows, _SparseLabels, install


def _check_labels(mask):
    original = cv2.connectedComponentsWithStats(mask, connectivity=8)
    compact = _SparseLabels.connectedComponentsWithStats(mask, connectivity=8)
    assert original[0] == compact[0]
    np.testing.assert_array_equal(original[1], compact[1])
    for expected, actual in zip(original[2:], compact[2:], strict=True):
        # The only consumed statistics are for foreground labels.
        np.testing.assert_array_equal(expected[1:], actual[1:])
    count, labels = cv2.connectedComponents(mask, connectivity=8)
    n, sparse = _SparseLabels.connectedComponents(mask, connectivity=8)
    assert count == n
    np.testing.assert_array_equal(labels, sparse)


@pytest.mark.parametrize("height,width", [(240, 310), (239, 311), (540, 960)])
def test_sparse_mask_preserves_every_foreground_label(height, width):
    rng = np.random.default_rng(43)
    for _ in range(8):
        image = np.zeros((height, width), dtype=np.uint8)
        image[0, -1] = image[-1, -1] = 255
        # A nested component and a diagonal link across a row-pair boundary.
        image[20:38, :18] = 255
        image[21:37, 1:17] = 0
        image[25:29, 7:10] = 255
        image[11, 2] = image[12, 3] = 255
        # Equal x coordinate on separate bands must never connect.
        image[44, 40] = image[50, 40] = 255
        for start in rng.integers(70, height - 7, 4):
            image[start:start + 6] = rng.integers(0, 2, (6, width), dtype=np.uint8) * 255
        assert _rows(image) is not None
        _check_labels(image)
        _check_labels(cv2.morphologyEx(image, cv2.MORPH_CLOSE, np.ones((4, 4), np.uint8)))


def test_tiny_empty_and_dense_masks_fall_back():
    for mask in (np.eye(32, dtype=np.uint8), np.zeros((256, 256), np.uint8),
                 np.eye(256, dtype=np.uint8)):
        assert _rows(mask) is None
        _check_labels(mask)


def test_binding_is_local_and_keeps_timing_wrapper():
    d = FastMotionDetector()
    fast = SimpleNamespace(_fast_motion=d)
    process = d.process
    d.process = lambda *a, **kw: process(*a, **kw)
    wrapper = d.process
    original = d._extract_candidates.__func__
    install(fast)
    method = d._extract_candidates
    assert method.__func__ is not original
    assert method.__self__ is d
    assert d.process is wrapper
    assert FastMotionDetector()._extract_candidates.__func__ is original
    assert original.__globals__["cv2"] is cv2
    install(fast)
    assert d._extract_candidates is method


@pytest.mark.parametrize("review", [False, True])
def test_tracks_and_masks_match_across_streaks_resets_and_weak_evidence(review):
    before, after = [FastMotionDetector(process_width=384) for _ in range(2)]
    for detector in (before, after):
        detector.enable_scale_normalization()
        if review:
            detector.enable_candidate_review(0.5)
    install(SimpleNamespace(_fast_motion=after))
    seen = set()
    for i in range(24):
        shape = (432, 768) if i < 16 else (241, 379)
        frame = np.zeros(shape, np.uint8)
        if i not in (0, 12, 16):
            x = 8 * i
            frame[6:16, x:x+18] = 192
            frame[130:148, x+48:x+64] = 64
            frame[-12:, -30:-19] = 224
        if i == 10:
            frame[90:94, :] = 200
        if i == 13:
            frame.fill(255)
        if i % 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        results = [d.process(frame, timestamp=i / 30) for d in (before, after)]
        np.testing.assert_array_equal(results[0].anomaly_map, results[1].anomaly_map)
        for result in results:
            result.anomaly_map = None
        assert results[0] == results[1]
        assert before._track_histories == after._track_histories
        np.testing.assert_array_equal(before._background, after._background)
        if results[0].has_detection:
            seen.add("detected")
        if any(len(c.trajectory) > 1 for c in results[0].candidates):
            seen.add("tracked")
        if results[0].suppression_reason:
            seen.add("suppressed")
        if any(not c["selected"] for c in results[0].review_candidates or []):
            seen.add("weak")
    assert seen == {"detected", "tracked", "suppressed"} | ({"weak"} if review else set())
