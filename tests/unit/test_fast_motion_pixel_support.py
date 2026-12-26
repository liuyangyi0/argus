"""Regression checks for sparse-mask reductions in the fast lane."""

from unittest.mock import patch

import cv2
import numpy as np
import pytest

from argus.prefilter.fast_motion import FastMotionDetector


def _extract(detector, closed, raw, motion):
    return detector._extract_candidates(
        motion=motion, mask=closed, raw_mask=raw, frame_shape=closed.shape, scale=1, timestamp=1,
    )


@pytest.mark.parametrize("review", [True, False])
def test_empty_mask_skips_labeling_but_retires_history(review):
    detector = FastMotionDetector()
    if review:
        detector.enable_candidate_review(0.3)
    detector._track_histories[1] = [(1.0, 4.0, 6.0)]
    blank = np.zeros((90, 130), dtype=np.uint8)
    with patch.object(cv2, "connectedComponentsWithStats") as label:
        items, accepted, proposals = _extract(detector, blank, blank, blank)
    label.assert_not_called()
    assert not items and not accepted.any() and not detector._track_histories
    assert proposals == ([] if review else None)


def test_nested_components_and_border_preserve_pixel_support():
    detector = FastMotionDetector(max_streak_frame_fraction=0, min_confidence=0.5)
    mask = np.zeros((90, 130), dtype=np.uint8)
    # A ring reaching the last row and column encloses a separate object.
    mask[-20:, -20:] = 255
    mask[-19:-1, -19:-1] = 0
    mask[-13:-9, -13:-9] = 255
    raw = mask.copy()
    raw[-20, -11] = 0
    raw[-1, -11] = 0
    motion = np.where(raw, 200, 0).astype(np.uint8)
    motion[-13:-9, -13:-9] = 250
    with patch.object(cv2, "connectedComponents", wraps=cv2.connectedComponents) as label:
        items, accepted, _ = _extract(detector, mask, raw, motion)
    assert label.call_count == 1
    assert len(items) == 2
    ring = next(c for c in items if c.bbox == (110, 70, 130, 90))
    assert ring.mean_motion == pytest.approx(200 / 255)
    assert ring.fragment_count == 2
    np.testing.assert_array_equal(accepted, mask)


def test_weaker_nested_object_is_not_written_to_top_mask():
    detector = FastMotionDetector(max_candidates_per_frame=1, max_streak_frame_fraction=0)
    mask = np.zeros((90, 130), dtype=np.uint8)
    mask[:20, :20] = 255
    mask[1:19, 1:19] = 0
    expected = mask.copy()
    mask[7:11, 7:11] = 255
    motion = mask.copy()
    motion[7:11, 7:11] = 155
    items, accepted, _ = _extract(detector, mask, mask, motion)
    assert len(items) == 1
    np.testing.assert_array_equal(accepted, expected)


def test_below_threshold_does_not_label_raw_fragments():
    detector = FastMotionDetector(min_confidence=0.99)
    mask = np.zeros((90, 130), dtype=np.uint8)
    mask[15:24, 21:34] = 255
    with patch.object(cv2, "connectedComponents") as label:
        items, accepted, _ = _extract(detector, mask, mask, np.zeros_like(mask))
    label.assert_not_called()
    assert not items and not accepted.any()
