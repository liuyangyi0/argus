"""Match fixed translation to the original pixel grid, including rounding boundaries."""

from unittest.mock import patch

import cv2
import numpy as np
import pytest

from argus.preprocessing.alignment import PhaseCorrelator
from argus.preprocessing.translation import translate_frame


def _check(image, dx, dy):
    expected = cv2.warpAffine(
        image, np.float64([[1, 0, -dx], [0, 1, -dy]]), image.shape[1::-1],
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
    actual = translate_frame(image, dx, dy, fast_gray=True)
    np.testing.assert_array_equal(actual, expected)
    assert actual.flags.c_contiguous
    assert not np.shares_memory(actual, image)
    return actual


@pytest.mark.parametrize("side", [-1, 0, 1])
def test_subpixel_half_step_cannot_flip_motion_threshold(side):
    a = np.zeros((1080, 1), dtype=np.uint8)
    a[-1] = 19
    for step in (-16.5, 15.5):
        dy = step / 1024 + side * 2 ** -43
        with patch.object(cv2, "filter2D", side_effect=AssertionError("ambiguous quantization")):
            _check(a, 0.0, dy)
    _check(np.uint8([[0], [19]]), 0, np.nextafter(-16.5 / 1024, -np.inf))


def test_all_phase_bins_match_legacy_translation():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (28, 17), dtype=np.uint8)
    inputs = (a, a[::-1], a.T, a[2:-1, 1::2])
    for x in range(32):
        for y in range(32):
            _check(inputs[(x + y) % 4], x / 32 - 2, y / 32 + 1)


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.float32])
def test_non_byte_input_uses_opencv(dtype):
    with patch.object(cv2, "filter2D", side_effect=AssertionError("wrong dtype")):
        _check(np.arange(60, dtype=dtype).reshape(6, 10), -0.25, 0.125)


def test_color_order_large_shifts_and_default_path_are_preserved():
    with patch.object(cv2, "filter2D", side_effect=AssertionError("not opted in")):
        _check(np.uint8([[[0, 0, 0], [5, 0, 0]]]), 0.5, 0)
        _check(np.ones((6, 8), np.uint8), 100, -3)
        translate_frame(np.zeros((6, 8), np.uint8), 1.25, 0.75)
    assert not PhaseCorrelator().fast_gray


def test_phase_correlator_preserves_pose_and_pixels():
    image = np.random.default_rng(123).integers(256, size=(540, 960), dtype=np.uint8)
    reference = np.roll(image, 2, axis=0)
    old = PhaseCorrelator(downsample=1)
    new = PhaseCorrelator(downsample=1, fast_gray=True)
    for item in (old, new):
        item.set_reference(reference, pinned=True)
    before, old_shift = old.align(image)
    after, new_shift = new.align(image)
    assert old_shift == new_shift
    np.testing.assert_array_equal(before, after)


def test_vendor_non_exact_mode_must_fall_back(monkeypatch):
    class NonExact:
        @staticmethod
        def useIPP_NotExact():
            return True

    monkeypatch.setattr(cv2, "ipp", NonExact(), raising=False)
    with patch.object(cv2, "filter2D", side_effect=AssertionError("nonexact mode")):
        _check(np.uint8([[1, 0], [0, 0]]), -0.5, 0)


def test_exact_backend_uses_fast_branch():
    if not hasattr(getattr(cv2, "ipp", None), "useIPP_NotExact") or cv2.ipp.useIPP_NotExact():
        pytest.skip("No compatible IPP controls")
    image = np.random.default_rng(9).integers(256, size=(90, 160), dtype=np.uint8)
    with patch.object(cv2, "filter2D", wraps=cv2.filter2D) as fast:
        _check(image, 0.225, -0.87)
        fast.assert_called_once()
