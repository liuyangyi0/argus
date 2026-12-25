from __future__ import annotations

import numpy as np
import pytest

from argus.validation.static_recovery import StaticRecovery


def _scene():
    empty = np.full((100, 140, 3), 30, dtype=np.uint8)
    frame = empty.copy()
    frame[32:52, 70:90] = 180
    return empty, frame


def _observe(review, i, frame, *, retained=(), compact=(), usable=True):
    return review.observe(
        i,
        usable=usable,
        retained=list(retained),
        compact=list(compact),
        read_registered=lambda: frame,
    )


def test_extent_requires_two_consistent_measurements_and_an_observed_core():
    empty, frame = _scene()
    review = StaticRecovery(empty, empty, step=6, fps=30)
    core = [73, 35, 87, 49]
    assert not _observe(review, 0, frame, retained=[core])
    assert _observe(review, 6, frame, retained=[core]) == [
        dict(kind="extent_recovered", source_bbox=core, bbox=[70, 32, 90, 52], support_pixels=400)
    ]
    assert not _observe(review, 12, frame)
    assert not _observe(review, 18, frame, retained=[core])
    assert not _observe(review, 24, empty, retained=[core])
    assert not _observe(review, 30, frame, retained=[core])


def test_foreground_supported_by_alternate_empty_scene_cannot_be_recovered():
    empty, frame = _scene()
    review = StaticRecovery(empty, frame, step=1, fps=5)
    for i in range(5):
        assert not _observe(review, i, frame, retained=[[73, 35, 87, 49]])


def test_compact_recovery_measures_new_pixels_without_renewing_anchor():
    empty, frame = _scene()
    review = StaticRecovery(empty, empty, step=6, fps=30)
    assert not _observe(review, 60, frame, compact=[[66, 32, 88, 56]])
    # Closing connects this slit, but the inferred pixels are not support.
    frame[32:52, 78:80] = 30
    for i in range(66, 121, 6):
        assert _observe(review, i, frame) == [
            dict(kind="compact_recovered", bbox=[70, 32, 90, 52], support_pixels=360)
        ]
    assert not _observe(review, 126, frame)


@pytest.mark.parametrize("break_reason", ["gap", "blocked", "absent", "global", "nearby"])
def test_compact_recovery_does_not_bridge_invalid_or_unsupported_samples(break_reason):
    empty, frame = _scene()
    review = StaticRecovery(empty, empty, step=1, fps=5)
    assert not _observe(review, 90, frame, compact=[[70, 32, 90, 52]])
    if break_reason != "gap":
        check = {
            "absent": empty,
            "global": np.full_like(frame, 180),
            "nearby": np.roll(frame, 17, axis=1),
        }.get(break_reason, frame)
        assert not _observe(review, 91, check, usable=break_reason != "blocked")
    assert not _observe(review, 92, frame)


def test_no_duplicate_when_compact_candidate_is_observed_again():
    empty, frame = _scene()
    review = StaticRecovery(empty, empty, step=1, fps=5)
    for i in range(3):
        assert not _observe(review, i, frame, compact=[[70, 32, 90, 52]])
