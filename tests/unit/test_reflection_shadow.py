"""Runtime reflection evidence shares the replay photometry, never mutating tracks."""

import json
from dataclasses import replace

import cv2
import numpy as np
import pytest

from argus.anomaly import reflection_shadow
from argus.anomaly.persistent_change import PersistentChangeCandidate
from argus.anomaly.reflection_shadow import ReflectionShadow
from argus.validation.reflection_review import compare_candidate, review_frame


def _scene():
    first = np.full((80, 120, 3), 60, np.uint8)
    second = np.full_like(first, 190)
    return first, second, np.full_like(first, 140)


def _item(track_id=7, box=(6, 12, 45, 41)):
    x, y, w, h = box
    return PersistentChangeCandidate(
        track_id=track_id,
        bbox=box,
        centroid=(x + w / 2, y + h / 2),
        area_px=w * h,
        mean_diff=50.0,
        max_diff=80.0,
        score=0.94,
        first_seen_ts=0.0,
        last_seen_ts=3.0,
        seen_frames=16,
        persistence_seconds=3.0,
        support_mask=np.ones((h, w), dtype=bool),
    )


def test_live_uses_frozen_views_returns_xyxy_and_matches_replay():
    first, second, frame = _scene()
    frame[25:50, 72:97] = 85  # between empty views, but with a new contour
    fresh = _item()
    old = replace(_item(8), observed_this_frame=False)
    changed = _item(9, (66, 16, 45, 54))
    candidates = [fresh, old, changed]
    before = [c.to_dict() for c in candidates]
    frame_before = frame.copy()
    shadow = ReflectionShadow(first, second)
    expected = review_frame(
        frame,
        first,
        second,
        {
            "score_eligible": True,
            "scene_guard": {"usable": True},
            "candidate_records": [
                {
                    "candidate_type": "persistent_change",
                    "decision": "candidate",
                    "evidence": {"candidates": before},
                }
            ],
        },
    )
    first[:] = frame
    second[:] = frame
    result = shadow.observe(frame, candidates)
    assert result == expected
    assert result["state"] == "reviewed"
    assert [(r["track_id"], r["bbox"], r["matches_background"]) for r in result["candidates"]] == [
        (7, [6, 12, 51, 53], True),
        (9, [66, 16, 111, 70], False),
    ]
    assert [c.to_dict() for c in candidates] == before
    assert all(c.support_mask.all() for c in candidates)
    assert np.array_equal(frame, frame_before)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


@pytest.mark.parametrize("value", [105, 130, (0, 138, 197)])
def test_faint_or_isoluminant_patch_is_not_demoted_to_a_weak_edge(value):
    first, second, frame = _scene()
    frame[25:49, 30:54] = value
    result = reflection_shadow.compare_candidate(frame, first, second, (10, 10, 90, 70))
    assert result["review_state"] in ("protected", "foreground_evidence")
    assert not result["matches_background"]
    if isinstance(value, tuple):
        assert result["chroma_core"] > 20


def test_known_smooth_panel_only_bypasses_protection_on_exact_match():
    first, _, _ = _scene()
    panel = first.copy()
    panel[15:65, 20:100] = 190
    frame = panel.copy()
    box = (16, 11, 104, 69)
    assert compare_candidate(frame, first, panel, box)["matches_background"]
    frame[30:45, 30:45] = 188
    assert not compare_candidate(frame, first, panel, box)["matches_background"]


def test_thin_isolated_line_on_plain_background_could_be_a_wire():
    first, second, frame = _scene()
    # Both sides of a narrow line can form a real, closed contour.
    cv2.line(frame, (20, 24), (70, 50), (178, 178, 178), 1)
    result = reflection_shadow.compare_candidate(frame, first, second, (10, 10, 90, 70))
    assert result["review_state"] == "protected"
    assert result["enclosed_area_px"] >= 64


def test_open_corner_of_a_screen_has_a_hull_but_no_closed_outline():
    first, second, frame = _scene()
    frame[:40, :60] = 157
    result = reflection_shadow.compare_candidate(frame, first, second, (10, 10, 90, 70))
    assert result["low_threshold_contour_area_px"] >= 64
    assert result["enclosed_area_px"] < 64
    assert result["review_state"] == "background"
    assert result["matches_background"]


def test_weak_nonphotometric_change_is_not_called_a_reflection():
    first, second, frame = _scene()
    frame[:] = 235
    result = reflection_shadow.compare_candidate(frame, first, second, (10, 10, 90, 70))
    assert result["review_state"] == "weak_boundary"
    assert not result["matches_background"] and not result["photometric_match"]
    assert result["local_edge_peak_px"] == 0


def test_solid_residual_smaller_than_contour_floor_survives():
    first, second, frame = _scene()
    frame[30:42, 30:42] = 0
    result = reflection_shadow.compare_candidate(frame, first, second, (10, 10, 90, 70))
    assert result["photometric_match"] and result["residual_core"] > 40
    assert result["review_state"] == "protected"


def test_skip_and_budget_never_result_in_partial_roi_evidence(monkeypatch):
    first, second, frame = _scene()
    item = _item()
    stale = replace(_item(99, (0, 0, 120, 80)), observed_this_frame=False)
    pixels = 45 * 41
    shadow = ReflectionShadow(first, second, max_pixels=pixels)
    assert shadow.observe(frame, [item, stale])["state"] == "reviewed"
    assert ReflectionShadow(first, second).observe(frame, [item, _item(8)])["state"] == "reviewed"

    def fail(*args, **kwargs):
        pytest.fail("no partial computation when skipping a batch")

    monkeypatch.setattr(reflection_shadow, "compare_candidate", fail)
    for tracks in ([], [stale]):
        assert shadow.observe(frame, tracks) == {"state": "not_observed", "candidates": []}
    # Two overlapping boxes are still two independent comparisons.
    assert shadow.observe(frame, [item, _item(8), stale]) == {
        "state": "budget_exceeded",
        "required_pixels": 2 * pixels,
        "candidates": [],
    }
    bad = replace(item, bbox=(10, 0, 150, 10))
    assert shadow.observe(frame, [item, bad]) == {"state": "unverified_geometry", "candidates": []}


def test_small_candidate_only_converts_padded_region(monkeypatch):
    first, second, frame = _scene()
    shadow = ReflectionShadow(first, second)
    calls = []
    original = cv2.cvtColor

    def inspect_region(patch, code):
        calls.append(patch.shape)
        return original(patch, code)

    monkeypatch.setattr(cv2, "cvtColor", inspect_region)
    shadow.observe(frame, [_item()])
    assert calls and set(calls) == {(41 + 6, 45 + 6, 3)}


def test_bad_references_and_invalid_budgets_rejected_at_construction():
    first, second, _ = _scene()
    for other in (first.copy(), second[1:], second[:, :, 0], second.astype(np.float32), None):
        with pytest.raises(ValueError):
            ReflectionShadow(first, other)
    for a, b in [(first[:0], second[:0]), (first[:, :, :1], second[:, :, :1])]:
        with pytest.raises(ValueError):
            ReflectionShadow(a, b)
    for invalid in (False, 0, -1, 12.5):
        with pytest.raises(ValueError, match="max_pixels"):
            ReflectionShadow(first, second, max_pixels=invalid)


@pytest.mark.parametrize(
    "bbox",
    [
        (-1, 0, 6, 15),
        (0, 0, 6, 0),
        (15, 20, 6, 61),
        (10, 20, 110.0, 5),
        (0, 0, True, 3),
        (0, 0, 1),
        None,
    ],
)
def test_malformed_geometry_is_never_a_match(bbox):
    first, second, frame = _scene()
    item = replace(_item(), bbox=bbox)
    assert ReflectionShadow(first, second).observe(frame, [item]) == {
        "state": "unverified_geometry",
        "candidates": [],
    }


def test_mismatched_frame_is_never_a_match():
    first, second, frame = _scene()
    shadow = ReflectionShadow(first, second)
    for bad in [frame[1:], frame[:, :, 1], frame.astype(float), None]:
        assert shadow.observe(bad, [_item()]) == {"state": "unverified_geometry", "candidates": []}


def test_byte_distance_matches_signed_arithmetic_including_edges():
    assert compare_candidate is reflection_shadow.compare_candidate
    rng = np.random.default_rng(711)
    for height, width in ((1, 1), (2, 5), (72, 91)):
        frames = [rng.integers(0, 256, (height, width, 3), np.uint8) for _ in range(3)]
        result = compare_candidate(*frames, (0, 0, width, height))
        current, first, second = (
            cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb), (5, 5), 0).astype(np.int16)
            for im in frames
        )
        delta = np.abs(current - first).max(axis=2)
        residual = np.maximum(
            np.minimum(first, second) - current, current - np.maximum(first, second)
        )
        excess = np.maximum(residual.max(axis=2), 0)
        assert result["primary_difference"] == round(float(delta.mean()), 3)
        assert result["outside_range_mean"] == round(float(excess.mean()), 3)
