"""Checks on registered pixel patches only, without a camera or model."""

import copy
import json

import cv2
import numpy as np
import pytest

from argus.validation.reflection_review import compare_candidate, review_frame


BOX = (14, 12, 74, 66)


def _scene():
    first = np.full((80, 96, 3), 60, dtype=np.uint8)
    second = np.full_like(first, 190)
    current = np.full_like(first, 140)
    return current, first, second


def _record():
    return {
        "score_eligible": True,
        "scene_guard": {"usable": True},
        "candidate_records": [{
            "candidate_type": "persistent_change", "decision": "candidate",
            "evidence": {"candidates": [
                {"track_id": 7, "bbox": [14, 12, 60, 54], "observed_this_frame": True},
                {"track_id": 8, "bbox": [2, 2, 70, 70], "observed_this_frame": False},
            ]},
        }],
    }


def test_uniform_change_is_reviewed_once_and_does_not_change_evidence():
    current, first, second = _scene()
    row = _record()
    row["candidate_records"].append({"candidate_type": "persistent_confirmation"})
    before = copy.deepcopy(row)
    result = review_frame(current, first, second, row)
    assert row == before
    assert result["state"] == "reviewed"
    assert len(result["candidates"]) == 1
    candidate = result["candidates"][0]
    assert candidate["matches_background"] is True
    assert candidate["track_id"] == 7
    assert candidate["bbox"] == list(BOX)
    assert np.all(current == 140) and np.all(first == 60) and np.all(second == 190)
    json.dumps(result, allow_nan=False)


def test_distinct_colour_survives_even_at_the_same_luminance():
    current, first, second = _scene()
    current[20:42, 24:46] = (0, 138, 197)
    gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    assert gray.min() == gray.max() == 140
    result = compare_candidate(current, first, second, BOX)
    assert result["matches_background"] is False
    assert result["largest_residual_area_px"] >= 250


@pytest.mark.parametrize("value", [80, 162])
def test_new_contour_protects_object_inside_known_light_range(value):
    current, first, second = _scene()
    current[22:46, 26:50] = value
    result = compare_candidate(current, first, second, BOX)
    assert result["photometric_match"] is True
    assert result["matches_background"] is False
    assert result["low_threshold_contour_area_px"] >= 64


def test_changed_object_on_box_boundary_is_not_explained_by_uniform_light():
    current, first, second = _scene()
    current[12:66, 14:74] = 90
    assert not compare_candidate(current, first, second, BOX)["matches_background"]


def test_no_support_for_background_match_from_identical_or_tiny_patches():
    current, first, second = _scene()
    for ref, alt, box in [
        (first, first, BOX), (current, second, BOX), (first, second, (0, 0, 12, 12)),
    ]:
        assert not compare_candidate(current, ref, alt, box)["matches_background"]
    with pytest.raises(ValueError, match="outside"):
        compare_candidate(current, first, second, (12, 14, 97, 30))
    with pytest.raises(ValueError, match="BGR"):
        compare_candidate(current, first, second[:, :-1], BOX)


def test_stale_pending_blocked_or_excluded_candidates_are_not_evidence():
    frames = _scene()
    row = _record()
    row["score_eligible"] = False
    assert review_frame(*frames, row)["state"] == "excluded"
    row["score_eligible"] = True
    row["scene_guard"]["usable"] = False
    assert review_frame(*frames, row)["state"] == "scene_blocked"
    row["scene_guard"]["usable"] = True
    entry = row["candidate_records"][0]
    entry["decision"] = "pending"
    assert review_frame(*frames, row)["state"] == "not_observed"
    entry["decision"] = "candidate"
    entry["evidence"]["candidates"][0]["observed_this_frame"] = False
    assert review_frame(*frames, row)["state"] == "not_observed"


@pytest.mark.parametrize("matrix", [None, [[1, 0, 0], [1, 0, 0], [0, 0, 1]]])
def test_unknown_warp_cannot_explain_any_observation(matrix):
    row = _record()
    row["scene_guard"].update(geometry_normalization_applied=True, homography=matrix)
    assert review_frame(*_scene(), row) == {"state": "unverified_geometry", "candidates": []}


def test_replay_applies_scene_then_micro_translation():
    current, first, second = _scene()
    current[:, :25] = 0
    row = _record()
    assert not review_frame(current, first, second, row)["candidates"][0]["matches_background"]
    row["scene_guard"].update(
        geometry_normalization_applied=True,
        homography=[[1, 0, -10], [0, 1, 0], [0, 0, 1]],
    )
    row["alignment_shift_px"] = [5, 0]
    assert review_frame(current, first, second, row)["candidates"][0]["matches_background"]
    row["alignment_shift_px"] = [float("inf"), 0]
    assert review_frame(current, first, second, row)["state"] == "unverified_geometry"


@pytest.mark.parametrize("bad", [[-1, 2, 30, 25], [0, 0, 0, 20], [1, 1, 400, 40], [1, 2, None, 4]])
def test_bad_candidate_geometry_is_never_a_match(bad):
    row = _record()
    row["candidate_records"][0]["evidence"]["candidates"][0]["bbox"] = bad
    assert review_frame(*_scene(), row)["state"] == "unverified_geometry"
