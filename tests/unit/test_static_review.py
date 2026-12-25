"""Offline supplementary locations, independent from alert decisions and labels."""

from copy import deepcopy

import numpy as np
import pytest

from argus.validation.static_review import StaticProposalReviewer


def _empty():
    return np.full((240, 320, 3), 150, np.uint8)


def _record(i, candidates=()):
    return {
        "frame_index": i * 6,
        "timestamp_sec": i / 5,
        "score_eligible": True,
        "scene_guard": {"usable": True},
        "candidate_records": [{
            "candidate_type": "persistent_change", "decision": "candidate",
            "evidence": {"candidates": list(candidates)},
        }],
    }


def _reviewer():
    return StaticProposalReviewer(_empty(), _empty() + 2, sample_every=6)


def _visible():
    img = _empty()
    img[50:90, 130:170] = (0, 193, 121)  # similar luminance to the background
    img[100:116, 80:96] = 10
    return img


def _repeat(reviewer, image, start=0, count=11, candidates=()):
    return [
        reviewer.review_frame(image, _record(i, candidates))["proposals"]
        for i in range(start, start + count)
    ]


def test_two_seconds_of_observations_and_frozen_references():
    first, second = _empty(), _empty()
    reviewer = StaticProposalReviewer(first, second, sample_every=6)
    frame = _visible()
    first[:] = frame
    second[:] = frame
    rows = _repeat(reviewer, frame)
    assert not any(rows[:-1])
    assert {p["kind"]: p["bbox"] for p in rows[-1]} == {
        "compact": [80, 100, 96, 116], "chroma": [130, 50, 170, 90],
    }
    assert all(p["persistence_seconds"] == 2.0 for p in rows[-1])
    assert np.array_equal(frame, _visible())


def test_alternate_explains_change_and_bright_edge_rejects_glint():
    alternate = _visible()
    reviewer = StaticProposalReviewer(_empty(), alternate, sample_every=6)
    assert not any(_repeat(reviewer, alternate))
    # The ring itself changes on a plain surface but surrounds a bright reflection.
    background = _empty()
    background[86:94, 106:114] = 245
    image = background.copy()
    image[80:100, 100:120] = 10
    image[86:94, 106:114] = 245
    reviewer = StaticProposalReviewer(background, background, sample_every=6)
    assert not any(_repeat(reviewer, image))


def test_bridge_only_groups_real_pixels_and_does_not_inflate_support():
    image = _empty()
    image[80:92, 80:86] = 10
    image[80:92, 90:96] = 10
    # Two 3x6 islands separated by two pixels at half resolution.
    items = _repeat(_reviewer(), image)[-1]
    assert len(items) == 1
    assert items[0]["bbox"] == [80, 80, 96, 92]
    assert items[0]["support_pixels_half_resolution"] == 36
    image[80:92, 80:82] = 150
    image[80:92, 94:96] = 150
    assert not any(_repeat(_reviewer(), image))  # 24 real pixels, 36 with gaps


def test_exact_two_seconds_despite_fractional_frame_timestamps():
    reviewer = _reviewer()
    rows = _repeat(reviewer, _visible(), start=631)
    assert not any(rows[:-1]) and rows[-1]


@pytest.mark.parametrize("problem", [
    "excluded", "scene_blocked", "unverified_geometry", "global_change",
    "invalid_time", "detector_global", "invalid_box", "detector_skipped",
])
def test_skip_breaks_track_and_preserves_record(problem):
    reviewer = _reviewer()
    assert _repeat(reviewer, _visible())[-1]
    record, frame = _record(11), _visible()
    expected = problem
    if problem == "excluded":
        record["score_eligible"] = False
    elif problem == "scene_blocked":
        record["scene_guard"]["usable"] = False
    elif problem == "unverified_geometry":
        record["scene_guard"]["geometry_normalization_applied"] = True
    elif problem == "invalid_time":
        record["timestamp_sec"] = float("nan")
    elif problem == "detector_global":
        record["candidate_records"][0]["evidence"]["suppression_reason"] = "global_change"
        expected = "global_change"
    elif problem == "detector_skipped":
        record["candidate_records"][0].update(decision="skipped", suppression_reason="scorer_error")
    elif problem == "invalid_box":
        record = _record(11, [{"observed_this_frame": True, "bbox": [20, 2, -1, 50]}])
        expected = "unverified_geometry"
    else:
        frame[:] = 0
    original = deepcopy(record)
    assert reviewer.review_frame(frame, record) == {"state": expected, "proposals": []}
    assert record == original
    rows = _repeat(reviewer, _visible(), start=12)
    assert not any(rows[:-1]) and rows[-1]


def test_omissions_backward_clock_and_disappearance_restart_confirmation():
    reviewer = _reviewer()
    frame = _visible()
    assert _repeat(reviewer, frame)[-1]
    assert not reviewer.review_frame(frame, _record(12))["proposals"]
    assert _repeat(reviewer, frame, start=13)[-1]
    record = _record(24)
    record["timestamp_sec"] = 1
    assert not reviewer.review_frame(frame, record)["proposals"]
    assert _repeat(reviewer, frame, start=25)[-1]
    assert not reviewer.review_frame(_empty(), _record(36))["proposals"]
    assert not reviewer.review_frame(frame, _record(37))["proposals"]


def test_confirmation_needs_at_least_five_samples_and_constant_location():
    reviewer = _reviewer()
    for i in range(5):
        record = _record(i)
        record["timestamp_sec"] = i * 2
        assert bool(reviewer.review_frame(_visible(), record)["proposals"]) == (i == 4)
    reviewer = _reviewer()
    for i in range(20):
        frame = np.roll(_visible(), 4 * i, axis=1)
        assert not reviewer.review_frame(frame, _record(i))["proposals"]


def test_existing_xywh_observations_suppress_duplicates_but_stale_tracks_do_not():
    reviewer = _reviewer()
    candidates = [
        {"observed_this_frame": True, "bbox": [60, 90, 60, 60]},
        {"observed_this_frame": False, "bbox": [130, 50, 40, 40]},
    ]
    original = deepcopy(candidates)
    rows = _repeat(reviewer, _visible(), candidates=candidates)
    assert [p["kind"] for p in rows[-1]] == ["chroma"]
    assert candidates == original


def test_real_fragment_input_is_xywh_and_stale_fragments_are_excluded():
    candidates = [
        {"track_id": i, "observed_this_frame": True, "bbox": b, "area_px": b[2] * b[3],
         "persistence_seconds": 5.0}
        for i, b in enumerate([[60, 16, 20, 44], [64, 78, 20, 96], [80, 208, 34, 16]], 1)
    ]
    reviewer = _reviewer()
    result = reviewer.review_frame(_empty(), _record(0, candidates))
    assert result["proposals"] == [
        {"kind": "fragment_group", "bbox": [60, 16, 114, 224], "track_ids": [1, 2, 3]}
    ]
    candidates[1]["observed_this_frame"] = False
    assert not reviewer.review_frame(_empty(), _record(1, candidates))["proposals"]


def test_applied_micro_shift_maps_output_to_reference():
    reviewer = _reviewer()
    for i in range(11):
        record = _record(i)
        record["alignment_shift_px"] = [10, 4]
        result = reviewer.review_frame(np.roll(_visible(), (4, 10), axis=(0, 1)), record)
    assert [p["bbox"] for p in result["proposals"]] == [
        [130, 50, 170, 90], [80, 100, 96, 116],
    ]


def test_reject_invalid_reference_pair_or_stride():
    with pytest.raises(ValueError):
        StaticProposalReviewer(_empty(), _empty(), sample_every=0)
    for alternate in (_empty()[:100], _empty().astype(np.float32)):
        with pytest.raises(ValueError):
            StaticProposalReviewer(_empty(), alternate)
