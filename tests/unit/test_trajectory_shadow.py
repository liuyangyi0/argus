"""Trajectory review uses only observations at or before the reporting frame."""

import copy
import json

import numpy as np
import pytest

from argus.prefilter.fast_motion import FastMotionDetector
from argus.prefilter.trajectory_shadow import TrajectoryShadow


def _p(x=100, y=150, *, width=20, selected=False):
    return {
        "centroid": [x, y],
        "bbox": [x - width // 2, y - 10, x + width // 2, y + 10],
        "selected": selected,
        "confidence": 0.74 if selected else 0.52,
    }


def _review(*rows, fps=30, start=0.0):
    shadow = TrajectoryShadow()
    return [
        shadow.observe(row, frame_id=i, timestamp=start + i / fps)["proposals"]
        for i, row in enumerate(rows)
    ]


@pytest.mark.parametrize("fps", [30, 60])
@pytest.mark.parametrize("start", [0.0, 1_750_000_000.0])
def test_adjacent_speed_depends_on_capture_seconds(fps, start):
    def pair(step):
        return _review([_p()], [_p(100 + step)], fps=fps, start=start)[1]

    assert not pair(1440 // fps - 1)
    (item,) = pair(1440 // fps)
    assert item["kind"] == "adjacent"
    assert item["frame_ids"] == [0, 1]
    assert item["candidate_indices"] == [0, 0]
    assert item["boxes"] == [_p()["bbox"], _p(100 + 1440 // fps)["bbox"]]
    assert item["bbox"] == item["boxes"][-1]
    assert pair(7200 // fps - 1)
    assert not pair(7200 // fps)


def test_mutual_nearest_ties_size_change_and_one_to_many():
    assert not _review([_p(100), _p(300)], [_p(200)])[1]
    assert not _review([_p(200)], [_p(100), _p(300)])[1]
    assert not _review([_p(100)], [_p(200, width=42)])[1]
    (item,) = _review([_p(100)], [_p(200), _p(160, width=40)])[1]
    assert item["candidate_indices"] == [0, 1]


def test_two_gaps_wait_for_third_observation_and_use_original_positions():
    rows = _review([_p(100)], [], [_p(220)], [], [_p(340)])
    assert not any(rows[:-1])
    assert rows[-1] == [
        {
            "kind": "triple_gap",
            "frame_ids": [0, 2, 4],
            "candidate_indices": [0, 0, 0],
            "boxes": [_p(x)["bbox"] for x in (100, 220, 340)],
            "bbox": _p(340)["bbox"],
        }
    ]


def test_adjacent_then_gap_and_reverse_order():
    rows = _review([_p(100)], [_p(160)], [], [_p(280)])
    assert [p["kind"] for p in rows[1]] == ["adjacent"]
    assert rows[-1][0]["frame_ids"] == [0, 1, 3]
    rows = _review([_p(100)], [], [_p(220)], [_p(280)])
    assert [p["kind"] for p in rows[-1]] == ["adjacent", "triple_gap"]
    assert rows[-1][1]["frame_ids"] == [0, 2, 3]


def test_gap_cannot_replace_an_adjacent_link_at_either_end():
    # The wide centre observation matches the first but not the narrow third.
    rows = _review([_p(100)], [_p(160, width=40)], [_p(220, width=10)], [_p(280, width=10)])
    assert [p["kind"] for p in rows[-1]] == ["adjacent"]
    rows = _review([_p(100)], [_p(120)], [_p(220)], [_p(280)])
    assert rows[2][0]["frame_ids"] == [1, 2]
    assert [p["kind"] for p in rows[-1]] == ["adjacent"]


@pytest.mark.parametrize("last", [_p(100), _p(220, 250), _p(500)])
def test_gap_rejects_turn_reversal_and_speed_jump(last):
    assert not any(_review([_p()], [], [_p(220)], [], [last]))


def test_single_selected_point_needs_a_unique_compatible_path_on_both_sides():
    mid = _p(160, width=60, selected=True)
    rows = _review([_p()], [mid], [_p(220)])
    assert not any(rows[:-1])  # area change prevents ordinary adjacent matching
    (item,) = rows[-1]
    assert item["kind"] == "triple_single"
    assert item["frame_ids"] == [0, 1, 2]
    assert item["boxes"][1] == mid["bbox"]
    assert item["bbox"] == _p(220)["bbox"]
    assert not any(_review([_p()], [{**mid, "selected": False}], [_p(220)]))
    assert not any(_review([_p()], [mid], []))
    assert not any(_review([_p()], [mid], [_p(220), _p(230)]))
    assert not any(_review([_p(), mid], [mid], [_p(220)]))
    assert not any(_review([_p()], [mid], [_p(220, width=18)]))
    assert not any(_review([_p()], [mid], [_p(100)]))


def test_elapsed_time_per_step_and_no_mutation_in_either_direction():
    subject = TrajectoryShadow()
    first = [_p(100)]
    snapshot = copy.deepcopy(first)
    subject.observe(first, frame_id=0, timestamp=0)
    assert first == snapshot
    first[0]["bbox"][0] = 0
    first[0]["centroid"][0] = 0
    second = subject.observe([_p(160)], frame_id=1, timestamp=1 / 60)
    assert second["proposals"][0]["boxes"][0] == snapshot[0]["bbox"]
    second["proposals"][0]["boxes"][0][0] = 1
    subject.observe([], frame_id=2, timestamp=1 / 60 + 1 / 30)
    result = subject.observe([_p(400)], frame_id=3, timestamp=1 / 60 + 2 / 30)
    (item,) = result["proposals"]
    assert item["boxes"][0] == snapshot[0]["bbox"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_isolated_paths_are_unique_per_middle_and_keep_input_indices():
    before = [_p(100, 600), _p(100), _p(110)]
    middle = [_p(160, width=60, selected=True), _p(160, 600, width=60, selected=True)]
    after = [_p(220), _p(220, 600)]
    (item,) = _review(before, middle, after)[-1]
    assert item["kind"] == "triple_single"
    assert item["candidate_indices"] == [0, 1, 1]
    assert json.loads(json.dumps(item, allow_nan=False)) == item


def test_dense_reversals_do_not_create_isolated_or_gap_trajectories():
    first = [_p(100 + i, selected=True) for i in range(50)]
    second = [_p(250 + i, selected=True) for i in range(50)]
    paths = _review(first, second, first)[-1]
    assert all(path["kind"] == "adjacent" for path in paths)


@pytest.mark.parametrize("index, timestamp", [(0, 0.04), (2, 0.04), (1, 0), (1, 0.0001), (1, 0.5)])
def test_discontinuous_frames_restart_instead_of_bridging(index, timestamp):
    subject = TrajectoryShadow()
    subject.observe([_p()], frame_id=0, timestamp=0)
    assert subject.observe([_p(160)], frame_id=index, timestamp=timestamp) == {
        "state": "discontinuity",
        "proposals": [],
    }
    subject.reset()
    assert subject.observe([_p(220)], frame_id=index + 1, timestamp=timestamp + 1 / 30) == {
        "state": "warming_up",
        "proposals": [],
    }


@pytest.mark.parametrize(
    "row",
    [
        None,
        [None],
        [{}],
        [_p()] * 51,
        [{**_p(), "bbox": [2, 3, 1, 9]}],
        [{**_p(), "centroid": [500, 200]}],
        [{**_p(), "centroid": [float("nan"), 20]}],
        [{**_p(), "bbox": [0, 1, float("inf"), 5]}],
        [{**_p(), "selected": 1}],
        [{**_p(), "confidence": float("inf")}],
    ],
)
def test_bad_observations_clear_links(row):
    subject = TrajectoryShadow()
    subject.observe([_p()], frame_id=0, timestamp=0)
    assert subject.observe(row, frame_id=1, timestamp=1 / 30) == {
        "state": "invalid_input",
        "proposals": [],
    }
    assert subject.observe([_p(220)], frame_id=2, timestamp=2 / 30)["state"] == "warming_up"


@pytest.mark.parametrize("i, t", [(None, 0), (True, 0), (0, float("nan")), (0, -1), (0, None)])
def test_invalid_identity_or_capture_time(i, t):
    assert TrajectoryShadow().observe([], frame_id=i, timestamp=t)["state"] == "invalid_input"


def test_live_fast_motion_candidates_are_reviewed_without_creating_detections():
    detector = FastMotionDetector(process_width=320, min_confidence=0.95)
    detector.enable_candidate_review(0.50)
    reviewer = TrajectoryShadow()
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detector.process(frame, timestamp=0)
    for i in [1, 2]:
        image = frame.copy()
        image[100:110, 60 * i : 60 * i + 10] = 100
        result = detector.process(image, timestamp=i / 30)
        assert not result.has_detection and not result.candidates
        original = copy.deepcopy(result.review_candidates)
        report = reviewer.observe(result.review_candidates, frame_id=i, timestamp=i / 30)
        assert result.review_candidates == original and not result.has_detection
    (item,) = report["proposals"]
    assert item["kind"] == "adjacent" and item["frame_ids"] == [1, 2]
