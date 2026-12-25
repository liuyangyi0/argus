"""Location review must use one final alert as the unit of evidence."""

import copy
import json

import pytest

from argus.validation.spatial_review import review_alert_locations

BOX = [0, 0, 10, 10]
OTHER = [10, 0, 20, 10]


def _alert(index, box=BOX, kind="projectile", **extra):
    return {
        "alert_id": f"a{index}",
        "frame_number": index,
        "detection_type": kind,
        "detected_objects": [{"bbox": box}],
        **extra,
    }


def _event(result, **annotation):
    raw = {"positive_ranges": [{"start_frame": 0, "end_frame": 2, **annotation}]}
    return review_alert_locations(result, raw, expected_types={"projectile"})["events"][0]


def test_same_alert_must_supply_both_type_and_position():
    result = {
        "frames": [
            {
                "frame_index": 1,
                "predicted": 1,
                "alert_ids": ["a1", "b1"],
                "detection_types": ["projectile", "anomaly"],
                "candidate_records": [{"candidate_type": "projectile", "bbox": BOX}],
            }
        ],
        "alerts": [_alert(1, OTHER), _alert(1, BOX, "anomaly", alert_id="b1")],
    }
    event = _event(result, bbox=BOX)
    assert event["status"] == "wrong_location"
    assert event["best_iou"] == 0  # touching edges do not intersect
    assert event["alert_id"] == "a1"
    assert event["frame_index"] == 1


def test_compare_every_object_and_use_the_best_same_frame_iou():
    result = {
        "frames": [{"frame_index": i} for i in range(3)],
        "alerts": [
            _alert(0, [0, 0, 2, 10]),
            _alert(1, detected_objects=[{"bbox": OTHER}, {"bbox": [0, 0, 3, 10]}]),
            _alert(2, OTHER),
        ],
    }
    event = _event(result, bbox=BOX)
    assert event["status"] == "matched"
    assert event["best_iou"] == 0.3
    assert event["alert_id"] == "a1"
    assert event["frame_index"] == 1


def test_moving_boxes_never_borrow_positions_from_another_frame():
    result = {"frames": [{"frame_index": 1}], "alerts": [_alert(1)]}
    event = _event(result, boxes_by_frame={"0": BOX, "1": OTHER})
    assert event["status"] == "wrong_location"
    assert _event(result, bbox=BOX, boxes_by_frame={"2": BOX})["status"] == "missing_ground_truth"
    assert _event(result, boxes_by_frame={"1": BOX})["status"] == "matched"


def test_alignment_applied_to_truth_but_unknown_homography_is_not_a_match():
    row = {"frame_index": 1, "alignment_shift_px": [10, 0]}
    result = {"frames": [row], "alerts": [_alert(1)]}
    assert _event(result, bbox=OTHER)["best_iou"] == 1
    row["scene_guard"] = {"geometry_normalization_applied": True}
    assert _event(result, bbox=OTHER)["status"] == "unverified_geometry"


def test_warp_all_corners_before_subtracting_applied_micro_shift():
    # Opposite corners alone would produce a zero-width box under this transform.
    guard = {
        "geometry_normalization_applied": True,
        "homography": [[1, -1, 12], [1, 1, 3], [0, 0, 1]],
    }
    row = {"frame_index": 1, "scene_guard": guard, "alignment_shift_px": [2, 3]}
    result = {"frames": [row], "alerts": [_alert(1, [0, 0, 20, 20])]}
    assert _event(result, bbox=BOX)["best_iou"] == 1
    guard["geometry_normalization_applied"] = False
    assert _event(result, bbox=BOX)["status"] == "wrong_location"


def test_per_frame_perspective_applies_to_each_end_of_a_motion_pair():
    rows = []
    for i, bbox in enumerate(([0, 0, 5, 10], OTHER)):
        rows.append({
            "frame_index": i,
            "scene_guard": {
                "geometry_normalization_applied": i == 0,
                "homography": [[1, 0, 0], [0, 1, 0], [0.1, 0, 1]],
            },
            "fast_motion_review": {
                "state": "compared",
                "proposals": [{
                    "bbox": bbox, "selected": True, "motion": "displaced", "previous_index": 0,
                }],
            },
        })
    result = {"frames": rows, "alerts": [_alert(0, [0, 0, 5, 10])]}
    event = _event(result, boxes_by_frame={"0": BOX, "1": OTHER})
    assert event["best_iou"] == 1
    assert event["motion"]["displaced_on_target_pairs"] == 1


@pytest.mark.parametrize("matrix", [
    None, [], [[1], [2], [3]],
    [[1, 0, 0], [0, 1, 0], [0, 0, float("nan")]],
    [[1, 0, 0], [0, 1, 0], [0, 0, 10**400]],
    [[1, 0, 0], [0, 1, 0], [0, 0, True]],
    [[1, 0, 0], [1, 0, 0], [0, 0, 1]],  # singular
    [[1, 0, 0], [0, 1, 0], [1, 0, -5]],  # horizon crosses box
    [[1, 0, 0], [0, 1, 0], [1, 0, -10]],  # zero denominator
])
def test_unusable_warp_is_never_scored_in_raw_coordinates(matrix):
    guard = {"geometry_normalization_applied": True, "homography": matrix}
    result = {"frames": [{"frame_index": 1, "scene_guard": guard}], "alerts": [_alert(1)]}
    assert _event(result, bbox=BOX)["status"] == "unverified_geometry"


def test_displacement_requires_two_consecutive_matches_for_the_same_target():
    result = {
        "frames": [
            {"frame_index": i, "fast_motion_review": {
                "state": "compared", "proposals": [{
                    "bbox": box, "motion": "displaced", "previous_index": 0, "selected": i == 0,
                }],
            }}
            for i, box in enumerate([BOX, OTHER, BOX])
        ]
    }
    event = _event(result, boxes_by_frame={"0": BOX, "1": OTHER, "2": BOX})
    assert event["status"] == "no_alert"
    assert event["motion"] == {
        "observed_labeled_frames": 3, "selected_on_target_frames": 1,
        "comparable_labeled_pairs": 2, "displaced_on_target_pairs": 2,
    }
    wrong = _event(result, boxes_by_frame={"0": BOX, "1": BOX, "2": BOX})
    assert wrong["motion"]["displaced_on_target_pairs"] == 0
    gap = _event(result, boxes_by_frame={"0": BOX, "2": BOX})
    assert gap["motion"]["comparable_labeled_pairs"] == 0
    single = _event(result, start_frame=1, end_frame=1, boxes_by_frame={"0": BOX, "1": OTHER})
    assert single["motion"]["comparable_labeled_pairs"] == 0


def test_exclusions_and_counting_are_per_raw_window_without_mutating_input():
    result = {
        "fps": 10.0,
        "frames": [{"frame_index": i, "score_eligible": i != 0} for i in range(6)],
        "alerts": [_alert(i, OTHER if i == 3 else BOX) for i in range(6)],
        "annotations": {"ignore_ranges": [{"start_frame": 2, "end_frame": 2}]},
    }
    raw = {
        "ignore_ranges": [{"start_sec": 0.1, "end_sec": 0.1}],
        "positive_ranges": [
            {"label": "warmup", "start_sec": 0.0, "end_sec": 0.2, "bbox": BOX},
            {"label": "partial", "start_frame": 1, "end_frame": 3, "bbox": BOX},
        ],
        "anomaly_ranges": [{"frame": 4, "bbox": BOX}],
        "events": [{"time_sec": 0.5}],
    }
    before = copy.deepcopy((result, raw))
    report = review_alert_locations(result, raw)
    assert (result, raw) == before
    assert report["status_counts"] == {
        "excluded": 1,
        "wrong_location": 1,
        "matched": 1,
        "missing_ground_truth": 1,
    }
    assert [e["eligible_frames"] for e in report["events"]] == [0, 1, 1, 1]
    assert report["events"][1]["name"] == "partial"
    assert report["events"][1]["frame_index"] == 3
    assert report["iou_threshold"] == 0.3


@pytest.mark.parametrize(
    "bad_box",
    [
        None,
        [],
        [0, 1, 2],
        [0, 0, 0, 1],
        [0, -1, 2, 2],
        [0, 0, True, 1],
        [0, 0, float("nan"), 1],
        [0, 0, 1e308, 1e308],
        [0, 0, 10**400, 1],
        [0, 0, 1e-300, 1e-300],
    ],
)
def test_missing_or_malformed_boxes_cannot_become_successes(bad_box):
    result = {"frames": [{"frame_index": 0}], "alerts": [_alert(0)]}
    assert _event(result, bbox=bad_box)["status"] == "missing_ground_truth"
    result["alerts"] = [_alert(0, bad_box)]
    event = _event(result, bbox=BOX)
    assert event["status"] == "missing_location"
    assert event["best_iou"] is None
    json.dumps(event, allow_nan=False)


@pytest.mark.parametrize("invalid", [None, [], 1, "wrong", {"0": [0, 0, 10**400, 1]}])
def test_malformed_per_frame_truth_cannot_reuse_the_static_box(invalid):
    result = {"frames": [{"frame_index": 0}], "alerts": [_alert(0)]}
    event = _event(result, bbox=BOX, boxes_by_frame=invalid)
    assert event["status"] == "missing_ground_truth"
    json.dumps(event, allow_nan=False)


@pytest.mark.parametrize(
    ("frame", "alerts", "status"),
    [
        ({"frame_index": 0}, [_alert(0, kind="persistent_change")], "wrong_type"),
        ({"frame_index": 0, "candidate_records": [{"bbox": BOX}]}, [], "no_alert"),
        ({"frame_index": 0, "alert_id": "a0"}, [_alert(1, alert_id="a0")], "no_alert"),
        ({"frame_index": 0, "alert_ids": ["a9"]}, [_alert(0)], "no_alert"),
        ({"frame_index": 0}, [_alert(0, camera_id="other")], "no_alert"),
        ({"frame_index": 0}, [_alert(0, score_eligible=False)], "no_alert"),
        ({"frame_index": 0, "predicted": 0}, [_alert(0)], "no_alert"),
        ({"frame_index": 0, "decision": "excluded"}, [_alert(0)], "excluded"),
        ({"frame_index": 9}, [_alert(9)], "excluded"),
    ],
)
def test_ineligible_or_unrelated_evidence(frame, alerts, status):
    result = {"camera_id": "cam", "frames": [frame], "alerts": alerts}
    assert _event(result, bbox=BOX)["status"] == status


def test_unparseable_window_never_matches_and_legacy_truth_is_unknown():
    result = {
        "frames": [{"frame_index": 0}],
        "alerts": [_alert(0)],
        "annotations": {"positive_ranges": [{"start_frame": 0, "end_frame": 0, "name": "old"}]},
    }
    assert _event(result, start_frame=3, end_frame=1, bbox=BOX)["status"] == "invalid_annotation"
    assert review_alert_locations(result, {})["status_counts"] == {"missing_ground_truth": 1}
    assert review_alert_locations({}, {})["events"] == []
    assert review_alert_locations({}, {"positive_ranges": 5, "ignore_ranges": 2})["events"] == []
