"""Independent per-frame grouping, with no tracking or alert side effects."""

import copy
import itertools
import json

import pytest

from argus.validation.fragment_review import group_static_fragments


def _piece(track, box, duration=3.0, area=200):
    return {
        "track_id": track,
        "observed": True,
        "persistence_seconds": duration,
        "area_px": area,
        "bbox": box,
    }


def _chain():
    return [
        _piece(3, [20, 10, 40, 50], area=550),
        _piece(2, [24, 68, 44, 164], area=1150),
        _piece(1, [40, 198, 74, 214], area=280),
    ]


def test_envelope_uses_original_boxes_in_any_order_without_replacing_them():
    pieces = _chain()
    before = copy.deepcopy(pieces)
    for order in itertools.permutations(pieces):
        result = group_static_fragments(list(order))
        assert result == [{
            "kind": "fragment_group", "bbox": [20, 10, 74, 214], "track_ids": [1, 2, 3],
        }]
        json.dumps(result, allow_nan=False)
    assert pieces == before


def test_inclusive_limits_on_aspect_gap_overlap_onset_and_fill():
    # Width overlap 2/10, gap 40, aspect 3, area 216/1440.
    upper = _piece(1, [0, 0, 10, 30], duration=4.4, area=140)
    lower = _piece(2, [8, 70, 18, 80], duration=4.0, area=76)
    assert group_static_fragments([upper, lower])[0]["bbox"] == [0, 0, 18, 80]
    for change in (
        {"bbox": [0, 0, 10, 29]},
        {"bbox": [0, 0, 9, 30]},
        {"bbox": [0, 0, 11, 30]},
        {"persistence_seconds": 4.401},
        {"area_px": 139},
    ):
        assert group_static_fragments([{**upper, **change}, lower]) == []


def test_missing_middle_observation_and_separate_calls_cannot_bridge_a_gap():
    upper, middle, lower = _chain()
    assert group_static_fragments([upper]) == []
    assert group_static_fragments([middle, lower])[0]["track_ids"] == [1, 2]
    middle["observed"] = False
    assert group_static_fragments([upper, middle, lower]) == []


def test_connected_pairs_do_not_allow_chained_start_time_drift():
    upper, middle, lower = _chain()
    upper["persistence_seconds"] = 2.7
    lower["persistence_seconds"] = 3.3
    assert group_static_fragments([upper, middle])
    assert group_static_fragments([middle, lower])
    assert group_static_fragments([upper, middle, lower]) == []


def test_conflicting_ids_and_ambiguous_branches_do_not_inflate_a_group():
    upper, middle, lower = _chain()
    assert group_static_fragments([upper, middle, lower, dict(middle)]) == []
    assert group_static_fragments([upper, middle, lower, {**lower, "track_id": 9}]) == []
    branch = _piece(9, [16, 198, 36, 214])
    assert group_static_fragments([upper, middle, lower, branch]) == []


def test_independent_components_ignore_unrelated_observations():
    left = _chain()
    right = [
        _piece(5, [140, 80, 150, 130]),
        _piece(8, [134, 132, 156, 156]),
    ]
    groups = group_static_fragments(right + left + [None, {}])
    assert [g["track_ids"] for g in groups] == [[1, 2, 3], [5, 8]]


@pytest.mark.parametrize("invalid", [
    {"track_id": True}, {"track_id": -1}, {"track_id": "2"},
    {"observed": 1}, {"observed": None},
    {"bbox": [24, 68, 44]}, {"bbox": [24, 68, 44, 68]}, {"bbox": [24, 68, 44, 10**400]},
    {"bbox": [-1, 68, 44, 164]}, {"bbox": [True, 68, 44, 164]},
    {"area_px": True}, {"area_px": 0}, {"area_px": 2000}, {"area_px": float("inf")},
    {"persistence_seconds": None}, {"persistence_seconds": -1},
    {"persistence_seconds": float("nan")}, {"persistence_seconds": 10**400},
])
def test_invalid_evidence_cannot_connect_otherwise_separate_fragments(invalid):
    upper, middle, lower = _chain()
    assert group_static_fragments([upper, {**middle, **invalid}, lower]) == []
