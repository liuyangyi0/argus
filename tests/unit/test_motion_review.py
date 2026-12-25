"""Pure replay checks. No decoder, model or camera required."""

import json

import pytest

from argus.validation.motion_review import review_frame, summarize_motion_review


def _proposal(x, *, width=40, selected=True):
    return {
        "centroid": [x, 200],
        "bbox": [x - width / 2, 180, x + width / 2, 220],
        "confidence": 0.65 if selected else 0.52,
        "selected": selected,
    }


def _frame(index, proposals, previous=None, *, eligible=True, timestamp=None, fps=60):
    row = {
        "frame_index": index, "timestamp_sec": index / 60 if timestamp is None else timestamp,
        "score_eligible": eligible, "label": 0,
    }
    stage = {"metadata": {"review_candidates": proposals}} if proposals is not None else None
    row["fast_motion_review"] = review_frame(stage, row, previous, fps)
    return row


def test_compare_uses_video_time_and_does_not_mutate_production_observations():
    first = _frame(0, [_proposal(100), _proposal(300, selected=False)])
    before = json.dumps(first)
    second = _frame(1, [_proposal(324, selected=False), _proposal(100)], first)
    moved, still = second["fast_motion_review"]["proposals"]
    assert moved["motion"] == "displaced" and moved["previous_index"] == 1
    assert moved["speed_px_per_sec"] == pytest.approx(1440)
    assert still["motion"] == "below_motion_threshold" and still["speed_px_per_sec"] == 0
    assert json.dumps(first) == before
    assert "motion" not in first["fast_motion_review"]["proposals"][0]


@pytest.mark.parametrize("prior, now, state", [
    (_frame(0, [_proposal(40)]), _proposal(42), "below_motion_threshold"),
    (_frame(0, [_proposal(40)]), _proposal(160), "unmatched"),
    (_frame(0, [_proposal(40), _proposal(80)]), _proposal(60), "unmatched"),
    (_frame(0, [_proposal(40)]), _proposal(64, width=10), "size_change"),
    (_frame(0, []), _proposal(64), "unmatched"),
])
def test_no_displacement_claim_for_jitter_ambiguous_or_unmatched(prior, now, state):
    row = _frame(1, [now], prior)
    assert row["fast_motion_review"]["proposals"][0]["motion"] == state


def test_one_old_point_cannot_confirm_two_new_points():
    prior = _frame(0, [_proposal(50)])
    row = _frame(1, [_proposal(70), _proposal(100)], prior)
    assert [p["motion"] for p in row["fast_motion_review"]["proposals"]] == [
        "displaced", "unmatched",
    ]


def test_excluded_missing_or_skipped_frames_break_continuity():
    prior = _frame(0, [_proposal(40)])
    for invalid in (
        _frame(1, [_proposal(64)], prior, eligible=False),
        _frame(1, [_proposal(64)], prior, fps=None),
        _frame(1, None, prior),
        prior,
    ):
        row = _frame(2, [_proposal(88)], invalid)
        assert row["fast_motion_review"]["state"] == "start_or_gap"
    for ts in (0, -1, 1, float("nan"), 0.00001):
        row = _frame(1, [_proposal(64)], prior, timestamp=ts)
        assert row["fast_motion_review"]["state"] == "start_or_gap"


def test_summary_separates_candidate_counts_from_alarms():
    first = _frame(0, [_proposal(100)])
    second = _frame(1, [_proposal(124, selected=False)], first)
    third = _frame(2, [_proposal(148)], second, eligible=False)
    summary = summarize_motion_review(
        [first, second, third], floor=0.5, source_fps=60, sample_every=1,
    )
    assert summary["states"] == {"start_or_gap": 1, "compared": 1, "excluded": 1}
    assert summary["selected_frames"] == summary["negative_selected_frames"] == 1
    assert summary["additional_motion_frames"] == summary["negative_displaced_frames"] == 1
    assert summary["mode"] == "diagnostic_only"
    for fps, step in ((30, 1), (60, 2), (None, 1)):
        assert not summarize_motion_review(
            [first], floor=0.5, source_fps=fps, sample_every=step,
        )["full_rate_59fps"]
