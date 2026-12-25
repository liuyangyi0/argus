"""Exercise archived projectile review with the real causal trajectory observer."""

from __future__ import annotations

import json

import pytest

from argus.validation.replay_fast import add_fast


def _frame(x=None, *, state="compared", selected=False, half=10):
    proposals = (
        []
        if x is None
        else [
            {
                "centroid": [x, 150],
                "bbox": [x - half, 140, x + half, 160],
                "selected": selected,
                "confidence": 0.74 if selected else 0.52,
            }
        ]
    )
    return {"state": state, "p": proposals}


def _review(root, rows, *, passes=None, labels=None, frames=None):
    normal = passes is None
    path = root / ("negfast.jsonl" if normal else "fast.jsonl")
    path.write_text("".join(json.dumps(dict(i=i, **r)) + "\n" for i, r in enumerate(rows)))
    if not normal:
        if labels is None:
            labels = {i: r["p"][0]["bbox"] for i, r in enumerate(rows) if r["p"]}
        reference = [
            {
                "id": 1,
                "boxes_by_frame": labels,
                "passes": [
                    {
                        "start_frame": a,
                        "end_frame": b,
                        "confidence": "high",
                        "boxed_frames": sum(a <= i <= b for i in labels),
                    }
                    for a, b in passes
                ],
            }
        ]
        (root / "fast-reference.json").write_text(json.dumps(reference), encoding="utf-8")

    boxes, captions = [], []
    result = add_fast(
        root,
        normal=normal,
        frames=frames if frames is not None else len(rows),
        fps=30,
        add_box=lambda *args: boxes.append(args),
        add_caption=lambda *args: captions.append(args),
    )
    return result, boxes, captions


@pytest.mark.parametrize(
    "kind, rows",
    [
        ("triple_gap", [_frame(100), _frame(), _frame(220, selected=True), _frame(), _frame(340)]),
        ("triple_single", [_frame(100), _frame(160, selected=True, half=30), _frame(220)]),
    ],
)
def test_three_point_match_draws_only_current_detection(tmp_path, kind, rows):
    last = len(rows) - 1
    result, boxes, captions = _review(tmp_path, rows, passes=[(0, last)])
    counts = result["counts"]
    assert counts[kind] == counts["raw_frames"] == counts["path_frames"] == 1
    assert counts["raw_hits"] == counts["path_hits"] == counts["window_hits"] == 1
    (case,) = result["cases"]
    assert case["status"] == "hit" and case["at"] == last / 30
    assert [b for b in boxes if b[-1] == "kept"] == [
        (last, last + 1, rows[-1]["p"][0]["bbox"], "kept"),
    ]
    assert [b[0] for b in boxes if b[-1] == "match"] == [0, last // 2, last]
    assert captions[0][:2] == (0, last + 1)


@pytest.mark.parametrize(
    "passes, labels",
    [
        ([(0, 1)], {1: [150, 140, 170, 160]}),  # First observation is not labeled.
        ([(0, 0), (1, 1)], None),  # Correct positions belong to different passes.
        ([(0, 1)], {0: [0, 10, 20, 30], 1: [150, 140, 170, 160]}),  # Wrong initial location.
    ],
)
def test_every_trajectory_point_must_match_same_pass(tmp_path, passes, labels):
    result, boxes, _ = _review(tmp_path, [_frame(100), _frame(160)], passes=passes, labels=labels)
    counts = result["counts"]
    assert counts["adjacent"] == counts["path_frames"] == 1
    assert counts["path_hits"] == counts["window_hits"] == 0
    assert all(c["status"] == "miss" for c in result["cases"])
    assert not any(b[-1] == "match" for b in boxes)


def test_global_motion_breaks_a_possible_three_point_path(tmp_path):
    rows = [_frame(100), _frame(), _frame(220), _frame(state="global_motion"), _frame(340)]
    result, _, _ = _review(tmp_path, rows, passes=[(0, 4)])
    counts = result["counts"]
    assert counts["global_motion"] == 1
    assert counts["path_frames"] == counts["path_hits"] == 0
    assert "1 帧受全局运动抑制" in result["cases"][0]["note"]


def test_declared_discontinuity_starts_new_history(tmp_path):
    rows = [_frame(100), _frame(160, state="start_or_gap"), _frame(220)]
    result, boxes, _ = _review(tmp_path, rows)
    assert result["counts"]["path_frames"] == 1
    assert [b[0] for b in boxes if b[-1] == "kept"] == [2]


def test_normal_review_exports_suspects_without_ground_truth(tmp_path):
    rows = [
        _frame(state="excluded"),
        _frame(100, state="start_or_gap", selected=True),
        _frame(160),
        _frame(220),
        *[_frame() for _ in range(30)],
        _frame(100),
        _frame(160),
    ]
    result, boxes, captions = _review(tmp_path, rows)
    counts = result["counts"]
    assert counts["raw_frames"] == 1 and counts["path_frames"] == 3
    assert "path_hits" not in counts
    assert {b[-1] for b in boxes} == {"raw", "kept"}
    assert [c[:2] for c in captions] == [(2, 3), (3, 4), (35, 36)]
    assert [(c["status"], c["start"], c["end"]) for c in result["cases"]] == [
        ("suspect", 2 / 30, 4 / 30),
        ("suspect", 35 / 30, 36 / 30),
    ]


@pytest.mark.parametrize("frames", [1, 3])
def test_reject_trailing_or_missing_motion_records(tmp_path, frames):
    with pytest.raises(ValueError):
        _review(tmp_path, [_frame(100), _frame(160)], frames=frames)


def test_reject_reference_overlapping_warmup(tmp_path):
    with pytest.raises(ValueError, match="warm-up"):
        _review(tmp_path, [_frame(state="excluded"), _frame(160)], passes=[(0, 1)])
