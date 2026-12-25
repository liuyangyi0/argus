from __future__ import annotations

import json

import pytest

from argus.validation.replay_static import add_static


def _archive(root, *, normal=False, bad=None):
    key = "negstatic" if normal else "static"
    for directory in ("alignment", "reflection", "small-objects"):
        (root / directory).mkdir()
    aligned = [dict(i=i, p=[]) for i in range(0, 3600, 6)]
    reviews, extras = [], []
    # The camera's reference frame sits 10 px to the right of the original.
    matrix = [[1, 0, 10], [0, 1, 0], [0, 0, 1]]
    target = [20, 10, 66, 42]
    for i in (3600, 3606, 3612, 3618):
        # Same boundary as the black block in event 10. 440 / 1472 < .30.
        box = [20, 10, 42, 30] if i == 3606 else target
        observed = dict(observed=True, bbox=box, track_id=2)
        aligned.append(
            dict(
                i=i,
                scene="unknown" if i == 3618 else "alignable",
                H=matrix,
                p=[observed, {"observed": False}],
            )
        )
        reviews.append(dict(i=i, t=2, b=box, normal=i != 3600, matches_background=i == 3612))
        extras.append(dict(i=i, proposals=[{"bbox": target}] if i == 3612 else []))
    if bad == "track":
        reviews[1]["t"] = 99
    if bad == "short":
        extras.pop()
    if bad == "trailing":
        reviews.append(reviews[-1])
    if bad == "matrix":
        aligned[-2]["H"] = None
    for path, rows in (
        (f"alignment/{key}.jsonl", aligned),
        (f"reflection/{key}.review", reviews),
        (f"small-objects/{key}.v3.jsonl", extras),
    ):
        (root / path).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if not normal:
        event = dict(
            id=10, start=3600, end=3612, frame=3609, bbox=[10, 10, 56, 42], both={"matched": 500}
        )  # Deliberately stale, never used for scoring.
        (root / "small-objects/static.v3.summary.json").write_text(
            json.dumps({"events": [event]}), encoding="utf-8"
        )


def _run(root, normal=False):
    boxes, captions = [], []
    result = add_static(
        root,
        normal=normal,
        frames=3619,
        fps=30,
        width=100,
        height=50,
        add_box=lambda *args: boxes.append(args),
        add_caption=lambda *args: captions.append(args),
    )
    return result, boxes, captions


def test_static_matches_after_projection_but_renders_in_source_coordinates(tmp_path):
    _archive(tmp_path)
    result, boxes, captions = _run(tmp_path)
    assert [kind for *_, kind in boxes] == [
        "raw",
        "miss",
        "raw",
        "kept",
        "miss",
        "raw",
        "reflection",
        "kept",
        "match",
    ]
    assert boxes[0][:3] == (3600, 3606, [10, 10, 56, 42])
    assert boxes[2][:3] == (3606, 3612, [10, 10, 32, 30])
    assert list(boxes[-1][2]) == [10, 10, 56, 42]
    assert len(captions) == 3 and "离线补框" in captions[-1][2]
    counts = result["counts"]
    assert (counts["window_samples"], counts["excluded"]) == (3, 1)
    assert (counts["raw_hits"], counts["kept_hits"], counts["combined_hits"]) == (2, 0, 1)
    (case,) = result["cases"]
    assert case["status"] == "partial" and case["at"] == 3606 / 30
    assert case["end"] == 3618 / 30
    assert "0.298913" in case["note"]


def test_normal_counts_distinct_samples_and_only_offers_review_examples(tmp_path):
    _archive(tmp_path, normal=True)
    result, boxes, captions = _run(tmp_path, normal=True)
    counts = result["counts"]
    assert (counts["samples"], counts["raw"], counts["kept"], counts["combined"]) == (3, 3, 1, 2)
    assert counts["structured"] == 2
    (case,) = result["cases"]
    assert case["status"] == "suspect" and case["at"] == 3606 / 30
    assert case["end"] == 3612 / 30
    assert not captions and all(kind not in {"match", "miss"} for *_, kind in boxes)


def test_glass_roi_is_diagnostic_only_in_aligned_coordinates(tmp_path):
    _archive(tmp_path, normal=True)
    for roi, expected in [((30, 19, 32, 21), 1), ((20, 19, 22, 21), 0)]:
        result = add_static(
            tmp_path,
            normal=True,
            frames=3619,
            fps=30,
            width=100,
            height=50,
            add_box=lambda *_: None,
            add_caption=lambda *_: None,
            glass_roi=roi,
        )
        assert result["counts"]["glass_samples"] == expected
        assert result["counts"]["kept"] == 1


@pytest.mark.parametrize("bad", ["track", "short", "trailing", "matrix"])
def test_inconsistent_static_archives_fail_instead_of_counting_as_misses(tmp_path, bad):
    _archive(tmp_path, bad=bad)
    with pytest.raises(ValueError):
        _run(tmp_path)
