"""Bind second-pass reflection decisions and sparse recovery to individual observations."""

from __future__ import annotations

import hashlib
import json

import pytest

from argus.validation.replay_static import _improved_samples, add_static


def _archive(root, *, normal=True, bad=None):
    key = "negstatic" if normal else "static"
    sha = "a" * 64
    for folder in (
        "alignment",
        "reflection",
        "small-objects",
        "improvement/static",
        "improvement/reflection",
    ):
        (root / folder).mkdir(parents=True)
    (root / f"alignment/{key}.done.json").write_text(
        json.dumps({"baseline": {"source_sha256_prechecked": sha}})
    )
    core, full = [10, 10, 20, 20], [10, 10, 32, 32]
    aligned = [dict(i=i, p=[]) for i in range(0, 3600, 6)]
    old, reviews, recovered, extras = [], [], [], []
    for i, state in (
        (3600, "weak_boundary"),
        (3606, "background"),
        (3612, "retained"),
        (3618, None),
    ):
        observed = []
        if state:
            observed.append(dict(observed=True, track_id=1, bbox=core))
            old.append(dict(i=i, t=1, b=core, normal=True, matches_background=False))
            reviews.append(
                dict(i=i, t=1, b=core, matches_background=state == "background", review_state=state)
            )
            proposal = dict(
                kind="extent_recovered", source_bbox=core, bbox=full, support_pixels=220
            )
        else:
            proposal = dict(kind="compact_recovered", bbox=full, support_pixels=180)
        if i == 3606:
            # Another valid track on the same frame must not authorize the rejected core.
            other = [44, 44, 60, 60]
            observed.append(dict(observed=True, track_id=2, bbox=other))
            old.append(dict(i=i, t=2, b=other, normal=True, matches_background=False))
            reviews.append(
                dict(i=i, t=2, b=other, review_state="retained", matches_background=False)
            )
        aligned.append(dict(i=i, p=observed, H=None, scene="stable", state="scored"))
        recovered.append(dict(i=i, proposals=[proposal]))
        extras.append(dict(i=i, proposals=[]))
    if bad == "track":
        reviews[0]["t"] = 99
    elif bad == "gap":
        aligned[-1]["state"] = "global_change"
    elif bad == "duplicate":
        recovered.append(recovered[-1])
    elif bad == "support":
        recovered[-1]["proposals"][0]["support_pixels"] = 0
    elif bad == "unaligned":
        recovered[-1]["i"] -= 1
    for path, rows in (
        (f"alignment/{key}.jsonl", aligned),
        (f"reflection/{key}.review", old),
        (f"small-objects/{key}.v3.jsonl", extras),
        (f"improvement/reflection/{key}.jsonl", reviews),
        (f"improvement/static/{key}.jsonl", recovered),
    ):
        file = root / path
        file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        if path.startswith("improvement/"):
            meta = dict(
                source_sha256=sha,
                output_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                version=1,
                rows=len(rows),
            )
            if rows is recovered:
                meta.update(frames=3619, samples=4, proposals=len(recovered))
                if bad == "count":
                    meta["proposals"] -= 1
                if bad == "digest":
                    meta["output_sha256"] = "0" * 64
            elif bad == "source":
                meta["source_sha256"] = "b" * 64
            file.with_suffix(".meta.json").write_text(json.dumps(meta))
    if not normal:
        target = dict(id=1, start=3600, frame=3612, end=3618, bbox=full)
        (root / "small-objects/static.v3.summary.json").write_text(json.dumps({"events": [target]}))


def _run(root, normal):
    boxes = []
    result = add_static(
        root,
        normal=normal,
        frames=3619,
        fps=30,
        width=80,
        height=80,
        improved=True,
        glass_roi=(0, 0, 40, 40),
        add_box=lambda *args: boxes.append(args),
        add_caption=lambda *_: None,
    )
    return result["counts"], boxes


def test_weak_and_reflected_cores_cannot_be_revived_by_extent_recovery(tmp_path):
    _archive(tmp_path)
    samples = list(_improved_samples(tmp_path, "negstatic", 3619))
    assert [[p["kind"] for p in extra] for *_, extra in samples] == [
        [],
        [],
        ["extent_recovered"],
        ["compact_recovered"],
    ]
    counts, boxes = _run(tmp_path, normal=True)
    assert (counts["weak_samples"], counts["after_background"], counts["kept"]) == (1, 3, 2)
    assert (counts["glass_after_background"], counts["glass_samples"]) == (2, 1)
    assert (counts["recovered"], counts["extra"], counts["combined"]) == (2, 2, 3)
    assert [kind for i, _, _, kind in boxes if i == 3600] == ["raw"]
    assert [b for i, _, b, kind in boxes if i == 3606 and kind == "kept"] == [[44, 44, 60, 60]]
    assert [kind for i, _, _, kind in boxes if i == 3606].count("reflection") == 1


def test_only_eligible_recovery_contributes_to_window_matches(tmp_path):
    _archive(tmp_path, normal=False)
    counts, boxes = _run(tmp_path, normal=False)
    assert (counts["window_samples"], counts["kept_hits"], counts["combined_hits"]) == (4, 0, 2)
    assert [(i, end) for i, end, _, kind in boxes if kind == "match"] == [
        (3612, 3618),
        (3618, 3619),
    ]
    assert [i for i, _, _, kind in boxes if kind == "miss"] == [3600, 3606]


@pytest.mark.parametrize(
    "bad, reason",
    [
        ("source", "reflection evidence mismatch"),
        ("digest", "static evidence mismatch"),
        ("count", "Incomplete static recovery"),
        ("track", "out of sync"),
        ("gap", "scene break"),
        ("support", "Bad recovery"),
        ("duplicate", "Invalid recovered"),
        ("unaligned", "Invalid recovered"),
    ],
)
def test_refuse_bad_recovery_evidence(tmp_path, bad, reason):
    _archive(tmp_path, bad=bad)
    with pytest.raises(ValueError, match=reason):
        list(_improved_samples(tmp_path, "negstatic", 3619))
