"""Check glass false positives, ungrouped routes and protected first reports.

The normal fixture is only used for scoring. It must never be read by the
router. Positive clips have separate source checks in their respective gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from argus.alerts.projectile_incidents import ProjectileIncidents
from argus.prefilter.material_mask import MaterialGlassMask

if __package__:
    from .check_all_pass_regression import check_all_replay
    from .check_fast_pass_regression import FIXTURE as FAST_FIXTURE
    from .check_static_history_regression import check_replay
else:
    from check_all_pass_regression import check_all_replay
    from check_fast_pass_regression import FIXTURE as FAST_FIXTURE
    from check_static_history_regression import check_replay


FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/glass_boundary_alerts.json"


def _read(path):
    return json.loads(path.read_bytes())


def _rows(path):
    with path.open(encoding="utf8") as f:
        yield from map(json.loads, f)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def check_window(before, after, fixture):
    start, end = fixture["interval"]

    def projectiles(events):
        return [
            (i, a["boxes"][0]) for i, a in events if start <= i < end and a["type"] == "projectile"
        ]

    expected = [(p["frame"], p["box"]) for p in fixture["targets"]]
    _check(
        len(expected) == 16 and projectiles(before) == expected, "expected all 16 baseline alerts"
    )
    _check(not projectiles(after), "remaining or new projectile in control interval")
    confirmed = {(i, a["id"]) for i, a in before}
    _check(all((i, a["id"]) in confirmed for i, a in after), "new normal alert")
    for events in (before, after):
        _check(len(events) == len({a["id"] for _, a in events}), "duplicate alert ID")
    _check(
        [(i, a) for i, a in before if a["type"] != "projectile"]
        == [(i, a) for i, a in after if a["type"] != "projectile"],
        "non-projectile change",
    )
    return len(expected)


def _alerts(path, frames):
    """Read the full observation timeline, including empty frames."""
    events = []
    seen = set()
    for i, row in zip(frames, _rows(path), strict=True):
        _check(type(row["i"]) is int and row["i"] == i, f"unexpected frame in {path} at {i}")
        for alert in row["alerts"]:
            uid = alert.get("id")
            _check(isinstance(uid, str) and uid.strip() and uid not in seen, f"bad alert ID at {i}")
            seen.add(uid)
            events.append((i, alert))
    return events


def _masks(folder, regions, *, coarse_file="coarse.png"):
    def load(name, key):
        data = np.frombuffer((folder / name).read_bytes(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        _check(
            image is not None and list(image.shape[::-1]) == regions["reference_size"],
            f"mask geometry mismatch for {name}",
        )
        mask = image > 0
        _check(hashlib.sha256(mask.tobytes()).hexdigest() == regions[key], f"wrong {name} mask")
        return mask

    return load("startup-glass.png", "mask_sha256"), load(coarse_file, "coarse_mask_sha256")


def _check_ledger(decisions, inputs, masks, *, static=False):
    """Compare every graded input, including decisions rejected by both lanes."""
    _check([(d["i"], d["alert"]) for d in decisions] == inputs, "raw alert ledger mismatch")
    fine, coarse = masks
    router = MaterialGlassMask("review", fine, coarse_mask=coarse)
    for row in decisions:
        decision = row["decision"] if static else row
        expected = router.route_alert(row["alert"], fine.shape)
        _check(
            row.get("routes") == decision.get("routes") == expected,
            f"missing or mismatched material route at frame {row['i']}",
        )
        before, after = decision["baseline_keep"], decision["keep"]
        _check(
            type(before) is bool and type(after) is bool and decision.get("reason"),
            "missing decision status or reason",
        )
        _check(
            before == after or (before and row["alert"]["type"] == "projectile"),
            "unexpected material decision change",
        )
        if static:
            _check(
                row["baseline"] is before and row["kept"] is after,
                "static decision ledger mismatch",
            )


def _check_unmerged(folder, prefix, meta, frames, source):
    filtered = folder / "filtered"
    replay = _read(filtered / f"{prefix}.json")
    _check(
        replay.get("material_routing")
        and replay["source"] == meta["sha256"]
        and replay["config_sha256"] == meta["config"]
        and len(frames) == meta["frames"],
        "inconsistent replay provenance",
    )
    raw = source or Path(replay["appearance_review"]["source_log"])
    _check(raw.is_file(), f"missing unfiltered input {raw}, specify its new path")
    inputs = _alerts(raw, frames)
    regions = (
        replay["glass_regions"] if prefix == "fast" else _read(raw.parent / "model.json")["regions"]
    )
    decisions = list(_rows(folder / "decisions.jsonl"))
    _check_ledger(decisions, inputs, _masks(filtered, regions))
    _check(Counter(d["reason"] for d in decisions) == meta["reasons"], "decision totals mismatch")
    for key, name in [("baseline_keep", "baseline"), ("keep", "filtered")]:
        _check(
            [(d["i"], d["alert"]) for d in decisions if d[key]]
            == _alerts(folder / name / f"{prefix}-new.jsonl", frames),
            f"{name} decision ledger mismatch",
        )
    return len(decisions)


def _check_static(folder, source):
    meta = _read(folder / "summary.json")
    timeline = source or folder.parent / "timeline.jsonl"
    manifest = _read(timeline.parent / "manifest.json")
    _check(meta["video"] == manifest["source"] == meta["masks"]["source"], "static source mismatch")
    with timeline.open("rb") as stream:
        _check(
            hashlib.file_digest(stream, "sha256").hexdigest()
            == manifest["sha256"]["timeline.jsonl"],
            "static timeline hash mismatch",
        )
    inputs = _alerts(timeline, range(meta["counts"]["decoded"]))
    masks = _masks(timeline.parent, meta["masks"]["regions"], coarse_file="coarse-glass.png")
    full = np.ones_like(masks[0])
    for lane, pair in (("dms", masks), ("forced", (full, full))):
        rows = _read(folder / f"{lane}-decisions.json")
        _check_ledger(rows, inputs, pair, static=True)


def _check_grouped_lane(
    folder: Path,
    prefix: str,
    source_lane: str,
    grouped_lane: str,
    meta: dict,
    frames,
    *,
    normal: bool,
) -> None:
    """Verify grouped lane (before/after) matches ProjectileIncidents on source lane (baseline/filtered)."""
    source_meta_path = folder / source_lane / f"{prefix}.json"
    if not source_meta_path.is_file():
        source_meta_path = folder / "filtered" / f"{prefix}.json"
    source_meta = _read(source_meta_path)

    grouped_meta_path = folder / grouped_lane / f"{prefix}.json"
    if grouped_meta_path.is_file():
        grouped_meta = _read(grouped_meta_path)
        _check(
            grouped_meta.get("merge_projectiles") is True,
            f"{grouped_lane} replay metadata missing merge_projectiles=True",
        )
        _check(
            grouped_meta.get("source") == meta["sha256"]
            and grouped_meta.get("config_sha256") == meta["config"],
            f"{grouped_lane} grouped replay provenance mismatch",
        )
        _check(
            bool(grouped_meta.get("material_routing")) == (grouped_lane == "after"),
            f"{grouped_lane} material_routing metadata mismatch",
        )

    fps = 30 if normal else _read(FAST_FIXTURE)["fps"]
    shape = tuple(reversed(source_meta.get("processed_size", [1920, 1080])))
    src_path = folder / source_lane / f"{prefix}-new.jsonl"
    grp_path = folder / grouped_lane / f"{prefix}-new.jsonl"
    diag_path = folder / source_lane / f"{prefix}-diagnostics.jsonl"
    use_diag = normal and diag_path.is_file()

    merger = ProjectileIncidents()
    diag_iter = _rows(diag_path) if use_diag else None

    for i, src_row, grp_row in zip(frames, _rows(src_path), _rows(grp_path), strict=True):
        _check(
            type(src_row["i"]) is int and src_row["i"] == i,
            f"unexpected frame in {src_path} at {i}",
        )
        _check(
            type(grp_row["i"]) is int and grp_row["i"] == i,
            f"unexpected frame in {grp_path} at {i}",
        )
        if diag_iter is not None:
            try:
                diag = next(diag_iter)
            except StopIteration as exc:
                raise ValueError(f"truncated diagnostics in {diag_path} at frame {i}") from exc
            _check(
                type(diag["i"]) is int and diag["i"] == i,
                f"diagnostics frame mismatch in {diag_path} at {i}",
            )
            if diag.get("outcome") == "blocked":
                merger.reset()

        expected_kept, expected_links = merger.group(
            src_row["alerts"],
            frame=i,
            timestamp=i / fps,
            shape=shape,
        )
        _check(
            grp_row["alerts"] == expected_kept,
            f"{grouped_lane} grouped alerts mismatch {source_lane} at frame {i}",
        )
        _check(
            grp_row.get("links", []) == expected_links,
            f"{grouped_lane} grouped links mismatch {source_lane} at frame {i}",
        )

    if diag_iter is not None:
        try:
            next(diag_iter)
        except StopIteration:
            pass
        else:
            raise ValueError(f"extra trailing diagnostics rows in {diag_path}")


def check_normal(folder, *, normal_input=None):
    meta = _read(folder / "summary.json")
    fixture = _read(FIXTURE)
    _check(
        meta.get("material_routing") and meta["sha256"] == fixture["sha256"], "wrong normal source"
    )
    frames = range(fixture["frames"])
    raw = _check_unmerged(folder, "negfast", meta, frames, normal_input)
    _check_grouped_lane(folder, "negfast", "baseline", "before", meta, frames, normal=True)
    _check_grouped_lane(folder, "negfast", "filtered", "after", meta, frames, normal=True)
    old, new = (
        _alerts(folder / name / "negfast-new.jsonl", frames) for name in ("before", "after")
    )
    resolved = check_window(old, new, fixture)
    start, end = fixture["interval"]
    expected_targets = {(p["frame"], tuple(p["box"])) for p in fixture["targets"]}
    filtered_events = _alerts(folder / "filtered" / "negfast-new.jsonl", frames)
    _check(
        not any(
            start <= i < end
            and a["type"] == "projectile"
            and a.get("boxes")
            and (i, tuple(a["boxes"][0])) in expected_targets
            for i, a in filtered_events
        ),
        "frozen target remained in filtered/ despite disappearing in after/",
    )
    for lane, events in [("before", old), ("after", new)]:
        _check(Counter(a["type"] for _, a in events) == meta[lane], f"{lane} result mismatch")
    return dict(
        frames=meta["frames"],
        resolved=resolved,
        raw=raw,
        before=len(old),
        after=len(new),
    )


def check_suite(normal, fast, static, *, normal_input=None, fast_input=None, static_input=None):
    result = check_normal(normal, normal_input=normal_input)
    before, after = (check_all_replay(fast / name) for name in ("before", "after"))
    _check(
        before["passed"] and after["passed"] and before["passes"] == after["passes"],
        "changed fast first report",
    )
    meta = _read(fast / "summary.json")
    _check(
        meta.get("material_routing") and meta["sha256"] == after["source"],
        "fast routing disabled or wrong source",
    )
    # check_all_replay validated the scored frame sequence against the frozen ranges.
    frames = [r["i"] for r in _rows(fast / "after" / "fast-new.jsonl")]
    _check_unmerged(fast, "fast", meta, frames, fast_input)
    _check_grouped_lane(fast, "fast", "baseline", "before", meta, frames, normal=False)
    _check_grouped_lane(fast, "fast", "filtered", "after", meta, frames, normal=False)
    anchors = check_replay(static)
    _check(all(v["passed"] for v in anchors.values()), "lost static alert")
    _check_static(static, static_input)
    return dict(normal=result, fast=len(after["retained"]), static=anchors)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("normal", "fast", "static"):
        cli.add_argument(name, type=Path)
        cli.add_argument(
            f"--{name}-input",
            type=Path,
            help="Relocated raw JSONL input in its original directory with masks and metadata",
        )
    args = cli.parse_args()
    print(json.dumps(check_suite(**vars(args)), indent=2))
