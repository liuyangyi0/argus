"""Check all 24 on-time location hits from the 1080_verified_edge material replay.

The original 23-hit gate owns the source ranges, annotations, eligibility and
location matching. This gate tightens its deadlines and protects one more pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from argus.validation.spatial_review import _eligible

if __package__:
    from .check_fast_pass_regression import FAST, FIXTURE, _require, _rows, check_replay
else:
    from check_fast_pass_regression import FAST, FIXTURE, _require, _rows, check_replay

BASELINE = FIXTURE.with_name("material_pass_baseline.json")
CONTROLS = FIXTURE.with_name("glass_boundary_controls.json")


def _deadlines() -> dict[str, int]:
    frozen = json.loads(BASELINE.read_bytes())
    truth = json.loads(FIXTURE.read_bytes())
    if frozen["source"] != truth["source"]:
        raise ValueError("material baseline source mismatch")
    deadlines = frozen["first_match"]
    items = {item["id"]: item for item in truth["passes"]}
    if not isinstance(deadlines, dict) or len(deadlines) != 24:
        raise ValueError("expected 24 material baseline hits")
    for key, frame in deadlines.items():
        if (
            key not in items
            or type(frame) is not int
            or str(frame) not in items[key]["boxes_by_frame"]
        ):
            raise ValueError(f"unlabelled material baseline frame for {key}")
    for key, item in items.items():
        previous = item["first_match"]
        if previous is not None and (key not in deadlines or deadlines[key] > previous):
            raise ValueError(f"material baseline weakens the original gate for {key}")
    return deadlines


def check_material_replay(path: Path | str) -> dict:
    """Recompute all matches from emitted alerts, ignoring any stored report."""
    deadlines = _deadlines()
    result = check_replay(Path(path))
    for row in result["passes"]:
        deadline = deadlines.get(row["id"])
        if deadline is None:
            continue
        first = row["first_match"]
        row["baseline"] = deadline
        row["status"] = "lost" if first is None else "late" if first > deadline else "retained"

    for name in ("retained", "lost", "late", "gained", "unmatched"):
        result[name] = [row["id"] for row in result["passes"] if row["status"] == name]
    result["required"] = len(deadlines)
    result["passed"] = len(result["retained"]) == len(deadlines)
    return result


def check_glass_controls(path: Path | str) -> dict:
    """Check all shadow alerts, including frames after the three old false positives."""
    from argus.alerts.grader import DetectionType

    frozen = json.loads(CONTROLS.read_bytes())
    types = FAST | {kind.value for kind in DetectionType}
    controls, alarms = [], []
    scored = skipped = 0
    for site, window in frozen["windows"].items():
        folder = Path(path) / site
        meta = json.loads((folder / "negfast.json").read_bytes())
        ranges = window["ranges"]
        expected = [(i, name) for name, lo, hi in ranges for i in range(lo, hi + 1)]
        _require(meta["source"] == frozen["source"], f"wrong control video at {site}")
        _require(meta["ranges"] == ranges and meta["failures"] == 0, f"invalid run at {site}")
        _require(meta["frames"] == meta["stats"]["captured"] == len(expected), "capture count")
        diagnostics = _rows(folder / "negfast-diagnostics.jsonl")
        _require(
            [(d["i"], d["part"]) for d in diagnostics] == expected,
            f"missing or reordered diagnostics at {site}",
        )
        rows = _rows(folder / "negfast-new.jsonl")
        active = [d for d in diagnostics if d["part"] != "warmup"]
        _require([r["i"] for r in rows] == [d["i"] for d in active], "control sequence mismatch")
        skips = {i: why for why, a, b in window["skips"] for i in range(a, b + 1)}
        selected = {i for a, b in window["selected"] for i in range(a, b + 1)}
        for d, row in zip(active, rows, strict=True):
            i = row["i"]
            shadow = d["shadow"]
            _require(
                type(i) is int
                and type(d["i"]) is int
                and _eligible(row)
                and _eligible(d)
                and d["scene"] == "stable"
                and d["outcome"] in ("normal", "alert")
                and d["reason"] == skips.get(i, "")
                and shadow
                and shadow != "not_observed"
                and not shadow.startswith("error:")
                and (i in skips or not shadow.startswith("skipped:")),
                f"invalid or skipped control frame {i}",
            )
            _require(isinstance(row["alerts"], list), f"invalid alerts at {i}")
            for event in row["alerts"]:
                kind = event["type"]
                _require(
                    kind in types
                    and _eligible(event)
                    and event.get("frame_number", i) == i
                    and (
                        kind in FAST
                        or not any(
                            obj.get("class_name") == "fast_projectile"
                            for obj in event.get("objects", [])
                        )
                    ),
                    f"invalid control alert at {i}",
                )
                if kind in FAST:
                    alarms.append(i)
            if i in selected:
                fast = d["fast"]
                boxes = [c["bbox"] for c in fast["review_candidates"] if c["selected"] is True]
                _require(len(boxes) == fast["candidates"] > 0, f"missing fast candidate at {i}")
                if str(i) in window["controls"]:
                    box = window["controls"][str(i)]
                    _require(box in boxes, f"missing original candidate at {i}")
                    if i not in alarms:
                        _require(
                            shadow == "glint_filtered"
                            and any(
                                g["bbox"] == box and g.get("boundary_panel") for g in d["glints"]
                            ),
                            f"unverified boundary rejection at {i}",
                        )
                    controls.append(i)
        scored += len(rows)
        skipped += len(skips)
    _require(scored == 302 and len(set(controls)) == 3, "incomplete boundary controls")
    return dict(
        passed=not alarms,
        source=frozen["source"],
        scored_frames=scored,
        fast_observed_frames=scored - skipped,
        control_frames=controls,
        fast_alerts=len(alarms),
        alert_frames=alarms,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="Replay directory or its fast-new.jsonl")
    parser.add_argument("--negative", type=Path, help="Directory containing both glass controls")
    parser.add_argument("--output", type=Path, help="Write the per-pass JSON report")
    args = parser.parse_args(argv)
    try:
        result = check_material_replay(args.replay)
        if args.negative:
            negative = check_glass_controls(args.negative)
            result["negative"] = negative
            result["passed"] = result["passed"] and negative["passed"]
            print(
                f"Glass controls: {negative['fast_alerts']} fast alerts in {negative['scored_frames']} frames"
            )
        if args.output:
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f"Invalid replay evidence: {exc}", file=sys.stderr)
        return 2
    print(
        f"On time {len(result['retained'])}/{result['required']}, "
        f"matched {result['matched']}/{len(result['passes'])}, "
        f"lost {result['lost']}, late {result['late']}"
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
