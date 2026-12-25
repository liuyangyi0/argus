"""Check the first on-time location match for all 34 passes from 1080_active.

Run on raw replay logs. The material gate verifies the original annotations,
the 23- and 24-pass deadlines and the emitted alerts before this stricter gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from .check_material_pass_regression import FIXTURE, check_glass_controls, check_material_replay
else:
    from check_material_pass_regression import FIXTURE, check_glass_controls, check_material_replay

BASELINE = FIXTURE.with_name("all_pass_baseline.json")


def check_all_replay(path: Path | str) -> dict:
    """Use the same spatial matches as the earlier gates and require all 34 on time."""
    result = check_material_replay(path)
    frozen = json.loads(BASELINE.read_bytes())
    if frozen["source"] != result["source"]:
        raise ValueError("all-pass baseline source mismatch")
    deadlines = frozen["first_match"]
    items = {p["id"]: p for p in json.loads(FIXTURE.read_bytes())["passes"]}
    if (
        not isinstance(deadlines, dict)
        or len(result["passes"]) != 34
        or len(items) != 34
        or deadlines.keys() != items.keys()
    ):
        raise ValueError("expected a deadline for each of the 34 passes")

    for row in result["passes"]:
        key = row["id"]
        item = items[key]
        deadline = deadlines[key]
        if (
            type(deadline) is not int
            or not item["start"] <= deadline <= item["end"]
            or str(deadline) not in item["boxes_by_frame"]
        ):
            raise ValueError(f"unlabelled baseline frame for {key}")
        if row["baseline"] is not None and deadline > row["baseline"]:
            raise ValueError(f"all-pass baseline weakens the material gate for {key}")
        row["baseline"] = deadline
        first = row["first_match"]
        row["status"] = "lost" if first is None else "late" if first > deadline else "retained"

    for name in ("retained", "lost", "late", "gained", "unmatched"):
        result[name] = [p["id"] for p in result["passes"] if p["status"] == name]
    result["required"] = len(deadlines)
    result["passed"] = result["passed"] and len(result["retained"]) == len(deadlines)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="Replay directory or its fast-new.jsonl")
    parser.add_argument("--negative", type=Path, help="Directory containing both glass controls")
    parser.add_argument("--output", type=Path, help="Write the per-pass JSON report")
    args = parser.parse_args(argv)
    try:
        result = check_all_replay(args.replay)
        if args.negative:
            negative = check_glass_controls(args.negative)
            result["negative"] = negative
            result["passed"] = result["passed"] and negative["passed"]
            print(
                f"Glass controls: {negative['fast_alerts']} fast alerts "
                f"in {negative['scored_frames']} frames"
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
