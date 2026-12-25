"""Check measured static alerts, never injected probes, against six frozen boxes.

Input is a paired static ledger directory with summary.json and two JSON
arrays (dms-decisions.json and forced-decisions.json). Only the original
source frames have annotations. Earlier reports are tracked separately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from argus.validation.spatial_review import _box, _iou

BASELINE = Path(__file__).resolve().parents[1] / "tests/fixtures/static_history_baseline.json"


def _matches(record, anchor):
    if record.get("synthetic") or record.get("i") != anchor["frame"]:
        return False
    alert = record["alert"]
    if alert.get("type") != "persistent_change" or not alert.get("id"):
        return False
    objects = alert.get("objects")
    if not isinstance(objects, list) or len(objects) != 1:
        return False
    obj = objects[0]
    box = _box(obj.get("bbox"))
    return (
        obj.get("class_name") == "static_foreign"
        and box is not None
        and alert.get("boxes") == [list(box)]
        and _iou(box, anchor["target"]) >= 0.30
    )


def check_anchors(records, source):
    baseline = json.loads(BASELINE.read_bytes())
    if source != baseline["source"]:
        raise ValueError("wrong static source")
    inside, early, lost = [], [], []
    for anchor in baseline["anchors"]:
        hits = [
            row for row in records if _matches(row, anchor) and row["appearance"]["keep"] is True
        ]
        if len(hits) != 1:
            raise ValueError(f"expected a unique measured match for {anchor['id']}")
        row = hits[0]
        if row["kept"] is not True or not row["decision"] or row["decision"]["keep"] is not True:
            lost.append(anchor["id"])
        elif anchor["start"] <= anchor["frame"] <= anchor["end"]:
            inside.append(anchor["id"])
        elif anchor["frame"] < anchor["start"]:
            early.append(anchor["id"])
        else:
            raise ValueError("invalid static anchor interval")
    return dict(inside=inside, early=early, lost=lost, passed=not lost)


def check_replay(folder: Path):
    meta = json.loads((folder / "summary.json").read_bytes())
    baseline = json.loads(BASELINE.read_bytes())
    counts = meta["counts"]
    if (
        counts["decoded"] != baseline["frames"]
        or counts["history_samples"] != 1198
        or counts["raw_shadow_events"] != 105
    ):
        raise ValueError("incomplete static replay")
    results = {}
    original = None
    for lane in ("dms", "forced"):
        rows = json.loads((folder / f"{lane}-decisions.json").read_bytes())
        inputs = [(r["i"], r["alert"]) for r in rows]
        if (
            len(inputs) != counts["raw_shadow_events"]
            or counts[f"{lane}_frames"] != counts["decoded"]
            or (original is not None and inputs != original)
        ):
            raise ValueError("inconsistent static replay lanes")
        original = inputs
        results[lane] = check_anchors(rows, meta["video"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = check_replay(parser.parse_args().directory)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if all(lane["passed"] for lane in result.values()) else 1)
