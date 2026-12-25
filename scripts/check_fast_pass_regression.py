"""Check existing 30 FPS projectile shadow replay logs against 23 frozen position hits.

Run on the directory containing fast.json, fast-diagnostics.jsonl and fast-new.jsonl.
Only emitted shadow alerts count. The source clip, inferred candidates and original
development archives are not required. This is a regression gate, not a release test.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from argus.validation.spatial_review import _box, _detector_truth, _eligible, _iou, _vector

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/fast_pass_regression.json"
FAST = {"projectile", "fast_motion"}
MIN_IOU = 0.30


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f]


def _inventory(folder: Path, fixture: dict, *, primary=False) -> tuple[dict, dict]:
    meta = json.loads((folder / "fast.json").read_text(encoding="utf-8-sig"))
    _require(meta["source"] == fixture["source"], "source SHA-256 mismatch")
    _require(meta["ranges"] == fixture["ranges"], "source ranges changed")
    _require(type(meta["failures"]) is int and meta["failures"] == 0, "shadow failures")
    expected = [(i, name) for name, a, b in fixture["ranges"] for i in range(a, b + 1)]
    _require(meta["frames"] == meta["stats"]["captured"] == len(expected), "capture count mismatch")
    diagnostics = _rows(folder / "fast-diagnostics.jsonl")
    _require(
        [(r["i"], r["part"]) for r in diagnostics] == expected, "incomplete diagnostic sequence"
    )
    scored = {}
    for r in diagnostics:
        i = r["i"]
        _require(type(i) is int, "invalid source index")
        if r["part"] == "warmup":
            continue
        _require(
            r["scene"] == "stable"
            and r["outcome"] in ("normal", "alert")
            and _eligible(r)
            and r["shadow"] not in (None, "", "not_observed")
            and not r["shadow"].startswith("error:"),
            f"unscorable diagnostic {i}",
        )
        _require(_vector(r["alignment"], 2), f"invalid alignment {i}")
        scored[i] = r
    lane = "primary" if primary else "shadow"
    rows = _rows(folder / ("fast-old.jsonl" if primary else "fast-new.jsonl"))
    _require([r["i"] for r in rows] == list(scored), f"incomplete {lane} sequence")
    seen = set()
    alerts = {}
    for r in rows:
        i = r["i"]
        _require(
            type(i) is int and _eligible(r) and isinstance(r["alerts"], list),
            f"invalid {lane} row {i}",
        )
        for a in r["alerts"]:
            uid = a["id"]
            _require(
                isinstance(uid, str) and uid.strip() and uid not in seen, f"bad alert ID at {i}"
            )
            seen.add(uid)
            _require(
                isinstance(a["type"], str)
                and a["type"].strip()
                and _eligible(a)
                and a.get("frame_number", i) == i
                and isinstance(a["boxes"], list)
                and all(_box(b) for b in a["boxes"]),
                f"invalid alert {uid}",
            )
            if "objects" in a:
                _require(
                    [o["bbox"] for o in a["objects"] if "bbox" in o] == a["boxes"],
                    f"alert/object box mismatch {uid}",
                )
        alerts[i] = r["alerts"]
    return scored, alerts


def _match(item: dict, diagnostics: dict, alerts: dict, size=(1920, 1080)) -> dict:
    baseline = item["first_match"]
    first = best = uid = None
    for i in range(item["start"], item["end"] + 1):
        target = item["boxes_by_frame"].get(str(i))
        if target is None:
            continue  # Never interpolate across gaps in a fast trajectory.
        d = diagnostics[i]
        if d["reason"] or d["shadow"].startswith("skipped:"):
            continue
        # Scored frames are stable. Only the per-frame translation was applied.
        # The fixed annotation lives in the original 1920x1080 frame.
        # Alignment is already expressed in pixels of the resized stream.
        sx, sy = size[0] / 1920, size[1] / 1080
        scaled = [v * s for v, s in zip(target, (sx, sy, sx, sy), strict=True)]
        truth = _detector_truth(scaled, {"alignment_shift_px": d["alignment"]})
        for a in alerts[i]:
            if a["type"] not in FAST:
                continue
            score = max((_iou(b, truth) for b in a["boxes"]), default=0.0)
            if score >= MIN_IOU and (best is None or score > best):
                first, best, uid = i, score, a["id"]
        if first is not None:
            break
    if baseline is None:
        status = "gained" if first is not None else "unmatched"
    elif first is None:
        status = "lost"
    elif first > baseline:
        status = "late"
    else:
        status = "retained"
    return dict(
        id=item["id"],
        status=status,
        baseline=baseline,
        first_match=first,
        first_iou=best,
        alert_id=uid,
    )


def check_replay(path: Path, *, primary=False) -> dict:
    """Use the 34 frozen deadlines for the primary lane, keeping the peer gate separate."""
    folder = path.parent if path.name == ("fast-old.jsonl" if primary else "fast-new.jsonl") else path
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    diagnostics, alerts = _inventory(folder, fixture, primary=primary)
    size = json.loads((folder / "fast.json").read_bytes()).get("processed_size", [1920, 1080])
    _require(
        isinstance(size, list)
        and len(size) == 2
        and all(type(x) is int and x > 0 for x in size)
        and size[0] * 9 == size[1] * 16,
        "invalid processing resolution",
    )
    if primary:
        frozen = json.loads(FIXTURE.with_name("all_pass_baseline.json").read_bytes())
        deadlines = frozen["first_match"]
        _require(frozen["source"] == fixture["source"], "wrong primary baseline source")
        _require(deadlines.keys() == {p["id"] for p in fixture["passes"]}, "missing primary deadline")
        for item in fixture["passes"]:
            deadline = deadlines[item["id"]]
            _require(
                type(deadline) is int and item["start"] <= deadline <= item["end"]
                and str(deadline) in item["boxes_by_frame"]
                and (item["first_match"] is None or deadline <= item["first_match"]),
                "invalid primary deadline",
            )
            item["first_match"] = deadline
    passes = [_match(item, diagnostics, alerts, size) for item in fixture["passes"]]
    if primary:
        ids = [p["alert_id"] for p in passes if p["alert_id"] is not None]
        _require(len(ids) == len(set(ids)), "a primary report matched multiple passes")
    required = [p["id"] for p in passes if p["baseline"] is not None]
    _require(len(set(required)) == len(required) == (34 if primary else 23), "incomplete baseline")
    groups = {
        name: [p["id"] for p in passes if p["status"] == name]
        for name in ("retained", "lost", "late", "gained", "unmatched")
    }
    return dict(
        passed=len(groups["retained"]) == len(required),
        source=fixture["source"],
        scored_frames=len(diagnostics),
        minimum_iou=MIN_IOU,
        processed_size=size,
        required=len(required),
        matched=sum(p["first_match"] is not None for p in passes),
        passes=passes,
        **groups,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="Replay directory or its fast-new.jsonl")
    parser.add_argument("--primary", action="store_true", help="Check all 34 primary first reports")
    parser.add_argument("--output", type=Path, help="Write the per-pass JSON report")
    args = parser.parse_args(argv)
    try:
        result = check_replay(args.replay, primary=args.primary)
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
