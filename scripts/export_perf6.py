"""Recreate PERF6 comparison tables from raw, audited GPU replay directories.

Each --group takes one control followed by at least two repeats. The new
destination receives the failed trials too. Exit 1 means a performance gate
failed and 2 means incomplete/incompatible input or a filesystem error.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

if __package__:
    from . import check_fast_pass_regression, compare_perf6
    from .audit_split_replay import _lines, _require
else:
    import check_fast_pass_regression
    import compare_perf6
    from audit_split_replay import _lines, _require


def _write(path, rows):
    columns = dict.fromkeys(key for row in rows for key in row)
    with path.open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _p95(values):
    return round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 3) if values else None


def _digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _diagnostics(path, row):
    timings = list(_lines(path / "timings.jsonl"))
    stages = [e["stages"] for e in timings]
    serial = [1000 * (e["end"] - e["start"]) for e in timings]
    ordinary = [ms for ms, s in zip(serial, stages, strict=True) if "orb_cuda_ms" not in s]
    checks = [s["guard"] for s in stages if "orb_cuda_ms" in s]
    motion = [s["motion"] for s in stages if "motion" in s]
    row.update(
        cpu_peak=round(max(x["busy"] for x in _lines(path / "resource.jsonl")), 3),
        serial_mean_ms=round(statistics.mean(serial), 3), serial_p95_ms=_p95(serial),
        ordinary_p95_ms=_p95(ordinary), motion_ms=round(statistics.mean(motion), 3) if motion else None,
        check_ms=round(statistics.mean(checks), 3) if checks else None,
        check_max_ms=round(max(checks), 3) if checks else None,
    )
    if "scene_count" in row:
        waits = [s["scene_wait_ms"] for s in stages if "scene_wait_ms" in s]
        misses = [s["scene_wait_ms"] for s in stages if s.get("scene_prefetched") is False]
        row.update(scene_wait_s=round(sum(waits) / 1000, 3),
                   scene_miss_wait_s=round(sum(misses) / 1000, 3))
    if row.get("scheduling") in ("focused", "partitioned"):
        focus = json.loads((path / "focus.json").read_bytes())
        row.update(gc_max_ms=round(focus["gc_max_ns"] / 1e6, 3),
                   gc_pauses_over_frame=focus["gc_long_count"])


def _fast(path, row, audited, truth):
    meta = json.loads((path / "result.json").read_bytes())
    dropped = set(meta["dropped"])
    published = json.loads((path / "published.json").read_bytes())
    row.update(source_fps=round(len(published) / published[-1][3], 4),
               read_s=round(sum(t[3] - t[2] for t in published), 3),
               cuda_coverage_pct=audited["prediction_coverage_pct"])
    for key in ("missed", "late"):
        row[key] = "|".join(row[key])
    labels = []
    for p, t in zip(audited["primary"]["passes"], truth, strict=True):
        _require(p["id"] == t["id"], "unexpected baseline order")
        frames = set(map(int, t["boxes_by_frame"]))
        before = range(max(0, min(frames) - 15), min(frames))
        after = range(max(frames) + 1, min(len(published), max(frames) + 16))
        labels.append(dict(tag=row["tag"], event=p["id"], annotated=len(frames),
                           dropped=len(frames & dropped),
                           dropped_before_15=len(dropped.intersection(before)),
                           dropped_after_15=len(dropped.intersection(after)), deadline=p["baseline"],
                           first_match=p["first_match"], status=p["status"], delay_ms=p["delay_ms"]))
    _require(sum(r["annotated"] - r["dropped"] for r in labels) == row["truth_frames"],
             "incorrect annotation coverage")
    return labels


def export(root: Path, destination: Path, groups: list[list[str]]) -> bool:
    """Keep trace hashes and separate failures from incomplete evidence."""
    if destination.exists():
        raise FileExistsError(destination)
    tags = [name.casefold() for group in groups for name in group]
    _require(groups and all(len(group) >= 3 for group in groups) and len(tags) == len(set(tags)),
             "need unique trial tags across complete comparison groups")
    truth = json.loads(check_fast_pass_regression.FIXTURE.read_bytes())["passes"]
    fast, office, labels, comparisons = [], [], [], []
    hashes = {}
    for group in groups:
        details = {}
        report = compare_perf6.compare(root, *group, details=details)
        if comparisons:
            _require(all(comparisons[0][k] == report[k] for k in ("gpu", "sources", "model_sha256")),
                     "incompatible GPU, model or sources across groups")
        comparisons.append(report)
        for item in report["runs"]:
            row = dict(item)
            name = row["run"]
            path, audited = root / name, details[name]
            _require(row["frames"] == row["calls"] + row["drops"] + 2,
                     "unexplained frame count difference")
            hashes[name] = {p.name: _digest(p) for p in sorted(path.iterdir())
                            if p.is_file() and p.suffix in (".json", ".jsonl")}
            _diagnostics(path, row)
            if row["clip"] == "pressure":
                labels.extend(_fast(path, row, audited, truth))
                fast.append(row)
            else:
                for column, key in (("frames", "i"), ("types", "kind"), ("groups", "group")):
                    row["alert_" + column] = "|".join(str(e[key]) for e in audited["events"])
                office.append(row)
    _require(len({h["timings.jsonl"] for h in hashes.values()}) == len(hashes),
             "repeated timing traces across groups")
    evidence = json.dumps(dict(runs=hashes, comparisons=comparisons), indent=2, allow_nan=False)
    destination.mkdir()
    _write(destination / "pressure6.csv", fast)
    _write(destination / "normal6.csv", office)
    _write(destination / "passes6.csv", labels)
    (destination / "evidence-6.json").write_text(evidence, encoding="utf8")
    return all(report["passed"] for report in comparisons)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--group", action="append", nargs="+", required=True)
    args = parser.parse_args(argv)
    try:
        passed = export(args.root, args.destination, args.group)
    except (OSError, ValueError, IndexError, KeyError, TypeError, ZeroDivisionError) as exc:
        parser.error(str(exc))
    print("PASS" if passed else "FAIL", args.destination)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
