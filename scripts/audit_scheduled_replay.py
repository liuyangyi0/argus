"""Compare complete split replays, independently checking source-clock FIFO selection.

Pass the old and new directories in chronological order. Only runs with matching
source and model identities are paired. Notification rates assume normal footage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

if __package__:
    from . import audit_split_replay as split
    from .audit_fast_pressure import _resources
else:
    import audit_split_replay as split
    from audit_fast_pressure import _resources

_require = split._require
_NS = 1_000_000_000


@dataclass
class _Offer:
    index: int
    admitted: bool
    earliest: float
    latest: float = math.inf


class _Scheduled:
    """Reconstruct tick boundaries from all eligible frames, including rejected ones."""

    def __init__(self, stats: dict):
        _require(isinstance(stats, dict), "invalid schedule")
        for key in ("capacity", "offered", "selected", "skipped", "overflow", "missing_ticks",
                    "drained_last", "taken", "pending", "peak_pending"):
            _require(type(stats[key]) is int and stats[key] >= 0, f"invalid schedule count: {key}")
        _require(split._number(stats["period_s"]) and stats["period_s"] > 0, "invalid period")
        self.period_ns = round(stats["period_s"] * _NS)
        _require(self.period_ns > 0 and stats["capacity"] > 0, "invalid schedule limits")
        _require(stats["closed"] is True and type(stats["skip_initial"]) is bool
                 and stats["pending"] == 0 and stats["drained_last"] <= 1, "undrained schedule")
        self.tick = 0 if stats["skip_initial"] else -1
        self.missing = 0
        self.last_offer = None
        self.ticks: list[_Offer] = []
        self.slow: list[tuple[int, float, float]] = []

    def on_fast(self, row: dict) -> None:
        if self.ticks and self.ticks[-1].latest == math.inf:
            self.ticks[-1].latest = row["start"]
        selected = row["slow_enqueued"]
        _require(type(selected) is bool, "invalid admission flag")
        if row["pass_slow"]:
            self.last_offer = row["i"]
            tick = round(row["pts"] * _NS) // self.period_ns
            if tick > self.tick:
                self.missing += tick - self.tick - 1
                self.tick = tick
                self.ticks.append(_Offer(row["i"], selected, row["end"]))
                return
        _require(not selected, f"ineligible slow admission at {row['i']}")

    def on_slow(self, row: dict, previous_end: float) -> None:
        self.slow.append((row["i"], row["start"], row["end"]))

    def verify(self, meta: dict) -> None:
        stats = meta["schedule"]
        selected = [entry for entry in self.ticks if entry.admitted]
        _require(
            stats["offered"] == meta["slow_offered"] and meta["slow_replaced"] == 0
            and stats["selected"] == len(selected)
            and stats["skipped"] == stats["offered"] - len(self.ticks)
            and stats["overflow"] == len(self.ticks) - len(selected)
            and stats["missing_ticks"] == self.missing
            and stats["taken"] == len(self.slow) == len(selected) + stats["drained_last"],
            "schedule totals mismatch",
        )
        if stats["drained_last"]:
            _require(self.last_offer is not None and
                     (not selected or self.last_offer > selected[-1].index), "duplicate EOF drain")
            tail = _Offer(self.last_offer, True, meta["fast_elapsed"])
            selected.append(tail)
            self.ticks.append(tail)
        for entry, (i, start, _) in zip(selected, self.slow, strict=True):
            _require(i == entry.index and start >= entry.earliest, f"unexpected slow frame at {i}")
        self._check_queue(stats)

    def _check_queue(self, stats: dict) -> None:
        # Offer is between fast end and next fast start. Dequeue occurs between
        # the preceding slow end and this slow start. Do not infer exact timings
        # (or count the in-service frame as waiting) from overlapping intervals.
        starts = [s for _, s, _ in self.slow]
        ends = [e for _, _, e in self.slow]
        admitted = lower = upper = 0
        for num, entry in enumerate(self.ticks):
            capacity = stats["capacity"]
            if stats["drained_last"] and num == len(self.ticks) - 1:
                capacity += 1
            most_waiting = admitted - bisect_left(starts, entry.earliest)
            least_waiting = max(0, admitted - (1 + bisect_right(ends, entry.latest)))
            if not entry.admitted:
                _require(most_waiting >= capacity, "impossible FIFO overflow")
                lower = max(lower, capacity)
            else:
                _require(least_waiting < capacity, "FIFO capacity exceeded")
                admitted += 1
                lower = max(lower, least_waiting + 1)
                upper = max(upper, min(capacity, most_waiting + 1))
        _require(lower <= stats["peak_pending"] <= upper, "impossible FIFO watermark")


class _Trace:
    """Collect measurements in the same pass as the shared evidence checks."""

    def __init__(self, policy: split._SlowPolicy):
        self.policy = policy
        self.fast_clock = hashlib.sha256()
        self.slow_clock = hashlib.sha256()
        self.slow_indices = []
        self.cuda_indices = []
        self.call_ms = []
        self.wait_ms = []
        self.events = []
        self.group_ids = {}
        self.alert_ids = set()

    def _notifications(self, row: dict) -> None:
        for a in row["alerts"]:
            group, alert = a["event_group_id"], a["alert_id"]
            _require(isinstance(group, str) and group.strip() and isinstance(alert, str)
                     and alert.strip() and alert not in self.alert_ids, "invalid notification ID")
            self.alert_ids.add(alert)
            self.events.append({
                "i": row["i"], "kind": a["detection_type"],
                "group": self.group_ids.setdefault(group, len(self.group_ids) + 1),
                "delay_ms": round((row["end"] - row["pts"]) * 1000, 3),
                "boxes": [o["bbox"] for o in a["detected_objects"] if "bbox" in o],
            })

    def on_fast(self, row: dict) -> None:
        if "slow_enqueued" in row:
            _require(isinstance(self.policy, _Scheduled), "missing schedule")
        self.policy.on_fast(row)
        # Hash the measured clocks, not deterministic PTS or alert IDs. A
        # renamed folder or reserialized JSON is still the same observation.
        self.fast_clock.update(struct.pack(">Qdd", row["i"], row["start"], row["end"]))
        self._notifications(row)

    def on_slow(self, row: dict, previous_end: float) -> None:
        self.policy.on_slow(row, previous_end)
        self.slow_clock.update(struct.pack(">Qdd", row["i"], row["start"], row["end"]))
        self._notifications(row)
        self.slow_indices.append(row["i"])
        self.wait_ms.append(1000 * (row["start"] - row["pts"]))
        if row["calls"]:
            self.cuda_indices.append(row["i"])
            self.call_ms.extend(c[0] for c in row["calls"])

    def verify(self, meta: dict) -> None:
        self.policy.verify(meta)


def audit(folder: Path, timelines: dict[str, bytes] | None = None) -> dict:
    meta = json.loads((folder / "result.json").read_bytes())
    _require(isinstance(meta, dict), "invalid replay metadata")
    policy = _Scheduled(meta["schedule"]) if "schedule" in meta else split._LatestOnly()
    trace = _Trace(policy)
    out = split._audit_lanes(folder, timelines if timelines is not None else {}, meta, trace)
    elapsed = meta["elapsed"]
    span = json.loads((folder / "published.json").read_bytes())[-1][1]
    out.update(
        run_tag=meta.get("args", {}).get("tag"),
        fast_clock_sha256=trace.fast_clock.hexdigest(),
        slow_clock_sha256=trace.slow_clock.hexdigest(),
        schedule=meta.get("schedule"), elapsed_s=elapsed, source_span_s=span,
        slow_indices=trace.slow_indices, cuda_indices=trace.cuda_indices,
        slow_wait_p95_ms=split._p95(trace.wait_ms),
        cuda_p95_ms=split._p95(trace.call_ms),
        cuda_calls_per_s=round(out["cuda_calls"] / elapsed, 4),
        cuda_views_per_s=round(meta["cuda_views"] / elapsed, 4),
        notifications=len(trace.events), groups=len(trace.group_ids), events=trace.events,
        notifications_per_hour=round(len(trace.events) * 3600 / span, 3) if span else None,
        groups_per_hour=round(len(trace.group_ids) * 3600 / span, 3) if span else None,
    )
    if (folder / "resource.jsonl").is_file():
        out["host"] = _resources(folder / "resource.jsonl", elapsed)
    return out


def compare(folders: list[Path]) -> dict:
    timelines: dict[str, bytes] = {}
    runs = [audit(path, timelines) for path in folders]
    comparisons = []
    for a, b in combinations(runs, 2):
        if any(a[k].lower() != b[k].lower() for k in ("source_sha256", "model_sha256")):
            continue
        pair = dict(before=a["run"], after=b["run"],
                    notification_delta=b["notifications"] - a["notifications"],
                    group_delta=b["groups"] - a["groups"])
        for lane in ("slow", "cuda"):
            left, right = (set(r[lane + "_indices"]) for r in (a, b))
            pair[lane] = dict(common=len(left & right), identical=left == right,
                              only_before=sorted(left - right), only_after=sorted(right - left))
        comparisons.append(pair)
    return dict(runs=runs, comparisons=comparisons)


def _repeat_failures(runs: list[dict], *, require_baseline: bool) -> list[str]:
    """Treat each source/model independently. An easier clip cannot offset a regression."""
    errors = []
    groups = {}
    for r in runs:
        key = (r["source_sha256"].lower(), r["model_sha256"].lower())
        groups.setdefault(key, []).append(r)
    for group in groups.values():
        scheduled = [r for r in group if r["schedule"] is not None]
        baselines = [r for r in group if r["schedule"] is None]
        seen = {}
        for r in group:
            fields = [("fast timings", r["fast_clock_sha256"]), ("slow timings", r["slow_clock_sha256"])]
            # Legacy traces may predate args.tag. Their measured clocks still
            # have to be independent in both lanes.
            tag = r["run_tag"]
            if tag is not None:
                if isinstance(tag, str) and tag.strip():
                    fields.append(("replay tag", tag.strip()))
                else:
                    errors.append(f"{r['run']}: invalid replay tag")
            for field, value in fields:
                key = field, value
                if key in seen:
                    errors.append(f"{r['run']}: duplicate {field} from {seen[key]}")
                else:
                    seen[key] = r["run"]
        if len(scheduled) < 2:
            errors.append(f"{group[0]['run']}: need two scheduled replays per source and model")
            continue
        if require_baseline and not baselines:
            errors.append(f"{group[0]['run']}: missing normal reference replay")
        first = scheduled[0]
        for r in scheduled:
            tag, stats = r["run"], r["schedule"]
            if r["dropped"] or stats["overflow"] or stats["missing_ticks"]:
                errors.append(f"{tag}: incomplete frame or tick coverage")
            if (r["capacity"] != first["capacity"] or
                    any(stats[k] != first["schedule"][k]
                        for k in ("capacity", "period_s", "skip_initial"))):
                errors.append(f"{tag}: schedule changed")
            for lane in ("slow", "cuda"):
                if r[lane + "_indices"] != first[lane + "_indices"]:
                    errors.append(f"{tag}: {lane} frame selection changed")
            if require_baseline:
                for key in ("notifications", "groups", "fast_notifications", "slow_notifications"):
                    if any(r[key] > base[key] for base in baselines):
                        errors.append(f"{tag}: {key} increased against normal reference")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--fail-on-drop", action="store_true",
                        help="Return 1 for fast drops or scheduled FIFO overflows, keeping JSON.")
    parser.add_argument("--require-stable", action="store_true",
                        help="Check independent scheduled runs for complete coverage and identical "
                             "slow and CUDA frame selections per recording and model.")
    parser.add_argument("--normal-regression", action="store_true",
                        help="Also require an unscheduled reference for each known-negative "
                             "recording with no increase in notifications or event groups.")
    args = parser.parse_args(argv)
    try:
        strict = args.require_stable or args.normal_regression
        if strict:
            _require(len({p.resolve() for p in args.runs}) == len(args.runs),
                     "duplicate replay directory")
        result = compare(args.runs)
        if strict:
            result["failures"] = _repeat_failures(
                result["runs"], require_baseline=args.normal_regression,
            )
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError, IndexError, KeyError, TypeError) as error:
        parser.error(str(error))
    if result.get("failures"):
        return 1
    return int(args.fail_on_drop and any(
        r["dropped"] or (r["schedule"] or {}).get("overflow") for r in result["runs"]
    ))


if __name__ == "__main__":
    raise SystemExit(main())
