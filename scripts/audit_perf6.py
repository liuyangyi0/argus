"""Audit process isolation and same-frame scene work on full PERF6 replays.

The original pressure/office audits own trace, PTS, CUDA and detector accounting.
This adds the independent AI and CPU evidence and reports separate wall-clock
and source-frame checks. Use audit_scheduled_replay for cross-run alarm gates.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from . import audit_fast_pressure as pressure
    from . import audit_scheduled_replay as office
    from .audit_split_replay import _lines, _number, _require
else:
    import audit_fast_pressure as pressure
    import audit_scheduled_replay as office
    from audit_split_replay import _lines, _number, _require


def _positive(value):
    return type(value) is int and value > 0


def _processes(folder, meta, mode):
    iso = meta["isolation"]
    _require(isinstance(iso, dict) and iso["mode"] == mode, "wrong isolation mode")
    fast, ai = iso["fast_pid"], iso["ai_pid"]
    _require(_positive(fast) and _positive(ai) and fast != ai
             and _positive(meta["ai_pid"]) and meta["ai_pid"] == ai, "invalid AI process isolation")
    _require(iso["scene_worker"] is True and _number(iso["cpu_s"]) and iso["cpu_s"] > 0,
             "no scene worker or AI CPU time")
    _require(_positive(iso["load_cores"]), "invalid load core count")
    transfers = meta["slow_frames"] if mode == "office" else 0
    _require(type(iso["transfers"]) is int and iso["transfers"] == transfers,
             "incorrect shared frame transfer count")
    path = "slow.jsonl" if mode == "office" else "gpu.jsonl"
    for row in _lines(folder / path):
        _require(type(row["pid"]) is int and row["pid"] == ai and type(row["i"]) is int,
                 "AI trace process or frame mismatch")
    return iso


def _stress(folder, iso, elapsed):
    plan = json.loads((folder / "stress-plan.json").read_bytes())
    _require(_positive(plan["parent"]) and plan["parent"] == iso["fast_pid"]
             and _positive(plan["pid"]) and plan["pid"] not in (iso["fast_pid"], iso["ai_pid"]),
             "load process identity mismatch")
    threads = plan["threads"]
    mask = int(plan["mask"], 16)
    _require(_positive(plan["cores"]) and plan["cores"] == iso["load_cores"]
             and _positive(threads) and threads == plan["cores"] * 2
             and mask > 0 and mask.bit_count() == threads, "load CPU assignment mismatch")
    period, busy = plan["period_ns"], plan["busy_ns"]
    duty = plan["duty"]
    _require(plan["clock"] == "perf_counter_ns" and _positive(plan["start_ns"])
             and _positive(period) and _positive(busy) and busy <= period
             and _number(duty) and 0 < duty <= 1 and round(period * duty) == busy,
             "invalid load schedule")
    last = cpu = longest = 0.0
    count = 0
    initial_cpu = None
    for sample in _lines(folder / "stress.jsonl"):
        sec, used = sample["sec"], sample["cpu"]
        # Process CPU is cumulative across the logical processors in the mask.
        # Windows accounts in ticks, so a sample may slightly exceed wall time.
        _require(_number(sec) and _number(used) and sec > last
                 and cpu <= used <= threads * (sec + 0.05), "invalid load CPU samples")
        longest = max(longest, sec - last)
        if not count:
            initial_cpu = used
        last, cpu = sec, used
        count += 1
    # The generator warms up before frame 0 and publishes every second. It
    # stops on parent shutdown without emitting an artificial final sample.
    _require(count >= 2 and cpu > initial_cpu and last >= elapsed - 2, "missing CPU workload")
    return dict(pid=plan["pid"], cores=plan["cores"], threads=threads, mask=plan["mask"],
                duty=duty, period_s=period / 1e9, samples=count, last_s=last,
                max_gap_s=round(longest, 4), cpu_s=cpu, mean_logical_cpus=round(cpu / last, 4))


def _scheduling(folder, iso, stress):
    """Check evidence written at context exit, after result.json is published."""
    focus = folder / "focus.json"
    parent, child = folder / "partition.json", folder / "ai-partition.json"
    split = parent.exists() or child.exists()
    if not focus.exists():
        _require(not split, "missing focus evidence for CPU partition")
        return "shared"
    state = json.loads(focus.read_bytes())
    load = int(stress["mask"], 16)
    camera = int(state["fast_mask"], 16)
    _require(state["fast_pid"] == iso["fast_pid"] and state["load_pid"] == stress["pid"]
             and int(state["load_mask"], 16) == load and camera > 0 and not (camera & load)
             and (camera | load).bit_count() == 20 and state["priority_class"] == 0x8000
             and all(state[k] is True for k in (
                 "active_verified", "normal_restored", "gc_restored", "complete")),
             "invalid fast process scheduling or restoration")
    if not split:
        return "focused"
    _require(parent.is_file() and child.is_file(), "incomplete CPU partition logs")
    parts = json.loads(parent.read_bytes())
    ai = json.loads(child.read_bytes())
    fast_mask, ai_mask = int(parts["fast_mask"], 16), int(parts["ai_mask"], 16)
    _require(parts["fast_pid"] == iso["fast_pid"] and parts["load_pid"] == stress["pid"]
             and parts["ai_pid"] == ai["ai_pid"] == iso["ai_pid"] and ai["priority_class"] == 0x20
             and int(parts["load_mask"], 16) == load and int(parts["camera_mask"], 16) == camera
             and fast_mask > 0 and ai_mask > 0
             and fast_mask.bit_count() == 6 and ai_mask.bit_count() == 2
             and not (fast_mask & ai_mask) and (fast_mask | ai_mask) == camera
             and all(parts[k] == ai[k] for k in (
                 "fast_mask", "ai_mask", "camera_mask", "load_mask"))
             and parts["ai_restored"] is True and all(
                 evidence[k] is True for evidence in (parts, ai)
                 for k in ("active_verified", "restored", "complete")),
             "invalid CPU partition or restoration")
    return "partitioned"


def _scene(folder):
    waits, times = [], []
    prefetched = 0
    threads = set()
    for row in _lines(folder / "timings.jsonl"):
        i, stage = row["i"], row["stages"]
        _require(row["fast_called"] == (i >= 2)
                 and (row["scene"] == "calibrating") == (i < 2),
                 f"unexpected calibration or skipped frame at {i}")
        _require(isinstance(stage, dict) and _number(stage["guard"]) and stage["guard"] >= 0,
                 f"missing scene guard timing at {i}")
        # The lightweight sentinel can itself trigger a full geometry check.
        if (i > 2 and "sentinel_cached" in stage and "orb_cuda_ms" not in stage
                and not any(key.startswith("scene_") for key in stage)):
            continue
        _require(type(stage["scene_index"]) is int and stage["scene_index"] == i,
                 f"scene frame mismatch at {i}")
        worker, owner = stage["scene_tid"], stage["scene_owner_tid"]
        _require(_positive(worker) and _positive(owner) and worker != owner,
                 f"scene worker not independent at {i}")
        threads.add((worker, owner))
        wait, compute = stage["scene_wait_ms"], stage["scene_compute_ms"]
        _require(_number(wait) and 0 <= wait <= stage["guard"] + 0.001
                 and _number(compute) and compute > 0 and type(stage["scene_prefetched"]) is bool,
                 f"invalid scene timings at {i}")
        waits.append(wait)
        times.append(compute)
        prefetched += stage["scene_prefetched"]
    _require(len(threads) == 1 and len(waits) >= 3, "missing or inconsistent scene workers")
    worker, owner = threads.pop()
    return dict(count=len(waits), prefetched=prefetched, tid=worker, owner_tid=owner,
                wait_ms=pressure._quantiles(waits), compute_ms=pressure._quantiles(times))


def audit(folder: Path) -> dict:
    """Keep the underlying lane report and add PERF6 isolation evidence."""
    gpu, slow = ((folder / name).is_file() for name in ("gpu.jsonl", "slow.jsonl"))
    _require(gpu != slow, "expected exactly one AI trace")
    meta = json.loads((folder / "result.json").read_bytes())
    result = pressure.audit(folder, check_fast_passes=True) if gpu else office.audit(folder)
    _require("host" in result and (gpu or result["schedule"] is not None),
             "missing host telemetry or schedule")
    _require(result["guard_skipped"] == 2 and not {0, 1}.intersection(meta["dropped"]),
             "expected only two initial calibration frames")
    iso = _processes(folder, meta, "pressure" if gpu else "office")
    result["isolation"] = iso
    result["fast_elapsed_s"] = meta["fast_elapsed"]
    result["stress"] = _stress(folder, iso, meta["fast_elapsed"])
    result["scheduling"] = _scheduling(folder, iso, result["stress"])
    result["scene"] = _scene(folder)
    return result


def _failures(report):
    tag = report["run"]
    # The shared audits round FPS for display. Gate on the original clock.
    calls = report.get("fast_calls", report.get("fast_called"))
    if calls / report["fast_elapsed_s"] < 60:
        yield f"{tag}: fewer than 60 fast calls per second"
    if report.get("loss_count", report.get("dropped")):
        yield f"{tag}: fast frame loss"
    if "primary" in report:
        if report["primary"]["matched"] != 34:
            yield f"{tag}: missed fast passes"
        if not report["primary"]["passed"]:
            yield f"{tag}: first-report deadlines missed"
    elif report["schedule"]["overflow"] or report["schedule"]["missing_ticks"]:
        yield f"{tag}: incomplete slow schedule"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--strict", action="store_true",
                        help="Exit 1 for low throughput, loss, late or missed passes, or slow gaps.")
    args = parser.parse_args(argv)
    try:
        runs = [audit(path) for path in args.runs]
        failures = [msg for report in runs for msg in _failures(report)]
        print(json.dumps(dict(runs=runs, failures=failures), indent=2, allow_nan=False))
    except (OSError, OverflowError, TypeError, KeyError, ValueError, IndexError) as exc:
        parser.error(str(exc))
    return int(args.strict and bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
