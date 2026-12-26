"""Audit fixed-rate camera stress runs using frame timestamps and host CPU samples.

The side workload is an independent CUDA replay. Its predictions are never
scored as detections on the stress video. All times are monotonic seconds
relative to the start of the run, except the returned durations in ms.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path


def _check(condition, label):
    if not condition:
        raise ValueError(label)


def _read(path):
    with path.open(encoding="utf-8-sig") as src:
        for line in src:
            yield json.loads(line)


def _finite(*values):
    return all(type(x) in (int, float) and math.isfinite(x) for x in values)


def _quantiles(samples):
    values = sorted(samples)
    return {
        "mean": round(statistics.mean(values), 4),
        "p95": round(values[math.ceil(0.95 * len(values)) - 1], 4),
        "max": round(values[-1], 4),
    }


def _resources(path, elapsed):
    # Take actual interval lengths into account if Windows delayed the sampler.
    busy = own = span = 0.0
    largest_interval = last = 0.0
    for row in _read(path):
        t, dt = row["t"], row["interval"]
        all_cpu, proc = row["busy"], row["proc"]
        _check(
            _finite(t, dt, all_cpu, proc) and t > last and dt > 0
            and (not last or abs(t - last - dt) <= 0.00001)
            and 0 <= all_cpu <= 100 and 0 <= proc <= 100,
            "invalid resource sample",
        )
        duration = max(0.0, min(elapsed, t) - max(0.0, t - dt))
        busy += all_cpu * duration
        own += proc * duration
        span += duration
        largest_interval = max(largest_interval, dt)
        last = t
    _check(span > 0, "no resource samples during replay")
    return {
        "cpu_pct": round(busy / span, 3),
        "process_pct": round(own / span, 3),
        "outside_process_pct_estimate": round((busy - own) / span, 3),
        "coverage_pct": round(100 * span / elapsed, 3),
        "longest_sample_s": round(largest_interval, 3),
    }


def audit(folder: Path, *, fps: float = 60) -> dict:
    """Validate one pressure run, keeping losses separate from observable latency."""
    _check(_finite(fps) and fps > 0, "invalid rate")
    meta = json.loads((folder / "result.json").read_bytes())
    _check(meta["complete"] is True and meta["eof"] is True and meta["sampled"] is False,
           "partial replay")
    args = meta.get("args", {})
    _check(isinstance(args, dict), "invalid replay arguments")
    stride = args.get("stride", 1)
    _check(type(stride) is int and stride == 1, "sampled input")
    for key in ("input_frames", "fast_frames", "fast_called", "fast_alerts",
                "cuda_calls", "cuda_views"):
        _check(type(meta[key]) is int and meta[key] >= 0, f"invalid count: {key}")
    identity = {key: meta[key] for key in ("video_sha256", "office_sha256", "model_sha256")}
    _check(all(re.fullmatch(r"[0-9a-fA-F]{64}", v) for v in identity.values()),
           "invalid replay or model identity")
    _check(type(meta["peak_q"]) is int and 0 < meta["peak_q"] <= 48, "invalid queue watermark")
    _check(
        meta["backend"] == {"expected": "torch-cuda", "actual": "torch-cuda"},
        "unverified CUDA backend",
    )
    pub = json.loads((folder / "published.json").read_bytes())
    n = len(pub)
    _check(n == meta["input_frames"] > 0, "input count mismatch")
    missing = meta["dropped"]
    _check(
        all(type(i) is int and 0 <= i < n for i in missing)
        and missing == sorted(set(missing)),
        "invalid lost IDs",
    )
    lost = set(missing)
    stream = _read(folder / "timings.jsonl")
    last = read_end = 0.0
    calls = notifications = 0
    phases = {k: [] for k in (
        "input_lateness", "read", "worker_wait", "preparation", "ordered_wait",
        "handoff", "processing", "frame_delay",
    )}
    for i, (index, pts, read_start, finished) in enumerate(pub):
        _check(
            type(index) is int and index == i and _finite(pts, read_start, finished)
            and abs(pts - i / fps) < 1e-6
            and max(pts - 1e-6, read_end) <= read_start <= finished,
            f"invalid release at {i}",
        )
        read_end = finished
        phases["input_lateness"].append(1000 * (read_start - pts))
        phases["read"].append(1000 * (read_end - read_start))
        if i in lost:
            continue
        r = next(stream, None)
        _check(r is not None and type(r["i"]) is int and r["i"] == i and r["pts"] == pts,
               f"frame mismatch at {i}")
        pre, ready, start, end = r["prep_start"], r["prep_end"], r["start"], r["end"]
        _check(
            _finite(pre, ready, start, end)
            and read_end <= pre <= ready <= start <= end and start >= last,
            f"invalid timing at {i}",
        )
        _check(type(r["q"]) is int and 0 <= r["q"] <= meta["peak_q"], f"queue overflow at {i}")
        stages, called = r["stages"], r["fast_called"]
        _check(type(called) is bool and isinstance(stages, dict)
               and called == ("motion" in stages) == ("recover" in stages),
               f"inconsistent fast stages at {i}")
        if called:
            _check(all(_finite(stages[k]) and stages[k] >= 0 for k in ("motion", "recover")),
                   f"invalid fast duration at {i}")
        _check(isinstance(r["alerts"], list) and (called or not r["alerts"])
               and all(type(a["frame_number"]) is int and a["frame_number"] == i
                       and a["detection_type"] == "projectile" for a in r["alerts"]),
               f"incorrect alert attribution at {i}")
        calls += r["fast_called"]
        notifications += len(r["alerts"])
        # Partition ready-to-start time. Never double-count overlapping
        # preparation and processing of the previous frame.
        phases["worker_wait"].append(1000 * (pre - read_end))
        phases["preparation"].append(1000 * (ready - pre))
        phases["ordered_wait"].append(1000 * max(0, last - ready))
        phases["handoff"].append(1000 * (start - max(last, ready)))
        phases["processing"].append(1000 * (end - start))
        phases["frame_delay"].append(1000 * (end - pts))
        last = end

    _check(next(stream, None) is None and last == meta["fast_elapsed"] > 0
           and n - len(lost) == meta["fast_frames"] and calls == meta["fast_called"] > 0
           and notifications == meta["fast_alerts"], "inconsistent fast totals")
    prior = 0.0
    gpu_times, gaps = [], []
    work = 0.0
    for j, row in enumerate(_read(folder / "gpu.jsonl")):
        start, end = row["start"], row["end"]
        _check(row["i"] == j and row["views"] == 28 and _finite(start, end, row["score"])
               and prior <= start < end and (j != 0 or start < min(last, 1)),
               f"invalid concurrent CUDA record at {j}")
        gaps.append(1000 * max(0, min(start, last) - prior))
        work += max(0, min(end, last) - start)
        prior = end
        gpu_times.append(1000 * (end - start))
    _check(len(gpu_times) == meta["cuda_calls"] > 0 and meta["cuda_views"] == 28 * len(gpu_times)
           and prior >= last - 0.2, "missing CUDA workload")
    return {
        "run": folder.name,
        **identity,
        "inputs": n,
        "processed": n - len(lost),
        "fast_calls": calls,
        "guard_skipped": n - len(lost) - calls,
        "notifications": notifications,
        "loss_count": len(lost),
        "loss_pct": round(100 * len(lost) / n, 4),
        "queue_peak": meta["peak_q"],
        "fast_fps": round(calls / last, 4),
        "cuda_calls": len(gpu_times),
        "cuda_ms": _quantiles(gpu_times),
        # Covers wall time inside synchronous predictions, not GPU utilization.
        "prediction_coverage_pct": round(100 * work / last, 3),
        "max_prediction_gap_ms": round(max(*gaps, 1000 * (last - prior)), 3),
        "host": _resources(folder / "resource.jsonl", last),
        "milliseconds": {name: _quantiles(v) for name, v in phases.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--fps", type=float, default=60)
    parser.add_argument(
        "--fail-on-drop", action="store_true",
        help="Keep the JSON report but return status 1 if any run lost frames.",
    )
    args = parser.parse_args(argv)
    try:
        results = [audit(d, fps=args.fps) for d in args.runs]
        print(json.dumps(results, indent=2, allow_nan=False))
    except (OSError, TypeError, ValueError, KeyError, IndexError) as exc:
        parser.error(str(exc))
    return int(args.fail_on_drop and any(row["loss_count"] for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
