"""Compare scheduled PERF5S controls with independent PERF6 trials.

Run: python scripts/compare_perf6.py LAB C1 S1 S2
Exit 0 for success, 1 for unmet candidate targets, 2 for incomparable evidence.
The control supplies per-recording alarm bounds, not a performance requirement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

if __package__:
    from . import audit_fast_pressure as pressure
    from . import audit_perf6 as perf6
    from . import audit_scheduled_replay as office
    from .audit_split_replay import _lines, _require
else:
    import audit_fast_pressure as pressure
    import audit_perf6 as perf6
    import audit_scheduled_replay as office
    from audit_split_replay import _lines, _require


def _directory(root, tag, clip):
    return root / (f"postnext{tag}_0" if clip == "pressure" else f"next{tag}_{clip}_1_0")


def _control(folder, meta, plan, result):
    _require("isolation" not in meta and "ai_pid" not in meta,
             f"{folder.name}: expected a threaded PERF5S control")
    if result is None:
        result = pressure.audit(folder, check_fast_passes=True)
    # The legacy runner used one process for its fast and CUDA threads.
    owner = dict(fast_pid=plan["parent"], ai_pid=plan["parent"], load_cores=plan["cores"])
    result["stress"] = perf6._stress(folder, owner, meta["fast_elapsed"])
    _require("host" in result and result["guard_skipped"] == 2, "invalid control telemetry")
    calls = [(r["i"], r["scene"]) for r in _lines(folder / "timings.jsonl")
             if not r["fast_called"]]
    _require(calls == [(0, "calibrating"), (1, "calibrating")],
             f"{folder.name}: unexpected control calibration")
    return result


def _pressure_clocks(folder):
    # Compare observed clocks independently of deterministic source timestamps.
    for name in ("timings", "gpu"):
        digest = hashlib.sha256()
        for row in _lines(folder / (name + ".jsonl")):
            digest.update(struct.pack(">Qdd", row["i"], row["start"], row["end"]))
        yield digest.digest()


def _summary(tag, clip, result):
    pressure_run = clip == "pressure"
    row = dict(
        tag=tag, clip=clip, run=result["run"], host_cpu_pct=result["host"]["cpu_pct"],
        stress_logical_cpus=result["stress"]["mean_logical_cpus"],
        frames=result["inputs" if pressure_run else "input"],
        calls=result["fast_calls" if pressure_run else "fast_called"],
        fps=result["fast_fps"], drops=result["loss_count" if pressure_run else "dropped"],
        drop_pct=result["loss_pct" if pressure_run else "drop_pct"],
        peak_queue=result["queue_peak" if pressure_run else "peak_queue"],
        cuda_calls=result["cuda_calls"],
    )
    if "scene" in result:
        scene = result["scene"]
        row.update(scheduling=result["scheduling"], scene_count=scene["count"],
                   scene_prefetched=scene["prefetched"],
                   scene_wait_p95_ms=scene["wait_ms"]["p95"],
                   scene_compute_p95_ms=scene["compute_ms"]["p95"])
    if pressure_run:
        p = result["primary"]
        row.update(frame_p95_ms=result["milliseconds"]["frame_delay"]["p95"],
                   input_late_p95_ms=result["milliseconds"]["input_lateness"]["p95"],
                   serial_mean_ms=result["milliseconds"]["processing"]["mean"],
                   cuda_p95_ms=result["cuda_ms"]["p95"],
                   event_p95_ms=(p["event_delay_ms"] or {}).get("p95"),
                   matched=p["matched"], on_time=p["on_time"], truth_frames=p["processed_truth_frames"],
                   missed=[x["id"] for x in p["passes"] if x["status"] == "lost"],
                   late=[x["id"] for x in p["passes"] if x["status"] == "late"])
    else:
        stats = result["schedule"]
        row.update(frame_p95_ms=result["fast_p95_ms"], slow_p95_ms=result["slow_p95_ms"],
                   cuda_p95_ms=result["cuda_p95_ms"],
                   slow_frames=result["slow_consumed"], overflow=stats["overflow"],
                   missing_ticks=stats["missing_ticks"], notifications=result["notifications"],
                   groups=result["groups"], notifications_per_hour=result["notifications_per_hour"],
                   groups_per_hour=result["groups_per_hour"])
        for lane in ("fast", "slow"):
            groups = {e["group"] for e in result["events"]
                      if (e["kind"] == "projectile") == (lane == "fast")}
            row[lane + "_groups"] = len(groups)
            row[lane + "_notifications"] = result[lane + "_notifications"]
    return row


def compare(root: Path, control: str, *candidates: str, details: dict | None = None) -> dict:
    """Compare repeats, optionally retaining audited lane results for CSV export."""
    tags = (control, *candidates)
    _require(len(candidates) >= 2 and len(set(tags)) == len(tags)
             and all(re.fullmatch(r"[A-Za-z0-9]+", t) for t in tags),
             "need distinct control and at least two candidate tags")
    failures, runs, pairs = [], [], []
    load = model = device = scheduling = None
    sources = {}
    for clip in ("pressure", "A", "B"):
        folders = [_directory(root, tag, clip) for tag in tags]
        identity = baseline = None
        seen_fast, seen_ai = set(), set()
        if clip != "pressure":
            # This checks all source PTS, then pairs only matching recordings.
            scheduled = office.compare(folders)
        for j, (tag, folder) in enumerate(zip(tags, folders, strict=True)):
            name = folder.name
            meta = json.loads((folder / "result.json").read_bytes())
            plan = json.loads((folder / "stress-plan.json").read_bytes())
            args = meta["args"]
            expected_case = "B" if clip == "pressure" else clip
            _require(args["tag"] == name and args["case"] == expected_case,
                     f"{name}: mismatched run tag or case")
            _require((folder / "gpu.jsonl").is_file() == (clip == "pressure")
                     and (folder / "slow.jsonl").is_file() == (clip != "pressure"),
                     f"{name}: wrong AI trace type")
            profile = {k: v for k, v in plan.items() if k not in ("parent", "pid", "start_ns")}
            if load is None:
                load, model, device = profile, meta["model_sha256"], meta["gpu"]
            _require(profile == load, f"{name}: CPU workload mismatch")
            _require(meta["model_sha256"] == model and meta["gpu"] == device,
                     f"{name}: model or GPU changed")
            source = meta["video_sha256"]
            _require(sources.setdefault(clip, source) == source, f"{name}: recording changed")
            signature = [meta["input_frames"], meta.get("reference_file_sha256"),
                         meta.get("threshold"), meta.get("calibration_n"), meta.get("pyramid")]
            scheduled_result = None
            if clip == "pressure":
                _require(sources.setdefault("B", meta["office_sha256"]) == meta["office_sha256"],
                         f"{name}: concurrent office recording changed")
            else:
                scheduled_result = scheduled["runs"][j]
                stats = scheduled_result["schedule"]
                _require(stats is not None, f"{name}: missing PTS schedule")
                signature.extend([meta["capacity"], stats["period_s"], stats["skip_initial"],
                                  stats["capacity"]])
            if identity is None:
                identity = signature
            _require(signature == identity, f"{name}: frame count, reference or schedule changed")
            if j == 0:
                result = _control(folder, meta, plan, scheduled_result)
            else:
                result = perf6.audit(folder)
                if scheduling is None:
                    scheduling = result["scheduling"]
                _require(result["scheduling"] == scheduling,
                         f"{name}: inconsistent candidate scheduling across repeats")
                manifest = root / (tag + ("-p" if clip == "pressure" else "-o") + ".inputs.json")
                if manifest.is_file():
                    settings = json.loads(manifest.read_bytes())
                    # Earlier shared-core trials have only a command-line record.
                    if "profile" in settings:
                        expected = dict(standard="shared", sustained="shared",
                                        focused="focused", partitioned="partitioned")
                        _require(expected.get(settings["profile"]) == scheduling
                                 and settings["cores"] == plan["cores"] and name in settings["tags"],
                                 f"{name}: inconsistent benchmark manifest")
                _require(result["isolation"]["mode"] ==
                         ("pressure" if clip == "pressure" else "office"),
                         f"{name}: wrong replay type")
                failures.extend(perf6._failures(result))
            if clip == "pressure":
                fast, ai = _pressure_clocks(folder)
            else:
                fast, ai = result["fast_clock_sha256"], result["slow_clock_sha256"]
            _require(fast not in seen_fast and ai not in seen_ai, f"{name}: repeated replay clocks")
            seen_fast.add(fast)
            seen_ai.add(ai)
            row = _summary(tag, clip, result)
            if details is not None:
                details[name] = result
            runs.append(row)
            if j == 0:
                baseline = row
            elif clip != "pressure":
                for key in ("notifications", "groups", "fast_notifications", "fast_groups",
                            "slow_notifications", "slow_groups"):
                    if row[key] > baseline[key]:
                        failures.append(f"{name}: {key} increased {baseline[key]} -> {row[key]}")
        if clip != "pressure":
            for pair in scheduled["comparisons"]:
                before, after = pair["before"], pair["after"]
                brief = dict(clip=clip, before=before, after=after,
                             notification_delta=pair["notification_delta"],
                             group_delta=pair["group_delta"])
                for lane in ("slow", "cuda"):
                    match = pair[lane]
                    brief[lane] = dict(common=match["common"], identical=match["identical"])
                    if before != folders[0].name and not match["identical"]:
                        failures.append(f"{after}: {lane} frame selection changed vs {before}")
                pairs.append(brief)
    _require(len(set(sources.values())) == 3, "expected three distinct recordings")
    return dict(control=control, candidates=list(candidates), load=load, gpu=device,
                model_sha256=model, sources=sources, runs=runs, comparisons=pairs,
                failures=failures, passed=not failures)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("control")
    parser.add_argument("candidates", nargs="+")
    args = parser.parse_args(argv)
    try:
        result = compare(args.root, args.control, *args.candidates)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, OverflowError, TypeError, KeyError, ValueError, IndexError, struct.error) as exc:
        parser.error(str(exc))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
