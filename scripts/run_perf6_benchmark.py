"""Serialize the matched control and split runs in an isolated Windows GPU lab.

Copy this file and the PERF6 helpers to the prepared lab before starting.
The launch6 / matched6 adapters and pinned recovery pipeline live in the lab.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path


def plan(labels):
    """Build one cabinet and one paired office job for every control or candidate."""
    if not labels or len(labels) != len({name.casefold() for name in labels}):
        raise ValueError("expected distinct trial labels")
    jobs = []
    for label in labels:
        if not re.fullmatch("[CS][A-Za-z0-9]{1,15}", label):
            raise ValueError("expected C (control) or S (split) followed by letters or digits")
        prefix = "next" + label
        jobs.extend([
            (label + "-p", ["post" + prefix + "_0"]),
            (label + "-o", [prefix + "_A_1_0", prefix + "_B_1_0"]),
        ])
    return jobs


def _preflight(root, jobs, profile):
    required = {"prep.py", "matched6.py", "launch6.py", "ai6.py", "sched5.py",
                "pressure6_run.py", "office6_run.py", "perf6_frames.py", "perf6_load.py",
                "perf6_process.py", "perf6_scene.py", "candidate-manifest.json"}
    if profile != "standard":
        required.add("perf6_sustained.py")
    if profile in ("focused", "partitioned"):
        required.add("perf6_focus.py")
    if profile == "partitioned":
        required.add("perf6_partition.py")
    missing = sorted(x for x in required if not (root / x).is_file())
    if missing:
        raise ValueError(f"missing frozen-lab dependencies: {missing}")
    outputs = set()
    for job, tags in jobs:
        outputs.update(tags)
        outputs.update(job + ext for ext in (".log", ".err", ".inputs.json"))
    for name in outputs:
        if (root / name).exists():
            raise FileExistsError(f"refusing to overwrite {name}")


def _pinned_ai(tag, control, data, slot, cores):
    """Run before the worker imports any inference engines in this process."""
    import ai6
    import perf6_partition
    from perf5_affinity import pin_role

    pin_role("camera", cores)
    with perf6_partition.ai_role(cores, folder=tag) as mask:
        print("AI partition", os.getpid(), hex(mask), flush=True)
        ai6.run(tag, control, data, slot)


def _child(job, tags, profile):
    # Use a separate interpreter for every job, including the PERF5S control.
    # The chosen generator supplies the exact same start() to both adapters.
    expected = dict(plan([job[:-2]]))
    if expected.get(job) != tags:
        raise ValueError("wrong trial tags")
    if profile == "partitioned" and job.startswith("S"):
        # The lab's parent imports its worker from launch6. Use a module-level
        # target, not __main__, so the spawn context can resolve it by name.
        import launch6
        import perf6_partition
        import run_perf6_benchmark

        launch6.ai_worker = run_perf6_benchmark._pinned_ai
        sys.modules["perf6_load"] = perf6_partition
    elif profile == "focused" and job.startswith("S"):
        import perf6_focus
        sys.modules["perf6_load"] = perf6_focus
    elif profile != "standard":
        import perf6_sustained
        sys.modules["perf6_load"] = perf6_sustained
    script = "matched6.py" if job.startswith("C") else "launch6.py"
    sys.argv = [script, *tags]
    runpy.run_path(script, run_name="__main__")


def run(root, labels, profile, cores):
    jobs = plan(labels)
    _preflight(root, jobs, profile)
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONUTF8="1",
               YOLO_CONFIG_DIR=str(root), MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
               LAB_DUTY="1", LAB_CORES=str(cores))
    for job, tags in jobs:
        cmd = [sys.executable, "-B", "-u", str(Path(__file__).resolve()),
               "--profile", profile, "--child", job, *tags]
        with (root / (job + ".log")).open("x") as log, (root / (job + ".err")).open("x") as errors:
            subprocess.run([sys.executable, "-B", "prep.py"], cwd=root, env=env,
                           stdout=log, stderr=errors, check=True)
            scripts = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.py")}
            with (root / (job + ".inputs.json")).open("x", encoding="utf8") as manifest:
                json.dump(dict(tags=tags, profile=profile, cores=cores, script_hashes=scripts),
                          manifest, indent=2)
            print("START", job, flush=True)
            subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=errors, check=True)
            for tag in tags:
                path = root / tag
                result = json.loads((path / "result.json").read_bytes())
                stress = json.loads((path / "stress-plan.json").read_bytes())
                if (result.get("complete") is not True or result.get("eof") is not True
                        or result["args"]["tag"] != tag or stress["cores"] != cores
                        or stress["duty"] != 1 or ("isolation" in result) != job.startswith("S")
                        or (profile == "standard" and "workload" in stress)
                        or (profile != "standard" and stress.get("workload") != "numpy-sin-f64")):
                    raise RuntimeError(f"incomplete or mismatched job {tag}")
                if profile in ("focused", "partitioned") and job.startswith("S"):
                    evidence = json.loads((path / "focus.json").read_bytes())
                    if (evidence["fast_pid"] != result["isolation"]["fast_pid"]
                            or evidence["load_pid"] != stress["pid"]
                            or not all(evidence[k] is True for k in (
                                "active_verified", "gc_restored", "normal_restored", "complete",
                            ))):
                        raise RuntimeError(f"incomplete focus restoration for {tag}")
                if profile == "partitioned" and job.startswith("S"):
                    parts = json.loads((path / "partition.json").read_bytes())
                    fast, ai = int(parts["fast_mask"], 16), int(parts["ai_mask"], 16)
                    if (parts["fast_pid"] != result["isolation"]["fast_pid"]
                            or parts["ai_pid"] != result["isolation"]["ai_pid"]
                            or fast.bit_count() != 6 or ai.bit_count() != 2
                            or fast & ai or (fast | ai) & int(stress["mask"], 16)
                            or (fast | ai) != int(parts["camera_mask"], 16)
                            or not all(parts[k] is True for k in (
                                "active_verified", "restored", "ai_restored", "complete",
                            ))):
                        raise RuntimeError(f"invalid partition evidence for {tag}")
            print("DONE", job, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["standard", "sustained", "focused", "partitioned"],
                        default="standard", help="partitioned reserves one physical core for AI")
    parser.add_argument("--cores", type=int, choices=[5, 6], default=6)
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("labels", nargs="+")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    if root != Path.cwd() or not (root / "candidate-manifest.json").is_file() or not __debug__:
        parser.error("use the isolated GPU lab with assertions enabled")
    if args.profile == "partitioned" and args.cores != 6:
        parser.error("partitioned requires 6 load cores")
    if args.child:
        _child(args.child, args.labels, args.profile)
    else:
        run(root, args.labels, args.profile, args.cores)


if __name__ == "__main__":
    main()
