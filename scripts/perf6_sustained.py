"""Opt-in, compute-intensive PERF6 load with the standard control and telemetry.

Use `import perf6_sustained as perf6_load` in both isolated replay drivers.
Keep the original perf6_load.py alongside this file. Each assigned logical
processor gets a worker with its own contiguous 1 MiB data buffer. A single
NumPy sin call does much more native work per GIL handoff than PERF5's sqrt.
Requested duty is an open-loop timing plan, not an achieved utilization claim.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from . import perf6_load as base
else:
    import perf6_load as base

_KERNEL = "numpy-sin-f64"
_ELEMENTS = 128 * 1024


def _work(sine, values, stop, origin, period, busy):
    limit = base._LIMIT * base._NS
    while not stop.is_set():
        elapsed = time.perf_counter_ns() - origin
        if elapsed >= limit:
            break
        idle = base._idle_ns(elapsed, period, busy)
        if idle:
            stop.wait(min(idle, limit - elapsed) / base._NS)
        else:
            sine(values, out=values)


def _record(stop, origin, cpu, alive):
    tick = 1
    while not stop.is_set() and alive():
        due = origin + tick * base._NS
        if stop.wait(max(0, due - time.perf_counter_ns()) / base._NS):
            return
        elapsed = time.perf_counter_ns() - origin
        sample = dict(sec=elapsed / base._NS, cpu=time.process_time() - cpu)
        print(json.dumps(sample), flush=True)
        if elapsed >= base._LIMIT * base._NS:
            raise TimeoutError("sustained load reached its 480 second limit")
        tick = elapsed // base._NS + 1


def _run(folder, parent, cores, duty, period_s, alive):
    period, busy = base._schedule(cores, duty, period_s)
    mask = base.pin_role("load", cores)
    count = 2 * cores
    if mask.bit_count() != count:
        raise RuntimeError("expected two logical CPUs per assigned physical core")
    import numpy as np

    stop = threading.Event()
    threading.Thread(target=base._watch_input, args=(stop,), daemon=True).start()
    errors = []
    barrier = threading.Barrier(count + 1, timeout=30)
    release = threading.Event()

    def worker():
        try:
            values = np.linspace(0.1, 1.0, _ELEMENTS, dtype=np.float64)
            barrier.wait()
            release.wait()
            _work(np.sin, values, stop, origin, period, busy)
        except BaseException as error:
            errors.append(error)
            stop.set()
            barrier.abort()

    workers = []
    origin = 0
    try:
        for _ in range(count):
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            workers.append(thread)
        barrier.wait()
        if stop.is_set() or not alive():
            raise RuntimeError("parent exited during sustained load setup")
        cpu = time.process_time()
        origin = time.perf_counter_ns()
        release.set()
        plan = dict(
            workload=_KERNEL,
            elements=_ELEMENTS,
            cores=cores,
            threads=count,
            mask=hex(mask),
            pid=os.getpid(),
            parent=parent,
            clock="perf_counter_ns",
            start_ns=origin,
            busy_ns=busy,
            period_ns=period,
            duty=duty,
            warmup_s=base._WARMUP,
            limit_s=base._LIMIT,
        )
        with (folder / "stress-plan.json").open("x", encoding="ascii") as output:
            json.dump(plan, output)
        _record(stop, origin, cpu, alive)
    finally:
        stop.set()
        barrier.abort()
        release.set()
        for thread in workers:
            thread.join(1)
    if errors:
        raise RuntimeError("sustained load worker failed") from errors[0]


def _ready(proc, path):
    deadline = time.monotonic() + 60
    while proc.poll() is None:
        if time.monotonic() >= deadline:
            raise TimeoutError("sustained load did not start")
        try:
            return json.loads(path.read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(0.01)
    raise RuntimeError("sustained load exited during setup")


def start(folder, stack, *, cores=6, duty=1.0, period_s=1.0):
    """Launch only the opt-in child, leaving the original generator unchanged."""
    period, busy = base._schedule(cores, duty, period_s)
    folder = Path(folder).resolve()
    path = folder / "stress-plan.json"
    if path.exists():
        raise FileExistsError(path)
    args = [
        sys.executable,
        "-B",
        "-u",
        str(Path(__file__).resolve()),
        str(folder),
        str(os.getpid()),
        str(cores),
        str(duty),
        str(period_s),
    ]
    with ExitStack() as cleanup:
        stream = cleanup.enter_context((folder / "stress.jsonl").open("xb"))
        proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=stream,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        cleanup.callback(base._finish, proc)
        plan = _ready(proc, path)
        if (
            plan["workload"] != _KERNEL
            or plan["elements"] != _ELEMENTS
            or plan["parent"] != os.getpid()
            or plan["threads"] != 2 * cores
            or plan["busy_ns"] != busy
            or plan["period_ns"] != period
        ):
            raise RuntimeError("unexpected sustained load schedule")
        time.sleep(base._WARMUP)
        if proc.poll() is not None:
            raise RuntimeError("sustained load exited during warmup")
        stack.callback(cleanup.pop_all().close)
        return plan


if __name__ == "__main__":
    _, directory, owner, count, fraction, seconds = sys.argv
    with base._parent_process(int(owner)) as is_alive:
        _run(Path(directory), int(owner), int(count), float(fraction), float(seconds), is_alive)
