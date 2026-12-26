"""Bounded, open-loop CPU load for isolated Windows PERF6 video replays.

The full-duty default uses the PERF5 numerical workload. For a pulsed run all
threads share the same monotonic phase, with the busy portion first. Neither
mode adjusts the schedule to observed throughput, CPU usage or queue depth.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

if __package__:
    from .perf5_affinity import pin_role
else:
    from perf5_affinity import pin_role

_NS = 1_000_000_000
_LIMIT = 480
_WARMUP = 0.7


def _schedule(cores, duty, period_s):
    if type(cores) is not int or not 1 <= cores < 64:
        raise ValueError("expected a positive physical core count in one CPU group")
    for value, ceiling in ((duty, 1), (period_s, _LIMIT)):
        if type(value) not in (int, float) or not 0 < value <= ceiling or not math.isfinite(value):
            raise ValueError("invalid load duty or period")
    period = round(period_s * _NS)
    busy = round(period * duty)
    if busy < 1 or (duty < 1 and busy >= period):
        raise ValueError("load phase shorter than one nanosecond")
    return period, busy


def _idle_ns(elapsed, period, busy):
    phase = elapsed % period
    return 0 if phase < busy else period - phase


@contextmanager
def _parent_process(pid):
    """Observe termination even if another process inherited a pipe handle."""
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())

    def alive():
        status = kernel.WaitForSingleObject(handle, 0)
        if status not in (0, 258):  # WAIT_OBJECT_0 or WAIT_TIMEOUT
            raise ctypes.WinError(ctypes.get_last_error())
        return status == 258

    try:
        yield alive
    finally:
        kernel.CloseHandle(handle)


def _watch_input(stop):
    try:
        os.read(sys.stdin.fileno(), 1)
    finally:
        stop.set()


def _run(folder, parent, cores, duty, period_s, alive):
    period, busy = _schedule(cores, duty, period_s)
    threads = cores * 2
    mask = pin_role("load", cores)
    if mask.bit_count() != threads:
        raise RuntimeError("expected two logical CPUs per assigned physical core")
    import numpy as np

    stop = threading.Event()
    threading.Thread(target=_watch_input, args=(stop,), daemon=True).start()
    barrier = threading.Barrier(threads + 1, timeout=30)
    release = threading.Event()
    errors = []

    def compute():
        try:
            values = np.linspace(0.1, 1, 48 * 1024, dtype=np.float64)
            barrier.wait()
            release.wait()
            while not stop.is_set():
                elapsed = time.perf_counter_ns() - origin
                if elapsed >= _LIMIT * _NS:
                    return
                delay = _idle_ns(elapsed, period, busy)
                if delay:
                    stop.wait(min(delay, _LIMIT * _NS - elapsed) / _NS)
                else:
                    np.sqrt(values, out=values)
        except BaseException as exc:
            errors.append(exc)
            stop.set()
            barrier.abort()

    workers = [threading.Thread(target=compute, daemon=True) for _ in range(threads)]
    for worker in workers:
        worker.start()
    try:
        barrier.wait()
        if stop.is_set() or not alive():
            raise RuntimeError("parent exited during load setup")
        cpu = time.process_time()
        origin = time.perf_counter_ns()
        release.set()
        plan = dict(
            cores=cores, threads=threads, mask=hex(mask), pid=os.getpid(), parent=parent,
            clock="perf_counter_ns", start_ns=origin, busy_ns=busy, period_ns=period,
            duty=duty, warmup_s=_WARMUP, limit_s=_LIMIT,
        )
        with (folder / "stress-plan.json").open("x", encoding="ascii") as file:
            json.dump(plan, file)
        tick = 1
        while not stop.is_set() and alive():
            remaining = origin + tick * _NS - time.perf_counter_ns()
            if stop.wait(max(0, remaining) / _NS):
                break
            elapsed = time.perf_counter_ns() - origin
            print(json.dumps(dict(sec=elapsed / _NS, cpu=time.process_time() - cpu)), flush=True)
            if elapsed >= _LIMIT * _NS:
                raise TimeoutError("CPU load reached its 480 second limit")
            tick = elapsed // _NS + 1
    finally:
        stop.set()
        release.set()
        for worker in workers:
            worker.join(1)
    if errors:
        raise RuntimeError("CPU load worker failed") from errors[0]


def _finish(proc):
    proc.stdin.close()
    try:
        code = proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait(timeout=5)
        raise
    if code:
        raise RuntimeError(f"CPU load failed with exit code {code}")


def start(folder, stack, *, cores=6, duty=1.0, period_s=1.0):
    """Start one child, verify setup and register its shutdown on the replay ExitStack."""
    period, busy = _schedule(cores, duty, period_s)
    folder = Path(folder).resolve()
    path = folder / "stress-plan.json"
    if path.exists():
        raise FileExistsError(path)
    args = [
        sys.executable, "-B", "-u", str(Path(__file__).resolve()), str(folder),
        str(os.getpid()), str(cores), str(duty), str(period_s),
    ]
    with ExitStack() as cleanup:
        out = cleanup.enter_context((folder / "stress.jsonl").open("xb"))
        proc = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=out,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        cleanup.callback(_finish, proc)
        deadline = time.monotonic() + 60
        while True:
            if proc.poll() is not None:
                raise RuntimeError("CPU load exited during setup")
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU load did not start")
            try:
                plan = json.loads(path.read_bytes())
                break
            except (FileNotFoundError, json.JSONDecodeError):
                time.sleep(0.01)
        if (plan["parent"] != os.getpid() or plan["threads"] != cores * 2
                or plan["busy_ns"] != busy or plan["period_ns"] != period):
            raise RuntimeError("unexpected CPU load schedule")
        time.sleep(_WARMUP)
        if proc.poll() is not None:
            raise RuntimeError("CPU load exited during warmup")
        stack.callback(cleanup.pop_all().close)
        return plan


if __name__ == "__main__":
    _, directory, owner, count, fraction, seconds = sys.argv
    with _parent_process(int(owner)) as is_alive:
        _run(Path(directory), int(owner), int(count), float(fraction), float(seconds), is_alive)
