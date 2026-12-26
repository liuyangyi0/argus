"""Optional process-local scheduling for a disposable PERF6 split replay.

Install in the fast parent only, after the AI worker has signalled readiness.
The sustained load is launched before changing the current process class.
Freezing moves all currently tracked objects out of cyclic scans until this
recording ends. New objects still undergo cyclic collection.
"""

from __future__ import annotations

import ctypes
import gc
import json
import os
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from sys import platform

if __package__:
    from . import perf5_affinity as affinity
    from . import perf6_sustained as sustained
else:
    import perf5_affinity as affinity
    import perf6_sustained as sustained

_NORMAL = 0x20
_ABOVE_NORMAL = 0x8000
_FRAME_NS = round(1e9 / 60)


def _kernel():
    if platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError("PERF6 focus requires 64-bit Windows")
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.argtypes = ()
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetPriorityClass.argtypes = (wintypes.HANDLE,)
    kernel.GetPriorityClass.restype = wintypes.DWORD
    kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.SetPriorityClass.restype = wintypes.BOOL
    ptr = ctypes.POINTER(ctypes.c_size_t)
    kernel.GetProcessAffinityMask.argtypes = (wintypes.HANDLE, ptr, ptr)
    kernel.GetProcessAffinityMask.restype = wintypes.BOOL
    return kernel


def _verify(kernel, handle, cores, plan):
    topology = affinity._system_cores(kernel)
    if len(topology) != 10 or any(mask.bit_count() != 2 for mask in topology):
        raise RuntimeError("expected the 10-core, 20-thread PERF6 host")
    masks = affinity.partition(topology, cores)
    process, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(handle, ctypes.byref(process), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    if (
        plan["parent"] != os.getpid()
        or type(plan["pid"]) is not int
        or plan["pid"] <= 0
        or plan["pid"] == os.getpid()
        or plan["cores"] != cores
        or plan["threads"] != 2 * cores
        or int(plan["mask"], 16) != masks["load"]
        or process.value != masks["camera"]
        or process.value & masks["load"]
        or system.value != (masks["camera"] | masks["load"])
    ):
        raise RuntimeError("unverified fast and load process partition")
    if kernel.GetPriorityClass(handle) != _NORMAL:
        raise RuntimeError("expected NORMAL priority before the experiment")
    if not gc.isenabled() or gc.get_freeze_count():
        raise RuntimeError("expected active GC without pre-frozen objects")
    return process.value


def _restore(kernel, handle, report):
    if not kernel.SetPriorityClass(handle, _NORMAL):
        raise ctypes.WinError(ctypes.get_last_error())
    report["normal_restored"] = kernel.GetPriorityClass(handle) == _NORMAL
    if not report["normal_restored"]:
        raise RuntimeError("could not verify restored NORMAL priority")


def _thaw(report):
    gc.unfreeze()
    report["gc_restored"] = gc.get_freeze_count() == 0 and gc.isenabled()
    if not report["gc_restored"]:
        raise RuntimeError("could not verify restored GC state")


def _gc_callback(report):
    """Record GC wall times, retaining at most 100 individual long pauses."""
    started = None

    def observe(phase, info):
        nonlocal started
        now = time.perf_counter_ns()
        if phase == "start":
            started = now
        elif phase == "stop" and started is not None:
            duration = now - started
            report["gc_count"] += 1
            report["gc_max_ns"] = max(report["gc_max_ns"], duration)
            if duration >= _FRAME_NS:
                report["gc_long_count"] += 1
                if len(report["pauses"]) < 100:
                    report["pauses"].append(
                        dict(start_ns=started, duration_ns=duration, generation=info["generation"])
                    )
            started = None

    return observe


@contextmanager
def _focused(path, kernel, cores, plan):
    report = dict(
        fast_pid=os.getpid(),
        load_pid=plan["pid"],
        load_mask=plan["mask"],
        normal_restored=False,
        gc_restored=False,
        active_verified=False,
        complete=False,
        gc_count=0,
        gc_max_ns=0,
        gc_long_count=0,
        gc_long_threshold_ns=_FRAME_NS,
        pauses=[],
    )
    with path.open("x", encoding="utf8") as audit:
        try:
            handle = kernel.GetCurrentProcess()
            report["fast_mask"] = hex(_verify(kernel, handle, cores, plan))
            with ExitStack() as undo:
                if not kernel.SetPriorityClass(handle, _ABOVE_NORMAL):
                    raise ctypes.WinError(ctypes.get_last_error())
                undo.callback(_restore, kernel, handle, report)
                report["priority_class"] = kernel.GetPriorityClass(handle)
                if report["priority_class"] != _ABOVE_NORMAL:
                    raise RuntimeError("ABOVE_NORMAL did not take effect")
                undo.callback(_thaw, report)
                gc.freeze()
                report["frozen_objects"] = gc.get_freeze_count()
                if not report["frozen_objects"] or not gc.isenabled():
                    raise RuntimeError("GC freeze did not take effect")
                callback = _gc_callback(report)
                gc.callbacks.append(callback)
                undo.callback(gc.callbacks.remove, callback)
                report["active_verified"] = True
                report["start_ns"] = time.perf_counter_ns()
                yield
            report["complete"] = True
        finally:
            report["end_ns"] = time.perf_counter_ns()
            json.dump(report, audit, indent=2)


@contextmanager
def _experiment(folder, path, kernel, cores, duty):
    with ExitStack() as cleanup:
        plan = sustained.start(folder, cleanup, cores=cores, duty=duty)
        with _focused(path, kernel, cores, plan):
            yield plan


def start(folder, stack, *, cores=6, duty=1.0):
    """Return the unmodified sustained plan and restore on ExitStack unwind."""
    folder = Path(folder).resolve()
    if type(cores) is not int or cores not in (5, 6):
        raise ValueError("expected 5 or 6 load cores")
    if threading.current_thread() is not threading.main_thread() or not all(
        (folder / name).is_file() for name in ("ai-run.yaml", "timings.jsonl")
    ):
        raise RuntimeError("only the isolated PERF6 fast parent can enable focus")
    path = folder / "focus.json"
    if path.exists():
        raise FileExistsError(path)
    return stack.enter_context(_experiment(folder, path, _kernel(), cores, duty))
