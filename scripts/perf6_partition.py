"""Split PERF6's existing four camera cores between two disposable processes.

The fast role keeps three complete physical cores. The AI process uses the
last core at its original NORMAL class. Neither role changes another process.
"""

from __future__ import annotations

import ctypes
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path

if __package__:
    from . import perf5_affinity as affinity
    from . import perf6_focus as focus
else:
    import perf5_affinity as affinity
    import perf6_focus as focus


def _layout(cores):
    if type(cores) is not int or cores != 6:
        raise ValueError("partitioned PERF6 expects six load cores")
    kernel = focus._kernel()
    topology = affinity._system_cores(kernel)
    if len(topology) != 10 or any(mask.bit_count() != 2 for mask in topology):
        raise RuntimeError("expected the 10-core, 20-thread PERF6 host")
    masks = affinity.partition(topology, cores)
    masks.update(fast=sum(topology[cores:-1]), ai=topology[-1])
    kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    kernel.SetProcessAffinityMask.restype = ctypes.c_int
    return kernel, masks


def _check(kernel, handle, masks, role):
    process, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(handle, ctypes.byref(process), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    if system.value != masks["camera"] | masks["load"] or process.value != masks[role]:
        raise RuntimeError(f"expected the verified {role} mask")


def _set(kernel, handle, mask):
    if not kernel.SetProcessAffinityMask(handle, mask):
        raise ctypes.WinError(ctypes.get_last_error())


@contextmanager
def _role(kernel, masks, role, report):
    handle = kernel.GetCurrentProcess()
    expected = focus._NORMAL if role == "ai" else focus._ABOVE_NORMAL
    if kernel.GetPriorityClass(handle) != expected:
        raise RuntimeError(f"unexpected {role} process priority")
    _check(kernel, handle, masks, "camera")
    _set(kernel, handle, masks[role])
    try:
        _check(kernel, handle, masks, role)
        report["active_verified"] = True
        yield masks[role]
    finally:
        _set(kernel, handle, masks["camera"])
        _check(kernel, handle, masks, "camera")
        report["restored"] = True


def _evidence(masks):
    return dict(
        camera_mask=hex(masks["camera"]),
        load_mask=hex(masks["load"]),
        fast_mask=hex(masks["fast"]),
        ai_mask=hex(masks["ai"]),
        active_verified=False,
        restored=False,
        complete=False,
    )


@contextmanager
def ai_role(cores, *, folder=None):
    """Call after pin_role('camera', cores) and before AI initialization."""
    kernel, masks = _layout(cores)
    report = dict(_evidence(masks), ai_pid=os.getpid(), priority_class=focus._NORMAL)
    with ExitStack() as stack:
        out = None
        if folder is not None:
            path = Path(folder) / "ai-partition.json"
            out = stack.enter_context(path.open("x", encoding="utf8"))
        try:
            with _role(kernel, masks, "ai", report) as mask:
                if out is not None:
                    json.dump(report, out)
                    out.flush()
                yield mask
            report["complete"] = True
        finally:
            if out is not None:
                out.seek(0)
                json.dump(report, out)
                out.truncate()


def _check_ai(path, report, *, done):
    ai = json.loads(path.read_bytes())
    pid = ai["ai_pid"]
    if (
        type(pid) is not int
        or pid <= 0
        or pid in (report["load_pid"], report["fast_pid"])
        or (done and pid != report["ai_pid"])
        or ai["priority_class"] != focus._NORMAL
        or ai["active_verified"] is not True
        or ai["restored"] is not done
        or ai["complete"] is not done
        or any(ai[k] != report[k] for k in ("camera_mask", "load_mask", "fast_mask", "ai_mask"))
    ):
        raise RuntimeError("AI process partition evidence mismatch")
    report.update(ai_pid=pid, ai_restored=done)


@contextmanager
def _experiment(folder, cores, duty):
    kernel, masks = _layout(cores)
    ai_path = folder / "ai-partition.json"
    report = dict(_evidence(masks), fast_pid=os.getpid(), ai_restored=False)
    with (folder / "partition.json").open("x", encoding="utf8") as out:
        try:
            with ExitStack() as cleanup:
                plan = focus.start(folder, cleanup, cores=cores, duty=duty)
                report["load_pid"] = plan["pid"]
                if plan["parent"] != report["fast_pid"] or int(plan["mask"], 16) != masks["load"]:
                    raise RuntimeError("unexpected load assignment")
                _check_ai(ai_path, report, done=False)
                with _role(kernel, masks, "fast", report):
                    yield plan
                _check_ai(ai_path, report, done=True)
            report["complete"] = True
        finally:
            json.dump(report, out)


def start(folder, stack, *, cores=6, duty=1.0):
    """Run after the AI child is ready. Finish the child before unwinding."""
    return stack.enter_context(_experiment(Path(folder).resolve(), cores, duty))
