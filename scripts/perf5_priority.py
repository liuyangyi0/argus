"""Opt-in Windows scheduling for the isolated PERF5 replay.

The lab target is THREAD_PRIORITY_ABOVE_NORMAL (+1 relative to the process
class). Only the calling thread changes. No process or system setting changes.
"""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from functools import wraps
from sys import platform
from typing import ParamSpec, TypeVar

_ABOVE_NORMAL = 1
_ERROR_RETURN = 0x7FFFFFFF
_P = ParamSpec("_P")
_R = TypeVar("_R")


def _kernel():
    if platform != "win32":
        raise RuntimeError("the PERF5 thread priority experiment requires Windows")
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentThread.argtypes = ()
    kernel.GetCurrentThread.restype = wintypes.HANDLE
    kernel.GetThreadPriority.argtypes = (wintypes.HANDLE,)
    kernel.GetThreadPriority.restype = wintypes.INT
    kernel.SetThreadPriority.argtypes = (wintypes.HANDLE, wintypes.INT)
    kernel.SetThreadPriority.restype = wintypes.BOOL
    return kernel


def _read(kernel, handle) -> int:
    value = kernel.GetThreadPriority(handle)
    if value == _ERROR_RETURN:
        raise ctypes.WinError(ctypes.get_last_error())
    return value


def _set(kernel, handle, value: int) -> None:
    if not kernel.SetThreadPriority(handle, value):
        raise ctypes.WinError(ctypes.get_last_error())


@contextmanager
def _priority(*, dedicated: bool) -> Iterator[None]:
    kernel = _kernel()
    handle = kernel.GetCurrentThread()
    before = _read(kernel, handle)
    if before == _ABOVE_NORMAL:
        yield
        return

    _set(kernel, handle, _ABOVE_NORMAL)
    keep = False
    try:
        if _read(kernel, handle) != _ABOVE_NORMAL:
            raise RuntimeError("PERF5 thread priority did not take effect")
        yield
        keep = dedicated
    finally:
        # A failed read-back after a successful write also needs rollback.
        if not keep:
            _set(kernel, handle, before)
            if _read(kernel, handle) != before:
                raise RuntimeError("PERF5 thread priority was not restored")


def fast_priority() -> AbstractContextManager[None]:
    """Temporarily select +1 for a synchronous replay section on this thread."""
    return _priority(dedicated=False)


def rapid(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """Wrap a synchronous worker target, restoring its priority even on failure."""

    @wraps(fn)
    def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        with fast_priority():
            return fn(*args, **kwargs)

    return run


def dedicated_worker() -> None:
    """Initializer for disposable PERF5 pool threads only, lasting until thread exit."""
    if threading.current_thread() is threading.main_thread():
        raise RuntimeError("dedicated_worker requires a disposable replay worker thread")
    with _priority(dedicated=True):
        pass
