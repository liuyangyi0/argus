"""Process-local CPU partition for the isolated Windows replay lab.

Call pin_role in each participating child *before* importing video, Torch or
NumPy. No system settings, service processes or unrelated tasks are changed.
This selects allowed CPUs, not exclusive reservations against third parties.
"""

from __future__ import annotations

import ctypes
import os


def _parse_cores(data: bytes) -> list[int]:
    """Read 64-bit SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX (RelationProcessorCore)."""
    def integer(start, size):
        return int.from_bytes(data[start:start + size], "little")

    offset = used = 0
    result = []
    while offset < len(data):
        size = integer(offset + 4, 4)
        if (size < 48 or offset + size > len(data) or integer(offset, 4) != 0
                or integer(offset + 30, 2) != 1 or integer(offset + 40, 2) != 0):
            raise ValueError("expected a full core record in processor group zero")
        mask = integer(offset + 32, 8)
        if not mask or used & mask:
            raise ValueError("empty or overlapping CPU mask")
        result.append(mask)
        used |= mask
        offset += size
    if not result:
        raise ValueError("missing CPU topology")
    return result


def _system_cores(kernel) -> list[int]:
    count = ctypes.c_uint32()
    query = kernel.GetLogicalProcessorInformationEx
    if query(0, None, ctypes.byref(count)) or not count.value or ctypes.get_last_error() != 122:
        raise OSError("unable to size CPU topology")
    buf = ctypes.create_string_buffer(count.value)
    if not query(0, buf, ctypes.byref(count)):
        raise ctypes.WinError(ctypes.get_last_error())
    return _parse_cores(buf.raw[:count.value])


def partition(cores: list[int], load_cores: int) -> dict[str, int]:
    """Keep all hardware siblings with their parent physical core."""
    if type(load_cores) is not int or not 0 < load_cores < len(cores):
        raise ValueError("both roles need at least one physical core")
    used = 0
    for mask in cores:
        if type(mask) is not int or not 0 < mask < 2**64 or mask & used:
            raise ValueError("invalid CPU topology")
        used |= mask
    return {"load": sum(cores[:load_cores]), "camera": sum(cores[load_cores:])}


def pin_role(role: str, load_cores: int) -> int:
    """Bind only this disposable experiment process for the rest of its lifetime."""
    if role not in ("load", "camera"):
        raise ValueError("expected load or camera")
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        raise RuntimeError("the PERF5 affinity experiment requires 64-bit Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    masks = partition(_system_cores(kernel), load_cores)
    mask = masks[role]
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    handle = kernel.GetCurrentProcess()
    set_mask = kernel.SetProcessAffinityMask
    set_mask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    read_mask = kernel.GetProcessAffinityMask
    ptr = ctypes.POINTER(ctypes.c_size_t)
    read_mask.argtypes = (ctypes.c_void_p, ptr, ptr)
    process, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not set_mask(handle, mask) or not read_mask(
        handle, ctypes.byref(process), ctypes.byref(system),
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    if process.value != mask:
        raise RuntimeError("CPU allocation did not take effect")
    return process.value
