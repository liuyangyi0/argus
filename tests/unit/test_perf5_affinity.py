"""Validate topology without changing the test runner's Windows scheduling."""

import struct

import pytest

from scripts.perf5_affinity import _parse_cores, partition, pin_role


def core(mask, group=0, count=1):
    return struct.pack("<II22xHQH6x", 0, 48, count, mask, group)


def test_physical_split_keeps_noncontiguous_siblings_together():
    records = core(0b0101) + core(0b1010) + core(0b110000)
    cores = _parse_cores(records)
    assert partition(cores, 1) == {"load": 5, "camera": 58}
    assert partition(cores, 2) == {"load": 15, "camera": 48}


def test_lab_ten_physical_cores_and_twenty_threads():
    masks = _parse_cores(b"".join(core(3 << (2 * k)) for k in range(10)))
    assert partition(masks, 5) == {"camera": 0xFFC00, "load": 0x3FF}


@pytest.mark.parametrize("records", [
    b"", core(0), core(1)[:-1], core(3) + core(1), core(1, group=1), core(1, count=2),
    core(2) + b"x", bytes(48),
])
def test_reject_unsupported_or_incomplete_topology(records):
    with pytest.raises(ValueError):
        _parse_cores(records)


@pytest.mark.parametrize("count", [0, 2, -1, 1.0, True])
def test_reserve_cores_for_both_roles(count):
    with pytest.raises(ValueError):
        partition([3, 12], count)


def test_unknown_role_cannot_affect_affinity():
    with pytest.raises(ValueError):
        pin_role("other", 4)
