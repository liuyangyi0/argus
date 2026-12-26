"""Single-slot frame delivery, including a real spawn with synthetic pixels."""

from __future__ import annotations

import multiprocessing as mp

import numpy as np
import pytest

from scripts.perf6_frames import SharedFrame


@pytest.fixture
def slot():
    return SharedFrame(mp.get_context("spawn"), shape=(4, 5, 3))


def _sample(i: int) -> np.ndarray:
    return np.random.default_rng(i).integers(256, size=(1080, 1920, 3), dtype=np.uint8)


def _consume(slot, pipe):
    with pipe:
        first = None
        for _ in range(2):
            i = pipe.recv()
            frame = slot.read(i)
            assert frame.flags.owndata and frame.flags.c_contiguous
            assert np.array_equal(frame, _sample(i))
            if first is None:
                first = frame
            else:
                assert np.array_equal(first, _sample(2))
            pipe.send(i)


def test_spawn_transfers_exact_1080p_pixels_and_keeps_previous_frame():
    ctx = mp.get_context("spawn")
    slot = SharedFrame(ctx)
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_consume, args=(slot, child))
    with parent, child:
        process.start()
        child.close()
        try:
            for i in (2, 10814):
                arr = _sample(i)
                slot.write(i, arr)
                arr.fill(0)
                parent.send(i)
                assert parent.poll(30)
                assert parent.recv() == i
            process.join(30)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.terminate()
                process.join(10)
            process.close()


@pytest.mark.parametrize(
    "shape", [(4, 5), (0, 5, 3), (1, -2, 3), (1.0, 3, 3), (True, 4, 3), (4, 5, 4)]
)
def test_invalid_shape_rejected_before_allocation(shape):
    with pytest.raises(ValueError, match="shape"):
        SharedFrame(mp.get_context("spawn"), shape)


@pytest.mark.parametrize("bad_index", [-1, 2**63, True, 3.0, "3", None])
def test_invalid_index_does_not_consume_or_publish(slot, bad_index):
    arr = np.zeros((4, 5, 3), np.uint8)
    with pytest.raises(ValueError, match="index"):
        slot.write(bad_index, arr)
    slot.write(0, arr)
    with pytest.raises(ValueError, match="index"):
        slot.read(bad_index)
    assert np.array_equal(slot.read(0), arr)


@pytest.mark.parametrize(
    "arr",
    [
        None,
        bytes(60),
        np.zeros((4, 5, 3)),
        np.zeros((5, 4, 3), np.uint8),
        np.zeros((4, 5), np.uint8),
    ],
)
def test_bad_pixels_never_publish(slot, arr):
    with pytest.raises(ValueError, match="uint8 BGR"):
        slot.write(1, arr)
    with pytest.raises(RuntimeError, match="no unread"):
        slot.read(1)


def test_indices_acknowledgement_and_noncontiguous_pixels(slot):
    first = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)[:, ::-1]
    second = np.zeros_like(first)
    assert not first.flags.c_contiguous
    slot.write(70, first)
    with pytest.raises(RuntimeError, match="has not been read"):
        slot.write(71, second)
    with pytest.raises(RuntimeError, match="expected frame 71, found 70"):
        slot.read(71)
    snapshot = slot.read(70)
    with pytest.raises(RuntimeError, match="no unread"):
        slot.read(70)
    for stale in (70, 69):
        with pytest.raises(ValueError, match="strictly increase"):
            slot.write(stale, second)
    last = 2**63 - 1
    slot.write(last, second)
    assert np.array_equal(slot.read(last), second)
    assert np.array_equal(snapshot, first)


def test_busy_slot_fails_without_waiting_for_peer(slot):
    arr = np.zeros((4, 5, 3), np.uint8)
    with slot._lock:
        with pytest.raises(RuntimeError, match="concurrent"):
            slot.write(3, arr)
        with pytest.raises(RuntimeError, match="concurrent"):
            slot.read(3)
    slot.write(3, arr)
    assert np.array_equal(slot.read(3), arr)
