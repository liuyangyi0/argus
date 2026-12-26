"""Offline replay checks for deterministic slow scheduling under load."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from scripts.perf5_schedule import PtsScheduler


def _drain(scheduler):
    scheduler.close(drain_last=True)
    items = list(iter(scheduler.take, None))
    assert scheduler.take() is None
    stats = scheduler.stats()
    assert stats["closed"] and stats["pending"] == 0
    assert stats["taken"] == stats["selected"] + stats["drained_last"]
    assert stats["offered"] == stats["selected"] + stats["skipped"] + stats["overflow"]
    assert json.loads(json.dumps(stats, allow_nan=False)) == stats
    return items


@pytest.mark.parametrize("consume_immediately", [True, False])
@pytest.mark.parametrize("skip_initial", [True, False])
def test_first_eligible_frame_per_interval_is_independent_of_consumer(
    consume_immediately, skip_initial,
):
    s = PtsScheduler(capacity=4, skip_initial=skip_initial)
    actual = []
    # Nonuniform PTS, with the frames at exactly 2 and 4 seconds ineligible.
    for i, ts in [(2, .033), (3, .05), (123, 2.05), (124, 2.066),
                  (241, 4.017), (360, 6.0), (362, 6.033)]:
        if s.offer(i, ts, object()) and consume_immediately:
            actual.append(s.take())
    actual.extend(_drain(s))
    assert [r[0] for r in actual] == ([] if skip_initial else [2]) + [123, 241, 360, 362]
    assert s.stats()["missing_ticks"] == s.stats()["overflow"] == 0
    assert s.stats()["drained_last"] == 1


def test_decimal_boundaries_and_sparse_source_do_not_trigger_catchup():
    s = PtsScheduler(period_s=.1, capacity=3)
    assert s.offer(20, .099999999, None)
    assert s.offer(21, .1, None)
    assert s.offer(32, .3, None)
    assert not s.offer(33, .301, None)
    assert s.stats()["missing_ticks"] == 1
    assert [item[0] for item in _drain(s)] == [20, 21, 32, 33]


def test_saturated_consumer_never_blocks_or_overwrites_pending_samples():
    s = PtsScheduler(capacity=1)
    assert s.offer(0, 0, "first")
    assert not s.offer(120, 2, "overflow")
    assert s.take() == (0, 0, "first")
    # A later frame in the same tick cannot enter just because the slot freed.
    assert not s.offer(121, 2.01, "late")
    assert s.offer(240, 4, "second")
    assert not s.offer(360, 6, "tail")
    assert _drain(s) == [(240, 4, "second"), (360, 6, "tail")]
    assert s.stats()["overflow"] == 2
    assert s.stats()["peak_pending"] == 2
    assert s.stats()["drained_last"] == 1


def test_eof_never_duplicates_an_already_admitted_frame():
    s = PtsScheduler()
    payload = object()
    assert s.offer(8, .1, payload)
    assert s.take()[2] is payload
    assert _drain(s) == []
    assert s.stats()["drained_last"] == 0
    s.close(drain_last=True)
    with pytest.raises(RuntimeError, match="closed"):
        s.offer(9, .2, payload)


def test_eof_drain_is_explicit_even_on_short_stream():
    s = PtsScheduler(skip_initial=True)
    assert not s.offer(8, .1, "skipped")
    s.close()
    assert _drain(s) == []
    assert s.stats()["drained_last"] == 0
    s = PtsScheduler(skip_initial=True)
    assert not s.offer(8, .1, "last")
    assert _drain(s) == [(8, .1, "last")]
    assert _drain(PtsScheduler()) == []


def test_consumer_wakes_on_admission_and_close():
    s = PtsScheduler()
    started = Event()

    def read():
        started.set()
        return s.take()

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            first = pool.submit(read)
            assert started.wait(2)
            assert s.offer(2, .033, "frame")
            assert first.result(timeout=2) == (2, .033, "frame")
            started.clear()
            eof = pool.submit(read)
            assert started.wait(2)
            s.close()
            assert eof.result(timeout=2) is None
        finally:
            s.close()


@pytest.mark.parametrize("bad", [0, -1, True, 1e-12, float("nan"), float("inf"), "1"])
def test_period_must_be_positive_and_finite(bad):
    with pytest.raises(ValueError):
        PtsScheduler(period_s=bad)


@pytest.mark.parametrize("kwargs", [{"capacity": False}, {"capacity": 0}, {"capacity": 1.5},
                                    {"skip_initial": 1}])
def test_config_types(kwargs):
    with pytest.raises(ValueError):
        PtsScheduler(**kwargs)


@pytest.mark.parametrize("index,pts", [(0, .1), (1, .1), (True, .1), (2, 0), (2, -.01),
                                       (2, float("nan")), (2, float("inf")), (2, True)])
def test_invalid_input_does_not_mutate_scheduler(index, pts):
    s = PtsScheduler()
    assert s.offer(1, 0, object())
    before = s.stats()
    with pytest.raises(ValueError):
        s.offer(index, pts, object())
    assert s.stats() == before
