"""Validate the opt-in pressure workload without creating an actual CPU load."""

import io
import json
import subprocess
import threading
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import perf6_load, perf6_sustained as load


def test_default_generator_is_still_separate():
    assert load.start is not perf6_load.start
    assert load.start.__kwdefaults__ == perf6_load.start.__kwdefaults__
    assert Path(perf6_load.start.__code__.co_filename).name == "perf6_load.py"


@pytest.mark.parametrize(
    "params",
    [{"cores": 0}, {"duty": False}, {"duty": 1.2}, {"period_s": 0}, {"period_s": 481}],
)
def test_invalid_plan_does_not_start(tmp_path, params):
    with pytest.raises(ValueError), ExitStack() as scope:
        load.start(tmp_path, scope, **params)
    assert not list(tmp_path.iterdir())


def test_worker_holds_busy_until_stop_and_writes_in_place(monkeypatch):
    stop = threading.Event()
    values = object()
    runs = []
    monkeypatch.setattr(load.time, "perf_counter_ns", lambda: 12)

    def kernel(data, *, out):
        assert data is values and out is values
        runs.append(1)
        if len(runs) == 4:
            stop.set()

    load._work(kernel, values, stop, 0, 12, 12)
    assert len(runs) == 4


def test_pulsed_duty_is_anchored_after_clock_jump(monkeypatch):
    stop = Mock()
    stop.is_set.side_effect = [False, False, True]
    kernel = Mock()
    times = iter([376, 450])
    monkeypatch.setattr(load.time, "perf_counter_ns", lambda: next(times))
    load._work(kernel, object(), stop, 50, 100, 25)
    stop.wait.assert_called_once_with(74 / 1e9)
    kernel.assert_called_once()


def test_worker_has_an_independent_480_second_limit(monkeypatch):
    kernel = Mock()
    monkeypatch.setattr(load.time, "perf_counter_ns", lambda: 480 * 10**9 + 1)
    load._work(kernel, object(), threading.Event(), 1, 10, 10)
    kernel.assert_not_called()


def test_logger_records_actual_cpu_without_inventing_missed_ticks(capsys, monkeypatch):
    stop = Mock()
    stop.wait.return_value = False
    stop.is_set.return_value = False
    alive = Mock(side_effect=[True, True, False])
    ns = load.base._NS
    times = iter([0, 3 * ns, 3 * ns, 4 * ns])
    monkeypatch.setattr(load.time, "perf_counter_ns", lambda: next(times))
    monkeypatch.setattr(load.time, "process_time", Mock(side_effect=[14.25, 17.5]))
    load._record(stop, 0, 1.5, alive)
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [
        {"sec": 3.0, "cpu": 12.75},
        {"sec": 4.0, "cpu": 16.0},
    ]
    assert [call.args[0] for call in stop.wait.call_args_list] == [1, 1]


def test_logger_rejects_timeout(monkeypatch):
    times = iter([479 * 10**9, 480 * 10**9])
    monkeypatch.setattr(load.time, "perf_counter_ns", lambda: next(times))
    stop = Mock()
    stop.wait.return_value = False
    stop.is_set.return_value = False
    with pytest.raises(TimeoutError, match="480"):
        load._record(stop, 0, 0, lambda: True)


def test_worker_uses_private_arrays_and_synchronized_phases(tmp_path, monkeypatch):
    pin = Mock(return_value=0xF)
    monkeypatch.setattr(load.base, "pin_role", pin)
    monkeypatch.setattr(load.base, "_watch_input", lambda stop: None)
    entries = []
    ready = threading.Barrier(5, timeout=5)

    def worker(kernel, values, stop, origin, period, busy):
        entries.append((kernel, values, origin, period, busy))
        ready.wait()

    monkeypatch.setattr(load, "_work", worker)
    monkeypatch.setattr(load, "_record", lambda *args: ready.wait())
    load._run(tmp_path, 123, 2, 0.75, 1.0, lambda: True)
    plan = json.loads((tmp_path / "stress-plan.json").read_bytes())
    pin.assert_called_once_with("load", 2)
    assert plan["threads"] == len(entries) == 4
    assert plan["mask"] == "0xf"
    assert plan["parent"] == 123 and plan["limit_s"] == 480
    assert plan["workload"] == "numpy-sin-f64" and plan["elements"] == 128 * 1024
    assert plan["busy_ns"] == 750_000_000
    assert len({values.ctypes.data for _, values, *_ in entries}) == 4
    for kernel, values, origin, period, busy in entries:
        assert kernel is np.sin
        assert values.dtype == np.float64 and values.flags.c_contiguous
        assert values.nbytes == 1024**2
        assert origin == plan["start_ns"]
        assert busy == plan["busy_ns"] and period == plan["period_ns"]


def test_wrong_cpu_mask_fails_before_start(tmp_path, monkeypatch):
    monkeypatch.setattr(load.base, "pin_role", lambda *args: 0x7FF)
    with pytest.raises(RuntimeError, match="logical CPUs"):
        load._run(tmp_path, 123, 6, 1.0, 1.0, lambda: True)
    assert not list(tmp_path.iterdir())


def test_parent_missing_after_setup_does_not_drive_load(tmp_path, monkeypatch):
    monkeypatch.setattr(load.base, "pin_role", lambda *args: 0b11)
    monkeypatch.setattr(load.base, "_watch_input", lambda stop: None)
    monkeypatch.setattr(load, "_record", Mock())
    with pytest.raises(RuntimeError, match="parent exited"):
        load._run(tmp_path, 123, 1, 1, 1, lambda: False)
    load._record.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bad_plan", [False, True])
def test_exclusive_child_process_teardown(tmp_path, monkeypatch, bad_plan):
    proc = Mock(stdin=io.BytesIO())
    proc.poll.return_value = None
    proc.wait.return_value = 0
    monkeypatch.setattr(load.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(load.time, "sleep", Mock())

    def launch(args, *, stdin, stdout, creationflags):
        assert args[3] == str(Path(load.__file__).resolve())
        assert args[4] == str(tmp_path.resolve())
        assert args[-3:] == ["6", "1.0", "1.0"]
        assert stdin == subprocess.PIPE and creationflags == 0x08000000
        plan = dict(
            workload="sqrt" if bad_plan else "numpy-sin-f64",
            elements=131072,
            parent=load.os.getpid(),
            threads=12,
            busy_ns=10**9,
            period_ns=10**9,
        )
        (tmp_path / "stress-plan.json").write_text(json.dumps(plan))
        stdout.write(b'{"sec":1.005,"cpu":7.25}\n')
        return proc

    monkeypatch.setattr(load.subprocess, "Popen", launch)
    with ExitStack() as stack:
        if bad_plan:
            with pytest.raises(RuntimeError, match="schedule"):
                load.start(tmp_path, stack)
            assert proc.stdin.closed
        else:
            assert load.start(tmp_path, stack)["threads"] == 12
            assert not proc.stdin.closed
            load.time.sleep.assert_called_once_with(0.7)
    assert proc.stdin.closed
    proc.wait.assert_called_once_with(timeout=15)
    assert json.loads((tmp_path / "stress.jsonl").read_bytes())["cpu"] == 7.25
