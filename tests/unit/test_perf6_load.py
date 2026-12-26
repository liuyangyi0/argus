"""Exercise PERF6 worker scheduling and cleanup without creating real CPU load."""

import io
import json
import subprocess
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import perf6_load as load


@pytest.mark.parametrize(
    "cores,duty,period",
    [
        (0, 1, 1),
        (True, 1, 1),
        (64, 1, 1),
        (1, True, 1),
        (1, 0, 1),
        (1, 1.01, 1),
        (1, float("nan"), 1),
        (1, 1, False),
        (1, 1, float("inf")),
        (1, 1, -1),
        (1, 1, 481),
        (1, 1, 1e-10),
        (1, 0.99, 1e-9),
    ],
)
def test_bad_plans_fail_before_opening_files(tmp_path, cores, duty, period):
    with ExitStack() as stack, pytest.raises(ValueError):
        load.start(tmp_path, stack, cores=cores, duty=duty, period_s=period)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("elapsed", [0, 999_999_999, 1_000_000_000, 479_999_999_999])
def test_full_load_never_sleeps(elapsed):
    assert load._idle_ns(elapsed, *load._schedule(6, 1, 1)) == 0


def test_pulses_are_phase_locked_even_after_skipped_periods():
    plan = load._schedule(5, 0.85, 2)
    assert plan == (2_000_000_000, 1_700_000_000)
    for period in (0, 11, 238):
        start = period * plan[0]
        assert load._idle_ns(start + plan[1] - 1, *plan) == 0
        assert load._idle_ns(start + plan[1], *plan) == 300_000_000
        assert load._idle_ns(start + plan[0] - 1, *plan) == 1
        assert load._idle_ns(start + plan[0], *plan) == 0


def _simulate(monkeypatch, tmp_path, *, status=None, changes=None):
    proc = Mock(stdin=io.BytesIO())
    proc.wait.return_value = 0
    proc.poll.return_value = status
    hidden = 0x08000000
    monkeypatch.setattr(load.subprocess, "CREATE_NO_WINDOW", hidden, raising=False)
    monkeypatch.setattr(load.time, "sleep", Mock())

    def launch(args, *, stdin, stdout, creationflags):
        assert creationflags == hidden and stdin == subprocess.PIPE
        assert args[4:] == [str(tmp_path.resolve()), str(load.os.getpid()), "6", "1.0", "1.0"]
        plan = dict(parent=load.os.getpid(), threads=12, busy_ns=load._NS, period_ns=load._NS)
        plan.update(changes or {})
        (tmp_path / "stress-plan.json").write_text(json.dumps(plan))
        stdout.write(b'{"sec":1.001,"cpu":8.1}\n')
        return proc

    monkeypatch.setattr(load.subprocess, "Popen", launch)
    return proc


def test_parent_keeps_telemetry_and_stops_child_on_replay_error(tmp_path, monkeypatch):
    proc = _simulate(monkeypatch, tmp_path)
    with pytest.raises(LookupError), ExitStack() as stack:
        plan = load.start(tmp_path, stack)
        assert plan["threads"] == 12
        assert not proc.stdin.closed
        load.time.sleep.assert_called_once_with(0.7)
        raise LookupError
    proc.wait.assert_called_once_with(timeout=15)
    assert proc.stdin.closed
    assert json.loads((tmp_path / "stress.jsonl").read_bytes()) == {"sec": 1.001, "cpu": 8.1}


@pytest.mark.parametrize(
    "plan", [{"parent": 0}, {"threads": 10}, {"busy_ns": 0}, {"period_ns": 800}]
)
def test_bad_readback_stops_child_immediately(tmp_path, monkeypatch, plan):
    proc = _simulate(monkeypatch, tmp_path, changes=plan)
    with ExitStack() as stack:
        with pytest.raises(RuntimeError, match="schedule"):
            load.start(tmp_path, stack)
        assert proc.stdin.closed


def test_exit_during_startup_is_not_reported_as_a_success(tmp_path, monkeypatch):
    proc = _simulate(monkeypatch, tmp_path, status=0)
    with ExitStack() as stack, pytest.raises(RuntimeError, match="during setup"):
        load.start(tmp_path, stack)
    assert proc.stdin.closed


def test_exit_after_warmup_is_reported(tmp_path, monkeypatch):
    proc = _simulate(monkeypatch, tmp_path)
    proc.wait.return_value = 1
    with pytest.raises(RuntimeError, match="exit code 1"), ExitStack() as stack:
        load.start(tmp_path, stack)


def test_refuse_overwriting_existing_logs(tmp_path, monkeypatch):
    proc = _simulate(monkeypatch, tmp_path)
    with ExitStack() as stack:
        load.start(tmp_path, stack)
    with ExitStack() as stack, pytest.raises(FileExistsError):
        load.start(tmp_path, stack)
    proc.wait.assert_called_once()


def test_terminate_unresponsive_child():
    proc = Mock(stdin=io.BytesIO())
    proc.wait.side_effect = [subprocess.TimeoutExpired("load", 15), 1]
    with pytest.raises(subprocess.TimeoutExpired):
        load._finish(proc)
    proc.terminate.assert_called_once()
    assert proc.stdin.closed


def test_parent_eof_stops_work(monkeypatch):
    monkeypatch.setattr(load.sys, "stdin", SimpleNamespace(fileno=lambda: 17))
    read = Mock(return_value=b"")
    monkeypatch.setattr(load.os, "read", read)
    stop = load.threading.Event()
    load._watch_input(stop)
    read.assert_called_once_with(17, 1)
    assert stop.is_set()


def test_windows_parent_handle_is_closed_after_death(monkeypatch):
    kernel = Mock()
    kernel.OpenProcess.return_value = 713
    kernel.WaitForSingleObject.side_effect = [258, 0]
    monkeypatch.setattr(load.ctypes, "WinDLL", Mock(return_value=kernel), raising=False)
    with load._parent_process(42) as alive:
        assert alive()
        assert not alive()
    kernel.OpenProcess.assert_called_once_with(0x00100000, False, 42)
    kernel.CloseHandle.assert_called_once_with(713)


def test_wrong_cpu_topology_stops_before_starting_threads(tmp_path, monkeypatch):
    pin = Mock(return_value=0x3FF)
    monkeypatch.setattr(load, "pin_role", pin)
    with pytest.raises(RuntimeError, match="logical CPUs"):
        load._run(tmp_path, 1, 6, 1, 1, lambda: True)
    pin.assert_called_once_with("load", 6)
