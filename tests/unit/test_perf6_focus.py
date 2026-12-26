"""Only simulated Windows, cyclic GC and load workers are used in this suite."""

import json
import os
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from scripts import perf6_focus as focus


@pytest.fixture
def lab(tmp_path, monkeypatch):
    for name in ("ai-run.yaml", "timings.jsonl"):
        (tmp_path / name).touch()

    state = SimpleNamespace(
        folder=tmp_path,
        log=[],
        kernel=Mock(),
        collector=Mock(callbacks=[]),
        mask=0xFF000,
        system=0xFFFFF,
        plan=dict(parent=os.getpid(), pid=os.getpid() + 1, cores=6, mask="0xfff", threads=12),
        cores=[3 << (2 * j) for j in range(10)],
    )
    state.report = lambda: json.loads((tmp_path / "focus.json").read_bytes())

    def fake_load(folder, stack, **params):
        assert folder == tmp_path.resolve()
        state.log.append("load")
        stack.callback(state.log.append, "stop")
        return state.plan

    def mask(handle, process, system):
        assert handle == 99
        process._obj.value, system._obj.value = state.mask, state.system
        return True

    def schedule(handle, priority):
        assert handle == 99 and priority in (0x20, 0x8000)
        state.log.append(priority)
        return True

    monkeypatch.setattr(focus, "platform", "win32")
    monkeypatch.setattr(focus, "gc", state.collector)
    monkeypatch.setattr(focus.affinity, "_system_cores", lambda kernel: state.cores)
    monkeypatch.setattr(focus.sustained, "start", Mock(side_effect=fake_load))
    monkeypatch.setattr(focus.ctypes, "WinDLL", Mock(return_value=state.kernel), raising=False)
    monkeypatch.setattr(focus.ctypes, "get_last_error", lambda: 5, raising=False)
    monkeypatch.setattr(focus.ctypes, "WinError", lambda n: OSError(n, "denied"), raising=False)
    state.kernel.GetCurrentProcess.return_value = 99
    state.kernel.GetProcessAffinityMask.side_effect = mask
    state.kernel.GetPriorityClass.side_effect = [0x20, 0x8000, 0x20]
    state.kernel.SetPriorityClass.side_effect = schedule
    state.collector.isenabled.return_value = True
    state.collector.get_freeze_count.side_effect = [0, 801, 0]
    state.collector.freeze.side_effect = lambda: state.log.append("freeze")
    state.collector.unfreeze.side_effect = lambda: state.log.append("thaw")
    return state


@pytest.mark.parametrize("cores", [5, 6])
def test_only_the_fast_parent_is_scoped_and_audited(lab, cores, monkeypatch):
    if cores == 5:
        lab.mask = 0xFFC00
        lab.plan.update(mask="0x3ff", threads=10, cores=5)
    original = lab.plan.copy()
    times = [1, 2, 99, 100, 20_000_100, 21_000_000]
    monkeypatch.setattr(focus, "time", SimpleNamespace(perf_counter_ns=Mock(side_effect=times)))
    with ExitStack() as stack:
        plan = focus.start(lab.folder, stack, cores=cores, duty=0.9)
        assert lab.log == ["load", 0x8000, "freeze"]
        assert focus.sustained.start.call_args.kwargs == dict(cores=cores, duty=0.9)
        assert plan is lab.plan and lab.plan == original
        (observer,) = lab.collector.callbacks
        for generation in (0, 2):
            observer("start", {"generation": generation})
            observer("stop", {"generation": generation})
    assert lab.log == ["load", 0x8000, "freeze", "thaw", 0x20, "stop"]
    assert not lab.collector.callbacks
    lab.collector.disable.assert_not_called()
    lab.kernel.SetProcessAffinityMask.assert_not_called()
    record = lab.report()
    assert record["fast_pid"] == os.getpid() and record["load_pid"] == lab.plan["pid"]
    assert record["fast_mask"] == hex(lab.mask)
    assert record["frozen_objects"] == 801 and record["priority_class"] == 0x8000
    assert record["gc_count"] == 2 and record["gc_long_count"] == 1
    assert record["gc_max_ns"] == 20_000_000
    assert record["pauses"] == [dict(start_ns=100, duration_ns=20_000_000, generation=2)]
    assert record["active_verified"] and record["normal_restored"] and record["gc_restored"]
    assert record["complete"]


def test_replay_error_restores_state_and_keeps_existing_callbacks(lab):
    previous = Mock()
    lab.collector.callbacks.append(previous)
    with pytest.raises(ValueError, match="interrupted"), ExitStack() as stack:
        focus.start(lab.folder, stack)
        raise ValueError("interrupted")
    assert lab.collector.callbacks == [previous]
    assert lab.log[-3:] == ["thaw", 0x20, "stop"]
    record = lab.report()
    assert record["normal_restored"] and record["gc_restored"]
    assert record["active_verified"] and not record["complete"]


@pytest.mark.parametrize(
    "changed",
    [
        dict(parent=-1),
        dict(pid=os.getpid()),
        dict(pid=0),
        dict(cores=5),
        dict(threads=10),
        dict(mask="0xff000"),
        dict(mask="0x3ff"),
    ],
)
def test_pressure_plan_must_match_this_partition(lab, changed):
    lab.plan.update(changed)
    with pytest.raises(RuntimeError, match="partition"), ExitStack() as stack:
        focus.start(lab.folder, stack)
    assert lab.log == ["load", "stop"]
    lab.kernel.SetPriorityClass.assert_not_called()
    lab.collector.freeze.assert_not_called()


@pytest.mark.parametrize("reason", ["shared", "system", "count", "smt", "off", "frozen", "class"])
def test_reject_unsafe_setup_before_changing_any_settings(lab, reason):
    if reason == "shared":
        lab.mask = lab.system
    elif reason == "system":
        lab.system = 0xFFFF
    elif reason == "count":
        lab.cores.pop()
    elif reason == "smt":
        lab.cores[0] = 1
    elif reason == "off":
        lab.collector.isenabled.return_value = False
    elif reason == "frozen":
        lab.collector.get_freeze_count.side_effect = [1]
    elif reason == "class":
        lab.kernel.GetPriorityClass.side_effect = [0x8000]
    with pytest.raises(RuntimeError), ExitStack() as stack:
        focus.start(lab.folder, stack)
    lab.kernel.SetPriorityClass.assert_not_called()
    lab.collector.freeze.assert_not_called()
    lab.collector.unfreeze.assert_not_called()
    assert lab.log == ["load", "stop"]


@pytest.mark.parametrize("bad", ["win", "bits", "tag", "exists", "cores", "thread"])
def test_reject_before_starting_load(lab, monkeypatch, bad):
    if bad == "win":
        monkeypatch.setattr(focus, "platform", "linux")
    elif bad == "bits":
        monkeypatch.setattr(focus.ctypes, "sizeof", lambda cls: 4)
    elif bad == "tag":
        (lab.folder / "ai-run.yaml").unlink()
    elif bad == "exists":
        (lab.folder / "focus.json").write_text("old")
    elif bad == "thread":
        monkeypatch.setattr(focus, "threading", Mock())
    with pytest.raises((ValueError, RuntimeError, FileExistsError)), ExitStack() as stack:
        focus.start(lab.folder, stack, cores=4 if bad == "cores" else 6)
    focus.sustained.start.assert_not_called()
    lab.kernel.SetPriorityClass.assert_not_called()


def test_failed_elevation_never_freezes(lab):
    lab.kernel.SetPriorityClass.side_effect = [False]
    with pytest.raises(OSError), ExitStack() as stack:
        focus.start(lab.folder, stack)
    assert lab.log == ["load", "stop"]
    lab.collector.freeze.assert_not_called()


def test_elevation_readback_failure_rolls_back(lab):
    lab.kernel.GetPriorityClass.side_effect = [0x20, 0x20, 0x20]
    with pytest.raises(RuntimeError, match="did not take effect"), ExitStack() as stack:
        focus.start(lab.folder, stack)
    assert lab.kernel.SetPriorityClass.call_args_list == [call(99, 0x8000), call(99, 0x20)]
    assert lab.report()["normal_restored"]
    assert lab.log[-1] == "stop"


@pytest.mark.parametrize("bad", ["freeze", "empty", "thaw", "restore", "verify"])
def test_later_failure_cannot_skip_remaining_cleanup(lab, bad):
    if bad == "freeze":
        lab.collector.freeze.side_effect = RuntimeError("failed")
        lab.collector.get_freeze_count.side_effect = [0, 0]
    elif bad == "empty":
        lab.collector.get_freeze_count.side_effect = [0, 0, 0]
    elif bad == "thaw":
        lab.collector.unfreeze.side_effect = RuntimeError("failed")
    elif bad == "restore":
        lab.kernel.SetPriorityClass.side_effect = [True, False]
    elif bad == "verify":
        lab.kernel.GetPriorityClass.side_effect = [0x20, 0x8000, 0x8000]
    with pytest.raises((OSError, RuntimeError)), ExitStack() as stack:
        focus.start(lab.folder, stack)
    lab.collector.unfreeze.assert_called_once()
    lab.kernel.SetPriorityClass.assert_called_with(99, 0x20)
    assert lab.log[-1] == "stop"
    assert not lab.report()["complete"]
    assert not lab.collector.callbacks
