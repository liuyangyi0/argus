"""Simulate the disposable AI/fast pair. No Windows setting or load is used."""

import json
import os
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from scripts import perf6_partition as part


@pytest.fixture
def lab(tmp_path, monkeypatch):
    state = SimpleNamespace(
        folder=tmp_path,
        ai=tmp_path / "ai-partition.json",
        fast=tmp_path / "partition.json",
        topology=[3 << (2 * i) for i in range(10)],
        kernel=Mock(),
        mask=0xFF000,
        system=0xFFFFF,
        priority=0x20,
        pid=os.getpid(),
        sequence=[],
    )
    state.plan = dict(parent=state.pid, pid=state.pid + 1, mask="0xfff")

    def read(handle, process, system):
        assert handle == 78
        process._obj.value = state.mask
        system._obj.value = state.system
        return True

    def write(handle, mask):
        assert handle == 78
        state.sequence.append(mask)
        state.mask = mask
        return True

    def leave():
        state.priority = 0x20
        state.sequence.append("normal")

    def focus(folder, stack, *, cores, duty):
        assert folder == state.folder and cores == 6 and duty == 1.0
        state.priority = 0x8000
        state.sequence.append("focus")
        stack.callback(leave)
        return state.plan

    def ai(done, **change):
        report = dict(
            camera_mask="0xff000",
            load_mask="0xfff",
            fast_mask="0x3f000",
            ai_mask="0xc0000",
            active_verified=True,
            restored=done,
            complete=done,
            priority_class=0x20,
            ai_pid=state.pid + 2,
        )
        state.ai.write_text(json.dumps(dict(report, **change)))

    state.save_ai = ai
    state.kernel.GetCurrentProcess.return_value = 78
    state.kernel.GetProcessAffinityMask.side_effect = read
    state.kernel.SetProcessAffinityMask.side_effect = write
    state.kernel.GetPriorityClass.side_effect = lambda h: state.priority
    monkeypatch.setattr(part.affinity, "_system_cores", lambda k: state.topology)
    monkeypatch.setattr(part.focus, "_kernel", lambda: state.kernel)
    monkeypatch.setattr(part.focus, "start", Mock(side_effect=focus))
    monkeypatch.setattr(part.ctypes, "get_last_error", lambda: 5, raising=False)
    monkeypatch.setattr(part.ctypes, "WinError", lambda n: OSError(n, "denied"), raising=False)
    return state


def test_ai_writes_ready_evidence_and_restores_for_cleanup(lab):
    with part.ai_role(6, folder=lab.folder) as mask:
        assert mask == lab.mask == 0xC0000
        active = json.loads(lab.ai.read_bytes())
        assert active["active_verified"] and not active["restored"] and not active["complete"]
        assert active["ai_mask"] == hex(mask) and active["ai_pid"] == lab.pid
    assert json.loads(lab.ai.read_bytes()) == dict(active, restored=True, complete=True)
    assert lab.sequence == [0xC0000, 0xFF000]
    lab.kernel.SetPriorityClass.assert_not_called()
    part.focus.start.assert_not_called()


def test_noncontiguous_physical_core_mapping(lab):
    lab.topology[-4:] = reversed(lab.topology[-4:])
    with part.ai_role(6) as mask:
        assert mask == 0x3000
    assert lab.mask == 0xFF000


def test_fast_release_precedes_normal_priority_and_records_both_pids(lab):
    lab.save_ai(False)
    with ExitStack() as stack:
        assert part.start(lab.folder, stack) is lab.plan
        assert lab.mask == 0x3F000
        assert lab.priority == 0x8000
        lab.save_ai(True)
    assert lab.sequence == ["focus", 0x3F000, 0xFF000, "normal"]
    result = json.loads(lab.fast.read_bytes())
    assert result["active_verified"] and result["restored"] and result["complete"]
    assert result["ai_restored"] and result["ai_pid"] == lab.pid + 2
    assert result["fast_pid"] == lab.pid and result["load_pid"] == lab.pid + 1
    assert result["fast_mask"] == "0x3f000" and result["ai_mask"] == "0xc0000"
    assert int(result["fast_mask"], 16) & int(result["ai_mask"], 16) == 0
    lab.kernel.SetPriorityClass.assert_not_called()


@pytest.mark.parametrize("role", ["ai", "fast"])
def test_replay_failure_restores_mask_even_if_ai_evidence_incomplete(lab, role):
    with pytest.raises(ValueError, match="interrupted"), ExitStack() as stack:
        if role == "ai":
            stack.enter_context(part.ai_role(6, folder=lab.folder))
        else:
            lab.save_ai(False)
            part.start(lab.folder, stack)
        raise ValueError("interrupted")
    result = json.loads(getattr(lab, role).read_bytes())
    assert result["restored"] and not result["complete"]
    assert lab.mask == 0xFF000 and lab.priority == 0x20


@pytest.mark.parametrize(
    "error", ["count", "smt", "overlap", "mask", "system", "priority", "cores"]
)
def test_unsafe_assignment_never_applied(lab, error):
    if error == "count":
        lab.topology.pop()
    elif error == "smt":
        lab.topology[0] = 1
    elif error == "overlap":
        lab.topology[0] = lab.topology[-1]
    elif error == "mask":
        lab.mask |= 3
    elif error == "system":
        lab.system = 0xFFFF
    elif error == "priority":
        lab.priority = 0x8000
    with pytest.raises((ValueError, RuntimeError)), part.ai_role(5 if error == "cores" else 6):
        pytest.fail("unsafe setup")
    lab.kernel.SetProcessAffinityMask.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        dict(ai_pid=os.getpid()),
        dict(ai_pid=os.getpid() + 1),
        dict(ai_mask="0x3f000"),
        dict(load_mask="0x3ff"),
        dict(active_verified=False),
        dict(priority_class=0x8000),
        dict(restored=True),
        dict(complete=True),
    ],
)
def test_unverified_ai_rejects_parent_replay(lab, change):
    lab.save_ai(False, **change)
    with pytest.raises(RuntimeError, match="AI process"), ExitStack() as stack:
        part.start(lab.folder, stack)
    assert lab.sequence == ["focus", "normal"]


@pytest.mark.parametrize(
    "change", [dict(ai_pid=1_000_000_000), dict(restored=False), dict(complete=False)]
)
def test_failed_ai_release_invalidates_run_but_masks_restore(lab, change):
    lab.save_ai(False)
    with pytest.raises(RuntimeError, match="AI process"), ExitStack() as stack:
        part.start(lab.folder, stack)
        lab.save_ai(True, **change)
    report = json.loads(lab.fast.read_bytes())
    assert report["restored"] and not report["complete"]
    assert lab.sequence[-2:] == [0xFF000, "normal"]


def test_fast_readback_mismatch_restores_original_mask(lab):
    lab.save_ai(False)
    lab.kernel.SetProcessAffinityMask.side_effect = [True, True]
    with pytest.raises(RuntimeError, match="fast mask"), ExitStack() as stack:
        part.start(lab.folder, stack)
    assert lab.kernel.SetProcessAffinityMask.call_args_list == [
        call(78, 0x3F000),
        call(78, 0xFF000),
    ]
    assert lab.priority == 0x20


def test_restoration_error_prevents_success_report(lab):
    lab.save_ai(False)
    with pytest.raises(OSError), ExitStack() as stack:
        part.start(lab.folder, stack)
        lab.kernel.SetProcessAffinityMask.side_effect = [False]
        lab.save_ai(True)
    report = json.loads(lab.fast.read_bytes())
    assert not report["restored"] and not report["complete"]
    assert lab.priority == 0x20
