"""Exercise PERF5 scheduling and rollback without calling any Win32 API."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, call

import pytest

from scripts import perf5_priority as priority


@pytest.fixture
def kernel(monkeypatch):
    api = Mock()
    api.GetCurrentThread.return_value = 0xFFFFFFFFFFFFFFFE
    monkeypatch.setattr(priority, "platform", "win32")
    loader = Mock(return_value=api)
    monkeypatch.setattr(priority.ctypes, "WinDLL", loader, raising=False)
    monkeypatch.setattr(priority.ctypes, "get_last_error", lambda: 5, raising=False)
    monkeypatch.setattr(priority.ctypes, "WinError", lambda n: OSError(n, "denied"), raising=False)
    return api


def test_only_the_current_thread_changes_and_negative_priority_is_restored(kernel):
    h = kernel.GetCurrentThread.return_value
    kernel.GetThreadPriority.side_effect = [-1, 1, -1]
    with priority.fast_priority():
        kernel.SetThreadPriority.assert_called_once_with(h, 1)
    assert kernel.mock_calls == [
        call.GetCurrentThread(),
        call.GetThreadPriority(h),
        call.SetThreadPriority(h, 1),
        call.GetThreadPriority(h),
        call.SetThreadPriority(h, -1),
        call.GetThreadPriority(h),
    ]


def test_rapid_preserves_signature_and_nested_use_does_not_stack(kernel):
    kernel.GetThreadPriority.side_effect = [0, 1, 1, 0]

    @priority.rapid
    def consume(frame, *, ts):
        with priority.fast_priority():
            return frame, ts

    assert consume.__name__ == "consume"
    assert consume(20, ts=0.5) == (20, 0.5)
    assert kernel.SetThreadPriority.call_count == 2


def test_worker_failure_still_restores_priority(kernel):
    kernel.GetThreadPriority.side_effect = [0, 1, 0]

    @priority.rapid
    def fail():
        raise ValueError("detection failed")

    with pytest.raises(ValueError, match="detection failed"):
        fail()
    kernel.SetThreadPriority.assert_called_with(kernel.GetCurrentThread.return_value, 0)


@pytest.mark.parametrize(
    ("reads", "writes", "error", "expected"),
    [
        ([0x7FFFFFFF], [], OSError, []),
        ([0], [False], OSError, [1]),
        ([0, 0x7FFFFFFF, 0], [True, True], OSError, [1, 0]),
        ([0, -1, 0], [True, True], RuntimeError, [1, 0]),
    ],
)
def test_activation_failure_never_runs_detection(kernel, reads, writes, error, expected):
    kernel.GetThreadPriority.side_effect = reads
    kernel.SetThreadPriority.side_effect = writes
    with pytest.raises(error):
        with priority.fast_priority():
            pytest.fail("detection ran despite failed priority setup")
    assert [args[1] for args, _ in kernel.SetThreadPriority.call_args_list] == expected


@pytest.mark.parametrize(
    ("reads", "writes", "error"),
    [
        ([0, 1], [True, False], OSError),
        ([0, 1, 0x7FFFFFFF], [True, True], OSError),
        ([0, 1, 1], [True, True], RuntimeError),
    ],
)
def test_rollback_failure_is_visible(kernel, reads, writes, error):
    kernel.GetThreadPriority.side_effect = reads
    kernel.SetThreadPriority.side_effect = writes
    with pytest.raises(error):
        with priority.fast_priority():
            pass
    kernel.SetThreadPriority.assert_called_with(kernel.GetCurrentThread.return_value, 0)


def test_dedicated_pool_initializer_keeps_priority_until_worker_exit(kernel):
    kernel.GetThreadPriority.side_effect = [0, 1]
    with ThreadPoolExecutor(1, initializer=priority.dedicated_worker) as pool:
        assert pool.submit(lambda: kernel.SetThreadPriority.call_count).result() == 1
    kernel.SetThreadPriority.assert_called_once_with(kernel.GetCurrentThread.return_value, 1)


def test_dedicated_worker_failed_readback_rolls_back(kernel):
    kernel.GetThreadPriority.side_effect = [-1, 0, -1]
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(RuntimeError, match="did not take effect"):
            pool.submit(priority.dedicated_worker).result()
    kernel.SetThreadPriority.assert_called_with(kernel.GetCurrentThread.return_value, -1)


def test_main_thread_cannot_be_disposable(kernel):
    with pytest.raises(RuntimeError, match="disposable"):
        priority.dedicated_worker()
    kernel.GetCurrentThread.assert_not_called()


def test_non_windows_platform_is_rejected(monkeypatch, kernel):
    monkeypatch.setattr(priority, "platform", "linux")
    with pytest.raises(RuntimeError, match="requires Windows"):
        with priority.fast_priority():
            pytest.fail("unsupported platform")
    kernel.GetCurrentThread.assert_not_called()
