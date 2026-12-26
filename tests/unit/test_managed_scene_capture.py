"""Managed SceneGuard freshness, capture ordering and source lifecycles."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from argus.capture.manager import CameraManager
from argus.core.diagnostics import FrameDiagnostics
from test_task_execution import synthetic_frame
from test_task_execution_manager import scene_pipeline


@pytest.fixture
def live(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(
        "argus.core.pipeline.time", SimpleNamespace(monotonic=lambda: clock.now),
    )
    pipeline = scene_pipeline()
    pipeline._scene_quick_evidence = Mock(return_value=(0.99, 0.0))
    pipeline._frame_counter = 0
    return pipeline, clock


def _apply(pipeline, frame):
    pipeline._frame_counter += 1
    diag = FrameDiagnostics(frame.frame_number, frame.timestamp, "cam")
    _, usable = pipeline._apply_scene_guard(frame.frame, frame, diag)
    return usable, diag.stages[-1]


def _can_commit(pipeline, epoch=1):
    callback = Mock()
    result = pipeline.commit_managed_scene_guard_observation(
        ("session", epoch), "approved-scene", callback,
    )
    assert callback.call_count == int(result)
    return result


@pytest.mark.parametrize("timestamp,identity_time", [
    (80, 80), (108, 108), (99.9, 99.8), (100.0, float("nan")),
    (float("inf"), float("inf")), (True, True), (100.0, None),
])
def test_bad_capture_cannot_advance_guard_or_commit(live, timestamp, identity_time):
    pipeline, _ = live
    assert _apply(pipeline, synthetic_frame(1, 99.7))[0] and _can_commit(pipeline)
    frame = synthetic_frame(999, timestamp)
    frame.identity.capture_monotonic_ts = identity_time
    usable, stage = _apply(pipeline, frame)
    assert not usable and stage.skip_reason == "invalid_scene_capture"
    assert not _can_commit(pipeline)
    assert _apply(pipeline, synthetic_frame(2, 99.95))[0] and _can_commit(pipeline)
    assert pipeline._scene_guard.evaluate.call_count == 1
    pipeline._scene_guard.require_reconfirmation.assert_not_called()


@pytest.mark.parametrize("number,timestamp,decoder_index", [
    (10, 99.8, 20), (10, 99.9, 21), (9, 99.9, 21),
    (11, 99.8, 21), (11, 99.7, 21), (11, 99.9, 20), (11, 99.9, 19),
])
def test_repeated_or_regressed_positions_cannot_advance_recovery(live, number, timestamp, decoder_index):
    pipeline, _ = live
    pipeline._scene_guard_policy_recovery_required = True
    first = synthetic_frame(10, 99.8)
    first.identity.source_frame_index = 20
    assert not _apply(pipeline, first)[0]
    replay = synthetic_frame(number, timestamp)
    replay.identity.source_frame_index = decoder_index
    assert _apply(pipeline, replay)[1].skip_reason == "invalid_scene_capture"
    assert pipeline._scene_guard_policy_recovery_count == 1
    assert pipeline._scene_guard.evaluate.call_count == 1
    assert not _apply(pipeline, synthetic_frame(11, 99.9))[0]
    assert _apply(pipeline, synthetic_frame(12, 100))[0] and _can_commit(pipeline)


@pytest.mark.parametrize("decoder", [False, True])
def test_geometry_uses_capture_and_decoder_distance_without_recalibrating_small_gaps(live, decoder):
    pipeline, _ = live
    for count, index in enumerate((1, 3, 10, 60, 61, 181, 184), 1):
        frame = synthetic_frame(count if decoder else index, 99.0 + count / 10)
        if decoder:
            frame.identity.source_frame_index = index
        usable, stage = _apply(pipeline, frame)
        assert usable and _can_commit(pipeline)
        assert stage.metadata["checked"] == (index in (1, 61, 181))
    assert pipeline._scene_guard.evaluate.call_count == 3
    pipeline._scene_guard.require_reconfirmation.assert_not_called()


def test_sentinel_cannot_extend_lifetime_of_a_queued_geometry_frame(live):
    pipeline, clock = live
    assert _apply(pipeline, synthetic_frame(1, 99.2))[0]
    clock.now = 100.1
    assert not _apply(pipeline, synthetic_frame(2, 100.02))[1].metadata["checked"]
    assert _can_commit(pipeline)
    clock.now = 100.21
    assert pipeline.get_managed_scene_guard_observation()["reason_code"] == "SCENE_EVIDENCE_EXPIRED"
    assert not _can_commit(pipeline)
    assert _apply(pipeline, synthetic_frame(3, 100.20))[1].metadata["checked"]
    assert _can_commit(pipeline)


def test_manager_rechecks_capture_age_at_commit_and_recovers_on_fresh_geometry(live):
    pipeline, clock = live
    manager = CameraManager.__new__(CameraManager)
    source = SimpleNamespace(source_token=("session", 1))
    manager._lock = threading.RLock()
    manager._sources = {"cam": source}
    manager._pipelines = {"cam": pipeline}
    manager._threads = {"cam": SimpleNamespace(is_alive=lambda: True)}
    callback = Mock()
    assert _apply(pipeline, synthetic_frame(1, 99.1))[0]
    snapshot = manager.get_managed_scene_guard_status("cam", source=source)
    assert snapshot["usable"]
    clock.now = 100.11
    assert not manager.commit_managed_scene_if_current(
        "cam", source=source, profile_id=snapshot["profile_id"], callback=callback,
    )
    callback.assert_not_called()
    status = manager.get_managed_scene_guard_status("cam", source=source)
    assert not status["usable"] and status["reason_code"] == "SCENE_EVIDENCE_EXPIRED"
    assert _apply(pipeline, synthetic_frame(2, 100.1))[1].metadata["checked"]
    assert manager.commit_managed_scene_if_current(
        "cam", source=source, profile_id=snapshot["profile_id"], callback=callback,
    )
    callback.assert_called_once_with()


@pytest.mark.parametrize("field,value", [
    ("frame_index", 3), ("source_frame_index", -1),
    ("source_session_id", None), ("source_epoch", True),
])
def test_malformed_identity_cannot_claim_bound_capture(live, field, value):
    pipeline, _ = live
    frame = synthetic_frame(1, 99.9)
    setattr(frame.identity, field, value)
    assert _apply(pipeline, frame)[1].skip_reason == "invalid_scene_capture"
    pipeline._scene_guard.evaluate.assert_not_called()
    assert not _can_commit(pipeline)


def test_session_resume_keeps_replay_fence_and_new_epoch_needs_three_fresh_checks(live):
    pipeline, _ = live
    first = synthetic_frame(42, 99.4)
    assert _apply(pipeline, first)[0] and _can_commit(pipeline)
    pipeline._auxiliary_shutdown = False
    pipeline.reconfirm_task_session()
    assert not _can_commit(pipeline)
    assert _apply(pipeline, first)[1].skip_reason == "invalid_scene_capture"
    assert not _apply(pipeline, synthetic_frame(1, 99.6, epoch=2))[0]
    assert _apply(pipeline, synthetic_frame(43, 99.7))[1].skip_reason == "invalid_scene_capture"
    assert not _apply(pipeline, synthetic_frame(2, 99.8, epoch=2))[0]
    assert _apply(pipeline, synthetic_frame(3, 99.9, epoch=2))[0]
    assert not _can_commit(pipeline) and _can_commit(pipeline, epoch=2)
    assert pipeline._scene_guard.require_reconfirmation.call_count == 2


def test_standalone_media_clock_never_grants_managed_authority(live):
    pipeline, _ = live
    pipeline._capture_runtime_bound = False
    for number, timestamp in enumerate((10.0, 100.0, 200.0), 1):
        assert _apply(pipeline, synthetic_frame(number, timestamp))[0]
        assert not _can_commit(pipeline)
    assert pipeline._scene_guard_last_capture is None
    assert pipeline._scene_guard.evaluate.call_count == 1
