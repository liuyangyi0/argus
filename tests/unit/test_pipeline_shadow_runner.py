"""Tests for DetectionPipeline shadow-runner integration."""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from argus.core.pipeline import DetectionPipeline, PipelineStats


def _shutdown_pipeline():
    pipeline = DetectionPipeline.__new__(DetectionPipeline)
    pipeline._camera = MagicMock()
    pipeline._shutdown_lock = threading.Lock()
    pipeline._scene_processing_lock = threading.RLock()
    pipeline._auxiliary_retired = {}
    pipeline._auxiliary_errors = {}
    pipeline._auxiliary_load_blocked = set()
    pipeline._detection_shadow = MagicMock()
    pipeline._shadow_runner = MagicMock()
    pipeline.camera_config = SimpleNamespace(camera_id="cam-01")
    pipeline.stats = PipelineStats()
    return pipeline


def test_shutdown_flushes_shadow_runner():
    pipeline = _shutdown_pipeline()
    shadow_runner = pipeline._shadow_runner
    pipeline.shutdown()

    pipeline._detection_shadow.reset.assert_called_once_with()
    pipeline._detection_shadow.bind.assert_called_once_with(None, None)
    pipeline._camera.stop.assert_called_once_with()
    shadow_runner.flush.assert_called_once_with()
    assert pipeline._shadow_runner is None


def test_shutdown_continues_when_shadow_flush_fails():
    pipeline = _shutdown_pipeline()
    shadow_runner = pipeline._shadow_runner
    shadow_runner.flush.side_effect = RuntimeError("flush failed")

    with pytest.raises(RuntimeError, match="shadow flush failed: flush failed"):
        pipeline.shutdown()

    pipeline._detection_shadow.bind.assert_called_once_with(None, None)
    assert pipeline._shadow_runner is shadow_runner
    pipeline._camera.stop.assert_called_once_with()
    shadow_runner.flush.assert_called_once_with()


def test_set_shadow_runner_replaces_and_flushes_old_runner():
    pipeline = DetectionPipeline.__new__(DetectionPipeline)
    pipeline.camera_config = SimpleNamespace(camera_id="cam-01")
    old_runner = MagicMock()
    old_runner.shadow_version_id = "shadow-v1"
    new_runner = MagicMock()
    new_runner.shadow_version_id = "shadow-v2"
    pipeline._shadow_runner = old_runner

    state = pipeline.set_shadow_runner(new_runner)

    assert state["shadow_attached"] is True
    assert state["shadow_detached"] is False
    assert state["shadow_previous_version"] == "shadow-v1"
    assert state["shadow_model_version"] == "shadow-v2"
    assert pipeline.get_shadow_runner_version() == "shadow-v2"
    old_runner.flush.assert_called_once_with()


def test_set_shadow_runner_removes_and_flushes_old_runner():
    pipeline = DetectionPipeline.__new__(DetectionPipeline)
    pipeline.camera_config = SimpleNamespace(camera_id="cam-01")
    old_runner = MagicMock()
    old_runner.shadow_version_id = "shadow-v1"
    pipeline._shadow_runner = old_runner

    state = pipeline.set_shadow_runner(None)

    assert state["shadow_attached"] is False
    assert state["shadow_detached"] is True
    assert state["shadow_previous_version"] == "shadow-v1"
    assert state["shadow_model_version"] is None
    assert pipeline.get_shadow_runner_version() is None
    old_runner.flush.assert_called_once_with()
