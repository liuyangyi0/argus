"""Startup-only alignment reuse at the real scene reset boundary."""

from copy import copy
from unittest.mock import Mock

import numpy as np
import pytest

from argus.core.pipeline import DetectionPipeline
from argus.preprocessing.alignment import PhaseCorrelator
from scripts import perf5_reference


def _pipeline():
    fast = DetectionPipeline.__new__(DetectionPipeline)
    fast._scene_guard_reference_frame = np.random.default_rng(55).integers(
        0, 256, size=(128, 256, 3), dtype=np.uint8,
    )
    fast._scene_guard_reference_edges = object()
    fast._scene_guard_reference_sha256 = "a" * 64
    fast._scene_guard_last_usable = False
    fast._incident_associations = {"old": 123}
    fast._fast_motion = Mock()
    fast._aligner = PhaseCorrelator()
    fast._aligner.set_reference(fast._scene_guard_reference_frame, pinned=True, now=-1)
    return fast


def test_queued_alignment_survives_calibration_only_and_every_reset_runs():
    fast = _pipeline()
    perf5_reference.install(fast)
    snapshot = copy(fast._aligner)
    gray = np.roll(fast._scene_guard_reference_frame[:, :, 0], 1, axis=1)
    queued, shift = snapshot.align(gray)
    fast._scene_guard_last_usable = True
    fast._reset_scene_sensitive_state()
    aligner = fast._aligner
    assert fast._incident_associations == {}
    fast._fast_motion.reset.assert_called_once_with()
    assert fast._candidate_model_evidence_epoch == 1
    assert aligner._ref_timestamp > snapshot._ref_timestamp
    assert aligner._hanning is not snapshot._hanning
    assert aligner._reference_pinned and aligner._ref_small is snapshot._ref_small
    actual, new_shift = aligner.align(gray)
    np.testing.assert_array_equal(actual, queued)
    assert new_shift == shift
    fast._reset_scene_sensitive_state()
    assert aligner._ref_small is not snapshot._ref_small
    assert fast._candidate_model_evidence_epoch == 2


@pytest.mark.parametrize("change", [
    "not_released", "aligner", "before_pin", "frame", "edges", "hash", "config",
    "before_small", "before_window", "changed_frame_pixels", "after_pin", "after_window",
    "after_small", "shape", "dtype", "after_frame", "removed", "after_hash", "signed_zero",
])
def test_any_invalidated_input_keeps_new_reset_result(change):
    fast = _pipeline()
    old = fast._aligner._ref_small
    original = fast._reset_scene_sensitive_state
    outcome = object()
    rebuilt = []

    def reset():
        original()
        a = fast._aligner
        if change == "after_pin":
            a._reference_pinned = False
        if change == "after_window":
            a._hanning[0, 0] += 1
        if change == "after_small":
            a._ref_small[0, 0] += 1
        if change == "signed_zero":
            a._hanning[0, 0] = -0.0
        if change == "shape":
            a._ref_small = a._ref_small.T.copy()
        if change == "dtype":
            a._ref_small = a._ref_small.astype(np.float64)
        if change == "after_frame":
            fast._scene_guard_reference_frame = fast._scene_guard_reference_frame.copy()
        if change == "after_hash":
            fast._scene_guard_reference_sha256 = "b" * 64
        rebuilt.append(a._ref_small)
        return outcome

    fast._reset_scene_sensitive_state = reset
    perf5_reference.install(fast)
    fast._scene_guard_last_usable = change != "not_released"
    if change == "aligner":
        fast._aligner = copy(fast._aligner)
    if change == "before_pin":
        fast._aligner._reference_pinned = False
    if change == "before_small":
        fast._aligner._ref_small = old.copy()
    if change == "before_window":
        fast._aligner._hanning = fast._aligner._hanning.copy()
    if change == "frame":
        fast._scene_guard_reference_frame = fast._scene_guard_reference_frame.copy()
    if change == "removed":
        fast._scene_guard_reference_frame = None
    if change == "edges":
        fast._scene_guard_reference_edges = object()
    if change == "hash":
        fast._scene_guard_reference_sha256 = "c" * 64
    if change == "config":
        fast._aligner.max_shift_px += 1
    if change == "changed_frame_pixels":
        fast._scene_guard_reference_frame.fill(0)
    assert fast._reset_scene_sensitive_state() is outcome
    assert fast._aligner._ref_small is rebuilt[0] and rebuilt[0] is not old
    assert fast._reset_scene_sensitive_state is reset


def test_error_propagates_without_rearming_or_reusing():
    fast = _pipeline()
    old = fast._aligner._ref_small
    original = fast._reset_scene_sensitive_state

    def fail():
        original()
        raise RuntimeError("reset failed")

    fast._reset_scene_sensitive_state = fail
    perf5_reference.install(fast)
    fast._scene_guard_last_usable = True
    with pytest.raises(RuntimeError, match="reset failed"):
        fast._reset_scene_sensitive_state()
    assert fast._aligner._ref_small is not old
    assert fast._reset_scene_sensitive_state is fail


@pytest.mark.parametrize("invalid", ["double", "unpinned", "late", "no_reference"])
def test_rejects_unsupported_installation(invalid):
    fast = _pipeline()
    if invalid == "double":
        perf5_reference.install(fast)
    if invalid == "unpinned":
        fast._aligner._reference_pinned = False
    if invalid == "late":
        fast._scene_guard_last_usable = True
    if invalid == "no_reference":
        fast._scene_guard_reference_frame = None
    with pytest.raises(ValueError, match="pinned"):
        perf5_reference.install(fast)
