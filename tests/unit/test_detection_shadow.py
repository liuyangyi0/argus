"""Exercise the two observers at the boundary of the detector and diagnostics."""

import hashlib
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from argus.capture.camera import FrameData
from argus.config.loader import load_config
from argus.config.schema import DetectionShadowConfig, ReflectionReferenceConfig
from argus.core.detection_shadow import DetectionShadow
from argus.core.diagnostics import FrameDiagnostics
from argus.prefilter.fast_motion import FastMotionResult


def _diag():
    return FrameDiagnostics(frame_number=1, timestamp=0, camera_id="c")


def _pair(tmp_path):
    primary = np.full((50, 100, 3), 125, np.uint8)
    other = np.full_like(primary, 30)
    ok, image = cv2.imencode(".png", other)
    assert ok
    sha = hashlib.sha256(image).hexdigest()
    (tmp_path / f"{sha}.png").write_bytes(image.tobytes())
    pin = ReflectionReferenceConfig(scene_sha256="1" * 64, image_sha256=sha)
    subject = DetectionShadow(DetectionShadowConfig(
        trajectory=True, reflection=True, reflection_reference=pin,
    ), tmp_path)
    return subject, primary, other, pin


def _inspect(subject, frame, reason=""):
    d = _diag()
    subject.static(d, frame, [
        SimpleNamespace(track_id=8, observed_this_frame=True, bbox=(5, 7, 30, 25))
    ], reason=reason)
    assert d.candidate_records == [] and d.suppression_reason is None
    stage, = d.stages
    assert stage.stage_name == "reflection_shadow"
    assert stage.metadata["mode"] == "shadow"
    json.dumps(d.to_dict(), allow_nan=False)
    return stage.metadata


def test_explicit_enablement_and_missing_reference_is_not_a_rejection(tmp_path):
    cfg = load_config("configs/default.yaml").cameras[0].detection_shadow
    assert cfg.reflection and cfg.trajectory and cfg.reflection_reference is None
    subject = DetectionShadow(cfg, tmp_path)
    first = np.zeros((10, 10, 3), np.uint8)
    assert _inspect(subject, first)["state"] == "missing_scene_reference"
    subject.bind(first, "4" * 64)
    assert _inspect(subject, first)["state"] == "missing_alternate_reference"
    disabled = DetectionShadow(DetectionShadowConfig(), tmp_path)
    diag = _diag()
    disabled.static(diag, first, [])
    disabled.fast(diag, _frame(0), None)
    assert not diag.stages


def test_binding_is_frozen_and_cleared_on_replacement(tmp_path):
    subject, primary, other, pin = _pair(tmp_path)
    subject.bind(primary, pin.scene_sha256)
    data = _inspect(subject, other)
    assert data["reference_state"] == "ready"
    assert data["image_sha256"] == pin.image_sha256
    assert data["candidates"][0]["matches_background"]
    assert data["candidates"][0]["bbox"] == [5, 7, 35, 32]
    assert _inspect(subject, other, "global_change")["candidates"] == []
    # A file change cannot modify an installed pair mid-stream.
    (tmp_path / f"{pin.image_sha256}.png").write_bytes(b"other")
    assert _inspect(subject, other) == data
    subject.bind(primary, pin.scene_sha256)
    assert _inspect(subject, other)["state"] == "image_hash_mismatch"
    subject.bind(primary, "2" * 64)
    assert _inspect(subject, other)["state"] == "scene_reference_mismatch"
    subject.bind(None, None)
    assert _inspect(subject, other)["state"] == "missing_scene_reference"


def test_pinned_reference_cannot_be_overridden_by_a_different_replay(tmp_path):
    subject, primary, other, pin = _pair(tmp_path)
    subject.bind(primary, pin.scene_sha256, replay_image=other, replay_image_sha256="f" * 64)
    assert _inspect(subject, other)["state"] == "image_hash_mismatch"
    subject.bind(primary, pin.scene_sha256, replay_image=primary, replay_image_sha256=pin.image_sha256)
    assert _inspect(subject, other)["state"] == "invalid_alternate_reference"
    with pytest.raises(ValidationError):
        ReflectionReferenceConfig(scene_sha256="a" * 64, image_sha256="../untrusted.png")
    with pytest.raises(ValidationError):
        DetectionShadowConfig(trajectory=True, enforce=True)


def _frame(i, session="s"):
    return FrameData(
        frame=np.zeros((50, 300, 3), np.uint8), camera_id="c", timestamp=i / 60,
        frame_number=i, resolution=(300, 50),
        identity=SimpleNamespace(source_session_id=session),
    )


def _fast(subject, i, session="s", *, skip=False):
    x = i * 30
    d = _diag()
    result = FastMotionResult(review_candidates=[{
        "selected": False, "bbox": [x, 10, x+8, 18],
        "centroid": [x+4, 14], "confidence": 0.53,
    }])
    if skip:
        result = FastMotionResult(suppression_reason="global_motion")
    subject.fast(d, _frame(i, session), result)
    assert not d.candidate_records and d.suppression_reason is None
    stage, = d.stages
    assert stage.stage_name == "trajectory_shadow"
    return stage.metadata


def test_switch_and_detector_suppression_interrupt_trajectory(tmp_path):
    subject, *_ = _pair(tmp_path)
    assert not _fast(subject, 0)["proposals"]
    assert _fast(subject, 1)["proposals"][0]["kind"] == "adjacent"
    assert not _fast(subject, 2, "new-stream")["proposals"]
    assert _fast(subject, 3, "new-stream", skip=True)["state"] == "global_motion"
    assert _fast(subject, 4, "new-stream")["state"] == "warming_up"
    assert _fast(subject, 5, "new-stream")["proposals"][0]["frame_ids"] == [4, 5]


def test_observer_errors_are_isolated_and_do_not_expose_paths(tmp_path, monkeypatch):
    subject, primary, other, pin = _pair(tmp_path)
    subject.bind(primary, pin.scene_sha256)

    def fail(*args, **kwargs):
        raise RuntimeError(str(tmp_path))

    _fast(subject, 0)
    with monkeypatch.context() as patcher:
        patcher.setattr(subject._reflection, "observe", fail)
        patcher.setattr(subject._trajectory, "observe", fail)
        for report in (_inspect(subject, other), _fast(subject, 1)):
            assert report["state"] == "observer_error"
            assert str(tmp_path) not in str(report)
    assert _fast(subject, 2)["state"] == "warming_up"
    assert _inspect(subject, other)["state"] == "reviewed"
