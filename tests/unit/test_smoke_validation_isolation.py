"""Confirmed smoke alerts must never enter the operator's validation set."""

import json
from unittest.mock import Mock

import pytest

from argus.alerts.feedback import FeedbackManager
from argus.config.loader import load_config_layered, save_config
from argus.config.schema import ArgusConfig, CameraConfig
from argus.storage.models import FeedbackType
from scripts import run_local_functional_server, smoke_core_loop, smoke_dashboard_business_flow


def test_core_smoke_with_no_cameras_uses_local_video(tmp_path):
    source = tmp_path / "empty.yaml"
    save_config(ArgusConfig(cameras=[]), source)
    video = tmp_path / "test.avi"

    config = smoke_core_loop._prepare_config(source, tmp_path, video, use_yolo=False)

    camera, = config.cameras
    assert (camera.protocol, camera.source) == ("file", str(video))
    assert not config.dashboard.go2rtc_enabled
    assert load_config_layered(source, apply_env=False).cameras == []


@pytest.mark.parametrize("entry", ["core", "business", "functional"])
def test_confirmed_snapshot_stays_in_work_dir(entry, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    work = tmp_path / entry
    work.mkdir()
    source = tmp_path / "source.yaml"
    camera = CameraConfig(camera_id="smoke", name="Smoke", source="test.avi", protocol="file")
    original = ArgusConfig(cameras=[camera])
    original.feedback.validation_dir = tmp_path / "operator-validation"
    save_config(original, source)

    if entry == "core":
        config = smoke_core_loop._prepare_config(source, work, work / "test.avi", use_yolo=False)
    elif entry == "business":
        runtime, _ = smoke_dashboard_business_flow._prepare_runtime_config(
            config_path=source, work_dir=work, port=18080, use_yolo=False,
        )
        config = load_config_layered(runtime, apply_env=False)
    else:
        config = run_local_functional_server._prepare_config(work, port=18080)

    assert config.feedback.validation_dir == work / "validation"
    snapshot = work / "test.jpg"
    snapshot.write_bytes(b"smoke snapshot")
    db = Mock()
    db.save_feedback.side_effect = lambda record: record
    manager = FeedbackManager(db, config=config.feedback)
    camera_id = config.cameras[0].camera_id
    record = manager.submit_feedback(
        alert_id="smoke-alert", feedback_type=FeedbackType.CONFIRMED,
        camera_id=camera_id, snapshot_path=str(snapshot),
    )
    confirmed = work / "validation" / camera_id / "confirmed"
    copied = confirmed / f"confirmed_{record.feedback_id[:16]}.jpg"
    assert copied.read_bytes() == snapshot.read_bytes()
    metadata = json.loads(copied.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert metadata["alert_id"] == "smoke-alert"
    assert not original.feedback.validation_dir.exists()
    assert load_config_layered(source, apply_env=False).feedback == original.feedback
