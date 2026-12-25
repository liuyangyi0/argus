"""Exercise continuous replay with small synthetic frames and no model loading."""

import hashlib
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock, call

import cv2
import numpy as np
import pytest

from scripts import replay_normal_stream as replay


def _capture():
    cap = Mock()
    cap.next_index = 0
    cap.extra = False
    cap.fps = 30
    cap.length = replay.FRAMES
    cap.bad = None

    def seek(key, index):
        assert key == cv2.CAP_PROP_POS_FRAMES
        cap.next_index = index
        return True

    def read():
        index = cap.next_index
        cap.next_index += 1
        if index == 10 and cap.bad == "missing":
            return False, None
        if index == 10 and cap.bad == "gap":
            cap.next_index += 1
        size = (9, 8, 3) if index == 10 and cap.bad == "size" else (9, 16, 3)
        return True, np.full(size, index % 256, dtype=np.uint8)

    cap.get.side_effect = lambda key: {
        cv2.CAP_PROP_POS_FRAMES: cap.next_index,
        cv2.CAP_PROP_FRAME_COUNT: cap.length,
        cv2.CAP_PROP_FPS: cap.fps,
    }[key]
    cap.set.side_effect = seek
    cap.read.side_effect = read
    cap.grab.side_effect = lambda: cap.extra
    return cap


def _event(index, kind):
    return SimpleNamespace(
        frame_number=index,
        alert_id=f"{kind}-{index}",
        detection_type=kind,
        detected_objects=[],
        camera_id="c",
        zone_id="default",
        anomaly_score=0.7,
        severity=SimpleNamespace(value="high"),
    )


@pytest.fixture
def case(tmp_path, monkeypatch):
    video = tmp_path / "video"
    video.write_bytes(b"verified test video")
    fixture = tmp_path / "controls.json"
    fixture.write_text(json.dumps({"source": hashlib.sha256(video.read_bytes()).hexdigest()}))
    cfg = tmp_path / "config"
    cfg.write_bytes(b"test-config")
    monkeypatch.setattr(replay, "CONFIG", cfg)
    monkeypatch.setattr(replay, "CONTROLS", fixture)
    monkeypatch.setattr(replay, "FRAMES", 301)
    monkeypatch.setattr(replay, "SIZE", (16, 9))
    calibration, frames = _capture(), _capture()
    monkeypatch.setattr(replay, "_capture", Mock(side_effect=[calibration, frames]))
    segmenter = Mock(sha256="model", glass=Mock(return_value=np.ones((9, 16), bool)))
    monkeypatch.setattr(replay, "DMSMaterialSegmenter", Mock(return_value=segmenter))
    monkeypatch.setattr(replay, "_warm_detector", Mock(return_value="local SSIM / YOLO CPU"))
    main, peer = Mock(), Mock()
    main.mode = replay.PipelineMode.LEARNING
    main._last_frame_outcome_kind.value = "normal"
    main.get_scene_guard_status.return_value = {"state": "stable"}
    main.stats.snapshot.return_value = {"captured": replay.FRAMES}
    main.initialize.return_value = True
    shadow = SimpleNamespace(
        failures=0,
        state="observed",
        region_decisions=[],
        glint_rejections=[],
        proposals=[],
        fast_paths=[dict(shadow_origin="temporal_three_points"), dict(shadow_origin="other")],
    )
    main.attach_glass_alert_shadow.return_value = shadow
    diagnostic = Mock()
    main.get_diagnostics_buffer.return_value.get_recent.return_value = [diagnostic]
    monkeypatch.setattr(replay, "create_pipeline", Mock(side_effect=[main, peer]))
    case = SimpleNamespace(
        video=video,
        output=tmp_path / "out",
        weights=tmp_path / "weights",
        main=main,
        peer=peer,
        calibration=calibration,
        frames=frames,
        shadow=shadow,
        detector=segmenter,
        fault=None,
    )

    def process(data):
        i = data.frame_number
        assert data.timestamp == i / 30
        assert time.time() == 1_700_000_000.0 + i / 30
        assert time.monotonic() == 1_000_000.0 + i / 30
        assert data.frame[0, 0, 0] == i % 256
        main._last_emitted_alerts = [_event(i, "anomaly")] if i == 10 else []
        shadow.alerts = [_event(i, "persistent_change"), _event(i, "projectile")] if i == 20 else []
        diagnostic.to_dict.return_value = dict(
            frame_number=i,
            alignment_shift_px=[0, 0],
            stages=[dict(stage_name="fast_motion", skip_reason="", metadata={"candidates": 0})],
        )
        if i == 10:
            if case.fault == "stale":
                shadow.alerts = [_event(i - 1, "projectile")]
            elif case.fault == "diagnostics":
                diagnostic.to_dict.return_value["frame_number"] = i - 1
            elif case.fault == "shadow":
                shadow.failures = 1
            elif case.fault == "mutated":
                video.write_bytes(b"modified")

    main.process_frame.side_effect = process
    return case


def _state():
    return time.time, time.monotonic, cv2.getNumThreads(), cv2.ocl.useOpenCL()


def test_continuous_all_channel_replay(case):
    state = _state()
    assert (
        replay.main(
            [
                "--video",
                str(case.video),
                "--output",
                str(case.output),
                "--material-weights",
                str(case.weights),
            ]
        )
        == 0
    )
    assert _state() == state
    assert [x.args[0][0, 0, 0] for x in case.detector.glass.call_args_list] == [0, 15, 30]
    case.calibration.release.assert_called_once()
    case.frames.set.assert_not_called()
    case.frames.release.assert_called_once()
    case.main.set_mode.assert_called_once_with(replay.PipelineMode.ACTIVE)
    case.main.set_scene_reference.assert_called_once()
    ref = case.main.set_scene_reference.call_args
    assert not ref.args[0].any() and ref.kwargs["metadata"]["frame_index"] == 0
    assert [x.args[0].frame_number for x in case.main.process_frame.call_args_list] == list(
        range(301)
    )
    case.main._fast_motion.reset.assert_not_called()
    case.main._fast_motion.enable_scale_normalization.assert_called_once()
    opts = case.main.attach_glass_alert_shadow.call_args.kwargs
    assert opts["temporal_recovery"] and opts["short_residue"] and opts["multilight"]
    assert opts["recover_partial"] and opts["normalize_motion"] and opts["suppress_stationary"]
    case.main.shutdown.assert_called_once()
    case.peer.shutdown.assert_called_once()
    assert (
        replay.create_pipeline.call_args_list
        == [call(config_path=replay.CONFIG, camera_id="c", model_path=None, video_path=case.video)]
        * 2
    )

    def lane(name):
        out = (case.output / f"negfast-{name}.jsonl").read_bytes().splitlines()
        rows = [json.loads(line) for line in out]
        assert [row["i"] for row in rows] == list(range(301))
        return rows

    assert lane("old")[10]["alerts"][0]["type"] == "anomaly"
    assert [a["type"] for a in lane("new")[20]["alerts"]] == ["persistent_change", "projectile"]
    assert lane("diagnostics")[0]["recovery_paths"] == [{"shadow_origin": "temporal_three_points"}]
    meta = json.loads((case.output / "negfast.json").read_bytes())
    assert meta["ranges"] == [["continuous", 0, 300]]
    assert meta["frames"] == 301 and meta["failures"] == 0 and meta["release"] is False
    assert meta["offline_overrides"] == {}
    assert meta["fps"] == 30 and meta["processed_size"] == [16, 9]
    assert meta["lighting_samples"] == [] and meta["temporal_recovery"]
    assert (case.output / "negfast.progress").read_text().startswith("negfast continuous 301 ")
    assert json.loads((case.output / "model.json").read_bytes())["weights"] == "model"


def test_alignable_is_explicit_recorded_and_never_changes_configuration(case):
    original = replay.CONFIG.read_bytes()
    metadata = replay.replay(case.video, case.output, case.weights, allow_alignable=True)
    assert metadata["offline_overrides"] == {"scene_guard.allow_alignable": True}
    assert case.main.camera_config.scene_guard.allow_alignable is True
    assert case.peer.camera_config.scene_guard.allow_alignable is True
    assert replay.CONFIG.read_bytes() == original


@pytest.mark.parametrize("fault", ["sha", "fps", "length", "existing"])
def test_reject_bad_source_or_existing_output_before_inference(case, fault):
    if fault == "sha":
        case.video.write_bytes(b"wrong")
    elif fault == "fps":
        case.calibration.fps = 29.97
    elif fault == "length":
        case.calibration.length -= 1
    else:
        case.output.mkdir()
    state = _state()
    with pytest.raises((ValueError, FileExistsError)):
        replay.replay(case.video, case.output, case.weights)
    assert _state() == state
    case.detector.glass.assert_not_called()
    case.main.process_frame.assert_not_called()


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "gap",
        "size",
        "extra",
        "stale",
        "diagnostics",
        "shadow",
        "mutated",
        "init",
        "stats",
    ],
)
def test_broken_replay_never_publishes_completion_or_leaks_clock(case, fault):
    state = _state()
    case.fault = case.frames.bad = fault
    if fault == "extra":
        case.frames.extra = True
    if fault == "init":
        case.main.initialize.return_value = False
    if fault == "stats":
        case.main.stats.snapshot.return_value["captured"] -= 1
    with pytest.raises((ValueError, RuntimeError)):
        replay.replay(case.video, case.output, case.weights)
    assert _state() == state
    case.main.shutdown.assert_called_once()
    case.peer.shutdown.assert_called_once()
    case.frames.release.assert_called_once()
    assert not (case.output / "negfast.json").exists()
