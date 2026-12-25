"""Exercise the standalone grader with a tiny on-disk observation trace."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from argus.validation.alert_shadow_replay import run


@pytest.fixture
def trace(tmp_path):
    video = tmp_path / "motion.avi"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (480, 270))
    assert out.isOpened()
    rows = []
    for i, x in enumerate((40, 140, 240)):
        image = np.full((270, 480, 3), 100, np.uint8)
        image[96:104, x - 5 : x + 5] = 220
        out.write(image)
        rows.append(
            {
                "i": i,
                "review": [
                    dict(
                        bbox=[x - 5, 96, x + 5, 104],
                        centroid=[x, 100],
                        selected=False,
                        confidence=0.51,
                    )
                ],
            }
        )
    out.release()
    trace = tmp_path / "fast.jsonl"
    trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = Path("configs/default.yaml")
    trace.with_suffix(".json").write_text(
        json.dumps(
            {
                "video": str(video),
                "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                "frames": 3,
                "camera_id": "c",
            }
        )
    )
    return trace, tmp_path / "result", config


def test_replay_grades_only_new_lane_at_last_frame(trace):
    path, output, config = trace
    run(path, output, config, "c", None, recover_fast=True)
    assert (output.parent / "result-old.jsonl").read_bytes() == b""
    row = json.loads((output.parent / "result-new.jsonl").read_bytes())
    assert row["i"] == 2
    assert row["alerts"][0]["type"] == "projectile"
    assert row["alerts"][0]["boxes"] == [[235, 96, 245, 104]]
    summary = json.loads((output.parent / "result-summary.json").read_bytes())
    assert summary["changed_frames"] == [2]
    assert summary["shadow_failures"] == 0


def test_continuous_photometry_uses_prior_empty_frames_and_preserves_primary(trace):
    path, output, config = trace
    video = path.with_name("motion.avi")
    image = np.full((270, 480, 3), 90, np.uint8)
    image[96:116, 100:160] = 252
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (480, 270))
    for _ in range(3):
        writer.write(image)
    writer.release()
    meta = json.loads(path.with_suffix(".json").read_bytes())
    meta["sha256"] = hashlib.sha256(video.read_bytes()).hexdigest()
    path.with_suffix(".json").write_text(json.dumps(meta))
    box = dict(bbox=[100, 96, 160, 116], centroid=[130, 106], confidence=0.8)
    last = dict(
        i=2,
        review=[dict(**box, selected=True)],
        candidates=[dict(**box, area_px=1200, streak_length_px=60)],
    )
    path.write_text('{"i":0}\n{"i":1}\n' + json.dumps(last) + "\n")
    run(path, output, config, "c", None, True, suppress_glints=True, suppress_stationary=True)
    report = json.loads((output.parent / "result-summary.json").read_bytes())
    assert report["reference_frame"] == 0
    assert report["counts"]["filtered_settled_highlight"] == 1
    assert report["counts"]["old_alerts"] == 1 and report["counts"]["new_alerts"] == 0
    assert report["changed_frames"] == [2]
    assert (output.parent / "result-new.jsonl").read_bytes() == b""


def test_replay_rejects_unrelated_inputs_and_missing_observations(trace):
    path, output, config = trace
    with pytest.raises(ValueError, match="glint review"):
        run(path, output, config, "c", None, True, suppress_stationary=True)
    with pytest.raises(ValueError, match="fast recovery"):
        run(path, output, config, "c", None, suppress_glints=True)
    with pytest.raises(ValueError, match="camera ID"):
        run(path, output, config, "another", None)
    with pytest.raises(ValueError, match="configuration"):
        run(path, output, path, "c", None)
    with pytest.raises(ValueError, match="without static geometry"):
        run(path, output, config, "c", path, recover_fast=True)
    path.write_text('{"i":0}\n{"i":2}\n')
    with pytest.raises(ValueError, match="discontinuity"):
        run(path, output, config, "c", None)
    assert not (output.parent / "result-summary.json").exists()
