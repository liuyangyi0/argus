"""Hold timing fixed and vary image scale independently of object identity."""

import json
from pathlib import Path

import numpy as np
import pytest

from argus.prefilter.fast_motion import FastMotionDetector
from argus.prefilter.motion_scale import reference_factors
from argus.prefilter.shadow_path import ShadowPath
from argus.prefilter.trajectory_shadow import TrajectoryShadow


def _row(x, y=150, *, selected=False):
    return dict(
        bbox=[x - 4, y - 5, x + 4, y + 5],
        centroid=[x, y],
        confidence=0.67 if selected else 0.52,
        selected=selected,
    )


def _project(row, height):
    return {
        **row,
        "bbox": [round(x * height / 1080) for x in row["bbox"]],
        "centroid": [x * height / 1080 for x in row["centroid"]],
    }


@pytest.mark.parametrize("height", [540, 720, 1080, 1440, 2160])
def test_frozen_23_paths_keep_id_frame_and_native_coordinates(height):
    # These are measured points, not redetections on resampled video.
    data = Path(__file__).parents[1] / "fixtures/fast_pass_regression.json"
    fixture = json.loads(data.read_bytes())
    trials = [p for p in fixture["passes"] if p["first_match"] is not None]
    assert len(trials) == 23
    for trial in trials:
        stage = ShadowPath()
        observations = {p["i"]: _project(p, height) for p in trial["trajectory"]}
        for i in range(min(observations), max(observations) + 1):
            result = stage.observe(
                [observations[i]] if i in observations else [],
                frame_id=i,
                timestamp=i / fixture["fps"],
                frame_shape=(height, height * 16 // 9, 3),
            )
            if i != trial["first_match"]:
                assert not result, trial["id"]
        assert len(result) == 1, trial["id"]
        item = result[0]
        assert item["bbox"] == observations[i]["bbox"]
        assert item["centroid"] == observations[i]["centroid"]
        assert [(p["x"], p["y"]) for p in item["trajectory_points"]] == [
            tuple(point["centroid"]) for point in observations.values()
        ]
        assert stage.corroborated == {tuple(item["bbox"])}


def test_resolution_change_cannot_bridge_tracks_even_when_detector_grid_is_unchanged():
    path = ShadowPath()
    side = TrajectoryShadow()
    for i, (x, shape) in enumerate([(100, (1080, 1920)), (200, (1080, 1920)), (150, (540, 960))]):
        row = _row(x, 150 if i < 2 else 75)
        opts = dict(frame_id=i, timestamp=i / 30, frame_shape=shape)
        assert not path.observe([row], **opts)
        state = side.observe([row], **opts)
    assert not path.corroborated
    assert state == {"state": "discontinuity", "proposals": []}
    head = FastMotionDetector()
    head.enable_scale_normalization()
    head.process(np.zeros((540, 960), np.uint8), timestamp=1)
    flash = np.zeros((1080, 1920), np.uint8)
    flash[20:32, 50:62] = 255
    warmed = head.process(flash, timestamp=1 + 1 / 30)
    assert not warmed.has_detection and warmed.motion_fraction == 0


@pytest.mark.parametrize("shape", [(), (0, 960), ("480", 800), (1080, -30), (True, 1280)])
def test_invalid_geometry_breaks_continuity(shape):
    with pytest.raises(ValueError):
        reference_factors(shape)
    for stage in [ShadowPath(), TrajectoryShadow()]:
        stage.observe([_row(100)], frame_id=0, timestamp=0)
        stage.observe([_row(200)], frame_id=1, timestamp=1 / 30, frame_shape=shape)
        result = stage.observe([_row(300)], frame_id=2, timestamp=2 / 30)
        assert result == (
            [] if isinstance(stage, ShadowPath) else {"state": "warming_up", "proposals": []}
        )


def test_scaled_triple_and_motion_protection_leave_original_boxes():
    path = ShadowPath()
    side = TrajectoryShadow()
    source = [_row(50), _row(90, selected=True), _row(130)]
    for i, row in enumerate(source):
        opts = dict(frame_id=i, timestamp=i / 30, frame_shape=(540, 960))
        assert not path.observe([row], **opts)  # Middle point was strong.
        result = side.observe([row], **opts)
    assert path.corroborated == {tuple(source[-1]["bbox"])}
    (triple,) = [p for p in result["proposals"] if p["kind"] == "triple_single"]
    assert triple["boxes"] == [r["bbox"] for r in source]


@pytest.mark.parametrize("height", [540, 1080, 2160])
def test_motion_bounds_reject_stationary_and_impossible_paths_at_every_scale(height):
    for step in (0, 20, 240, 300):
        stage = ShadowPath()
        for i in range(3):
            assert not stage.observe(
                [_project(_row(60 + i * step), height)],
                frame_id=i,
                timestamp=i / 30,
                frame_shape=(height, height * 16 // 9),
            )


def test_fast_head_score_is_invariant_but_outputs_are_native():
    # Aligned 4x2 blobs on the same 960-wide detector grid. A 50 px
    # displacement on that grid is 100 px in the 1080p reference view.
    scores = []
    for factor in (1, 2, 4):
        head = FastMotionDetector(min_confidence=0.45, streak_gap_px=1)
        head.enable_scale_normalization()
        blank = np.zeros((540 * factor, 960 * factor), np.uint8)
        head.process(blank, timestamp=0)
        first = None
        for i, x in enumerate((20, 70), 1):
            image = blank.copy()
            image[60 * factor : 62 * factor, x * factor : (x + 4) * factor] = 160
            result = head.process(image, timestamp=i / 30)
            (candidate,) = result.candidates
            assert candidate.area_px == 8 * factor**2
            assert candidate.streak_length_px == 4 * factor
            assert candidate.bbox == (x * factor, 60 * factor, (x + 4) * factor, 62 * factor)
            if first is None:
                first = candidate
                scores.append(candidate.confidence)
            else:
                assert candidate.track_id == first.track_id
                assert candidate.speed_px_per_sec == pytest.approx(1500 * factor)
    assert scores == pytest.approx([scores[1]] * 3)
