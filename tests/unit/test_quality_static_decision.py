"""Offline decision tests using synthetic contours and feature bytes, without a GPU."""

import hashlib
import json
import math

import cv2
import numpy as np
import pytest

from scripts import quality_static_decision as decision
from scripts.quality_static_score import score_normal

FPS = decision.FPS
BOX = (120, 120, 216, 216)
NEIGHBOR = (216, 120, 312, 216)
FRAGMENT = (144, 144, 168, 192)


def _obs(box=BOX, surface="ordinary"):
    return decision.Observation(box, "c", surface, 90, 40, 220, 190)


def _notices(frames):
    ledger = decision.Ledger()
    return [(i, r["track"]) for i, obs in enumerate(frames)
            for r in ledger.advance(i, obs) if r["alert"]]


def test_short_gap_keeps_one_alert_and_long_absence_allows_a_new_object():
    held = [[_obs()]] * (4 * FPS)
    frames = held + [[]] * 5 + held + [[]] * (4 * FPS) + held
    first, second = _notices(frames)
    assert 0 < first[0] < len(held)
    assert second[0] > len(frames) - len(held)
    assert first[1] != second[1]


def test_sparse_evidence_cannot_accumulate_across_old_windows():
    # Each observation is close enough to retain the track. Counting lifetime
    # votes instead of recent evidence would eventually issue an alert.
    frames = [[_obs()] if i % 5 == 0 else [] for i in range(20 * FPS)]
    assert not _notices(frames)


def test_drifting_reflection_does_not_borrow_persistence_from_prior_positions():
    boxes = [(x, 80, x + 100, 180) for x in range(0, 1000, 3)]
    assert not _notices([[_obs(b)] for b in boxes])


@pytest.mark.parametrize("surface", ["glass", "boundary"])
def test_material_routes_preserve_real_stationary_items(surface):
    ordinary, = _notices([[_obs()]] * (5 * FPS))
    reflective, = _notices([[_obs(surface=surface)]] * (5 * FPS))
    assert ordinary[0] < reflective[0]


def test_nested_candidates_collapse_but_adjacent_objects_report_independently():
    ledger = decision.Ledger()
    items = [_obs(FRAGMENT), _obs(NEIGHBOR), _obs(), _obs()]
    reported = []
    for i in range(5 * FPS):
        rows = ledger.advance(i, items if i % 2 else items[::-1])
        assert {tuple(r["box"]) for r in rows} == {BOX, NEIGHBOR}
        assert len({r["track"] for r in rows}) == len(rows) == 2
        reported.extend(tuple(r["box"]) for r in rows if r["alert"])
    assert sorted(reported) == [BOX, NEIGHBOR]


def _dump(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


@pytest.fixture
def trace(tmp_path):
    n = 5 * FPS
    source = hashlib.sha256(b"synthetic test recording").hexdigest()
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    mask[:, :216] = 1
    sha = hashlib.sha256(mask).hexdigest()
    for name in ("startup-glass.png", "coarse-glass.png"):
        assert cv2.imwrite(str(tmp_path / name), mask * 255)
    regions = dict(mask_sha256=sha, coarse_mask_sha256=sha)
    _dump(tmp_path / "model.json", dict(source=source, regions=regions))
    candidates = tmp_path / "candidates.jsonl"
    # The neighbor appears only in the chroma lane. The same cached feature
    # bytes and original frame sequence are shared across both variants.
    with candidates.open("w", encoding="utf8") as file:
        for i in range(n):
            line = dict(i=i, g=[[*BOX, 6000, 95, 5]], c=[[*NEIGHBOR, 6000, 15, 75]], s=[])
            file.write(json.dumps(line) + "\n")
    inputs = dict(frames=n, width=1920, height=1080, fps=FPS, video_sha256=source,
                  reference_frame=0, dropped=[], sample_stride=1, complete=True, eof=True,
                  sampled=False, output_sha256=decision.digest(candidates))
    _dump(candidates.with_suffix(".json"), inputs)
    grid = tmp_path / "cnn.u8"
    # Stand-in data with an intentionally short final batch.
    grid.write_bytes(bytes([210]) * n * 3600)
    meta = dict(source=source, reference=0, encoder="wide_resnet50_2.layer2",
                weight_sha=decision.ENCODER, grid=[45, 80], frames=n, cuda_frames=n,
                eof=True, sampled=False, gpu="synthetic test fixture", batch=16,
                cuda_batches=math.ceil(n / 16), sha256=decision.digest(grid))
    _dump(tmp_path / "complete.json", meta)
    return candidates, tmp_path, tmp_path, tmp_path / "output"


def test_full_trace_replay_keeps_control_separate_and_preserves_coordinates(trace):
    decision.replay(*trace)
    output = trace[-1]
    summary = json.loads((output / "summary.json").read_bytes())
    for lane, boxes in (("control", [BOX]), ("experiment", [BOX, NEIGHBOR])):
        path = output / (lane + ".jsonl")
        result = score_normal(path, 5 * FPS)
        notices = [tuple(r["box"]) for line in path.read_bytes().splitlines()
                   for r in json.loads(line)["rows"] if r["alert"]]
        assert sorted(notices) == boxes
        assert summary["counts"][lane] == result["alerts"] == len(boxes)


@pytest.mark.parametrize("name, field, bad", [
    ("model", "source", "other camera"),
    ("complete", "source", "other recording"),
    ("complete", "weight_sha", "unknown weights"),
    ("complete", "cuda_frames", 5 * FPS - 1),
    ("complete", "cuda_batches", 1),
    ("complete", "sampled", True),
    ("complete", "eof", False),
    ("complete", "gpu", ""),
    ("candidates", "reference_frame", 1),
    ("candidates", "output_sha256", "wrong trace"),
    ("candidates", "dropped", [42]),
    ("candidates", "sample_stride", 2),
])
def test_rejects_unmatched_or_incomplete_input_before_reporting(trace, name, field, bad):
    path = trace[1] / (name + ".json")
    _dump(path, {**json.loads(path.read_bytes()), field: bad})
    with pytest.raises(ValueError):
        decision.replay(*trace)
    assert not trace[-1].exists()


@pytest.mark.parametrize("truncated", [True, False])
def test_invalid_feature_bytes_cannot_generate_a_report(trace, truncated):
    path = trace[1] / "cnn.u8"
    data = path.read_bytes()
    path.write_bytes(data[:-1] if truncated else data[:-1] + b"\x00")
    with pytest.raises(ValueError):
        decision.replay(*trace)
    assert not trace[-1].exists()


def test_pixel_change_alone_cannot_confirm_without_appearance_change(trace):
    cache = trace[1] / "cnn.u8"
    cache.write_bytes(bytes(cache.stat().st_size))
    manifest = trace[1] / "complete.json"
    _dump(manifest, {**json.loads(manifest.read_bytes()), "sha256": decision.digest(cache)})
    decision.replay(*trace)
    for lane in ("control", "experiment"):
        result = score_normal(trace[-1] / f"{lane}.jsonl", 5 * FPS)
        assert result["alerts"] == 0


@pytest.mark.parametrize("mask", ["startup-glass.png", "coarse-glass.png"])
def test_rejects_unrecorded_mask_changes(trace, mask):
    path = trace[2] / mask
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    image[0, 0] = 0
    assert cv2.imwrite(str(path), image)
    with pytest.raises(ValueError):
        decision.replay(*trace)
    assert not trace[-1].exists()


def test_frame_gap_is_rejected_even_if_candidate_digest_matches(trace):
    path = trace[0]
    rows = path.read_text(encoding="utf8").splitlines()
    path.write_text("\n".join(rows[:12] + rows[13:]), encoding="utf8")
    manifest = path.with_suffix(".json")
    _dump(manifest, {**json.loads(manifest.read_bytes()), "output_sha256": decision.digest(path)})
    with pytest.raises(ValueError):
        decision.replay(*trace)
    assert not (trace[-1] / "summary.json").exists()
