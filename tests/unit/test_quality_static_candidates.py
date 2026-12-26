"""Content and time-integrity probes. No external model or footage required."""

import cv2
import numpy as np
import pytest

from scripts.quality_static_candidates import FixedCandidates
from scripts.quality_static_confirm import decision, registration
from scripts.quality_static_decision import Ledger, Observation, proposal


@pytest.mark.parametrize("scale", [1, 2])
def test_equal_luma_colored_item_retains_its_original_coordinates(scale):
    ref = np.full((540 * scale, 960 * scale, 3), 150, dtype=np.uint8)
    frame = ref.copy()
    frame[100 * scale:140 * scale, 210 * scale:250 * scale] = (0, 255, 0)
    rows = FixedCandidates(ref).process(frame, 17)
    assert rows["i"] == 17 and rows["g"] == [] and len(rows["c"]) == 1
    item = rows["c"][0]
    expected = [210 * scale, 100 * scale, 250 * scale, 140 * scale]
    assert all(abs(a - b) <= 2 * scale for a, b in zip(item[:4], expected, strict=True))
    assert item[5] < 1 and item[6] > 60


def test_small_fragment_requires_native_evidence_and_does_not_contaminate_reference():
    ref = np.full((1080, 1920, 3), 180, dtype=np.uint8)
    detector = FixedCandidates(ref)
    frame = ref.copy()
    frame[370:388, 450:468] = 10
    rows = detector.process(frame, 1)
    # The cache preserves small contours for inspection, even when they
    # cannot clear the broad-component area gate in the actual decision.
    grid = np.full((45, 80), 130, dtype=np.uint8)
    accepted = [k for k in "gcs" for r in rows[k] if proposal(r, k, grid, lambda box: "ordinary")]
    assert accepted == ["s"]
    assert detector.process(ref, 2) == dict(i=2, g=[], c=[], s=[])


def test_shifted_background_can_be_registered_with_sufficient_support():
    ref = np.random.default_rng(5).integers(0, 255, (540, 960), dtype=np.uint8)
    ref = cv2.GaussianBlur(ref, (5, 5), 1)
    current = cv2.warpAffine(ref, np.float32([[1, 0, -7], [0, 1, 1]]), (960, 540))
    matrix = registration(ref, current)
    assert matrix is not None
    assert matrix[:2, 2] == pytest.approx([-14, 2], abs=.6)
    assert registration(np.zeros_like(ref), ref) is None


def test_moving_and_texture_erasing_foregrounds_need_another_check():
    case = dict(novel_edge=.1, strong=.25, highlight=0., local_std=35.)
    assert decision(dict(case, recent_motion=.4), "ordinary") == "moving_foreground"
    assert decision(dict(case, recent_motion=.01), "ordinary") == "confirmed"
    flat = dict(case, prior_std=45, novel_edge=0, local_std=2)
    assert decision(flat, "ordinary") == "diffuse_occlusion"


def test_nested_part_of_recently_notified_item_cannot_restart_votes():
    full = Observation((10, 10, 60, 60), "c", "ordinary", 70, 30, 145, 121)
    fragment = Observation((12, 12, 36, 36), "s", "ordinary", 70, 30, 145, 121)
    ledger = Ledger()
    trace = [row for i in range(180)
             for row in ledger.advance(i, [full if i < 80 else fragment])]
    assert sum(row["alert"] for row in trace) == 1
    assert len({row["track"] for row in trace}) == 1
