"""The additional DMS edge scope is only for isolated, recurring highlights."""

import hashlib
from unittest.mock import MagicMock

import numpy as np
import pytest

from argus.prefilter.material_mask import MaterialGlassMask
from scripts.replay_fast_pass_regression import _startup_map
from test_glint_shadow import _frame, _pair_with_review, _result
from test_multilight_shadow import _candidate


def test_startup_keeps_the_vote_when_refinement_clips_a_curved_edge(monkeypatch):
    # A small loss of extent on the refined side moves the box midpoint
    # off the surface even though it is less than a model cell away.
    y, x = np.ogrid[:480, :1920]
    vote = (x - 440) ** 2 + (y - 110) ** 2 <= 310**2
    curved = (x - 440) ** 2 + (y - 110) ** 2 <= 284**2
    cap, detector = MagicMock(), MagicMock()
    cap.get.side_effect = [1, 16, 31]
    cap.read.return_value = (True, np.zeros((*vote.shape, 3), np.uint8))
    detector.glass.side_effect = [vote, ~vote, vote]
    monkeypatch.setattr("argus.prefilter.dms_material.refine_glass", lambda *_: curved)
    regions = _startup_map(cap, 30, material_model=detector, refine_material=True)
    assert regions.model_dump()["coarse_mask_sha256"] == hashlib.sha256(vote).hexdigest()
    for right in (180, 178, 176, 174):
        box = (132, 100, right, 120)
        assert regions.region_id(box, vote.shape) is None
        assert regions.interior_id(box, vote.shape) is None
        assert regions.history_boundary_id(box, vote.shape) == "glass-1"
    assert regions.history_boundary_id((132, 100, 172, 120), vote.shape) is None


@pytest.mark.parametrize("scale", [1, 2, 3])
@pytest.mark.parametrize("rotate", [False, True])
def test_boundary_tolerance_is_in_model_cells_and_never_changes_routing(scale, rotate):
    box = tuple(v * scale for v in (40, 40, 80, 80))
    fine = np.zeros((128 * scale, 512 * scale), bool)
    fine[:, 60 * scale :] = True
    for gap in (0, 1, 2, 3):
        vote = np.zeros_like(fine)
        vote[:, (40 + gap) * scale :] = True
        a, b = (fine.T, vote.T) if rotate else (fine, vote)
        regions = MaterialGlassMask("cam", a, coarse_mask=b)
        assert not regions.contains(box, a.shape)
        assert regions.interior_id(box, a.shape) is None
        expected = "glass-1" if gap <= 2 else None
        assert regions.history_boundary_id(box, a.shape) == expected
        assert regions.history_boundary_id(box, a.shape[::-1]) is None
        assert regions.history_boundary_id((-1, 2, 3, 20), a.shape) is None
        assert regions.history_boundary_id((1, 2, 5, 20), a.shape) is None


def test_original_vote_is_an_immutable_independently_verified_input():
    coarse = np.ones((128, 512), bool)
    fine = coarse.copy()
    fine[43, 43] = False  # one refinement cell
    box = (40, 40, 80, 80)
    digest = hashlib.sha256(coarse).hexdigest()
    scope = MaterialGlassMask("cam", fine, coarse_mask=coarse)
    coarse.fill(False)
    assert scope.model_dump()["coarse_mask_sha256"] == digest
    assert scope.history_boundary_id(box, fine.shape) == "glass-1"
    assert scope.interior_id(box, fine.shape) is None
    assert MaterialGlassMask("cam", fine).history_boundary_id(box, fine.shape) is None
    for invalid in (coarse.T, coarse.astype("uint8"), 1):
        with pytest.raises(ValueError, match="DMS"):
            MaterialGlassMask("cam", fine, coarse_mask=invalid)


@pytest.mark.parametrize(
    "case", ["outside", "speck", "split", "hole", "shared_hole", "coarse_split", "coarse_core"]
)
def test_ambiguous_boundary_gets_no_extra_review(case):
    vote = np.ones((128, 512), bool)
    fine = vote.copy()
    fine[:, :42] = False
    box = (40, 40, 80, 80)
    if case == "outside":
        fine[:, :61] = False
    elif case == "speck":
        fine.fill(False)
        fine[60, 60] = True
    elif case == "split":
        fine[:, 46] = False
    elif case == "hole":
        fine[47:50, 47:50] = False
    elif case == "shared_hole":
        fine[47, 47] = vote[47, 47] = False
    elif case == "coarse_split":
        vote[:, 45] = False
    elif case == "coarse_core":
        vote[40:55, 60] = False  # narrow notch reaches deep inside
    scope = MaterialGlassMask("cam", fine, coarse_mask=vote)
    assert scope.history_boundary_id(box, fine.shape) is None


@pytest.mark.parametrize(
    "mode",
    [
        "restored",
        "settled",
        "two_samples",
        "shifted",
        "unmarked",
        "dark",
        "two_points",
        "path",
        "jitter",
        "leaving",
        "fast",
        "missing",
        "two_in_core",
    ],
)
def test_boundary_history_in_the_real_shadow_grader(mode):
    dark = np.random.default_rng(62).integers(30, 160, (480, 640, 3), dtype=np.uint8)
    lit = dark.copy()
    lit[100:120, 132:180] = 252
    vote = np.zeros(dark.shape[:2], bool)
    vote[:, 130:] = True
    fine = np.zeros_like(vote)
    fine[:, 156:] = True
    if mode == "shifted":
        fine[:, :164] = False
    if mode == "unmarked":
        vote.fill(False)
    main, peer, _ = _pair_with_review()
    branch = main.attach_glass_alert_shadow(
        peer,
        recover_fast=True,
        suppress_glints=True,
        suppress_stationary=True,
        normalize_motion=True,
        multilight=True,
        glass_regions=MaterialGlassMask("test_cam", fine, coarse_mask=vote),
    )
    main._scene_guard_reference_frame = dark
    # Exercise boundary filtering on an independently alertable single observation.
    final = _result([dict(_candidate(), confidence=0.8)])
    obj = final.candidates[0]
    obj.speed_px_per_sec = 2400
    obj.trajectory = [(100 + 3 / 30, 156, 110)]
    if mode == "missing":
        obj.trajectory = []
    if mode == "two_points":
        obj.trajectory.insert(0, (100 + 2 / 30, 141, 110))
        obj.speed_px_per_sec = 450  # even a slow measured link wins at an uncertain edge
    earlier = [_result([]), _result([])]
    if mode in {"jitter", "leaving", "fast", "two_in_core"}:
        earlier[1] = _result([_candidate(x=131, selected=False)])
        obj.trajectory.insert(0, (100 + 2 / 30, 141 if mode == "leaving" else 155, 110))
        obj.speed_px_per_sec = {"fast": 1000, "leaving": 450}.get(mode, 30)
    if mode == "path":
        earlier = [_result([_candidate(x=x, selected=False)]) for x in (12, 72)]
    main._fast_motion.process = MagicMock(side_effect=[*earlier, final])
    main.process_frame(_frame(dark, 1))
    settled = mode in {"settled", "jitter", "leaving", "fast"}
    main.process_frame(_frame(lit if settled else dark, 2))
    history = branch.stationary.lighting
    history.reset()
    for t in (60, 70) if mode == "two_samples" else (60, 70, 80):
        assert history.record(lit, dark, t)
    current = lit.copy()
    if mode == "dark":
        current[100:120, 132:180] = 10
    main.process_frame(_frame(current, 3))
    assert branch.failures == 0 and len(main._last_emitted_alerts) == 1
    assert branch.region_decisions[0]["panel"] is None
    assert branch.region_decisions[0]["rim"] is None
    if mode in {"restored", "settled", "jitter"}:
        assert branch.alerts == []
        assert branch.glint_rejections[0]["boundary_panel"] == "glass-1"
        assert branch.glint_rejections[0]["lighting_samples"] == 3
    else:
        if mode == "path":
            assert tuple(obj.bbox) in branch.path.corroborated
        assert not branch.glint_rejections
        assert len(branch.alerts) == 1


def test_next_frame_does_not_retrigger_or_hide_an_object_leaving_the_highlight():
    dark = np.random.default_rng(96).integers(30, 160, (480, 640, 3), dtype=np.uint8)
    lit = dark.copy()
    lit[100:120, 132:180] = 252
    coarse = np.ones(dark.shape[:2], bool)
    fine = coarse.copy()
    fine[:, :155] = False
    main, peer, _ = _pair_with_review()
    shadow = main.attach_glass_alert_shadow(
        peer,
        recover_fast=True,
        suppress_glints=True,
        suppress_stationary=True,
        multilight=True,
        glass_regions=MaterialGlassMask("test_cam", fine, coarse_mask=coarse),
    )
    main._scene_guard_reference_frame = dark
    sequence = [_result([])]
    points = []
    for i, (x, speed) in enumerate([(156, 2000), (155, 30), (156, 30), (120, 1080)], 2):
        points.append((100 + i / 30, x, 110))
        result = _result([_candidate(x=x - 24)])
        result.candidates[0].trajectory = points.copy()
        result.candidates[0].speed_px_per_sec = speed
        sequence.append(result)
    main._fast_motion.process = MagicMock(side_effect=sequence)
    main.process_frame(_frame(dark, 1))
    shadow.stationary.lighting.reset()
    for t in (60, 70, 80):
        assert shadow.stationary.lighting.record(lit, dark, t)
    for i in (2, 3, 4):
        main.process_frame(_frame(lit, i))
        assert not shadow.alerts and not shadow.failures
        assert shadow.glint_rejections[0]["boundary_panel"] == "glass-1"
    main.process_frame(_frame(lit, 5))
    assert not shadow.glint_rejections
    assert len(shadow.alerts) == 1 and not shadow.failures
