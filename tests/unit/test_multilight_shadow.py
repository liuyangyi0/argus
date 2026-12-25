"""Causality, motion and scene isolation for short-lived reflection evidence."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from argus.prefilter.lighting_history import LightingHistory
from argus.prefilter.stationary_shadow import StationaryShadow
from argus.validation.lighting_replay import prime_video_lighting
from test_glint_shadow import _frame, _pair_with_review, _result


@pytest.fixture
def scene():
    rng = np.random.default_rng(101)
    # Leave sufficient stationary, textured surroundings to register the light.
    dark = rng.integers(30, 160, (480, 640, 3), dtype=np.uint8)
    lit = dark.copy()
    lit[100:120, 132:180] = 252
    return dark, lit


def _candidate(x=132, width=48, height=20, selected=True):
    return dict(
        bbox=[x, 100, x + width, 100 + height],
        centroid=[x + width / 2, 100 + height / 2],
        confidence=0.68 if selected else 0.5,
        selected=selected,
    )


def _observe(guard, reference, i, frame, candidates):
    return guard.observe(frame, candidates, frame_id=i, timestamp=i / 30, reference=reference)


def test_history_requires_three_separate_aligned_samples(scene):
    dark, lit = scene
    assert not LightingHistory().record(lit, np.zeros_like(dark), 0)
    history = LightingHistory()
    assert not history.record(np.roll(lit, 8, axis=1), dark, 0)
    assert not history.record(np.full_like(lit, 255), dark, 10)
    assert history.record(lit, dark, 20)
    assert not history.record(lit, dark, 21)
    assert history.record(lit, dark, 30)
    assert history.prior_votes(dark, 31) is None
    assert history.record(lit, dark, 40)
    assert history.prior_votes(dark, 40) is None
    assert history.prior_votes(dark, 41)[55, 75] == 3
    assert history.prior_votes(dark, 141) is None


@pytest.mark.parametrize("fault", ["reference", "rollback", "reset"])
def test_history_does_not_survive_a_scene_or_clock_reset(scene, fault):
    dark, lit = scene
    guard = StationaryShadow(multilight=True)
    for t in (0, 10, 20):
        guard.lighting.record(lit, dark, t)
    if fault == "reset":
        guard.reset()
    if fault == "reference":
        dark = dark.copy()
    assert guard.lighting.prior_votes(dark, 10 if fault == "rollback" else 30) is None
    assert not guard.lighting.times


@pytest.mark.parametrize("mode", ["return", "settled", "dark", "outside", "single", "off"])
def test_prior_light_must_actually_return(scene, mode):
    dark, lit = scene
    guard = StationaryShadow(multilight=mode != "off")
    if guard.lighting:
        for t in (0, 10, 20):
            guard.lighting.record(lit if mode != "single" or t == 10 else dark, dark, t)
    last = lit if mode == "settled" else dark
    current = dark if mode == "dark" else lit.copy()
    if mode == "outside":
        current[100:120, 180:210] = 245
    assert not _observe(guard, dark, 899, last, [])
    row = _candidate(width=78 if mode == "outside" else 48)
    out = _observe(guard, dark, 900, current, [row])
    if mode in ("return", "settled"):
        assert len(out) == 1
        assert out[0]["reason"] == (
            "history_highlight_restored" if mode == "return" else "history_settled_highlight"
        )
    else:
        assert not out


def test_live_history_does_not_learn_candidates_or_motion(scene):
    dark, lit = scene
    guard = StationaryShadow(multilight=True)
    assert not guard.observe(lit, None, frame_id=0, timestamp=0, reference=dark, global_motion=True)
    for i in range(3):
        assert not _observe(guard, dark, 300 * i, lit, [_candidate(selected=False)])
    assert not guard.lighting.times
    for i in (900, 1200, 1500):
        assert not _observe(guard, dark, i, lit, [])
    assert len(guard.lighting.times) == 3
    assert (
        _observe(guard, dark, 1501, lit, [_candidate()])[0]["reason"] == "history_settled_highlight"
    )


@pytest.mark.parametrize(
    "case", ["fade", "motion", "brighten", "jump", "gap", "strong", "disabled", "large"]
)
def test_only_a_small_contained_weak_box_can_become_short_residue(case):
    guard = StationaryShadow(short_residue=case != "disabled")
    width = 40 if case == "large" else 12
    light = np.full((200, 320, 3), 170, np.uint8)
    weak = _candidate(width=width // 2, height=8, selected=case == "strong")
    strong = _candidate(x=141 if case == "motion" else 132, width=width, height=8)
    assert not _observe(guard, None, 0, light, [])
    mid = light.copy()
    mid[100:108, 132:138] = 150
    assert not _observe(guard, None, 1, mid, [weak])
    last = mid.copy()
    last[100:108, 132:138] = {"brighten": 191, "jump": 60}.get(case, 130)
    out = _observe(guard, None, 3 if case == "gap" else 2, last, [strong])
    if case == "fade":
        assert out[0]["reason"] == "short_fade"
    else:
        assert not out


@pytest.mark.parametrize("moving", [False, True])
def test_measured_motion_over_a_prior_light_still_alerts(scene, moving):
    dark, lit = scene
    main, peer, _ = _pair_with_review()
    shadow = main.attach_glass_alert_shadow(
        peer,
        recover_fast=True,
        suppress_glints=True,
        suppress_stationary=True,
        multilight=True,
        short_residue=True,
    )
    main._scene_guard_reference_frame = dark
    last = _result([_candidate()])
    obj = last.candidates[0]
    obj.speed_px_per_sec = 2400
    obj.trajectory = [(100 + 2 / 30, 156, 110)]
    if moving:
        obj.trajectory.insert(0, (100 + 1 / 30, 76, 110))
    main._fast_motion.process = MagicMock(side_effect=[_result([]), last])
    main.process_frame(_frame(dark, 1))
    history = shadow.stationary.lighting
    history.reset()
    for t in (60, 70, 80):
        assert history.record(lit, dark, t)
    main.process_frame(_frame(lit, 2))
    assert not shadow.failures and len(main._last_emitted_alerts) == 1
    assert bool(shadow.alerts) == moving
    if moving:
        assert not shadow.glint_rejections
    else:
        assert shadow.glint_rejections[0]["reason"] == "history_highlight_restored"


def test_pre_roll_never_reads_the_burst_or_future_frames(scene):
    dark, lit = scene

    class Capture:
        def __init__(self):
            self.index = -1
            self.reads = []

        def set(self, prop, index):
            assert prop == cv2.CAP_PROP_POS_FRAMES
            self.index = index
            return True

        def get(self, prop):
            return self.index

        def read(self):
            self.reads.append(self.index)
            self.index += 1
            return True, lit

    cap = Capture()
    main = SimpleNamespace(_scene_guard_reference_frame=dark)
    shadow = SimpleNamespace(stationary=StationaryShadow(multilight=True))
    ids = prime_video_lighting(cap, main, shadow, 4800, 30)
    assert ids == cap.reads == list(range(1200, 4800, 300))
    assert cap.index == 4800
    assert prime_video_lighting(cap, main, shadow, 0, 30) == []
    assert not shadow.stationary.lighting.times
