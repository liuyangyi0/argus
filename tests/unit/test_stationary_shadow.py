"""Checks for temporal residue and light changes on the isolated fast lane."""

import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from argus.prefilter.fast_motion import FastMotionDetector
from argus.prefilter.stationary_shadow import StationaryShadow
from test_glint_shadow import _frame, _pair, _result


def _image():
    return np.full((480, 640, 3), 80, np.uint8)


def _box(*, selected=True, x=200):
    return dict(
        bbox=[x, 180, x + 80, 220],
        centroid=[x + 40, 200],
        confidence=0.64 if selected else 0.51,
        selected=selected,
    )


def _observe(guard, i, image, candidates, reference=None, **kwargs):
    return guard.observe(
        image, candidates, frame_id=i, timestamp=i / 30, reference=reference, **kwargs
    )


def _reference():
    ref = _image()
    ref[180:220, 200:240] = 250
    return ref


def test_stationary_requires_distinct_aligned_observations_and_small_change():
    guard = StationaryShadow()
    image = _image()
    # Three simultaneous boxes must not count as three times.
    assert not _observe(guard, 0, image, [_box(selected=False)] * 3)
    assert not _observe(guard, 1, image, [_box()])
    assert not _observe(guard, 2, image, [_box(selected=False)])
    records = _observe(guard, 3, image, [_box()])
    assert records[0]["reason"] == "stationary_contrast"
    assert records[0]["previous_overlap_frames"] == 3
    json.dumps(records, allow_nan=False)
    # A new surface entering at the same position should survive.
    assert not _observe(guard, 4, _reference(), [_box()])


def test_saturated_footprint_requires_both_prior_pixels_and_reference():
    guard = StationaryShadow()
    base = _image()
    ref = _reference()
    assert not _observe(guard, 0, base, [], ref)
    decisions = _observe(guard, 1, ref, [_box()], ref)
    assert decisions[0]["reason"] == "highlight_restored"
    assert _observe(guard, 2, ref, [_box()], ref)[0]["reason"] == "settled_highlight"
    guard.reset()
    assert not _observe(guard, 0, base, [])
    assert not _observe(guard, 1, ref, [_box()])


def test_do_not_hide_a_change_extending_outside_the_light():
    guard = StationaryShadow()
    ref = _reference()
    assert not _observe(guard, 0, ref, [_box(selected=False)], ref)
    changed = ref.copy()
    changed[180:220, 215:268] = 10
    assert not _observe(guard, 1, changed, [_box()], ref)


def test_occlusion_needs_preceding_box_even_on_a_known_light():
    ref = _reference()
    changed = ref.copy()
    changed[180:220, 200:222] = 65
    for expect, previous in ((False, []), (True, [_box(selected=False)])):
        guard = StationaryShadow()
        assert not _observe(guard, 0, ref, previous, ref)
        got = _observe(guard, 1, changed, [_box()], ref)
        assert bool(got) == expect
        if got:
            assert got[0]["reason"] == "highlight_edge"


@pytest.mark.parametrize(
    "fault", ["gap", "missing", "new_ref", "invalid", "clock", "size", "outside"]
)
def test_source_and_geometry_discontinuities_do_not_suppress(fault):
    img = _image()
    guard = StationaryShadow()
    ref = _reference()
    for i in range(3):
        assert not _observe(guard, i, img, [_box(selected=False)], ref)
    if fault == "new_ref":
        ref = ref.copy()
    if fault == "missing":
        assert not _observe(guard, 3, img, None, ref)
    if fault == "invalid":
        assert not _observe(guard, 3, img, [{}], ref)
    if fault == "size":
        assert not _observe(guard, 3, img[:150], [_box()], ref)
    if fault == "outside":
        assert not _observe(guard, 3, img, [_box(x=590)], ref)
    if fault == "clock":
        assert not guard.observe(img, [_box()], frame_id=3, timestamp=0, reference=ref)
        return
    assert not _observe(guard, 3 if fault == "new_ref" else 4, img, [_box()], ref)


def test_global_motion_never_counts_as_an_observation_or_bridges_a_track():
    stage = StationaryShadow()
    img = _image()
    for i in range(3):
        assert not _observe(stage, i, img, [_box(selected=False)])
    assert not _observe(stage, 3, img, None, global_motion=True)
    assert not _observe(stage, 4, img, [_box()])
    # A valid registered image still lets us verify an unchanged light.
    ref = _reference()
    assert not _observe(stage, 5, img, None, ref, global_motion=True)
    assert _observe(stage, 6, img, [_box()], ref)[0]["reason"] == "settled_highlight"


def test_scene_streak_breaks_the_track_but_keeps_brightness_for_the_next_frame():
    detector = FastMotionDetector(max_motion_fraction=0.1)
    detector.enable_candidate_review(0.45)
    image = _image()
    assert not detector.process(image, timestamp=1).scene_streak
    image[20:24, 20:230] = 255
    broken = detector.process(image, timestamp=1 + 1 / 30)
    assert broken.scene_streak and broken.review_candidates is None and not broken.has_detection
    main, peer = _pair()
    for p in (main, peer):
        p.camera_config.detection_shadow.trajectory = True
    shadow = main.attach_glass_alert_shadow(
        peer, recover_fast=True, suppress_glints=True, suppress_stationary=True
    )
    main._scene_guard_reference_frame = _reference()
    strong = dict(_box(), confidence=0.8)
    main._fast_motion.process = MagicMock(side_effect=[broken, _result([strong])])
    for i in (1, 2):
        main.process_frame(_frame(image, i))
    assert len(main._last_emitted_alerts) == 1
    assert not shadow.failures and not shadow.alerts
    assert shadow.glint_rejections[0]["reason"] == "settled_highlight"
    assert shadow.glint_rejections[0]["previous_overlap_frames"] == 0


@pytest.mark.parametrize("measured", [False, True])
def test_only_measured_track_speed_can_override_residue_and_main_is_untouched(measured):
    main, peer = _pair()
    for p in (main, peer):
        p.camera_config.detection_shadow.trajectory = True
    shadow = main.attach_glass_alert_shadow(
        peer, recover_fast=True, suppress_glints=True, suppress_stationary=True
    )
    rows = [_result([_box(selected=False)]) for _ in range(3)]
    # Keep both branches alertable so only the presence of measured motion differs.
    last = _result([dict(_box(), confidence=0.8)])
    obj = last.candidates[0]
    obj.speed_px_per_sec = 2400
    obj.trajectory = [(100 + 4 / 30, 240.0, 200.0)]
    if measured:
        obj.trajectory.insert(0, (100 + 3 / 30, 160.0, 200.0))
    main._fast_motion.process = MagicMock(side_effect=[*rows, last])
    main._on_alert = MagicMock()
    for i in range(1, 5):
        main.process_frame(_frame(_image(), i))
    assert shadow.failures == 0
    assert bool(shadow.alerts) == measured
    assert bool(shadow.glint_rejections) != measured
    assert len(main._last_emitted_alerts) == 1
    assert peer.stats.alerts_emitted == 0
    main._on_alert.assert_called_once()
