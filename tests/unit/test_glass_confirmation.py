"""The static shadow sees only source-time history and never edits its inputs."""

import numpy as np
import pytest

from argus.anomaly.glass_confirmation import GlassConfirmation

_BOX = (40, 36, 78, 66)
_OTHER = (80, 70, 126, 105)


def _scene(value=40):
    return np.full((144, 192, 3), value, np.uint8)


def _changed(image, value=210, box=_BOX):
    x, y, u, v = box
    new = image.copy()
    new[y:v, x:u] = value
    return new


def _tick(guard, step, image, *boxes):
    return guard.observe(image, list(boxes), index=step * 6, timestamp=step / 5)


def _calibrated(background):
    guard = GlassConfirmation(alternate_seconds=1)
    for step in range(11):
        assert _tick(guard, step, background) == []
    return guard


def test_30fps_frames_are_not_equivalent_to_four_static_samples():
    guard = GlassConfirmation()
    image = _scene()
    flags = []
    for i in range(20):
        (kept,) = guard.observe(image, [_BOX], index=i, timestamp=i / 30)
        flags.append(kept)
    assert flags == [False] * 18 + [True, True]
    # Even between sample points, a different box needs its own history.
    assert guard.observe(image, [_OTHER, _BOX], index=20, timestamp=20 / 30) == [False, True]
    assert not guard.proposals


def test_overlapping_chain_needs_four_consecutive_observations():
    guard = GlassConfirmation()
    image = _scene()
    for step in range(3):
        assert _tick(guard, step, image, _BOX) == [False]
    assert _tick(guard, 3, image, _OTHER, _BOX) == [False, True]
    assert _tick(guard, 4, image) == []
    assert _tick(guard, 5, image, _BOX) == [False]
    assert _tick(guard, 6, image, _BOX) == [False]
    assert _tick(guard, 7, image, _BOX) == [False]
    assert _tick(guard, 8, image, _BOX) == [True]


@pytest.mark.parametrize("restart", ["time_gap", "new_source", "smaller_view", "reset"])
def test_continuity_never_spans_a_discontinuity(restart):
    guard = GlassConfirmation()
    image = _scene()
    for step in range(4):
        last = _tick(guard, step, image, _BOX)
    assert last == [True]
    if restart == "reset":
        guard.reset()
    if restart == "smaller_view":
        image = image[:-10]
    step = {"time_gap": 5, "new_source": 0}.get(restart, 4)
    assert _tick(guard, step, image, _BOX) == [False]
    assert not guard.proposals


def test_fresh_candidate_can_use_three_earlier_consistent_contours():
    guard = GlassConfirmation()
    background = _scene()
    appeared = _changed(background)
    _tick(guard, 0, background)
    for sample in range(1, 4):
        _tick(guard, sample, appeared)
        assert not guard.proposals  # No second reference for new proposals yet
    assert _tick(guard, 4, appeared, _OTHER, _BOX) == [False, True]
    assert not guard.proposals
    assert _tick(guard, 5, _changed(background, box=_OTHER), _OTHER) == [False]


def test_contours_are_anchored_to_current_box_not_followed_through_motion():
    guard = GlassConfirmation()
    image = _scene()
    _tick(guard, 0, image)
    for step in range(1, 5):
        box = (10 + 10 * step, 40, 50 + 10 * step, 70)
        flags = _tick(guard, step, _changed(image, box=box), *([box] if step == 4 else []))
    assert flags == [False]
    assert not guard.proposals


def test_new_stationary_proposal_is_not_repeated_between_ticks_or_alongside_existing_box():
    background = _scene()
    guard = _calibrated(background)
    appeared = _changed(background)
    saved = appeared.copy()
    for sample in range(11, 14):
        assert _tick(guard, sample, appeared) == []
        assert guard.proposals == []
    assert _tick(guard, 14, appeared) == []
    assert guard.proposals == [_BOX]
    guard.observe(appeared, [], index=85, timestamp=85 / 30)
    assert not guard.proposals
    assert _tick(guard, 15, appeared, _BOX) == [True]
    assert not guard.proposals
    assert np.array_equal(appeared, saved)
    for sample in range(16, 34):
        _tick(guard, sample, appeared)
    assert not guard.proposals  # no longer new vs either history frame


def test_recent_motion_in_patch_or_surround_prevents_early_proposal():
    background = _scene()
    guard = _calibrated(background)
    for sample in range(11, 15):
        _tick(guard, sample, _changed(background, value=210 if sample % 2 else 160))
    assert not guard.proposals
    guard = _calibrated(background)
    for sample in range(11, 15):
        image = _changed(background)
        if sample == 14:
            image[26:36, 40:78] += 25  # below shape threshold, above motion threshold
        _tick(guard, sample, image)
    assert not guard.proposals


def test_loss_of_reflected_light_does_not_propose_new_dark_object():
    narrow = (40, 40, 112, 52)
    empty = _scene(40)
    light = _changed(empty, 230, narrow)
    guard = _calibrated(light)
    for sample in range(11, 15):
        _tick(guard, sample, empty)
    assert not guard.proposals
    # A similarly shaped dark object on a plain background still qualifies.
    ordinary = _changed(empty, 190, narrow)
    guard = _calibrated(ordinary)
    for sample in range(11, 15):
        _tick(guard, sample, empty)
    assert guard.proposals == [narrow]


def test_two_background_views_filter_recurring_display_but_keep_colored_object():
    first, other, screen = _scene(60), _scene(190), _scene(140)
    guard = GlassConfirmation(alternate_seconds=1)
    _tick(guard, 0, first)
    _tick(guard, 5, other)
    first[:] = 140  # references must survive reuse of captured frames
    other[:] = 140
    for step in range(6, 11):
        assert _tick(guard, step, screen, _BOX) == [False]
    physical = _changed(screen, value=(0, 0, 255))
    for step in range(11, 15):
        accepted = _tick(guard, step, physical, _BOX)
    assert accepted == [True]


def test_second_reference_is_not_adopted_from_an_occupied_sample():
    guard = GlassConfirmation(alternate_seconds=1)
    _tick(guard, 0, _scene(60))
    for step in range(5, 9):
        flags = _tick(guard, step, _scene(190), _BOX)
    assert flags == [True]
    assert not guard.proposals


def test_bilateral_dimming_with_retained_texture_only():
    image = _scene(150)
    image[:, ::3] += 50
    candidate = (50, 40, 130, 100)
    guard = _calibrated(image)
    for step in range(11, 16):
        assert _tick(guard, step, image - 35, candidate) == [False]
    local = image.copy()
    local[40:100, 50:130] -= 35
    for step in range(16, 20):
        flags = _tick(guard, step, local, candidate)
    assert flags == [True]


def test_full_size_proposal_is_reported_in_input_coordinates():
    image = np.full((1080, 1920, 3), 40, np.uint8)
    box = (940, 504, 976, 522)
    guard = _calibrated(image)
    appeared = _changed(image, box=box)
    for step in range(11, 15):
        _tick(guard, step, appeared)
    assert guard.proposals == [box]


def test_invalid_input_and_nonfinite_clock():
    with pytest.raises(ValueError, match="positive"):
        GlassConfirmation(alternate_seconds=0)
    guard = GlassConfirmation()
    with pytest.raises(ValueError, match="source"):
        guard.observe(_scene(), [], index=9, timestamp=float("nan"))
    with pytest.raises(ValueError, match="BGR"):
        _tick(guard, 0, _scene().astype(float))
    with pytest.raises(ValueError, match="box"):
        _tick(guard, 0, _scene(), (-1, 7, 23, 30))
