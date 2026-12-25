"""Motion recovery requires real, compatible observations, not a widened alert gate."""

from types import SimpleNamespace

import numpy as np
import pytest

from argus.prefilter.temporal_projectile import TemporalProjectile
from test_glass_alert_shadow import _frame, _pair
from test_glint_shadow import _pair_with_review


def _image(x=None, *, scale=1, value=230):
    image = np.full((270, 480, 3), 60, np.uint8)
    if x is not None:
        image[100:120, x : x + 16] = value
    return image.repeat(scale, axis=0).repeat(scale, axis=1)


def _observe(stage, x, i, *, available=True, emit=True, scale=1):
    image = _image(x, scale=scale) if available else None
    return stage.observe(image, i, i / 30, can_emit=emit)


def _warm():
    stage = TemporalProjectile(18)
    for i in range(6):
        assert _observe(stage, None, i) is None
    return stage


@pytest.mark.parametrize("scale", [1, 2, 4])
@pytest.mark.parametrize("samples", [[20, 50, 80], [20, None, 80, 110], [20, 50, None, 110]])
def test_only_current_measured_endpoint_with_one_gap(scale, samples):
    stage = TemporalProjectile(18)
    for i in range(6):
        assert not _observe(stage, None, i, scale=scale)
    for i, x in enumerate(samples, 6):
        event = _observe(stage, x, i, scale=scale)
        if i < 5 + len(samples):
            assert not event
    x = samples[-1]
    assert event["bbox"] == [n * scale for n in (x, 100, x + 16, 120)]
    assert event["shadow_origin"] == "temporal_three_points"
    assert [p["x"] for p in event["trajectory_points"]] == [
        (j + 8) * scale for j in samples if j is not None
    ]
    assert not _observe(stage, x + 30, i + 1, scale=scale)
    assert not _observe(stage, None, i + 2, scale=scale)  # no departure ghost


@pytest.mark.parametrize("samples", [[30, 30, 30], [20, 50, 20], [20, 30, 40], [20, 50, 150]])
def test_static_blinks_reversals_and_incompatible_speed(samples):
    stage = _warm()
    for i, x in enumerate(samples, 6):
        assert _observe(stage, x, i) is None


@pytest.mark.parametrize("break_kind", ["missing", "cut", "time", "shape", "seek", "reset"])
def test_gap_or_widespread_change_breaks_history(break_kind):
    stage = _warm()
    assert not _observe(stage, 20, 6)
    assert not _observe(stage, 50, 7)
    if break_kind == "missing":
        assert not _observe(stage, 80, 8, available=False)
    elif break_kind == "cut":
        image = np.full((270, 480, 3), 210, np.uint8)
        assert not stage.observe(image, 8, 8 / 30, can_emit=False)
    elif break_kind == "time":
        assert not stage.observe(_image(80), 8, 7 / 30, can_emit=True)
    elif break_kind == "shape":
        assert not _observe(stage, 80, 8, scale=2)
    elif break_kind == "reset":
        stage.reset()
    assert not _observe(stage, 110, 9)


def test_localized_history_never_emits_during_a_global_skip():
    stage = _warm()
    for i, x in enumerate((20, 50, 80), 6):
        assert _observe(stage, x, i, emit=False) is None
    result = _observe(stage, 110, 9)
    assert result["bbox"] == [110, 100, 126, 120]


def test_old_and_new_paths_share_motion_only_if_already_reported():
    stage = _warm()
    for i, x in enumerate((20, 50, 80), 6):
        path = _observe(stage, x, i)
    shape = (270, 480, 3)
    prior = dict(path, shadow_origin="three_points")
    assert not stage.repeated(path, shape)
    stage.remember([SimpleNamespace(detected_objects=[prior])])
    assert stage.repeated(path, shape)
    assert not stage.repeated(prior, shape)
    for shifted in (
        [dict(p, t=p["t"] + 1) for p in path["trajectory_points"]],
        [dict(p, y=p["y"] + 40) for p in path["trajectory_points"]],
        list(reversed(path["trajectory_points"])),
    ):
        assert not stage.repeated(dict(path, trajectory_points=shifted), shape)
    stage.reset()
    assert not stage.repeated(path, shape)


def test_opt_in_only_and_ordinary_trajectory_keeps_priority():
    main, peer, branch = _pair_with_review()
    assert branch.temporal is None
    with pytest.raises(ValueError, match="normalized"):
        main.attach_glass_alert_shadow(peer, recover_fast=True, temporal_recovery=True)
    branch = main.attach_glass_alert_shadow(
        peer, recover_fast=True, normalize_motion=True, temporal_recovery=True
    )
    for i, x in enumerate([None] * 6 + [20, 50, 80]):
        image = _image(x)
        rows = (
            []
            if x is None
            else [
                dict(
                    bbox=[x, 100, x + 16, 120],
                    centroid=[x + 8, 110],
                    selected=False,
                    confidence=0.51,
                )
            ]
        )
        branch.begin(_frame(image, i))
        branch.observe_fast(i, i / 30, rows, image)
    assert [p["shadow_origin"] for p in branch.fast_paths] == ["three_points"]


def test_globally_skipped_images_cannot_trigger_alerts_or_bypass_a_strong_box():
    main, peer = _pair()
    for pipeline in (main, peer):
        pipeline.camera_config.detection_shadow.trajectory = True
    branch = main.attach_glass_alert_shadow(
        peer, recover_fast=True, normalize_motion=True, temporal_recovery=True
    )
    for i, x in enumerate([None] * 6 + [20, 50, 80]):
        image = _image(x)
        branch.begin(_frame(image, i))
        branch.observe_fast(i, i / 30, None, image, global_motion=True)
        assert not branch.fast_paths
    image = _image(110)
    branch.begin(_frame(image, 9))
    candidate = dict(bbox=[110, 100, 126, 120], centroid=[118, 110], selected=True, confidence=0.7)
    branch.observe_fast(9, 9 / 30, [candidate], image)
    assert not branch.fast_paths
