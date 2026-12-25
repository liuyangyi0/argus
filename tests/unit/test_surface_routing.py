"""Surface review must preserve ordinary motion, especially at borders."""

from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from argus.anomaly.glass_confirmation import GlassConfirmation
from argus.prefilter.glass_regions import GlassPane, GlassRegions
from argus.prefilter.pane_detection import _iou, consensus, find_glass_candidates
from argus.prefilter.shadow_path import ShadowPath
from argus.prefilter.stationary_shadow import StationaryShadow
from argus.preprocessing.alignment import PhaseCorrelator
from scripts import check_fast_pass_regression as gate
from test_fast_pass_regression import _alarm
from test_glass_alert_shadow import _frame
from test_glint_shadow import _flash, _pair_with_review, _point, _result


def _map():
    return GlassRegions(
        version=1,
        camera_id="test_cam",
        reference_size=(640, 480),
        regions=(
            GlassPane(id="a", polygon=((0.25, 0.25), (0.5, 0.25), (0.5, 0.75), (0.25, 0.75))),
        ),
    )


def test_majority_deduplicates_nearly_coincident_edges():
    q = np.asarray(_map().regions[0].polygon, np.float32)
    shifted = q.copy()
    shifted[3, 0] += 1 / 960
    panes = consensus("test_cam", (640, 480), [[q, shifted], [q, shifted], []])
    assert len(panes.regions) == 1
    assert consensus("test_cam", (640, 480), [[q, shifted], [], []]) is None
    assert not find_glass_candidates(_flash())


def test_normalized_pane_overlap_is_symmetric():
    a = np.array([[85, 90], [218, 87], [232, 399], [98, 409]], np.float32) / [960, 540]
    b = a.copy()
    b[:, 0] += 0.001
    b[0, 1] += 0.002
    a, b = a.astype(np.float32), b.astype(np.float32)
    assert 0.97 < _iou(a, b) < 1
    assert _iou(b, a) == pytest.approx(_iou(a, b), abs=0.0001)


def test_detector_uses_the_image_and_finds_a_row_of_framed_panels():
    im = np.full((540, 960, 3), 195, np.uint8)
    rng = np.random.default_rng(203)
    for x in (75, 350, 675):
        im[80:440, x : x + 190] = rng.integers(25, 120, size=(360, 190, 1), dtype=np.uint8)
    samples = [find_glass_candidates(im) for _ in range(3)]
    result = consensus("cam", (960, 540), samples)
    assert result is not None
    assert all(result.contains((x, 200, x + 20, 230), im.shape) for x in (100, 400, 740))
    assert not result.contains((600, 200, 650, 230), im.shape)


@pytest.mark.parametrize("x,filtered", [(300, True), (320, False), (460, False)])
def test_only_fully_inside_repeated_glints_are_filtered(x, filtered):
    main, _, branch = _pair_with_review()
    branch.glass_regions = _map()
    spec = [[_point(x, selected=False)], [_point(x, selected=False)], [], [_point(x)]]
    main._fast_motion.process = MagicMock(side_effect=[_result(rows) for rows in spec])
    for i, rows in enumerate(spec, 1):
        main.process_frame(_frame(_flash(x) if rows else _flash(), i))
    assert branch.failures == 0 and len(main._last_emitted_alerts) == 1
    assert len(branch.alerts) == int(not filtered)
    assert branch.region_decisions[0]["panel"] == ("a" if filtered else None)


def test_rim_needs_multi_light_not_just_a_single_reference_change():
    _, _, branch = _pair_with_review()
    branch.glass_regions = _map()
    branch.stationary = MagicMock()
    box = [300, 190, 320, 210]
    frame = _flash()
    for i, reason in enumerate(
        ("highlight_restored", "history_highlight_restored", "history_highlight_restored")
    ):
        if i == 2:
            box = [310, 190, 330, 210]
        row = dict(_point(), bbox=box, centroid=[(box[0] + box[2]) // 2, 200])
        branch.stationary.observe.return_value = [dict(bbox=box, reason=reason)]
        branch.begin(_frame(frame, i))
        branch.observe_fast(i, i / 30, [row], frame)
        assert bool(branch.glint_rejections) == (i == 1)


def test_movement_across_glass_keeps_a_single_path():
    _, _, branch = _pair_with_review()
    branch.glass_regions = _map()
    for i, x in enumerate((220, 320, 420), 1):
        frame = _flash(x)
        branch.begin(_frame(frame, i))
        branch.observe_fast(i, i / 30, [_point(x, selected=False)], frame)
    assert [p["x"] for p in branch.fast_paths[0]["trajectory_points"]] == [220, 320, 420]


def test_recent_pane_evidence_only_continues_one_unambiguous_spot():
    stationary = StationaryShadow()
    image = _flash()
    for i, x in enumerate([313, 315, 316, 317]):
        stationary.observe(image, [_point(x)], frame_id=i, timestamp=i / 30)
    # A large displacement cannot continue a glass rejection.
    assert stationary.anchored_pane(_point(317)["bbox"], _map(), image.shape) is None
    stationary.reset()
    for i, x in enumerate([315, 315, 316, 317]):
        stationary.observe(image, [_point(x)], frame_id=i, timestamp=i / 30)
    assert stationary.anchored_pane(_point(317)["bbox"], _map(), image.shape) == "a"
    stationary.history[0].append(stationary.history[0][0])
    assert stationary.anchored_pane(_point(317)["bbox"], _map(), image.shape) is None


def test_only_inside_static_boxes_can_be_vetoed_as_glass():
    guard = GlassConfirmation()
    guard._reflection = MagicMock(return_value=True)
    boxes = [(180, 140, 200, 160), (440, 180, 460, 200)]
    for i in range(4):
        flags = guard.observe(_flash(), boxes, index=i, timestamp=i / 5, pane_boxes={boxes[0]})
        assert flags == [False, i == 3]
    assert all(call.args[2] == boxes[0] for call in guard._reflection.call_args_list)


def _path(xs, sizes, partial):
    trial = ShadowPath(recover_partial=partial)
    for i, (x, h) in enumerate(zip(xs, sizes, strict=True)):
        row = [] if x is None else [dict(_point(x, selected=False), bbox=[x - h, 196, x + h, 204])]
        found = trial.observe(row, frame_id=i, timestamp=i / 30, frame_shape=(1080, 1920, 3))
    return bool(found)


def test_partial_is_opt_in_and_never_relaxes_two_conditions():
    assert not _path([100, 200, 300], [2, 10, 10], False)
    assert _path([100, 200, 300], [2, 10, 10], True)
    assert not _path([100, 200, 300], [2, 13, 13], True)
    assert not _path([100, 200, 300], [10, 2, 2], True)
    assert not _path([100, 200, 400], [4, 4, 4], True)
    assert _path([100, 200, None, 600], [4, 4, 4, 4], True)
    assert not _path([100, 200, None, 600], [2, 10, 10, 10], True)


@pytest.mark.parametrize("size", [(960, 540), (540, 960), (1280, 720), (1920, 1080)])
def test_odd_dft_has_no_phantom_translation(size):
    image = np.random.default_rng(4).integers(0, 256, (size[1], size[0]), dtype=np.uint8)
    pc = PhaseCorrelator(downsample=4)
    pc.set_reference(image)
    _, delta = pc.align(image)
    assert delta == pytest.approx((0, 0), abs=0.025)
    moved = cv2.warpAffine(image, np.float32([[1, 0, 4], [0, 1, -4]]), size)
    _, delta = pc.align(moved)
    assert delta == pytest.approx((4, -4), abs=0.25)


def test_regression_scales_source_truth_before_native_alignment():
    item = dict(
        id="test", start=8, end=8, first_match=8, boxes_by_frame={"8": [400, 200, 500, 300]}
    )
    diag = {8: dict(alignment=[10, -3], reason="", shadow="projectile_bypass")}
    alert = {8: [_alarm(8, [190, 103, 240, 153])]}
    assert gate._match(item, diag, alert, (960, 540))["first_iou"] == 1
    assert gate._match(item, diag, alert)["first_match"] is None
