"""Shared scoring rules for polygon and dense material predictions."""

import json

import numpy as np
import pytest

from argus.prefilter.glass_regions import GlassRegions
from argus.validation.material_metrics import glass_mask, mask_metrics, pane_coverage


def _map(*polygons):
    return GlassRegions(
        version=1,
        camera_id="demo",
        reference_size=(8, 4),
        regions=tuple(dict(id=f"p{i}", polygon=p) for i, p in enumerate(polygons)),
    )


_LEFT = ((0, 0), (0.5, 0), (0.5, 1), (0, 1))
_RIGHT = ((0.5, 0), (1, 0), (1, 1), (0.5, 1))


@pytest.mark.parametrize("h", [2, 4, 8])
def test_normalized_frame_edges_rasterize_at_pixel_centres(h):
    mask = glass_mask(_map(_LEFT[::-1]), (h, h * 2, 3))
    assert mask.shape == (h, h * 2)
    assert mask.dtype == bool
    assert mask[:, :h].all()
    assert not mask[:, h:].any()
    assert glass_mask(_map(_LEFT, _RIGHT), mask.shape).all()


def test_slanted_edge_includes_centres_on_edge_and_excludes_other_side():
    tri = ((0, 0), (0.5, 0), (0, 1))
    actual = glass_mask(_map(tri), (2, 4))
    np.testing.assert_array_equal(actual, [[1, 1, 0, 0], [1, 0, 0, 0]])


def test_overlaps_count_once_but_individual_pane_coverage_is_separate():
    middle = ((0.25, 0), (0.75, 0), (0.75, 1), (0.25, 1))
    regions = _map(_LEFT, middle)
    mask = glass_mask(regions, (4, 8))
    assert mask.sum() == 24
    predicted = glass_mask(_map(_LEFT), (4, 8))
    assert pane_coverage(predicted, regions) == {"p0": 1.0, "p1": 0.5}


def test_absent_and_subpixel_panes_have_no_spurious_positive_pixels():
    tiny = _map(((0, 0), (0.01, 0), (0.01, 0.01), (0, 0.01)))
    empty = glass_mask(None, (4, 8))
    assert not empty.any()
    np.testing.assert_array_equal(glass_mask(tiny, (4, 8)), empty)
    assert pane_coverage(~empty, tiny) == {"p0": 0.0}


@pytest.mark.parametrize("shape", [None, (0, 0), (4,), (4, 8, 0), (True, 2), (4, 8.0)])
def test_invalid_raster_shapes_fail(shape):
    with pytest.raises(ValueError, match="shape"):
        glass_mask(None, shape)


def test_view_aspect_mismatch_cannot_silently_rescale_truth():
    with pytest.raises(ValueError, match="aspect"):
        glass_mask(_map(_LEFT), (8, 4))
    with pytest.raises(ValueError, match="aspect"):
        pane_coverage(np.ones((4, 4), bool), _map(_LEFT))


@pytest.mark.parametrize("dtype,fg", [(bool, True), (np.float32, 1), (np.uint8, 255)])
def test_mask_metrics_report_counts_and_ratios_without_mutating_inputs(dtype, fg):
    pred = np.array([[fg, 0, 0], [0, fg, fg]], dtype=dtype)
    truth = np.array([[1, 1, 1], [0, 1, 0]], dtype=bool)
    pred.flags.writeable = truth.flags.writeable = False
    scores = mask_metrics(pred, truth)
    assert json.loads(json.dumps(scores, allow_nan=False)) == {
        "tp_pixels": 2,
        "fp_pixels": 1,
        "fn_pixels": 2,
        "tn_pixels": 1,
        "predicted_pixels": 3,
        "reference_pixels": 4,
        "union_pixels": 5,
        "iou": 2 / 5,
        "precision": 2 / 3,
        "recall": 0.5,
    }


@pytest.mark.parametrize("p,r", [(False, True), (True, False), (False, False)])
def test_missing_foreground_does_not_earn_a_perfect_score(p, r):
    scores = mask_metrics(np.full((2, 4), p), np.full((2, 4), r))
    assert scores["iou"] == scores["precision"] == scores["recall"] == 0.0
    assert scores["fp_pixels"] == 8 * int(p)
    assert scores["fn_pixels"] == 8 * int(r)


@pytest.mark.parametrize(
    "mask",
    [np.empty((2, 0)), np.zeros((2, 3, 1)), [[0.5]], [[np.nan]], [[0, 1, 2]], [[1, 255]]],
)
def test_masks_must_be_binary_and_two_dimensional(mask):
    with pytest.raises(ValueError, match="binary|2D"):
        mask_metrics(mask, mask)


def test_mask_shapes_are_not_broadcast():
    with pytest.raises(ValueError, match="same shape"):
        mask_metrics(np.ones((2, 1)), np.ones((2, 3)))
