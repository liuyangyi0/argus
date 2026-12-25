"""A glass segmentation scopes photometric review without hiding movement."""

import hashlib
import json

import numpy as np
import pytest

from argus.prefilter.material_mask import MaterialGlassMask


def test_frozen_disconnected_mask_with_a_hole():
    image = np.zeros((32, 48), bool)
    image[2:16, 2:16] = True
    image[16:30, 16:30] = True  # diagonal contact is not a shared surface
    image[9, 9] = False
    regions = MaterialGlassMask("a", image)
    assert regions.component_count == 2
    assert regions.region_id((4, 4, 7, 7), image.shape) == "glass-1"
    assert regions.region_id((18, 18, 27, 27), (*image.shape, 3)) == "glass-2"
    for box in ((4, 4, 14, 14), (10, 10, 22, 22)):
        assert not regions.contains(box, image.shape)
        assert regions.interior_id(box, image.shape) is None


def test_guard_pixel_does_not_expand_mask():
    image = np.zeros((32, 48), bool)
    image[2:16, 2:16] = True
    regions = MaterialGlassMask("a", image)
    assert regions.contains((3, 3, 15, 15), image.shape)
    assert not regions.contains((2, 3, 15, 15), image.shape)
    assert regions.interior_id((2, 3, 15, 15), image.shape) == "glass-1"
    assert regions.interior_id((2, 3, 6, 15), image.shape) is None
    assert regions.interior_id((1.99, 3, 15, 15), image.shape) is None
    assert regions.interior_id((2, 3, 16.01, 15), image.shape) is None
    assert not regions.contains((3, 3, 15.01, 15), image.shape)


def test_empty_prediction_is_ordinary_everywhere():
    regions = MaterialGlassMask("a", np.zeros((24, 32), bool))
    assert regions.component_count == 0
    assert not regions.contains((3, 2, 26, 21), (24, 32))
    assert regions.interior_id((3, 2, 26, 21), (24, 32)) is None


def test_saved_evidence_is_an_immutable_snapshot_in_frame_order():
    original = np.ones((64, 48), bool)[::2].T
    original[11, 7] = False
    digest = hashlib.sha256(original.astype(np.uint8).tobytes()).hexdigest()
    regions = MaterialGlassMask("demo", original)
    original.fill(False)
    with pytest.raises(ValueError):
        regions.mask[0, 0] = False
    with pytest.raises(ValueError):
        regions.mask.flags.writeable = True
    assert regions.contains((8, 20, 18, 30), (48, 32))
    assert regions.mask.dtype == np.bool_
    assert not regions.mask[11, 7]
    assert json.loads(json.dumps(regions.model_dump(mode="json"))) == {
        "kind": "material_mask",
        "camera_id": "demo",
        "reference_size": [32, 48],
        "glass_pixels": 32 * 48 - 1,
        "component_count": 1,
        "mask_sha256": digest,
    }


@pytest.mark.parametrize("camera_id", ["", " ", "a" * 129, None, 1])
def test_reject_invalid_camera(camera_id):
    with pytest.raises(ValueError):
        MaterialGlassMask(camera_id, np.zeros((5, 5), bool))


@pytest.mark.parametrize(
    "mask",
    [
        None,
        [[True]],
        np.zeros((5, 5)),
        np.ones((1, 1), np.uint8),
        np.zeros((5, 0), bool),
        np.zeros(4, bool),
        np.zeros((4, 5, 1), bool),
    ],
)
def test_reject_invalid_array(mask):
    with pytest.raises(ValueError):
        MaterialGlassMask("a", mask)


@pytest.mark.parametrize(
    "bad_box",
    [
        None,
        [],
        [1, 2],
        [1, 1, 21, 12],
        [1, 1, 13, 16],
        [-1, 1, 8, 8],
        [True, 1, 10, 10],
        [0, 1, 11, np.nan],
        [2, 2, np.inf, 8],
        ["2", 1, 10, 10],
        [10, 10, 1, 1],
        [1, 1, 1, 10],
    ],
)
def test_reject_invalid_box(bad_box):
    regions = MaterialGlassMask("a", np.ones((15, 20), bool))
    assert regions.region_id(bad_box, (15, 20)) is None
    assert regions.interior_id(bad_box, (15, 20)) is None


@pytest.mark.parametrize("bad_shape", [None, (), (12,), (20, 15), (30, 40), (15.0, 20)])
def test_different_resolution_cannot_reuse_mask(bad_shape):
    regions = MaterialGlassMask("a", np.ones((15, 20), bool))
    assert regions.region_id((2, 2, 9, 9), bad_shape) is None
    assert regions.interior_id((2, 2, 9, 9), bad_shape) is None


def test_fast_path_continues_across_materials():
    from test_glass_alert_shadow import _frame
    from test_glint_shadow import _flash, _pair_with_review, _point

    _, _, branch = _pair_with_review()
    mask = np.zeros((480, 640), bool)
    mask[:, :320] = True
    branch.glass_regions = MaterialGlassMask("test_cam", mask)
    for i, x in enumerate([220, 320, 420], 1):
        frame = _flash(x)
        branch.begin(_frame(frame, i))
        branch.observe_fast(i, i / 30, [_point(x, selected=False)], frame)
        assert branch.region_decisions[0]["panel"] == ("glass-1" if i == 1 else None)
    assert [p["x"] for p in branch.fast_paths[0]["trajectory_points"]] == [220, 320, 420]
