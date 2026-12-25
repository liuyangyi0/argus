"""Offline segmentation contracts: weights are optional and never fetched by tests."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from argus.prefilter.dms_material import (
    DMSMaterialSegmenter,
    GLASS_CLASS,
    _prepare,
    majority_glass,
    refine_glass,
)
from scripts import replay_fast_pass_regression as replay
from scripts.compare_glass_material import _variant, infer


def test_rgb_normalization_and_aspect():
    img = np.empty((9, 16, 3), np.uint8)
    img[:] = [15, 100, 235]
    x = _prepare(img)
    assert x.shape == (1, 3, 288, 512) and x.dtype == np.float32
    assert x[0, :, 0, 0] == pytest.approx(
        (np.array([235, 100, 15]) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225], abs=1e-6
    )
    assert _prepare(img[:, :7]).shape == (1, 3, 512, 399)


@pytest.mark.parametrize(
    "img", [None, np.zeros((0, 5, 3), np.uint8), np.zeros((4, 5, 3)), np.zeros((4, 5), np.uint8)]
)
def test_invalid_input(img):
    with pytest.raises(ValueError):
        _prepare(img)


def test_weights_checked_before_torchscript_load(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    path = tmp_path / "DMS46_v1.pt"
    path.write_bytes(b"untrusted data")
    load = Mock()
    monkeypatch.setattr(torch.jit, "load", load)
    with pytest.raises(ValueError, match="checksum"):
        DMSMaterialSegmenter(path)
    load.assert_not_called()


def test_dense_subset_index_and_no_label_interpolation():
    torch = pytest.importorskip("torch")
    labels = torch.tensor([[[[18, 20], [39, 23]]]])
    model = object.__new__(DMSMaterialSegmenter)
    model._model = Mock(return_value=(labels, torch.tensor([1])))
    frame = np.zeros((8, 8, 3), np.uint8)
    result = model.glass(frame)
    assert GLASS_CLASS == 18 and result.sum() == 16 and result[:4, :4].all()
    assert set(np.unique(model.labels(frame))) == {18, 20, 39, 23}
    model._model.return_value = (torch.full((1, 1, 2, 3), 46),)
    with pytest.raises(ValueError, match="labels"):
        model.labels(frame)


def test_majority_preserves_holes_and_partial_surfaces():
    mask = np.ones((40, 60), bool)
    mask[12:16, 7:14] = False
    mask[:, 25:45] = False
    assert np.array_equal(majority_glass([mask, ~mask, mask]), mask)
    for bad in ([mask, mask], [mask, mask, mask[:2]], [mask, mask, mask.astype(np.uint8)]):
        with pytest.raises(ValueError):
            majority_glass(bad)


def test_semantic_startup_has_no_geometric_fallback(monkeypatch):
    seen = []

    class Cap:
        def set(self, key, i):
            seen.append(i)
            return True

        def read(self):
            return True, np.zeros((90, 160, 3), np.uint8)

        def get(self, key):
            return seen[-1] + 1

    mask = np.zeros((90, 160), bool)
    detector = SimpleNamespace(glass=Mock(return_value=mask))
    geometry = Mock(side_effect=AssertionError("geometry was used"))
    monkeypatch.setattr(replay, "find_glass_candidates", geometry)
    result = replay._startup_map(Cap(), 30, material_model=detector)
    assert seen == [0, 15, 30] and detector.glass.call_count == 3
    assert result is not None and not result.mask.any()
    geometry.assert_not_called()


def test_incompatible_modes_fail_before_opening_video(tmp_path):
    args = (tmp_path / "missing", tmp_path / "out", tmp_path / "config")
    with pytest.raises(ValueError, match="one glass source"):
        replay.replay(*args, auto_glass=True, material_weights=tmp_path / "weights.pt")
    with pytest.raises(ValueError, match="requires a material model"):
        replay.replay(*args, refine_material=True)


def test_refinement_is_local_and_preserves_empty_full_and_unseeded():
    image = np.zeros((100, 150, 3), np.uint8)
    for m in [
        np.zeros(image.shape[:2], bool),
        np.ones(image.shape[:2], bool),
        np.eye(100, 150, dtype=bool),
    ]:
        assert np.array_equal(refine_glass(m, image), m)
    m = np.zeros(image.shape[:2], bool)
    m[20:70, 20:80] = True
    image[m] = 224
    a = refine_glass(m, image)
    assert np.array_equal(a, refine_glass(m, image))
    assert a[40:50, 40:50].all() and not a[:, 100:].any()
    with pytest.raises(ValueError):
        refine_glass(~m, image[:50])


def test_pair_and_crop_use_same_coordinates():
    frame = np.full((100, 200, 3), 80, np.uint8)
    y, x = np.indices(frame.shape[:2])
    mask = ((x - 90) ** 2 + (y - 50) ** 2) < 30**2
    frame[mask] = (220, 155, 95)
    cropped = _variant(frame, "center")
    target = _variant(mask, "center")
    assert cropped.shape[:2] == target.shape == (60, 120)
    assert np.array_equal(target, cropped[:, :, 0] > 128)
    assert np.array_equal(_variant(mask, "grey"), mask)
    model = SimpleNamespace(glass=lambda f: f[:, :, 0] > 128)
    result = infer([cropped] * 3, "cam", model)
    assert np.array_equal(result["dms"][0], target)
    assert set(result) == {"dms", "geometry", "refined"}
    assert not result["geometry"][0].any()
