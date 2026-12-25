"""An independent contour, corroboration or missing geometry must survive review."""

import copy
import hashlib
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from argus.validation.appearance_review import review
from scripts import replay_fast_pass_regression as fast
from scripts.review_appearance_replay import _load_mask, _registered


BOX = [45, 35, 175, 170]


def _event(kind="persistent_change"):
    if kind == "anomaly":
        return dict(
            type=kind,
            boxes=[],
            objects=[],
            severity="info",
            score=0.57,
            map_support=dict(bbox=BOX, peak=0.57),
        )
    obj = dict(bbox=BOX, track_id=3, class_name="static_foreign")
    return dict(type=kind, boxes=[BOX], objects=[obj])


@pytest.fixture
def images():
    ref = np.full((220, 270, 3), 125, dtype=np.uint8)
    ref[:, 10::16] = 205
    ref[:, 11::16] = 205
    return ref - 32, ref, np.ones(ref.shape[:2], dtype=bool)


def _review(event, images):
    return review(event, *images, ssim_threshold=0.7)


def test_shadow_with_preserved_texture_only_on_material(images):
    evt = _event()
    original = copy.deepcopy(evt)
    result = _review(evt, images)
    assert result["reason"] == "glass_light_change" and not result["keep"]
    assert evt == original
    images[2][:] = False
    assert _review(evt, images)["keep"]


def test_known_structure_restored(images):
    frame, ref, _ = images
    frame[:] = ref
    assert _review(_event(), images)["reason"] == "reference_restored"


def test_textureless_or_local_only_change_is_not_evidence(images):
    frame, ref, _ = images
    frame[:, :], ref[:, :] = 93, 125
    assert _review(_event(), images)["keep"]


def test_enclosed_darkening_with_unchanged_surround_is_preserved(images):
    frame, ref, _ = images
    frame[:] = ref
    frame[35:170, 45:175] -= 32
    assert _review(_event(), images)["keep"]


@pytest.mark.parametrize("channel", ["anomaly", "persistent_change"])
@pytest.mark.parametrize("bgr", [(0, 0, 0), (140, 90, 134), (245, 245, 245)])
def test_contrast_and_color_protect_a_true_object_even_on_glass(images, channel, bgr):
    frame, _, _ = images
    frame[56:140, 60:105] = bgr
    assert _review(_event(channel), images)["keep"]


@pytest.mark.parametrize("kind", ["projectile", "water", "plume", "hybrid", "object"])
def test_unrelated_channels_are_unchanged(kind, images):
    assert _review(_event(kind), images)["keep"]


def test_independent_static_and_ambiguous_objects_preserved(images):
    for obj in (
        dict(track_id="simplex-1"),
        dict(object_safety_alert_contributed=True),
        dict(class_name="fast_projectile"),
        dict(track_id=None),
    ):
        evt = _event()
        evt["objects"][0].update(obj)
        assert _review(evt, images)["keep"]
    evt = _event()
    evt["objects"] *= 2
    assert _review(evt, images)["keep"]


def test_weak_unconfirmed_local_component_below_parent_threshold(images):
    event = _event("anomaly")
    assert _review(event, images)["reason"] == "weak_local_component"
    assert _review(dict(event, score=0.7), images)["keep"]
    assert _review(dict(event, severity="high"), images)["keep"]
    assert _review(dict(event, objects=[{"class_name": "item"}]), images)["keep"]
    assert _review(dict(event, boxes=[BOX]), images)["keep"]
    for peak in (0.7, 1.0, None, float("nan"), 0.0):
        event["map_support"]["peak"] = peak
        assert _review(event, images)["keep"]
    del event["map_support"]
    assert _review(event, images)["keep"]


def test_missing_geometry_fails_open(images):
    evt = _event()
    frame, ref, glass = images
    for vals in ((None, ref, glass), (frame, ref[:20], glass), (frame, ref, None)):
        assert _review(evt, vals)["keep"]
    for box in ([-1, 0, 10, 10], [1, 1, 1, 2], [0, 0, 300, 400], None):
        evt["objects"][0]["bbox"] = box
        evt["boxes"] = [box]
        assert _review(evt, images)["keep"]


def test_replay_uses_recorded_warp_before_negative_micro_shift(images):
    frame, ref, _ = images
    h = [[1, 0, 5], [0, 1, 0], [0, 0, 1]]
    diag = dict(
        outcome="normal", scene="alignable", normalized=True, homography=h, alignment=[2, 0]
    )
    corrected = _registered(frame, ref, diag, 5)
    assert np.array_equal(corrected[:, 3:-2], frame[:, :-5])
    assert np.array_equal(corrected[:, :3], ref[:, 2:5])
    assert _registered(frame, ref, dict(diag, outcome="blocked"), 5) is None
    with pytest.raises(ValueError, match="normalization"):
        _registered(frame, ref, dict(diag, normalized=False), 5)
    with pytest.raises(ValueError, match="homography"):
        _registered(frame, ref, dict(diag, homography=None), 5)


def test_material_digest_and_size_are_verified(images, tmp_path):
    mask = images[2]
    path = tmp_path / "mask.png"
    assert cv2.imwrite(str(path), mask.astype("uint8") * 255)
    metadata = dict(
        reference_size=list(mask.shape[::-1]),
        mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
    )
    assert np.array_equal(_load_mask(path, metadata), mask)
    with pytest.raises(ValueError, match="mask mismatch"):
        _load_mask(path, dict(metadata, mask_sha256="wrong"))


def test_map_support_is_separate_from_objects(monkeypatch):
    heat = np.zeros((10, 10), np.float32)
    heat[1:4, 2:8] = 0.6
    monkeypatch.setattr(fast, "serialize", lambda a: dict(type=a.kind, objects=[], boxes=[]))
    a = SimpleNamespace(heatmap=heat, frame_number=8, kind="anomaly")
    b = SimpleNamespace(heatmap=heat, frame_number=8, kind="projectile")
    first, other = fast._with_support([a, b], 8, (300, 200))["alerts"]
    assert first["boxes"] == [] and first["objects"] == []
    assert first["map_support"]["bbox"] == [60, 20, 240, 80]
    assert first["map_support"]["fraction"] == pytest.approx(0.18)
    assert first["map_support"]["peak"] == pytest.approx(0.6)
    assert "map_support" not in other
