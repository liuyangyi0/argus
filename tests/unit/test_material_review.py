"""Safety controls for shared, two-mask, post-grading material review."""

from __future__ import annotations

import copy
import numpy as np
import pytest

from argus.prefilter.material_mask import MaterialGlassMask
from argus.validation.material_review import MaterialReview

BOX = [300, 200, 312, 212]


def target(box=BOX, *, speed=480, points=None):
    x, y, r, b = box
    obj = dict(
        class_name="fast_projectile",
        bbox=box,
        track_id=4,
        object_safety_alert_contributed=False,
        speed_px_per_sec=speed,
        trajectory_points=points
        if points is not None
        else [dict(x=(x + r) / 2, y=(y + b) / 2, t=1)],
    )
    return dict(
        id="t",
        type="projectile",
        camera_id="camera",
        zone_id="zone",
        severity="high",
        boxes=[box],
        objects=[obj],
    )


def observation(box=BOX, selected=True):
    x, y, r, b = box
    return dict(bbox=box, centroid=[(x + r) / 2, (y + b) / 2], selected=selected)


def setup(edge=308, coarse=True):
    ref = np.full((1080, 1920, 3), 90, np.uint8)
    glass = np.zeros(ref.shape[:2], bool)
    glass[:, :edge] = True
    initial = np.full_like(glass, coarse)
    return MaterialReview(ref, glass, initial), ref


def sparkle(ref, box=BOX):
    x, y, r, b = box
    frame = ref.copy()
    cx, cy = (x + r) // 2, (y + b) // 2
    frame[cy - 3 : cy + 3, cx - 3 : cx + 3] = 205
    frame[cy - 2 : cy + 2, cx - 2 : cx + 2] = 252
    return frame


def send(model, f, i=1, alert=None, **kw):
    return model.step(
        i, i / 30, f, [target() if alert is None else alert], fast_candidates=[observation()], **kw
    )[0]


def previous(model, ref, box=BOX, i=0):
    model.step(i, i / 30, ref, [], fast_candidates=[observation(box, False)])


@pytest.mark.parametrize(
    "kind", ["anomaly", "persistent_change", "object", "water", "plume", "hybrid", "other"]
)
def test_every_channel_passes_through_both_masks(kind):
    model, ref = setup()
    alert = dict(type=kind, boxes=[BOX], objects=[])
    if kind == "anomaly":
        alert.update(boxes=[], map_support=dict(bbox=BOX))
    if kind == "object":
        alert.update(boxes=[], objects=[dict(bbox=BOX)])
    prior = copy.deepcopy(alert)
    out = send(model, ref, alert=alert)
    assert alert == prior
    assert out["keep"] and out["baseline_keep"]
    (route,) = out["routes"]
    assert route["material"] == "boundary" and route["coarse"] == 1
    assert route["fine"] == pytest.approx(2 / 3) and route["boundary"]


def test_mask_disagreement_unknown_and_non_glass_are_distinct():
    fine = np.zeros((100, 120), bool)
    coarse = fine.copy()
    coarse[:, :60] = True
    fine[:, :50] = True
    mask = MaterialGlassMask("test", fine, coarse_mask=coarse)
    for x, expected in [(10, "glass"), (45, "boundary"), (61, "ordinary")]:
        assert mask.route([x, 10, x + 10, 20], fine.shape)["material"] == expected
    for bbox in [None, [-1, 0, 1, 2], [1, 2, 3], ["bad", 3, 4, 5]]:
        assert mask.route(bbox, fine.shape)["material"] == "unknown"
    assert mask.route_alert(dict(type="object"), fine.shape)[0]["material"] == "unknown"
    assert mask.route([1, 2, 3, 5], (101, 120))["material"] == "unknown"


@pytest.mark.parametrize("edge", [306, 312, 316])
def test_optical_support_not_membership_is_required(edge):
    model, ref = setup(edge)
    f = sparkle(ref)
    first = send(model, f, 0)
    assert first["keep"]
    second = send(model, f, 1)
    assert not second["keep"] and second["baseline_keep"]
    assert second["slow_steps"] == 1 and second["reason"] == "glass_glint"
    assert send(model, ref, i=2)["keep"]


def test_unselected_edge_fragment_can_only_support_a_containing_current_box():
    h, ref = setup()
    previous(h, ref, [308, 204, 312, 209])
    assert not send(h, sparkle(ref))["keep"]
    h.reset()
    previous(h, ref, [309, 204, 313, 209])
    assert send(h, sparkle(ref))["keep"]


@pytest.mark.parametrize(
    "kind",
    [
        "solid",
        "colored",
        "shadow",
        "no_coarse",
        "no_fine",
        "two_boxes",
        "security",
        "path",
        "unknown_speed",
        "unselected",
        "no_location",
    ],
)
def test_glass_is_never_a_blanket_veto(kind):
    h, ref = setup(edge=0 if kind == "no_fine" else 308, coarse=kind != "no_coarse")
    previous(h, ref)
    f = sparkle(ref)
    a = target()
    obj = a["objects"][0]
    if kind == "solid":
        f[200:212, 300:312] = 250
    if kind == "colored":
        f[:, :, 0] = 60
    if kind == "shadow":
        f[200:208, 300:312] = 10
    if kind == "two_boxes":
        a["boxes"].append([440, 230, 443, 235])
    if kind == "security":
        obj["object_safety_alert_contributed"] = True
    if kind == "path":
        obj["shadow_origin"] = "three_points"
    if kind == "unknown_speed":
        obj.pop("speed_px_per_sec")
    if kind == "no_location":
        a = dict(type="projectile")
    d = h.step(1, 1 / 30, f, [a], fast_candidates=[observation(selected=kind != "unselected")])[0]
    assert d["keep"]


def test_measured_fast_displacement_protects_a_white_target():
    h, ref = setup()
    previous(h, ref)
    a = target(points=[dict(t=0, x=126, y=206), dict(t=1 / 30, x=306, y=206)])
    assert send(h, sparkle(ref), alert=a)["reason"] == "motion_protected"


def test_long_single_streak_needs_multiple_slow_observations():
    h, ref = setup()
    previous(h, ref)
    f = sparkle(ref)
    assert send(h, f, alert=target(speed=2040))["keep"]
    assert not send(h, f, 2, target(speed=2040))["keep"]


@pytest.mark.parametrize(
    "kind", ["index", "blocked", "delay", "time", "shape", "manual", "expired"]
)
def test_support_cannot_survive_stream_breaks(kind):
    h, ref = setup()
    previous(h, ref)
    i = 1
    t = 1 / 30
    if kind == "index":
        i = 3
    if kind == "time":
        t = 0
    if kind == "delay":
        t = 0.45
    if kind == "manual":
        h.reset()
    if kind in ("blocked", "shape"):
        h.step(i, t, None if kind == "blocked" else ref[:50], [])
        i = 2
        t = 2 / 30
    if kind == "expired":
        previous(h, ref, i=1)
        for j in range(2, 310):
            h.step(j, j / 30, ref, [])
        i = 310
        t = i / 30
    assert h.step(i, t, sparkle(ref), [target()], fast_candidates=[observation()])[0]["keep"]


def test_companion_requires_a_separate_verified_glint_on_same_pane():
    h, ref = setup(edge=600)
    tiny = [302, 202, 306, 206]
    partner = [400, 200, 412, 212]
    f = sparkle(ref, partner)
    f[202:205, 302:305] = 184
    f[203, 303:305] = 230

    def run(partner_reason):
        h.reset()
        return h.step(
            0,
            0,
            f,
            [target(tiny)],
            fast_candidates=[observation(tiny)],
            glints=[dict(bbox=partner, reason=partner_reason)],
        )[0]

    assert run("stationary_contrast")["keep"]
    assert run("repeated_glint")["reason"] == "companion_glint"
    f[200:212, 400:412] = 90
    assert run("repeated_glint")["keep"]
