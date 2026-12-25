"""Causality and retention tests for the opt-in, post-grading history review."""

import numpy as np
import pytest

from argus.validation.static_history import StaticHistory

BOX = [64, 50, 76, 62]
ROI = np.s_[50:62, 64:76]


def event(uid="first", *, box=BOX, **kwargs):
    obj = dict(
        class_name="static_foreign", track_id=8, bbox=box, object_safety_alert_contributed=False
    )
    return dict(
        dict(
            type="persistent_change",
            id=uid,
            severity="medium",
            boxes=[box],
            camera_id="cam",
            zone_id="a",
            objects=[obj],
        ),
        **kwargs,
    )


def base():
    return np.full((120, 160, 3), 150, np.uint8)


def history(ref=None, glass=True):
    ref = base() if ref is None else ref
    return StaticHistory(ref, np.full(ref.shape[:2], glass, bool))


def item(color=60):
    img = base()
    img[ROI] = color
    return img


def prime(h, frames):
    for i, f in enumerate(frames):
        assert h.step(i, float(i), f, []) == []


def test_same_appearance_new_id_keeps_the_first_and_expires():
    h = history()
    for i in range(63):
        evt = event(str(i))
        evt["objects"][0]["track_id"] = i
        decisions = h.step(i, i, item(), [evt] if i in (0, 4, 40, 62) else [])
        if i in (0, 62):
            assert decisions[0]["keep"]
        if i in (4, 40):
            assert decisions[0] == dict(
                keep=False, reason="continuous_repeat", first_frame=0, first_id="0", glass=1.0
            )


@pytest.mark.parametrize(
    "override",
    [
        dict(zone_id="b"),
        dict(camera_id="other"),
        dict(severity="high"),
        dict(type="anomaly"),
        dict(type="projectile"),
        dict(type="water"),
    ],
)
def test_cross_scope_or_other_channels_cannot_merge(override):
    h = history()
    h.step(0, 0, item(), [event()])
    for i in range(1, 5):
        h.step(i, i, item(), [])
    assert h.step(5, 5, item(), [event("second", **override)])[0]["keep"]


def test_prior_placement_does_not_validate_a_reinserted_foreground():
    h = history()
    for i in range(36):
        report = i in (10, 35)
        f = item() if 10 <= i < 19 or i >= 33 else base()
        d = h.step(i, i, f, [event(str(i))] if report else [])
        if report:
            assert d[0]["keep"]


def test_near_identical_box_but_a_small_second_item_breaks_continuity():
    h = history()
    for i in range(10):
        h.step(i, i, item(), [event()] if not i else [])
    f = item()
    f[51, 76] = 255
    assert h.step(10, 10, f, [event("other", box=[64, 50, 77, 62])])[0]["keep"]


def test_old_uninterrupted_foreground_cannot_become_background():
    h = history()
    prime(h, [base()] * 50 + [item()] * 1000)
    outcome = h.step(1050, 1050, item(), [event()])[0]
    assert outcome["keep"] and 90 < outcome["samples"] <= 270


@pytest.mark.parametrize("gap", ["frame", "clock", "blocked", "size", "nan"])
def test_history_cannot_span_discontinuities(gap):
    h = history()
    for i in range(20):
        h.step(i, i, item(), [event()] if not i else [])
    if gap in ("blocked", "size", "nan"):
        frame = {"blocked": None, "size": base()[:100], "nan": base()}[gap]
        assert h.step(20, float("nan") if gap == "nan" else 20, frame, [event()])[0]["keep"]
        result = h.step(21, 21, item(), [event("other")])
    else:
        result = h.step(
            21 if gap == "frame" else 20, 19 if gap == "clock" else 20, item(), [event("other")]
        )
    assert result[0]["reason"] == "cold_start"


def flicker():
    return [item((60, 88, 170, 125)[(i // 3) % 4]) for i in range(60)]


def test_recurrent_background_requires_a_departure_and_older_matches():
    h = history()
    prime(h, flicker() + [base()] * 6)
    d = h.step(66, 66, item(), [event()])[0]
    assert not d["keep"] and d["reason"] == "recurring_appearance"
    assert d["matches"] >= 2 and d["nearest_frame"] <= 56


def test_changing_content_inside_history_but_a_new_colour_is_protected():
    h = history()
    prime(h, flicker() + [base()] * 6)
    f = item()
    f[50:56, 64:76] = 88
    d = h.step(66, 66, f, [event()])[0]
    assert not d["keep"] and d["reason"] == "variable_reflection"
    f[51, 65] = (0, 0, 255)
    assert h.step(67, 67, f, [event()])[0]["keep"]


def test_recovery_needs_a_departure_and_current_frame_is_excluded():
    h = history()
    prime(h, [base()] * 12 + [item()] * 2)
    d = h.step(14, 14, base(), [event()])[0]
    assert not d["keep"] and d["reason"] == "returned_background" and d["samples"] == 14


@pytest.mark.parametrize(
    "change",
    [
        dict(track_id="Simplex-1"),
        dict(track_id=True),
        dict(object_safety_alert_contributed=True),
        dict(observed=False),
        dict(class_name="unclassified"),
    ],
)
def test_independent_and_ambiguous_evidence_is_protected(change):
    h = history()
    prime(h, flicker() + [base()] * 6)
    evt = event()
    evt["objects"][0].update(change)
    assert h.step(66, 66, item(), [evt])[0]["keep"]


def test_simultaneous_overlap_and_large_regions_preserved():
    h = history()
    prime(h, flicker() + [base()] * 6)
    assert all(d["keep"] for d in h.step(66, 66, item(), [event(), event("other")]))
    assert h.step(67, 67, item(), [event(box=[0, 0, 150, 100])])[0]["reason"] == "large_foreground"


def test_history_does_not_suppress_non_glass():
    h = history(glass=False)
    prime(h, flicker() + [base()] * 6)
    assert h.step(66, 66, item(), [event()])[0]["keep"]


@pytest.mark.parametrize("distributed", [True, False])
def test_broad_shadow_and_isolated_change(distributed):
    ref = base()
    ref[:, ::2] = 95
    f = ref.copy()
    f[ROI] -= 36
    if distributed:
        f = ref - 36
    h = history(ref)
    prime(h, [ref] * 17)
    d = h.step(17, 17, f, [event()])[0]
    assert d["keep"] is not distributed
    if distributed:
        assert d["reason"] == "distributed_light"


@pytest.mark.parametrize("synchronized", [True, False])
def test_darkening_needs_simultaneous_support_beyond_the_box(synchronized):
    ref = base()
    ref[:, ::2] = 100
    f = ref - 40
    f[50:56, 64:76] = ref[50:56, 64:76] - 20
    f[56:62, 64:76] = ref[56:62, 64:76] - 80
    h = history(ref)
    old = ref.copy() if synchronized else ref - 40
    old[ROI] = ref[ROI]
    prime(h, [old] * 16 + [f] * 4)
    d = h.step(20, 20, f, [event()])[0]
    assert d["keep"] is not synchronized
    if synchronized:
        assert d["reason"] == "moving_shadow"
        assert d["synchronous_outside"] >= 1.5


def test_bad_mask_geometry_rejected():
    with pytest.raises(ValueError):
        StaticHistory(base(), np.ones((80, 90), bool))
