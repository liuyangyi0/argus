"""Positive controls for history, motion, and pre-delivery audit of a single view."""

import json

import numpy as np
import pytest

from argus.prefilter.material_mask import MaterialGlassMask
from argus.prefilter.primary_glint import PrimaryGlintReview
from scripts.check_event_decisions import FIXTURE, _valid_primary_veto, check_normal_glints

BOX = [64, 62, 84, 78]


def _scene(*, glass=True, samples=3):
    ref = np.random.default_rng(37).integers(50, 140, (192, 320, 3), dtype=np.uint8)
    ref[62:78, 64:84] = 252
    mask = np.full(ref.shape[:2], glass, dtype=bool)
    gate = PrimaryGlintReview(MaterialGlassMask("c", mask, coarse_mask=mask), ref, background=True)
    for t in range(0, 10 * samples, 10):
        assert gate.background.lighting.record(ref.copy(), ref, t)
    return gate, ref


def _observe(gate, frame, i, *, x=74, box=BOX, stream="c", selected=True, protected=False):
    row = dict(bbox=box, centroid=[x, 70], confidence=0.78, selected=selected)
    kw = dict(index=i, timestamp=21 + i / 30, stream=stream)
    gate.observe(frame, [row], corroborated={tuple(box)} if protected else set(), **kw)
    return kw


def _alert(*xs, box=BOX):
    obj = dict(
        class_name="fast_projectile", track_id=2, bbox=box,
        speed_px_per_sec=30 * abs(xs[-1] - xs[0]),
        trajectory_points=[dict(x=x, y=70, t=i / 30) for i, x in enumerate(xs)],
        object_safety_alert_contributed=False,
    )
    return dict(type="projectile", boxes=[box], objects=[obj])


def test_independent_registered_past_only():
    gate, ref = _scene(samples=2)
    history = gate.background.lighting
    assert not history.record(ref, ref, 11)
    assert not history.record(np.roll(ref, 16, axis=1), ref, 20)
    _observe(gate, ref, 0)
    kw = _observe(gate, ref, 1)
    assert gate.review(_alert(74, 74), ref, **kw)["keep"]
    assert history.times == [0, 10]
    assert history.prior_votes(ref, 130.01) is None
    assert history.times == []


def test_settled_glass_uses_real_preceding_frame_and_is_auditable():
    gate, ref = _scene()
    _observe(gate, ref, 0)
    kw = _observe(gate, ref, 1)
    alert = _alert(74, 74)
    veto = gate.review(alert, ref, **kw)
    assert not veto["keep"] and veto["reason"] == "background_settled_highlight"
    assert veto["lighting_samples"] == 3
    record = dict(alert=alert, **veto)
    assert _valid_primary_veto(record, True, (320, 192))
    assert not _valid_primary_veto(record, False, (320, 192))
    assert not _valid_primary_veto(dict(record, lighting_samples=2), True, (320, 192))


@pytest.mark.parametrize(
    "case",
    ["unselected", "gap", "stream", "protected", "safety", "recovered", "three",
     "high_speed", "wrong_centroid", "unknown", "fast", "middle"],
)
def test_background_does_not_override_motion_or_safety(case):
    gate, ref = _scene()
    img = ref.copy()
    _observe(gate, ref, 0, selected=case != "unselected")
    x = {"fast": 83, "middle": 79}.get(case, 74)
    kw = _observe(
        gate, img, 2 if case == "gap" else 1, x=x, protected=case == "protected",
        stream="other" if case == "stream" else "c",
    )
    alert = _alert(74, x)
    obj = alert["objects"][0]
    if case == "wrong_centroid":
        obj["trajectory_points"][0]["x"] = 75
    if case == "unknown":
        obj["speed_px_per_sec"] = None
    if case == "recovered":
        obj["recovery_origin"] = "three_points"
    if case == "safety":
        obj["object_safety_alert_contributed"] = True
    if case == "high_speed":
        obj["speed_px_per_sec"] = 480
    if case == "three":
        alert = _alert(74, 74, 74)
    assert gate.review(alert, img, **kw)["keep"]


def test_global_motion_interrupts_association_and_never_votes():
    gate, ref = _scene()
    _observe(gate, ref, 0)
    gate.observe(ref, None, index=1, timestamp=21 + 1 / 30, stream="c",
                 global_motion=True, corroborated=set())
    kw = _observe(gate, ref, 2)
    assert gate.review(_alert(74, 74), ref, **kw)["keep"]
    assert gate.background.lighting.times == [0, 10, 20]
    assert not gate.background.prior
    gate.reset()
    assert not gate.background.lighting.times

@pytest.mark.parametrize("new_object", [False, True])
def test_merged_light_must_have_no_separate_moving_pixels(new_object):
    gate, ref = _scene()
    dark = ref.copy()
    dark[62:78, 64:84] = 90
    intermediate = ref.copy()
    intermediate[62:78, 64:84] = 185
    _observe(gate, dark, 0, selected=False)
    _observe(gate, intermediate, 1)
    assert gate.background.decisions[tuple(BOX)]["reason"] == "background_highlight_restored"
    now = ref.copy()
    expanded = [64, 62, 100, 78]
    if new_object:
        now[62:78, 88:98] = 0
    kw = _observe(gate, now, 2, x=79, box=expanded)
    verdict = gate.review(_alert(74, 79, box=expanded), now, **kw)
    assert verdict["keep"] is new_object
    if not new_object:
        assert verdict["reason"] == "background_light_continuation"


def test_ordinary_needs_three_preceding_stable_observations():
    gate, ref = _scene(glass=False)
    for i in range(4):
        kw = _observe(gate, ref, i)
        verdict = gate.review(_alert(74), ref, **kw)
        assert verdict["keep"] is (i < 3)
    assert verdict["reason"] == "background_stationary_contrast"
    assert verdict["route"]["material"] == "ordinary"
    dark = ref.copy()
    dark[62:78, 64:84] = 0
    kw = _observe(gate, dark, 4)
    assert gate.review(_alert(74), dark, **kw)["keep"]


def test_corroborated_baseline_fails_on_silent_loss_and_new_alarms():
    fixed = json.loads(FIXTURE.with_name("primary_background_baseline.json").read_bytes())
    events = [(i, tuple(box)) for i, box in fixed["projectiles"]]
    args = fixed["source"], fixed["frames"]
    control = check_normal_glints(*args, events, [], corroborated=True)
    assert control["after"] == control["before"] == 25
    assert control["burst_after"] == control["burst_before"] == 19
    result = check_normal_glints(*args, [], events, corroborated=True, background=True)
    assert result["rejected"] == 25 and result["after"] == 0
    with pytest.raises(ValueError, match="background regression"):
        check_normal_glints(*args, events[:1], events[1:], corroborated=True, background=True)
    with pytest.raises(ValueError, match="pre-review"):
        check_normal_glints(*args, [], events[1:], corroborated=True, background=True)
