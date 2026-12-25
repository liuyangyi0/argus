"""Causal grouping, evidence reconciliation and independent camera lanes."""

from copy import deepcopy

import pytest

from argus.alerts.event_decision import MultiFrameDecisions, reports
from argus.alerts.projectile_incidents import ProjectileIncidents
from scripts.check_event_decisions import (
    _check_frozen_matches,
    _check_online,
    _replay_delivery,
    _static_anchors,
)


def static(
    uid, *, head="static_foreign", track=1, zone="z", x=20, age=5.0, level="medium", safety=False
):
    box = [x, 10, x + 40, 60]
    target = dict(
        class_name=head,
        track_id=track,
        bbox=box,
        persistence_seconds=age,
        independent_visual_alert_eligible=True,
        object_safety_alert_contributed=safety,
    )
    return dict(
        id=uid,
        type="persistent_change",
        boxes=[box],
        objects=[target],
        zone_id=zone,
        camera_id="cam",
        severity=level,
    )


def fast(uid, x):
    points = [dict(x=x + 80 * i, y=200, t=i / 30) for i in (-2, -1, 0)]
    return dict(
        id=uid,
        camera_id="cam",
        zone_id="z",
        severity="high",
        type="projectile",
        objects=[dict(class_name="fast_projectile", trajectory_points=points)],
    )


def step(engine, i, *alerts, timestamp=None, shape=(1080, 1920), stream="cam", **kw):
    return engine.step(
        list(alerts),
        frame=i,
        timestamp=i / 30 if timestamp is None else timestamp,
        shape=shape,
        stream=stream,
        **kw,
    )


def test_static_merge_keeps_initial_identity_and_reports_escalation():
    engine = MultiFrameDecisions()
    a = static("a")
    raw = deepcopy(a)
    assert reports(step(engine, 0, a)) == [a]
    b = static("b", head="simplex_static", x=21, track=22)
    merged = step(engine, 1, b)
    assert reports(merged) == [] and merged[0]["event_id"] == "a"
    c = static("c", level="high")
    upgrade = step(engine, 2, c)
    assert upgrade[0]["action"] == "upgrade" and reports(upgrade) == [c]
    assert upgrade[0]["event_id"] == "a" and upgrade[0]["first_frame"] == 0
    assert reports(step(engine, 3, static("d", level="high"))) == []
    assert a == raw


@pytest.mark.parametrize(
    "change",
    [
        dict(zone="other"),
        dict(track=2),
        dict(safety=True),
        dict(age=0.01),
        dict(x=40),
        dict(age=float("nan")),
        dict(head="person"),
    ],
)
def test_same_site_or_score_alone_cannot_merge(change):
    engine = MultiFrameDecisions()
    step(engine, 0, static("a"))
    other = static("b", **change)
    assert reports(step(engine, 1, other)) == [other]


@pytest.mark.parametrize(
    "change", [dict(stream="new"), dict(shape=(720, 1280)), dict(timestamp=0), dict(timestamp=1.2)]
)
def test_discontinuity_resets_both_lanes(change):
    engine = MultiFrameDecisions()
    step(engine, 0, static("a"), fast("p", 300))
    later = [static("b"), fast("q", 380)]
    assert reports(step(engine, 1, *later, **change)) == later


def test_horizon_does_not_slide_on_repeated_observations():
    engine = MultiFrameDecisions(horizon_seconds=0.05)
    step(engine, 0, static("a"))
    assert not reports(step(engine, 1, static("b")))
    assert reports(step(engine, 2, static("c")))
    step(engine, 3, usable=False)
    assert reports(step(engine, 4, static("d")))
    assert reports(step(engine, 6, static("e")))


def test_single_dropped_frame_preserves_static_and_projectile_continuity():
    engine = MultiFrameDecisions()
    a = static("a")
    p = fast("p", 300)
    assert reports(step(engine, 0, a, p)) == [a, p]

    # Frame 1 is dropped; frame 2 arrives within the bounded gap (2/30s <= 1s).
    b = static("b", head="simplex_static", x=21, track=22)
    q = fast("q", 300 + 2 * 80)
    decisions = step(engine, 2, b, q)
    assert reports(decisions) == []
    assert decisions[0]["action"] == "merge" and decisions[0]["event_id"] == "a"
    assert decisions[1]["action"] == "merge" and decisions[1]["event_id"] == "p"

    strict = MultiFrameDecisions(strict_consecutive_frames=True)
    assert reports(step(strict, 0, a, p)) == [a, p]
    assert reports(step(strict, 2, b, q)) == [b, q]


def test_one_to_many_and_many_to_one_are_preserved():
    engine = MultiFrameDecisions()
    step(engine, 0, static("a"))
    ambiguous = [static("b"), static("c", head="simplex_static")]
    assert reports(step(engine, 1, *ambiguous)) == ambiguous
    assert reports(step(engine, 2, static("d")))


def test_review_exclusion_never_seeds_group_and_keeps_reason():
    engine = MultiFrameDecisions()
    a = fast("a", 300)
    r = dict(i=0, alert=a, keep=False, reason="glass_glint", routes=[{"material": "glass"}])
    row = step(engine, 0, a, reviews=[r])[0]
    assert row["action"] == "reject" and row["event_id"] is None
    assert row["reason"] == "glass_glint" and row["review"]["routes"] == r["routes"]
    b = fast("b", 380)
    assert reports(step(engine, 1, b)) == [b]
    link = step(engine, 2, fast("c", 460))[0]
    assert link["action"] == "merge" and link["event_id"] == "b" and link["first_frame"] == 1


def test_review_drop_swap_or_duplicate_fails_closed():
    engine = MultiFrameDecisions()
    a, b = static("a"), static("b")
    for rows in ([], [dict(i=0, alert=b, keep=True)], [dict(i=1, alert=a, keep=True)]):
        with pytest.raises(ValueError, match="mismatch"):
            step(engine, 0, a, reviews=rows)
    with pytest.raises(ValueError, match="duplicate"):
        step(engine, 0, a, a)
    with pytest.raises(ValueError, match="unavailable"):
        step(engine, 0, a, usable=False)


def test_second_head_track_change_means_new_target():
    engine = MultiFrameDecisions()
    step(engine, 0, static("a"))
    assert not reports(step(engine, 1, static("b", head="simplex_static", track="b1")))
    different = static("c", head="simplex_static", track="b2")
    assert reports(step(engine, 2, different)) == [different]


def test_runtime_mismatch_is_not_a_pass():
    a = static("a")
    expected = step(MultiFrameDecisions(), 0, a)
    runtime = {
        "events": deepcopy(expected),
        "grades": [dict(alert_id="a", suppression=None, type=a["type"], zone=a["zone_id"])],
    }
    with pytest.raises(ValueError, match="grade"):
        _check_online({**runtime, "grades": []}, [a], expected, 0)
    _check_online(runtime, [a], expected, 0)
    runtime["events"][0]["event_id"] = "different"
    with pytest.raises(ValueError, match="runtime mismatch"):
        _check_online(runtime, [a], expected, 0)


def test_each_raw_lane_requires_its_original_targets():
    anchors = [dict(id="S1", frame=10, target=[20, 10, 60, 60])]
    source = {10: [static("a")]}
    assert _static_anchors(source, source, anchors, "main") == ["S1"]
    for original, selected in (({}, {}), (source, {})):
        with pytest.raises(ValueError, match="S1"):
            _static_anchors(original, selected, anchors, "main")
    for first in (None, 11):
        with pytest.raises(ValueError, match="F1"):
            _check_frozen_matches([dict(id="F1", first_match=first)], {"F1": 10}, "main")


def test_graded_continuation_must_link_to_the_real_first_report():
    groups = ProjectileIncidents()
    a, b = fast("first", 300), fast("tail", 380)
    assert _replay_delivery(groups, {}, [a], 0) == 0
    linked = dict(id="tail", first_id="wrong", first_frame=0, reason="overlapping_paths", alert=b)
    with pytest.raises(ValueError, match="pre-delivery replay mismatch"):
        _replay_delivery(groups, {"merged_before_delivery": [linked]}, [], 1)
