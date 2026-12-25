"""Reject a recurring glint on the peer only, even when several objects share a frame."""

import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from argus.alerts.grader import DetectionType
from argus.prefilter.fast_motion import FastMotionCandidate, FastMotionResult
from argus.prefilter.glint_shadow import GlintShadow
from test_glass_alert_shadow import _frame, _pair


def _point(x=300, *, selected=True, y=200):
    return dict(
        bbox=[x - 4, y - 4, x + 4, y + 4],
        centroid=[x, y],
        selected=selected,
        confidence=0.78 if selected else 0.56,
    )


def _flash(*locations):
    frame = np.full((480, 640, 3), 85, np.uint8)
    for x in locations:
        frame[198:202, x - 2 : x + 2] = 200
        frame[199:201, x - 1 : x + 1] = 254
    return frame


def _observe(guard, i, points, frame=None):
    if frame is None:
        frame = _flash(*(row["centroid"][0] for row in points or []))
    return guard.observe(frame, points, frame_id=i, timestamp=i / 30)


def _primed():
    guard = GlintShadow()
    for i in (1, 2):
        assert not _observe(guard, i, [_point(selected=False)])
    return guard


def test_filter_requires_two_prior_frames_and_never_rejects_a_weak_box():
    guard = GlintShadow()
    assert not _observe(guard, 1, [_point(), _point()])
    assert not _observe(guard, 2, [_point()])
    assert not _observe(guard, 3, [_point(selected=False)])
    assert not _observe(guard, 4, [])
    records = _observe(guard, 5, [_point()])
    assert len(records) == 1
    assert records[0]["bbox"] == _point()["bbox"]
    assert records[0]["reason"] == "repeated_glint"
    json.dumps(records, allow_nan=False)


@pytest.mark.parametrize("kind", ["dark", "solid", "colour", "large", "streak", "near_edge"])
def test_object_over_glint_history_survives(kind):
    guard = _primed()
    image = _flash(300)
    row = _point()
    if kind == "dark":
        image[196:204, 296:304] = 8
    elif kind == "solid":
        image[199:201, 299:301] = 254
        image[198:202, 298:302] = 254
    elif kind == "colour":
        image[199:201, 299:301] = (240, 240, 10)
    elif kind == "large":
        image[196:204, 296:304] = 254
    elif kind == "streak":
        row["bbox"] = [292, 198, 308, 202]
    else:
        # A cropped neighbourhood is insufficient evidence, even with history.
        guard = GlintShadow()
        for i in (1, 2):
            assert not _observe(guard, i, [_point(12)])
        row = _point(7)
        image = _flash(7)
    assert not _observe(guard, 3, [row], image)


def test_previous_displacement_protects_real_motion_into_a_bright_area():
    guard = _primed()
    assert not _observe(guard, 3, [_point(250, selected=False)])
    assert not _observe(guard, 4, [_point()])


def test_no_reuse_after_expiration_gaps_unavailable_or_invalid_data():
    guard = _primed()
    assert not _observe(guard, 4, [_point()])
    for unavailable in (None, [{"bbox": None}], [_point()] * 6):
        guard = _primed()
        assert not _observe(guard, 3, unavailable, _flash())
        assert not _observe(guard, 4, [_point()])
    guard = _primed()
    blank = _flash()
    for i in range(3, 305):
        _observe(guard, i, [], blank)
    assert not _observe(guard, 305, [_point()])


def _pair_with_review():
    main, peer = _pair()
    for p in (main, peer):
        p.camera_config.detection_shadow.trajectory = True
    branch = main.attach_glass_alert_shadow(peer, recover_fast=True, suppress_glints=True)
    return main, peer, branch


def _result(rows):
    strong = [
        FastMotionCandidate(
            bbox=tuple(p["bbox"]),
            centroid=tuple(p["centroid"]),
            area_px=24,
            streak_length_px=8,
            confidence=p["confidence"],
        )
        for p in rows
        if p["selected"]
    ]
    return FastMotionResult(
        has_detection=bool(strong),
        candidates=strong,
        review_candidates=rows,
        max_confidence=max([p.confidence for p in strong], default=0.0),
    )


def test_filtered_frame_does_not_reemit_or_change_main_payload():
    main, peer, branch = _pair_with_review()
    main._on_alert = MagicMock()
    spec = [[_point(selected=False)], [_point(selected=False)], [_point(480)], [_point()]]
    main._fast_motion.process = MagicMock(side_effect=[_result(rows) for rows in spec])
    for i, rows in enumerate(spec, 1):
        image = _flash(rows[0]["centroid"][0])
        main.process_frame(_frame(image, i))
        if i == 3:
            assert len(branch.alerts) == 1
    assert branch.state == "glint_filtered" and branch.failures == 0
    assert branch.alerts == [] and peer._last_zone_alerts == []
    assert len(main._last_emitted_alerts) == 1
    assert main._last_emitted_alerts[0].detected_objects[0]["bbox"] == _point()["bbox"]
    assert main._on_alert.call_count == 2
    assert peer.stats.alerts_emitted == 0


@pytest.mark.parametrize("weak", [False, True])
def test_independent_strong_or_weak_motion_survives_in_same_frame(weak):
    main, peer, branch = _pair_with_review()
    spec = [
        [_point(selected=False), _point(40, selected=False)],
        [_point(selected=False), _point(140, selected=False)],
        [_point(), _point(240, selected=not weak)],
    ]
    main._fast_motion.process = MagicMock(side_effect=[_result(rows) for rows in spec])
    for i in range(1, 4):
        main.process_frame(_frame(_flash(300), i))
    assert branch.failures == 0
    assert len(branch.glint_rejections) == 1
    assert len(branch.alerts) == 1
    assert branch.alerts[0].detection_type == DetectionType.PROJECTILE
    assert branch.alerts[0].detected_objects[0]["bbox"] == _point(240)["bbox"]
    assert peer.stats.alerts_emitted == 0


def test_explicit_motion_support_keeps_a_bright_strong_endpoint():
    main, peer, branch = _pair_with_review()
    spec = [
        [_point(selected=False)],
        [_point(selected=False)],
        [],
        [],
        [],
        [_point(100, selected=False)],
        [_point(200, selected=False)],
        [_point()],
    ]
    main._fast_motion.process = MagicMock(side_effect=[_result(rows) for rows in spec])
    for i in range(1, 9):
        main.process_frame(_frame(_flash(300), i))
    assert branch.failures == 0
    assert tuple(_point()["bbox"]) in branch.path.corroborated
    assert not branch.glint_rejections
    assert len(branch.alerts) == 1


def test_glint_filter_requires_motion_protection():
    main, peer = _pair()
    with pytest.raises(ValueError, match="requires fast recovery"):
        main.attach_glass_alert_shadow(peer, suppress_glints=True)
    assert main._glass_alert_shadow is None
