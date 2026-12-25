"""Check observation causality and paired alarm behavior for weak fast motion."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from argus.alerts.grader import DetectionType
from argus.prefilter.fast_motion import FastMotionResult
from argus.prefilter.shadow_path import ShadowPath
from test_glass_alert_shadow import _frame, _pair


def weak(x, y=100, *, strong=False):
    return dict(
        bbox=[x - 5, y - 4, x + 5, y + 4],
        centroid=[x, y],
        selected=strong,
        confidence=0.62 if strong else 0.51,
    )


def sequence(data):
    head = ShadowPath()
    return [head.observe(obs, frame_id=i, timestamp=i / 30) for i, obs in enumerate(data)]


def test_one_causal_result_on_final_position_without_repeated_reports():
    points = sequence([[weak(x)] for x in (40, 140, 240, 340, 440)])
    assert list(map(len, points)) == [0, 0, 1, 0, 0]
    assert points[2][0]["bbox"] == [235, 96, 245, 104]
    assert points[2][0]["confidence"] == 0.51


def test_empty_observation_can_bridge_but_suppressed_frame_cannot():
    assert sequence([[weak(40)], [], [weak(240)], [weak(340)]])[-1]
    assert not sequence([[weak(40)], None, [weak(240)], [weak(340)]])[-1]
    assert not sequence([[weak(40)], [weak(240)], [weak(40)]])[-1]
    assert not sequence([[weak(40)], [weak(140, strong=True)], [weak(240)]])[-1]


def test_flickering_background_cannot_link_stationary_lights():
    assert not any(sequence([[weak(x) for x in (40, 140, 240)]] * 8))


def test_position_still_occupied_during_a_gap_invalidates_the_departure():
    assert sequence([[weak(40)], [], [weak(240)], [], [weak(440)]])[-1]
    assert not any(sequence([[weak(40)], [weak(44)], [weak(240)], [], [weak(440)]]))
    assert not any(sequence([[weak(40)], [], [weak(240)], [weak(244)], [weak(440)]]))


@pytest.mark.parametrize("last,ts", [(4, 0.1), (3, 0.2), (3, 0.01)])
def test_inconsistent_source_time_or_gap_resets(last, ts):
    head = ShadowPath()
    head.observe([weak(40)], frame_id=1, timestamp=1 / 30)
    head.observe([weak(140)], frame_id=2, timestamp=2 / 30)
    assert not head.observe([weak(240)], frame_id=last, timestamp=ts)


def test_weak_path_runs_real_grade_only_in_peer_even_when_no_primary_alert():
    main, peer = _pair()
    for p in (main, peer):
        p.camera_config.detection_shadow.trajectory = True
    branch = main.attach_glass_alert_shadow(peer, recover_fast=True)
    main._on_alert = MagicMock()
    frame = np.full((480, 640, 3), 90, np.uint8)
    main._fast_motion.process = MagicMock(
        side_effect=[FastMotionResult(review_candidates=[weak(x)]) for x in (40, 140, 240)]
    )
    for i in range(1, 4):
        assert main.process_frame(_frame(frame.copy(), i)) is None
        if i < 3:
            assert not branch.alerts
    assert branch.failures == 0
    assert len(branch.alerts) == 1
    hit = branch.alerts[0]
    assert hit.frame_number == 3
    assert hit.detection_type == DetectionType.PROJECTILE
    assert hit.detected_objects[0]["bbox"] == [235, 96, 245, 104]
    assert main._last_emitted_alerts == []
    assert main.stats.alerts_emitted == peer.stats.alerts_emitted == 0
    main._on_alert.assert_not_called()
