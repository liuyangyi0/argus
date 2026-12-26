"""Only current observations can contribute persistent-change evidence."""

import numpy as np
import pytest

from argus.anomaly.persistent_change import PersistentChangeScorer


def _frame(x: int | None = None, intensity: int = 230) -> np.ndarray:
    frame = np.full((120, 160, 3), 80, dtype=np.uint8)
    if x is not None:
        frame[40:60, x : x + 20] = intensity
    return frame


def _scorer(max_missed_frames: int = 2) -> PersistentChangeScorer:
    scorer = PersistentChangeScorer(
        min_persistence_seconds=0.5,
        min_persistence_frames=2,
        max_missed_frames=max_missed_frames,
        max_candidates_per_frame=1,
        learning_alpha=0.0,
    )
    scorer.set_reference(_frame())
    return scorer


def test_missed_track_is_retained_for_reassociation_without_new_evidence():
    scorer = _scorer()
    scorer.process(_frame(20), timestamp=1)
    original = scorer.process(_frame(20), timestamp=2).candidates[0]

    for timestamp in (3, 4):
        result = scorer.process(_frame(), timestamp=timestamp)
        assert not result.has_detection
        assert result.candidates == []
        assert result.score == 0.0
        assert result.anomaly_map is None
        evidence = result.evidence()
        assert evidence["candidate_count"] == 0
        assert evidence["active_track_count"] == 1
        track = evidence["active_tracks"][0]
        assert track["track_id"] == original.track_id
        assert not track["observed_this_frame"]
        assert track["last_seen_ts"] == 2
        assert track["seen_frames"] == 2

    recovered = scorer.process(_frame(22), timestamp=5).candidates[0]
    assert recovered.track_id == original.track_id
    assert recovered.observed_this_frame
    assert recovered.seen_frames == 3
    assert recovered.last_seen_ts == 5


@pytest.mark.parametrize("max_missed_frames", [0, 2])
def test_expired_track_must_qualify_again(max_missed_frames):
    scorer = _scorer(max_missed_frames)
    scorer.process(_frame(20), timestamp=1)
    original = scorer.process(_frame(20), timestamp=2).candidates[0]
    for timestamp in range(3, 3 + max_missed_frames):
        assert scorer.process(_frame(), timestamp=timestamp).active_tracks
    expired = scorer.process(_frame(), timestamp=3 + max_missed_frames)
    assert expired.active_tracks == []
    assert not expired.has_detection

    pending = scorer.process(_frame(20), timestamp=4 + max_missed_frames)
    assert pending.suppression_reason == "persistence_not_met"
    assert not pending.has_detection
    assert pending.active_tracks[0].track_id != original.track_id
    assert pending.active_tracks[0].seen_frames == 1
    confirmed = scorer.process(_frame(20), timestamp=5 + max_missed_frames)
    assert confirmed.candidates[0].track_id == pending.active_tracks[0].track_id


def test_retained_high_score_track_cannot_displace_visible_candidate():
    scorer = _scorer()
    scorer.process(_frame(20), timestamp=1)
    original = scorer.process(_frame(20), timestamp=2).candidates[0]
    other = _frame(100, intensity=140)
    pending = scorer.process(other, timestamp=3)
    confirmed = scorer.process(other, timestamp=4)

    assert len(confirmed.active_tracks) == 2
    assert len(confirmed.candidates) == 1
    candidate = confirmed.candidates[0]
    assert candidate.track_id != original.track_id
    assert candidate.observed_this_frame
    assert candidate.centroid[0] > 80
    assert confirmed.score == candidate.score < original.score
    assert not pending.has_detection
    assert pending.suppression_reason == "persistence_not_met"
