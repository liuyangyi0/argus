"""Tests for the Simplex safety channel detector."""

import time

import numpy as np
import pytest

from argus.prefilter.simple_detector import SimplexDetector


class TestSimplexDetector:

    def _make_gray(self, value=128, shape=(480, 640)):
        return np.full(shape, value, dtype=np.uint8)

    def test_detect_static_object(self):
        """参考帧纯灰 → 当前帧有黑色矩形 → 等待 min_static_seconds 后检测到。"""
        detector = SimplexDetector(
            diff_threshold=20, min_area_px=100, min_static_seconds=0.01,
            match_radius_px=100,
        )
        ref = self._make_gray(128)
        detector.set_reference(ref)

        # Frame with a large dark rectangle
        frame = self._make_gray(128)
        frame[100:250, 100:350] = 0  # 150x250=37500 px

        # First detection: starts tracking
        result = detector.detect(frame)
        assert result.max_static_seconds >= 0

        # Small delay then re-detect to exceed min_static_seconds
        time.sleep(0.02)
        result = detector.detect(frame)
        assert result.has_detection is True
        assert len(result.static_regions) > 0

    def test_region_track_ids_are_stable_unique_and_not_stale(self):
        """当前帧只输出 observed 区域，并为重联区域保留稳定身份。"""
        detector = SimplexDetector(
            diff_threshold=20,
            min_area_px=100,
            min_static_seconds=0.0,
            match_radius_px=100,
        )
        ref = self._make_gray(128)
        detector.set_reference(ref)

        frame = self._make_gray(128)
        frame[50:100, 50:100] = 0
        # Distinct contours whose centroids are still inside the association
        # radius must receive two IDs, not match a track created earlier in
        # this same frame.
        frame[50:100, 130:180] = 0
        first = detector.detect(frame)

        assert len(first.static_regions) == 2
        first_ids_by_centroid = {
            region.centroid: region.track_id for region in first.static_regions
        }
        assert None not in first_ids_by_centroid.values()
        assert len(set(first_ids_by_centroid.values())) == 2

        second = detector.detect(frame.copy())
        assert {
            region.centroid: region.track_id for region in second.static_regions
        } == first_ids_by_centroid

        disappeared = detector.detect(ref.copy())
        assert disappeared.has_detection is False
        assert disappeared.static_regions == []
        assert disappeared.max_static_seconds == 0.0
        # Tracks remain internally for the two-second reconnection grace period.
        assert len(detector._tracked) == 2

        reconnected = detector.detect(frame.copy())
        assert {
            region.centroid: region.track_id for region in reconnected.static_regions
        } == first_ids_by_centroid

    def test_missing_31_seconds_cannot_confirm_stationary_object(self):
        detector = SimplexDetector(min_static_seconds=30)
        ref = self._make_gray(shape=(100, 100))
        detector.set_reference(ref)
        frame = ref.copy()
        frame[20:60, 20:60] = 0
        detector.detect(frame, timestamp=10.0)
        first_id = detector._tracked[0].track_id
        resumed = detector.detect(frame, timestamp=41.0)
        assert not resumed.has_detection
        assert resumed.max_static_seconds == 0
        assert detector._tracked[0].track_id != first_id

        # Heartbeat-only observations can still meet the configured duration.
        for t in (46, 51, 56, 61, 66):
            assert not detector.detect(frame, timestamp=t).has_detection
        confirmed = detector.detect(frame, timestamp=71)
        assert confirmed.has_detection
        assert confirmed.max_static_seconds == 30
        assert confirmed.static_regions[0].first_seen == 41

    def test_missing_object_breaks_duration_but_brief_reconnect_keeps_id(self):
        detector = SimplexDetector(min_static_seconds=1)
        ref = self._make_gray(shape=(100, 100))
        detector.set_reference(ref)
        frame = ref.copy()
        frame[20:60, 20:60] = 0
        detector.detect(frame, timestamp=0)
        first = detector.detect(frame, timestamp=1).static_regions[0]
        assert not detector.detect(ref, timestamp=1.25).has_detection
        resumed = detector.detect(frame, timestamp=1.5)
        assert not resumed.has_detection
        assert resumed.max_static_seconds == 0
        second = detector.detect(frame, timestamp=2.5).static_regions[0]
        assert second.track_id == first.track_id
        assert (first.first_seen, first.last_seen) == (0, 1)
        assert (second.first_seen, second.last_seen) == (1.5, 2.5)

        detector.detect(ref, timestamp=3)
        detector.detect(frame, timestamp=4.5)
        assert detector._tracked[0].track_id != second.track_id

    def test_source_time_boundaries_reset_or_skip_discontinuous_frames(self):
        detector = SimplexDetector(min_static_seconds=2, max_gap_seconds=2)
        ref = self._make_gray(shape=(100, 100))
        detector.set_reference(ref)
        frame = ref.copy()
        frame[20:60, 20:60] = 0
        detector.detect(frame, timestamp=0)
        first = detector.detect(frame, timestamp=2).static_regions[0]
        assert not detector.detect(frame, timestamp=2).has_detection
        assert detector.detect(frame, timestamp=3).static_regions[0].track_id == first.track_id
        assert not detector.detect(frame, timestamp=5.1).has_detection
        assert not detector.detect(frame, timestamp=4).has_detection
        assert detector.detect(frame, timestamp=6).static_regions[0].first_seen == 4
        assert not detector.detect(frame, timestamp=float("nan")).has_detection
        assert not detector.detect(frame, timestamp=7).has_detection

    def test_distinct_frames_within_one_monotonic_clock_tick(self, monkeypatch):
        monkeypatch.setattr("argus.prefilter.simple_detector.time.monotonic", lambda: 4.0)
        detector = SimplexDetector(min_static_seconds=0)
        ref = self._make_gray(shape=(100, 100))
        detector.set_reference(ref)
        frame = ref.copy()
        frame[20:60, 20:60] = 0
        first = detector.detect(frame).static_regions[0]
        assert not detector.detect(ref).has_detection
        same_tick = detector.detect(frame)
        assert same_tick.static_regions[0].track_id == first.track_id
        assert same_tick.max_static_seconds == 0

    @pytest.mark.parametrize("gap", [0, -1, float("inf"), float("nan")])
    def test_invalid_sample_gap(self, gap):
        with pytest.raises(ValueError, match="max_gap_seconds"):
            SimplexDetector(max_gap_seconds=gap)

    def test_reset_and_reference_change_do_not_reuse_track_ids(self):
        detector = SimplexDetector(
            diff_threshold=20,
            min_area_px=100,
            min_static_seconds=0.0,
        )
        ref = self._make_gray(128)
        frame = self._make_gray(128)
        frame[100:200, 100:200] = 0

        detector.set_reference(ref)
        first_id = detector.detect(frame).static_regions[0].track_id
        detector.reset()
        second_id = detector.detect(frame).static_regions[0].track_id
        detector.set_reference(ref)
        third_id = detector.detect(frame).static_regions[0].track_id

        assert first_id is not None
        assert second_id is not None
        assert third_id is not None
        assert first_id < second_id < third_id

    def test_no_detection_on_reference(self):
        """参考帧 == 当前帧 → 无检测。"""
        detector = SimplexDetector(min_area_px=100, min_static_seconds=0.0)
        ref = self._make_gray(128)
        detector.set_reference(ref)

        result = detector.detect(ref.copy())
        assert result.has_detection is False
        assert len(result.static_regions) == 0

    def test_small_object_filtered(self):
        """面积 < min_area_px → 不检测。"""
        detector = SimplexDetector(
            diff_threshold=20, min_area_px=5000, min_static_seconds=0.0,
        )
        ref = self._make_gray(128)
        detector.set_reference(ref)

        # Tiny 10x10 white patch (100 px < 5000 min)
        frame = self._make_gray(128)
        frame[200:210, 200:210] = 255

        time.sleep(0.01)
        result = detector.detect(frame)
        # Should not detect (too small)
        assert result.has_detection is False

    def test_moving_object_not_static(self):
        """物体每帧移动 → centroid 不匹配 → 不触发静止检测。"""
        detector = SimplexDetector(
            diff_threshold=20, min_area_px=100, min_static_seconds=0.5,
            match_radius_px=10,  # tight matching radius
        )
        ref = self._make_gray(128)
        detector.set_reference(ref)

        for i in range(10):
            frame = self._make_gray(128)
            # Move rectangle far each frame (beyond match_radius)
            y = 50 + i * 30
            frame[y:y+50, 100:200] = 255
            result = detector.detect(frame)

        # Object is moving, first_seen keeps resetting → not static
        assert result.has_detection is False

    def test_reset_clears_tracking(self):
        """reset() 后 tracked regions 清空。"""
        detector = SimplexDetector(min_area_px=100, min_static_seconds=0.0)
        ref = self._make_gray(128)
        detector.set_reference(ref)

        frame = self._make_gray(128)
        frame[100:250, 100:350] = 0
        detector.detect(frame)

        assert len(detector._tracked) > 0
        detector.reset()
        assert len(detector._tracked) == 0

    def test_reference_frame_required(self):
        """未设置 reference → 返回空结果。"""
        detector = SimplexDetector()
        frame = self._make_gray(128)
        result = detector.detect(frame)
        assert result.has_detection is False
        assert len(result.static_regions) == 0
