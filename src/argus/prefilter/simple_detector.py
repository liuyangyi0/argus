"""Simplex safety channel: formally verifiable frame-difference detector.

This detector uses only classical CV primitives (absdiff, threshold,
morphology, contour analysis) with no learned parameters. It provides
a detection floor that works even when the ML channel fails.

An observed component must remain matched over min_static_seconds of
consecutive samples. Long sampling gaps break the continuity of a track.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import structlog

logger = structlog.get_logger()


# A process-wide sequence prevents a detector reset/recreation from reusing an
# incident identity that may still be covered by AlertGrader's cooldown window.
_TRACK_ID_SEQUENCE = itertools.count(1)
_RECONNECT_SECONDS = 2.0


@dataclass
class StaticRegion:
    """A connected component that has been stationary."""

    centroid: tuple[int, int]
    area_px: int
    first_seen: float
    last_seen: float
    bbox: tuple[int, int, int, int]  # x, y, w, h
    # Optional for backwards compatibility with callers that construct
    # StaticRegion evidence manually. Detector-created regions always have one.
    track_id: int | None = None
    observation_count: int = 1
    observed_seconds: float = 0.0


@dataclass
class SimplexResult:
    """Result from simplex detector."""

    has_detection: bool = False
    static_regions: list[StaticRegion] = field(default_factory=list)
    max_static_seconds: float = 0.0


class SimplexDetector:
    """Frame-difference based detector for the safety channel.

    Algorithm:
    1. cv2.absdiff(current, reference) -> diff
    2. cv2.cvtColor(diff, GRAY) if color
    3. cv2.GaussianBlur(diff, (5,5)) -> suppress noise
    4. cv2.threshold(diff, diff_threshold, 255, BINARY) -> mask
    5. cv2.morphologyEx(mask, OPEN, kernel) -> remove small noise
    6. cv2.morphologyEx(mask, CLOSE, kernel) -> fill holes
    7. cv2.findContours -> connected components
    8. Filter by min_area_px
    9. Track centroids: if a region's centroid stays within
       match_radius_px for > min_static_seconds -> detection
    """

    def __init__(
        self,
        diff_threshold: int = 30,
        min_area_px: int = 500,
        min_static_seconds: float = 30.0,
        morph_kernel_size: int = 5,
        match_radius_px: int = 50,
        *,
        max_gap_seconds: float = 10.0,
        max_step_credit_seconds: float | None = None,
        min_observations: int = 2,
    ):
        if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
            raise ValueError("max_gap_seconds must be finite and positive")
        if max_step_credit_seconds is not None and (
            not math.isfinite(max_step_credit_seconds) or max_step_credit_seconds <= 0
        ):
            raise ValueError("max_step_credit_seconds must be finite and positive")
        if min_observations < 1:
            raise ValueError("min_observations must be >= 1")
        self._max_gap_seconds = max_gap_seconds
        self._max_step_credit_seconds = max_step_credit_seconds
        self._min_observations = int(min_observations)
        self._last_sample: float | None = None
        self._observed_ids: set[int | None] = set()
        self._diff_threshold = diff_threshold
        self._min_area_px = min_area_px
        self._min_static_seconds = min_static_seconds
        self._kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size)
        )
        self._match_radius = match_radius_px
        self._reference: np.ndarray | None = None
        self._tracked: list[StaticRegion] = []

    def set_reference(self, frame: np.ndarray) -> None:
        """Set the reference frame (from baseline)."""
        self._reference = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if len(frame.shape) == 3
            else frame.copy()
        )
        self.reset()

    def detect(self, frame: np.ndarray, *, timestamp: float | None = None) -> SimplexResult:
        """Run simplex detection on a single frame.

        Supply the source time in seconds for replay or queued frames. The
        monotonic clock is the fallback for direct, real-time callers.
        """
        if self._reference is None:
            return SimplexResult()

        now = time.monotonic() if timestamp is None else timestamp
        if not math.isfinite(now):
            self.reset()
            return SimplexResult()
        if self._last_sample is not None:
            gap = now - self._last_sample
            # Direct callers may submit distinct frames within one tick of
            # the platform's monotonic clock. A repeated source PTS, however,
            # must not be counted as another observation.
            if gap == 0 and timestamp is not None:
                return SimplexResult()
            if gap < 0 or gap > self._max_gap_seconds:
                self.reset()
        gray = (
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if len(frame.shape) == 3
            else frame
        )

        if gray.shape != self._reference.shape:
            logger.warning(
                "simplex.resolution_changed",
                expected_shape=self._reference.shape,
                actual_shape=gray.shape,
            )
            self._reference = gray.copy()
            self.reset()
            return SimplexResult()

        # Step 1-2: Frame difference
        diff = cv2.absdiff(gray, self._reference)

        # Step 3: Noise suppression
        diff = cv2.GaussianBlur(diff, (5, 5), 0)

        # Step 4: Binary threshold
        _, mask = cv2.threshold(diff, self._diff_threshold, 255, cv2.THRESH_BINARY)

        # Step 5-6: Morphology
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

        # Step 7: Connected components
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Step 8: Filter by area and extract centroids
        current_regions = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= self._min_area_px:
                x, y, w, h = cv2.boundingRect(cnt)
                cx, cy = x + w // 2, y + h // 2
                current_regions.append((cx, cy, area, (x, y, w, h)))

        # A track missed on a sampled frame may reconnect briefly for identity
        # only. Expire it before matching, otherwise a late hit revives it.
        unmatched = [
            t for t in self._tracked
            if t.track_id in self._observed_ids or now - t.last_seen < _RECONNECT_SECONDS
        ]
        # Cap per-step duration credit so sparse isolated hits separated by long
        # blind gaps cannot manufacture full stationary duration.
        default_credit = min(self._max_gap_seconds, 5.0)
        step_credit_cap = (
            default_credit
            if self._max_step_credit_seconds is None
            else min(self._max_gap_seconds, self._max_step_credit_seconds)
        )

        observed_regions: list[StaticRegion] = []
        for cx, cy, area, bbox in current_regions:
            best_match = None
            best_dist = float("inf")
            for i, tracked in enumerate(unmatched):
                dist = ((cx - tracked.centroid[0]) ** 2 + (cy - tracked.centroid[1]) ** 2) ** 0.5
                if dist < self._match_radius and dist < best_dist:
                    best_match = i
                    best_dist = dist

            previous = unmatched.pop(best_match) if best_match is not None else None
            # Keep previous results stable for evidence consumers. Only a
            # match on consecutive samples can extend the stationary span, and
            # each step is bounded by step_credit_cap to prevent blind-gap inflation.
            first_seen = now
            observation_count = 1
            observed_seconds = 0.0
            if previous is not None and previous.track_id in self._observed_ids:
                first_seen = previous.first_seen
                observation_count = previous.observation_count + 1
                dt = max(0.0, now - previous.last_seen)
                observed_seconds = previous.observed_seconds + min(dt, step_credit_cap)
            observed_regions.append(StaticRegion(
                centroid=(cx, cy),
                area_px=area,
                first_seen=first_seen,
                last_seen=now,
                bbox=bbox,
                track_id=previous.track_id if previous else next(_TRACK_ID_SEQUENCE),
                observation_count=observation_count,
                observed_seconds=observed_seconds,
            ))

        self._tracked = observed_regions + [
            t for t in unmatched if now - t.last_seen < _RECONNECT_SECONDS
        ]
        self._last_sample = now
        self._observed_ids = {region.track_id for region in observed_regions}

        # Check for static detections
        # Unmatched tracks stay alive briefly for reconnection, but they are not
        # evidence for the current frame and must never produce a stale alert.
        required_observations = (
            1 if self._min_static_seconds <= 0 else self._min_observations
        )
        static = [
            region
            for region in observed_regions
            if region.observed_seconds >= self._min_static_seconds
            and region.observation_count >= required_observations
        ]

        max_static = max(
            (region.observed_seconds for region in observed_regions),
            default=0.0,
        )

        return SimplexResult(
            has_detection=len(static) > 0,
            static_regions=static,
            max_static_seconds=max_static,
        )

    def reset(self) -> None:
        """Reset tracked regions (e.g., after model reload)."""
        self._tracked.clear()
        self._last_sample = None
        self._observed_ids.clear()
