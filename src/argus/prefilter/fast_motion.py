"""Fast-motion detector for tiny fly-through objects.

This is a lightweight classical-CV channel for objects that may only appear
for one or two frames. It complements SimplexDetector: Simplex is deliberately
static-object focused, while this detector is transient-motion focused.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from argus.prefilter.motion_scale import reference_factors


@dataclass
class FastMotionCandidate:
    """One tiny high-speed motion candidate in full-resolution coordinates."""

    bbox: tuple[int, int, int, int]
    centroid: tuple[float, float]
    area_px: int
    streak_length_px: float
    confidence: float
    mean_motion: float = 0.0
    fragment_count: int = 1
    track_id: int | None = None
    speed_px_per_sec: float | None = None
    trajectory: list[tuple[float, float, float]] = field(default_factory=list)
    recovery_origin: str | None = None

    def to_detected_object(self) -> dict:
        payload = {
            "class_name": "fast_projectile",
            "confidence": round(self.confidence, 3),
            "track_id": self.track_id,
            "bbox": [int(v) for v in self.bbox],
            "centroid": [round(self.centroid[0], 1), round(self.centroid[1], 1)],
            "area_px": int(self.area_px),
            "streak_length_px": round(float(self.streak_length_px), 1),
            "mean_motion": round(float(self.mean_motion), 3),
            "fragment_count": int(self.fragment_count),
            "speed_px_per_sec": (
                round(float(self.speed_px_per_sec), 1)
                if self.speed_px_per_sec is not None
                else None
            ),
            "trajectory_points": [
                {"t": round(float(t), 4), "x": round(float(x), 1), "y": round(float(y), 1)}
                for t, x, y in self.trajectory
            ],
        }
        if self.recovery_origin:
            payload["recovery_origin"] = self.recovery_origin
            # Corroboration compares capture times across paths. Retain the
            # exact three observations rather than display-rounded timestamps.
            payload["trajectory_points"] = [
                dict(t=t, x=x, y=y) for t, x, y in self.trajectory
            ]
        return payload


@dataclass
class FastMotionResult:
    """Detector output for one frame."""

    has_detection: bool = False
    candidates: list[FastMotionCandidate] = field(default_factory=list)
    anomaly_map: np.ndarray | None = None
    max_confidence: float = 0.0
    motion_fraction: float = 0.0
    suppression_reason: str | None = None
    # Shadow/replay diagnostics only. None breaks continuity, [] is a valid miss.
    review_candidates: list[dict] | None = None
    # An oversized streak breaks tracks but still leaves a usable image
    # for an adjacent-frame brightness comparison in the shadow branch.
    scene_streak: bool = False


class FastMotionDetector:
    """Detect tiny, transient motion without running heavyweight ML models."""

    def __init__(
        self,
        *,
        process_width: int = 960,
        diff_threshold: int = 18,
        background_alpha: float = 0.03,
        min_area_px: int = 2,
        max_area_px: int = 1500,
        min_streak_length_px: int = 4,
        min_confidence: float = 0.6,
        max_motion_fraction: float = 0.015,
        max_streak_frame_fraction: float = 0.25,
        streak_gap_px: int = 4,
        max_candidates_per_frame: int = 5,
        fps_hint: float | None = None,
        trajectory_history_length: int = 16,
    ) -> None:
        self._process_width = process_width
        self._diff_threshold = diff_threshold
        self._background_alpha = background_alpha
        self._min_area_px = min_area_px
        self._max_area_px = max_area_px
        self._min_streak_length_px = min_streak_length_px
        self._min_confidence = min_confidence
        self._max_motion_fraction = max_motion_fraction
        self._max_streak_frame_fraction = max_streak_frame_fraction
        self._streak_gap_px = max(1, int(streak_gap_px))
        self._max_candidates = max_candidates_per_frame
        self._fps_hint = fps_hint
        self._trajectory_history_length = trajectory_history_length
        self._prev_gray: np.ndarray | None = None
        self._background: np.ndarray | None = None
        self._prev_candidates: list[FastMotionCandidate] = []
        self._prev_timestamp: float | None = None
        self._next_track_id = 1
        self._track_histories: dict[int, list[tuple[float, float, float]]] = {}
        self._review_floor: float | None = None
        self._normalize_scale = False
        self._source_shape: tuple[int, int] | None = None

    def enable_scale_normalization(self) -> None:
        """Opt into reference-scale motion scoring, keeping measurements in source pixels."""
        if not self._normalize_scale:
            self.reset()
            self._normalize_scale = True

    def enable_candidate_review(self, min_confidence: float) -> None:
        """Include weaker proposals in diagnostics without changing detections."""
        if not 0 <= min_confidence <= self._min_confidence:
            raise ValueError("Review confidence must be between zero and the detector threshold")
        self._review_floor = min_confidence

    def process(self, frame: np.ndarray, *, timestamp: float | None = None) -> FastMotionResult:
        """Run detection on one BGR frame."""
        if frame is None or frame.size == 0:
            return FastMotionResult()

        ts = timestamp if timestamp is not None else time.time()
        frame_h, frame_w = frame.shape[:2]
        if self._normalize_scale and self._source_shape != (frame_h, frame_w):
            # Different source resolutions can share a processing grid but not tracks.
            self.reset()
            self._source_shape = (frame_h, frame_w)
        scale = min(1.0, self._process_width / max(frame_w, 1))
        proc_w = max(1, int(round(frame_w * scale)))
        proc_h = max(1, int(round(frame_h * scale)))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if scale < 1.0:
            small = cv2.resize(gray, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        else:
            small = gray.copy()

        if (
            (self._prev_gray is not None and self._prev_gray.shape != small.shape)
            or (self._background is not None and self._background.shape != small.shape)
        ):
            self.reset()
            if self._normalize_scale:
                self._source_shape = (frame_h, frame_w)

        if self._prev_gray is None or self._background is None:
            self._prev_gray = small
            self._background = small.astype(np.float32)
            self._prev_timestamp = ts
            return FastMotionResult()

        frame_diff = cv2.absdiff(small, self._prev_gray)
        bg_u8 = cv2.convertScaleAbs(self._background)
        bg_diff = cv2.absdiff(small, bg_u8)
        motion = cv2.max(frame_diff, bg_diff)
        _, raw_mask = cv2.threshold(motion, self._diff_threshold, 255, cv2.THRESH_BINARY)
        _, current_raw_mask = cv2.threshold(
            bg_diff,
            self._diff_threshold,
            255,
            cv2.THRESH_BINARY,
        )

        # Close short gaps in dashed motion streaks without erasing tiny objects.
        if self._streak_gap_px > 1:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (self._streak_gap_px, self._streak_gap_px),
            )
            mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)
            current_mask = cv2.morphologyEx(
                current_raw_mask,
                cv2.MORPH_CLOSE,
                kernel,
            )
        else:
            mask = raw_mask
            current_mask = current_raw_mask

        motion_fraction = float(np.count_nonzero(mask)) / float(mask.size)
        if self._max_motion_fraction > 0 and motion_fraction > self._max_motion_fraction:
            cv2.accumulateWeighted(small, self._background, self._background_alpha)
            self._prev_gray = small
            self._prev_candidates = []
            self._prune_inactive_track_histories([])
            self._prev_timestamp = ts
            return FastMotionResult(
                motion_fraction=motion_fraction,
                suppression_reason="global_motion",
            )

        candidates, accepted_mask, review = self._extract_candidates(
            # Frame differencing contains both the object's new position and a
            # disappearance ghost at its old position.  Candidate geometry
            # must therefore come from current-vs-background evidence only.
            # The union mask above remains useful for camera/global-motion
            # suppression, but must never create a trackable old-position
            # candidate.
            motion=bg_diff,
            mask=current_mask,
            raw_mask=current_raw_mask,
            frame_shape=(frame_h, frame_w),
            scale=scale,
            timestamp=ts,
        )

        cv2.accumulateWeighted(small, self._background, self._background_alpha)
        self._prev_gray = small
        self._prev_candidates = candidates
        self._prev_timestamp = ts

        if not candidates:
            return FastMotionResult(
                motion_fraction=motion_fraction,
                review_candidates=review,
                scene_streak=self._review_floor is not None and review is None,
            )

        anomaly_map = cv2.resize(
            accepted_mask.astype(np.float32) / 255.0,
            (frame_w, frame_h),
            interpolation=cv2.INTER_NEAREST,
        )
        max_conf = max(candidate.confidence for candidate in candidates)
        return FastMotionResult(
            has_detection=True,
            candidates=candidates,
            anomaly_map=anomaly_map,
            max_confidence=max_conf,
            motion_fraction=motion_fraction,
            review_candidates=review,
        )

    def reset(self) -> None:
        self._source_shape = None
        self._prev_gray = None
        self._background = None
        self._prev_candidates.clear()
        self._prev_timestamp = None
        self._track_histories.clear()

    def _extract_candidates(
        self,
        *,
        motion: np.ndarray,
        mask: np.ndarray,
        raw_mask: np.ndarray,
        frame_shape: tuple[int, int],
        scale: float,
        timestamp: float,
    ) -> tuple[list[FastMotionCandidate], np.ndarray, list[dict] | None]:
        if not cv2.countNonZero(mask):
            # Preserve the distinction between a valid miss and a scene break.
            self._prune_inactive_track_histories([])
            return [], np.zeros_like(mask), [] if self._review_floor is not None else None

        frame_h, frame_w = frame_shape
        inv_scale = 1.0 / max(scale, 1e-6)
        # The connected-component area limits and morphological kernel already
        # use processing-grid pixels. Only source-domain decisions need scaling.
        factors = reference_factors(frame_shape if self._normalize_scale else None)
        ref_x, ref_y = inv_scale * factors[0], inv_scale * factors[1]
        max_scene_streak = self._max_streak_frame_fraction * max(
            frame_w * factors[0], frame_h * factors[1]
        )
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8,
        )
        raw_labels = None
        accepted_with_labels: list[tuple[FastMotionCandidate, int]] = []
        weaker: list[FastMotionCandidate] = []

        for label in range(1, num_labels):
            x, y, w, h, area = stats[label]
            if area < self._min_area_px:
                continue

            score_streak = float(max(w * ref_x, h * ref_y))
            if self._max_streak_frame_fraction > 0 and score_streak > max_scene_streak:
                # This frame deliberately breaks all fast-motion tracks.  The
                # next frame can only match against ``_prev_candidates`` and
                # process() replaces that list with this empty result, so no
                # trajectory history remains reconnectable.
                self._prune_inactive_track_histories([])
                return [], np.zeros_like(mask), None

            if area > self._max_area_px:
                continue

            streak = float(max(w, h) * inv_scale)
            full_area = int(round(area * inv_scale * inv_scale))
            score_area = int(round(area * ref_x * ref_y))
            if score_streak < self._min_streak_length_px and score_area < self._min_area_px * 4:
                continue

            # Keep global connectivity and label order. Only visit pixels inside
            # the component's bounding rectangle for per-candidate reductions.
            roi = (slice(y, y + h), slice(x, x + w))
            label_mask = labels[roi] == label
            raw_support = label_mask & (raw_mask[roi] > 0)
            motion_support = raw_support if np.any(raw_support) else label_mask
            mean_motion = float(motion[roi][motion_support].mean()) / 255.0
            streak_score = min(1.0, score_streak / max(self._min_streak_length_px, 1))
            area_score = min(1.0, score_area / max(self._min_area_px * 16, 1))
            confidence = min(
                1.0,
                0.20 + mean_motion * 0.55 + streak_score * 0.20 + area_score * 0.05,
            )
            if confidence < self._min_confidence and (
                self._review_floor is None or confidence < self._review_floor
            ):
                continue

            if raw_labels is None:
                _, raw_labels = cv2.connectedComponents(raw_mask, connectivity=8)
            raw_components = np.unique(raw_labels[roi][raw_support])
            fragment_count = int(np.count_nonzero(raw_components))
            cx_small, cy_small = centroids[label]
            x1 = max(0, int(math.floor(x * inv_scale)))
            y1 = max(0, int(math.floor(y * inv_scale)))
            x2 = min(frame_w, int(math.ceil((x + w) * inv_scale)))
            y2 = min(frame_h, int(math.ceil((y + h) * inv_scale)))
            centroid = (float(cx_small * inv_scale), float(cy_small * inv_scale))

            candidate = FastMotionCandidate(
                bbox=(x1, y1, x2, y2),
                centroid=centroid,
                area_px=full_area,
                streak_length_px=streak,
                confidence=confidence,
                mean_motion=mean_motion,
                fragment_count=max(1, fragment_count),
            )
            if confidence < self._min_confidence:
                weaker.append(candidate)
                continue
            accepted_with_labels.append((candidate, label))

        accepted_with_labels.sort(key=lambda item: item[0].confidence, reverse=True)
        if len(accepted_with_labels) > self._max_candidates:
            accepted_with_labels = accepted_with_labels[: self._max_candidates]
        accepted_mask = np.zeros_like(mask)
        for _candidate, cand_label in accepted_with_labels:
            x, y, w, h, _ = stats[cand_label]
            roi = (slice(y, y + h), slice(x, x + w))
            accepted_mask[roi][labels[roi] == cand_label] = 255
        accepted = [candidate for candidate, _label in accepted_with_labels]
        self._assign_tracks(accepted, timestamp, factors=factors)
        review = [] if self._review_floor is not None else None
        if review is not None:
            # Keep the original top-K and masks untouched. Only spend unused
            # slots on weaker proposals, and never assign them live track IDs.
            weaker.sort(key=lambda item: item.confidence, reverse=True)
            for selected, group in (
                (True, accepted),
                (False, weaker[: self._max_candidates - len(accepted)]),
            ):
                review.extend({
                    "bbox": list(c.bbox),
                    "centroid": list(c.centroid),
                    "confidence": round(c.confidence, 6),
                    "selected": selected,
                } for c in group)
        return accepted, accepted_mask, review

    def _assign_tracks(
        self,
        candidates: list[FastMotionCandidate],
        timestamp: float,
        *,
        factors: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        """Assign previous tracks to this frame's candidates one-to-one."""
        max_match_distance = 120.0
        match_options: list[tuple[float, int, int]] = []
        dt: float | None = None
        if self._prev_timestamp is not None:
            raw_dt = timestamp - self._prev_timestamp
            if math.isfinite(raw_dt) and raw_dt > 0.0:
                dt = raw_dt
        if dt is not None:
            for candidate_index, candidate in enumerate(candidates):
                for previous_index, previous in enumerate(self._prev_candidates):
                    if previous.track_id is None:
                        continue
                    dx = candidate.centroid[0] - previous.centroid[0]
                    dy = candidate.centroid[1] - previous.centroid[1]
                    distance = math.hypot(dx * factors[0], dy * factors[1])
                    if distance < max_match_distance:
                        match_options.append((distance, candidate_index, previous_index))

        matched_candidates: set[int] = set()
        consumed_previous_tracks: set[int] = set()
        for distance, candidate_index, previous_index in sorted(match_options):
            previous = self._prev_candidates[previous_index]
            track_id = previous.track_id
            if (
                candidate_index in matched_candidates
                or track_id is None
                or track_id in consumed_previous_tracks
            ):
                continue

            candidate = candidates[candidate_index]
            candidate.track_id = track_id
            if dt is not None:
                candidate.speed_px_per_sec = math.dist(candidate.centroid, previous.centroid) / dt
            self._append_history(candidate, timestamp)
            matched_candidates.add(candidate_index)
            consumed_previous_tracks.add(track_id)

        for candidate_index, candidate in enumerate(candidates):
            if candidate_index in matched_candidates:
                continue
            candidate.track_id = self._next_track_id
            self._next_track_id += 1
            if self._fps_hint and self._fps_hint > 0:
                candidate.speed_px_per_sec = candidate.streak_length_px * float(self._fps_hint)
            self._append_history(candidate, timestamp)

        # Matching is intentionally one-frame only: the next invocation can
        # reconnect a track only through a candidate present in this invocation.
        # Keeping histories for anything else cannot improve continuity and
        # would leak one bounded list for every short-lived projectile forever.
        self._prune_inactive_track_histories(candidates)

    def _prune_inactive_track_histories(
        self,
        candidates: list[FastMotionCandidate],
    ) -> None:
        """Keep trajectory history in lock-step with current active tracks."""
        active_track_ids = {
            candidate.track_id
            for candidate in candidates
            if candidate.track_id is not None
        }
        for track_id in list(self._track_histories):
            if track_id not in active_track_ids:
                self._track_histories.pop(track_id, None)

    def _append_history(self, candidate: FastMotionCandidate, timestamp: float) -> None:
        if candidate.track_id is None:
            return
        history = self._track_histories.setdefault(candidate.track_id, [])
        history.append((
            float(timestamp),
            float(candidate.centroid[0]),
            float(candidate.centroid[1]),
        ))
        if len(history) > self._trajectory_history_length:
            del history[:-self._trajectory_history_length]
        candidate.trajectory = list(history)
