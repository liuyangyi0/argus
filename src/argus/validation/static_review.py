"""Additional location hypotheses for offline fixed-camera replays only.

Keep the original candidates, their pixel support and final decisions intact.
The diagnostic parameters below are exploratory settings for 1080p footage.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import cv2
import numpy as np

from argus.validation.fragment_review import group_static_fragments
from argus.validation.reflection_review import _registered_frame
from argus.validation.spatial_review import _iou

_DELTA = 28
_MIN_SECONDS = 2.0
_MIN_FRAMES = 5
_MIN_OVERLAP = 0.4


def _planes(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)


def _residual(current: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> tuple:
    delta = cv2.max(cv2.subtract(current, upper), cv2.subtract(lower, current))
    y, cr, cb = cv2.split(delta)
    return y, cv2.max(cr, cb)


def _contrast(values: np.ndarray) -> float:
    return float(np.ptp(np.percentile(values, [10, 90])))


def _covered(box: list[int], others: list[dict]) -> bool:
    """Avoid recounting a small piece of an existing observation."""
    x, y, u, v = box
    for item in others:
        a, b, c, d = item["bbox"]
        overlap = max(0, min(u, c) - max(x, a)) * max(0, min(v, d) - max(y, b))
        if overlap >= 0.8 * (u - x) * (v - y) or _iou(box, item["bbox"]) >= 0.30:
            return True
    return False


@dataclass
class _Track:
    item: dict
    anchor: list[int]
    start: float
    samples: int


class StaticProposalReviewer:
    """Review colour, compact high-contrast changes and fragmented observations.

    Two empty frames in the same coordinate system must be supplied explicitly.
    No location annotations or future frames enter the proposal generator.
    """

    def __init__(
        self, reference: np.ndarray, alternate: np.ndarray, *, sample_every: int = 1,
    ) -> None:
        if sample_every < 1:
            raise ValueError("sample_every must be positive")
        if (
            reference.ndim != 3 or reference.shape[2] != 3 or min(reference.shape[:2]) < 2
            or alternate.shape != reference.shape
            or reference.dtype != np.uint8 or alternate.dtype != np.uint8
        ):
            raise ValueError("expected equally sized uint8 BGR frames")
        self._sample_every = sample_every
        self._reference = reference.copy()
        a, b = _planes(reference), _planes(alternate)
        self._luminance = (a[:, :, 0], b[:, :, 0])
        self._lower, self._upper = cv2.min(a, b), cv2.max(a, b)
        kernel = np.ones((3, 3), np.uint8)
        self._local_lower = cv2.erode(self._lower, kernel)
        self._local_upper = cv2.dilate(self._upper, kernel)
        self._reset()

    def _reset(self) -> None:
        self._tracks: list[_Track] = []
        self._previous_index: int | None = None
        self._previous_time: float | None = None

    def _components(self, delta: np.ndarray, local: np.ndarray, y: np.ndarray, kind: str):
        # Allow a one-pixel registration error. Preserve the raw connectivity
        # of thin objects that would be lost to a 5x5 opening.
        mask = ((delta > _DELTA) & (local > _DELTA // 2)).astype(np.uint8)
        compact = kind == "compact"
        # A thin tip can break into two parts in a single frame. Join small
        # gaps for grouping only. Never count filled pixels as observations.
        groups = (
            cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            if compact else mask
        )
        _, labels, stats, _ = cv2.connectedComponentsWithStats(groups, connectivity=8)
        widths, heights, counts = stats[:, 2:].T
        eligible = (widths >= 5) & (heights >= 5)
        eligible[0] = False
        if compact:
            eligible &= (widths <= 32) & (heights <= 32) & (counts >= 25)
        else:
            eligible &= counts >= 63  # 250 source pixels at half resolution
        for label in np.flatnonzero(eligible):
            x, top, w, h, count = map(int, stats[label])
            roi = np.s_[top:top + h, x:x + w]
            support = labels[roi] == label
            if compact:
                support &= mask[roi].astype(bool)
                count = int(np.count_nonzero(support))
                if not 25 <= count <= 125:
                    continue
            values = local[roi][support]
            if compact:
                if values.max() < 3 * _DELTA or np.count_nonzero(values >= 2 * _DELTA) < 4:
                    continue
                # Require a quiet background on the changed pixels. An
                # extreme edge across the box can also be a shifting glint.
                if not any(
                    _contrast(plane[roi][support]) <= _DELTA
                    and _contrast(plane[roi]) <= 3 * _DELTA
                    for plane in self._luminance
                ):
                    continue
            else:
                if np.count_nonzero(values >= 1.5 * _DELTA) < count / 4:
                    continue
                if np.count_nonzero(y[roi][support] <= _DELTA) < count / 2:
                    continue
            height, width = self._reference.shape[:2]
            sx, sy = width / delta.shape[1], height / delta.shape[0]
            yield {
                "kind": kind,
                "bbox": [round(x * sx), round(top * sy), round((x + w) * sx), round((top + h) * sy)],
                "support_pixels_half_resolution": count,
            }

    def _advance(self, items: list[dict], timestamp: float) -> list[dict]:
        """Require a continuous track close to its first and previous boxes."""
        tracks = []
        confirmed = []
        # Ambiguous splits and merges restart the streak in both directions.
        associations = []
        for item in items:
            box = item["bbox"]
            associations.append([
                index for index, track in enumerate(self._tracks)
                if track.item["kind"] == item["kind"]
                and _iou(track.anchor, box) >= _MIN_OVERLAP
                and _iou(track.item["bbox"], box) >= _MIN_OVERLAP
            ])
        uses = Counter(index for matches in associations for index in matches)
        for item, matches in zip(items, associations, strict=True):
            track = _Track(item, item["bbox"], timestamp, 1)
            if len(matches) == 1 and uses[matches[0]] == 1:
                old = self._tracks[matches[0]]
                track = _Track(item, old.anchor, old.start, old.samples + 1)
            tracks.append(track)
            duration = timestamp - track.start
            if track.samples >= _MIN_FRAMES and duration + 1e-9 >= _MIN_SECONDS:
                confirmed.append({**item, "persistence_seconds": round(duration, 3)})
        self._tracks = tracks
        return confirmed

    def _review_residuals(
        self, residuals: tuple, observed: list[dict], frame_index: int, timestamp: float,
    ) -> dict:
        if not math.isfinite(timestamp):
            self._reset()
            return {"state": "invalid_time", "proposals": []}
        if (
            self._previous_index is None
            or self._previous_index + self._sample_every != frame_index
            or self._previous_time is None or timestamp <= self._previous_time
        ):
            self._reset()
        self._previous_index, self._previous_time = frame_index, timestamp
        y, chroma, local_y, local_chroma = residuals
        if np.count_nonzero(cv2.max(y, chroma) > _DELTA) > 0.12 * y.size:
            self._reset()
            return {"state": "global_change", "proposals": []}
        items = list(self._components(chroma, local_chroma, y, "chroma"))
        items.extend(self._components(y, local_y, y, "compact"))
        proposals = group_static_fragments(observed)
        for item in self._advance(items, timestamp):
            if not _covered(item["bbox"], observed + proposals):
                proposals.append(item)
        return {"state": "reviewed", "proposals": proposals}

    def review_frame(self, raw_frame: np.ndarray, record: dict) -> dict:
        """Report supplementary locations without modifying the original record."""
        def skip(state: str) -> dict:
            self._reset()
            return {"state": state, "proposals": []}

        if not record.get("score_eligible"):
            return skip("excluded")
        if (record.get("scene_guard") or {}).get("usable") is not True:
            return skip("scene_blocked")
        frame = _registered_frame(raw_frame, self._reference, record)
        if frame is None:
            return skip("unverified_geometry")

        observed = []
        for entry in record.get("candidate_records") or []:
            if entry.get("candidate_type") != "persistent_change":
                continue
            evidence = entry.get("evidence") or {}
            if "global_change" in (entry.get("suppression_reason"), evidence.get("suppression_reason")):
                return skip("global_change")
            if entry.get("decision") == "skipped":
                return skip("detector_skipped")
            if entry.get("decision") != "candidate":
                continue
            for candidate in evidence.get("candidates") or []:
                if candidate.get("observed_this_frame") is not True:
                    continue
                box = candidate.get("bbox")
                if (
                    not isinstance(box, (list, tuple)) or len(box) != 4
                    or any(type(value) is not int for value in box)
                ):
                    return skip("unverified_geometry")
                x, y, w, h = box
                if not (0 <= x < x + w <= frame.shape[1] and 0 <= y < y + h <= frame.shape[0]):
                    return skip("unverified_geometry")
                observed.append({**candidate, "observed": True, "bbox": [x, y, x + w, y + h]})
        small = _planes(frame)
        residuals = (
            *_residual(small, self._lower, self._upper),
            *_residual(small, self._local_lower, self._local_upper),
        )
        return self._review_residuals(
            residuals, observed, record["frame_index"], record["timestamp_sec"],
        )
