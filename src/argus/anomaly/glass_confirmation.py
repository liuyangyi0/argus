"""Causal, per-stream static evidence for the glass *shadow* grader.

Only observed static boxes belong here. Projectile observations never need
this confirmation. References are local observations, not approved scene
profiles. They must not be persisted or reused across streams.
"""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from argus.anomaly.reflection_shadow import compare_candidate

Box = tuple[int, int, int, int]
_STEP = 0.2
_EPS = 1e-6
_CLOSE = np.ones((11, 11), dtype=np.uint8)
_SMALL = np.ones((3, 3), dtype=np.uint8)


def _iou(a: Box, b: Box) -> float:
    x, y, r, d = a
    left, t, u, v = b
    common = max(0, min(r, u) - max(x, left)) * max(0, min(d, v) - max(y, t))
    return common / ((r - x) * (d - y) + (u - left) * (v - t) - common)


def _changed(diff: np.ndarray, limits: tuple[int, int, int]) -> np.ndarray:
    return cv2.bitwise_not(cv2.inRange(diff, (0, 0, 0), limits))


def _view(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = min(1.0, 960 / w, 540 / h)
    if scale < 1.0:
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)


def _contours(diff: np.ndarray, raw: np.ndarray) -> list[Box]:
    """The same low-level shape support used by the 960x540 onset replay."""
    height, width = raw.shape
    closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, _CLOSE)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    # Do not try to recover objects in an unstable, highly fragmented image.
    if len(contours) > 256:
        return []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if (
            min(x, y, width - x - w, height - y - h) < 4
            or min(w, h) < 6
            or not 60 <= area <= width * height * 0.16
            or max(w, h) > 9 * min(w, h)
        ):
            continue
        roi = np.s_[y : y + h, x : x + w]
        if cv2.countNonZero(raw[roi]) < max(30, 0.10 * area):
            continue
        if cv2.countNonZero(_changed(diff[roi], (75, 30, 30))) >= max(15, 0.04 * area):
            out.append((x, y, x + w, y + h))
    return out


def _stable_onset(
    box: Box,
    current: np.ndarray,
    refs: list[np.ndarray],
    history: deque[np.ndarray],
    raw: np.ndarray,
    diff: np.ndarray,
) -> bool:
    """Require new signal vs 2 or 4 seconds ago, now still inside and around the box."""
    if len(refs) != 2 or len(history) < 10:
        return False
    x, y, u, v = box
    w, h = u - x, v - y
    area = w * h
    roi = np.s_[y:v, x:u]
    if max(w, h) >= 3 * min(w, h):
        # An arm occluding a reflected light can otherwise look like a dark object.
        back = cv2.min(refs[0][roi][:, :, 0], refs[1][roi][:, :, 0])
        loss = cv2.subtract(back, current[roi][:, :, 0])
        if np.count_nonzero((back >= 220) & (loss > 50)) >= 0.20 * area:
            return False
    if area < 2048:
        strong = cv2.countNonZero(_changed(diff[roi], (90, 38, 38)))
        if strong < area * (0.16 if area < 640 else 0.05):
            return False
        if area < 640 and any(cv2.meanStdDev(ref[roi])[1].max() > 8 for ref in refs):
            return False
    if cv2.countNonZero(_changed(diff[roi], (75, 30, 30))) < 0.08 * area:
        return False
    if cv2.countNonZero(cv2.erode(raw[roi], _SMALL)) < 0.05 * area:
        return False
    pad = min(24, max(5, min(w, h) // 3))
    left, t = max(0, x - pad), max(0, y - pad)
    padded = np.s_[t : v + pad, left : u + pad]
    surround = raw[padded].size - area
    if cv2.countNonZero(raw[padded]) - cv2.countNonZero(raw[roi]) > 0.05 * surround:
        return False
    if not any(
        cv2.countNonZero(_changed(cv2.absdiff(current[roi], history[-lag][roi]), (38, 16, 16)))
        >= 0.25 * area
        for lag in (10, 20)
        if len(history) >= lag
    ):
        return False
    speeds = []
    for lag in (1, 2, 3):
        moving = _changed(cv2.absdiff(current[padded], history[-lag][padded]), (16, 10, 10))
        inside = cv2.countNonZero(moving[y - t : v - t, x - left : u - left])
        speeds.append(max(inside / area, (cv2.countNonZero(moving) - inside) / surround))
    return speeds[0] < 0.05 and sorted(speeds)[1] < 0.05 and max(speeds) < 0.10


def _broad_shadow(now: np.ndarray, base: np.ndarray, box: Box) -> bool:
    """Conservative bilateral case: require preserved gradients and dim sides."""
    x, y, u, v = box
    roi = np.s_[y:v, x:u]
    if not (x >= 35 and y >= 35 and u + 35 <= now.shape[1] and v + 35 <= now.shape[0]):
        return False
    old, new = base[roi], now[roi]
    change = cv2.subtract(old, new)
    if (change > 14).mean() < 0.5 or (cv2.subtract(new, old) > 14).mean() > 0.06:
        return False
    if cv2.erode(change, np.ones((5, 5), np.uint8)).max() > 72:
        return False
    sides = []
    for side in (
        np.s_[y - 35 : y - 5, x:u],
        np.s_[v + 5 : v + 35, x:u],
        np.s_[y:v, x - 35 : x - 5],
        np.s_[y:v, u + 5 : u + 35],
    ):
        sides.append(float((cv2.subtract(base[side], now[side]) > 14).mean()))
    if max(min(sides[:2]), min(sides[2:])) < 0.20:
        return False
    strong = retained = 0
    for dx, dy in ((1, 0), (0, 1)):
        before = cv2.Sobel(old, cv2.CV_16S, dx, dy)
        after = cv2.Sobel(new, cv2.CV_16S, dx, dy)
        strong += np.count_nonzero(np.abs(before) >= 45)
        retained += np.count_nonzero(
            ((before >= 45) & (cv2.dilate(after, _SMALL) >= 0.45 * before))
            | ((before <= -45) & (cv2.erode(after, _SMALL) <= 0.45 * before))
        )
    return bool(strong >= 1500 and retained >= 0.65 * strong)


class GlassConfirmation:
    """One camera's shadow-only static filter, sampled on source time.

    Feed registered BGR frames and xyxy boxes, including empty observations.
    Call reset() on a camera, reference, or coordinate-system change. No
    frame is stored at source size beyond the two 1080p reference snapshots.
    """

    def __init__(self, *, alternate_seconds: float = 60.0) -> None:
        if not math.isfinite(alternate_seconds) or alternate_seconds <= 0:
            raise ValueError("alternate_seconds must be positive and finite")
        self._alternate_seconds = alternate_seconds
        self.reset()

    def reset(self) -> None:
        self._last_index = -1
        self._last_time = -math.inf
        self._sample_time = -math.inf
        self._next_time = -math.inf
        self._start = -math.inf
        self._size: tuple[int, ...] | None = None
        self._refs: list[np.ndarray] = []
        self._bgr: list[np.ndarray] = []
        self._frames: deque[np.ndarray] = deque(maxlen=20)
        self._shapes: deque[list[Box]] = deque(maxlen=3)
        self._previous: list[tuple[Box, int]] = []
        self._accepted: list[Box] = []
        self.proposals: list[Box] = []

    def _reflection(
        self,
        frame: np.ndarray,
        small: np.ndarray,
        box: Box,
        scaled: Box,
    ) -> bool:
        x, y, u, v = box
        if len(self._bgr) < 2 or not 250 <= (u - x) * (v - y) <= 65_536:
            return False
        evidence = compare_candidate(frame, self._bgr[0], self._bgr[1], box)
        if evidence["matches_background"]:
            return True
        if (
            evidence["enclosed_area_px"] is None
            or evidence["enclosed_area_px"] > 48
            or evidence["chroma_core"] is None
            or evidence["chroma_core"] > 24
        ):
            return False
        return _broad_shadow(small[:, :, 0], self._refs[0][:, :, 0], scaled)

    def observe(
        self,
        frame: np.ndarray,
        boxes: list[Box],
        *,
        index: int,
        timestamp: float,
        pane_boxes: set[Box] | None = None,
    ) -> list[bool]:
        """Return flags in input order. Extra proposals exist only on a new sample."""
        self.proposals = []
        if not math.isfinite(timestamp) or index < 0:
            self.reset()
            raise ValueError("invalid source time or index")
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("expected a uint8 BGR frame")
        h, w = frame.shape[:2]
        if min(w, h) < 1 or any(not (0 <= x < u <= w and 0 <= y < v <= h) for x, y, u, v in boxes):
            raise ValueError("invalid frame or box coordinates")
        if frame.shape != self._size or index < self._last_index or timestamp < self._last_time:
            self.reset()
            self._size = frame.shape
            self._start = self._next_time = timestamp
        repeated = index == self._last_index
        self._last_index, self._last_time = index, timestamp
        if repeated or timestamp + _EPS < self._next_time:
            return [any(_iou(b, old) >= 0.50 for old in self._accepted) for b in boxes]

        if timestamp - self._sample_time >= 2 * _STEP - _EPS:
            self._frames.clear()
            self._shapes.clear()
            self._previous.clear()
            self._next_time = timestamp
        self._next_time += _STEP
        self._sample_time = timestamp
        small = _view(frame)
        if not self._refs or (
            len(self._refs) == 1
            and not boxes
            and timestamp - self._start >= self._alternate_seconds
        ):
            self._refs.append(small)
            if h <= 1080 and w <= 1920:
                self._bgr.append(frame.copy())

        diff = cv2.absdiff(small, self._refs[0])
        if len(self._refs) == 2:
            diff = cv2.min(diff, cv2.absdiff(small, self._refs[1]))
        raw = _changed(diff, (52, 20, 20))
        shapes = _contours(diff, raw)
        sh, sw = small.shape[:2]
        mapped = [
            (round(x * w / sw), round(y * h / sh), round(u * w / sw), round(v * h / sh))
            for x, y, u, v in shapes
        ]
        here = []
        keep = []
        self._accepted = []
        for box in boxes:
            x, y, u, v = box
            scaled = (x * sw // w, y * sh // h, math.ceil(u * sw / w), math.ceil(v * sh / h))
            # Persistence is a scene-wide requirement. Only an unambiguous
            # pane may invoke the material-specific reflection veto.
            if (pane_boxes is None or box in pane_boxes) and self._reflection(
                frame, small, box, scaled
            ):
                keep.append(False)
                continue
            age = 1 + max((age for b, age in self._previous if _iou(b, box) >= 0.30), default=0)
            here.append((box, min(age, 4)))
            # Each raw contour must overlap the current box, preventing drift.
            supported = len(self._shapes) == 3 and all(
                any(_iou(box, b) >= 0.50 for b in layer) for layer in (*self._shapes, mapped)
            )
            keep.append(age >= 4 or supported)
            if keep[-1]:
                self._accepted.append(box)

        if len(self._shapes) == 3:
            for local, box in zip(shapes, mapped, strict=True):
                if any(_iou(box, b) >= 0.30 for b in (*boxes, *self.proposals)):
                    continue
                if not all(any(_iou(box, b) >= 0.50 for b in layer) for layer in self._shapes):
                    continue
                if _stable_onset(local, small, self._refs, self._frames, raw, diff):
                    self.proposals.append(box)
                    if len(self.proposals) >= 5:
                        break
        self._previous = here
        self._frames.append(small)
        self._shapes.append(mapped)
        return keep
