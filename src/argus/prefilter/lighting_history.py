"""Short-lived evidence of recurring bright pixels in a registered camera view."""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np


def gray_half(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    small = cv2.resize(image, ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


class LightingHistory:
    """Keep only thresholded footprints. Never update the scene guard reference."""

    interval = 10.0
    horizon = 120.0

    def __init__(self):
        self.reset()

    def reset(self):
        self._reference = None
        self._edges = None
        self._votes = None
        self._samples = deque()
        self._attempt = -math.inf
        self._last = -math.inf

    @property
    def times(self):
        return [t for t, _ in self._samples]

    def _advance(self, reference, timestamp):
        if reference is not self._reference or timestamp < self._last:
            self.reset()
        self._last = timestamp
        self._reference = reference
        while self._samples and timestamp - self._samples[0][0] > self.horizon:
            _, old = self._samples.popleft()
            self._votes -= old

    def record(self, image, reference, timestamp):
        """Use independent samples only, ignoring changes of viewpoint or large glare."""
        if not math.isfinite(timestamp):
            return False
        self._advance(reference, timestamp)
        if (
            reference is None
            or timestamp - self._attempt < self.interval
            or image.shape != reference.shape
            or image.dtype != np.uint8
            or reference.dtype != np.uint8
            or image.ndim != 3
            or image.shape[2] != 3
            or min(image.shape[:2]) < 64
        ):
            return False
        self._attempt = timestamp
        small = gray_half(image)
        if self._edges is None:
            self._edges = cv2.Laplacian(gray_half(reference), cv2.CV_32F)
            self._votes = np.zeros(small.shape, dtype=np.uint8)
        edges = cv2.Laplacian(small, cv2.CV_32F)
        (dx, dy), quality = cv2.phaseCorrelate(self._edges, edges)
        # Refuse a poorly registered sample rather than grow a mask around it.
        if not (quality >= 0.5 and math.hypot(dx, dy) <= 0.75):
            return False
        lit = small >= 225
        if np.count_nonzero(lit) > 0.2 * lit.size:
            return False
        self._samples.append((timestamp, lit))
        self._votes += lit
        return True

    def prior_votes(self, reference, timestamp):
        self._advance(reference, timestamp)
        if len(self._samples) < 3 or self._samples[-1][0] >= timestamp:
            return None
        return self._votes
