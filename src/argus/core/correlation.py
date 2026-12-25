"""Cross-camera anomaly correlation.

When cameras have overlapping fields of view, an anomaly seen by one
camera but not corroborated by another is likely a false positive
(e.g., lens-specific contamination, single-camera glare).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
import structlog

logger = structlog.get_logger()


@dataclass
class CameraOverlapPair:
    """A pair of cameras with overlapping fields of view."""

    camera_a: str
    camera_b: str
    homography: list[list[float]]


@dataclass
class CorrelationResult:
    """Result of cross-camera correlation check."""

    corroborated: bool = True
    partner_camera: str | None = None
    partner_score_at_location: float = 0.0
    status: str = "corroborated"


class CrossCameraCorrelator:
    """Correlates anomalies across overlapping camera pairs.

    Usage:
    1. Configure camera pairs with homography matrices
    2. Feed anomaly results from each camera
    3. Query correlation before emitting alert
    """

    _PRUNE_INTERVAL_SECONDS = 60.0

    def __init__(
        self,
        pairs: list[CameraOverlapPair],
        corroboration_threshold: float = 0.3,
    ):
        self._corroboration_threshold = corroboration_threshold
        self._pairs: dict[str, list[tuple[str, np.ndarray]]] = self._build_pair_map(pairs)
        self._recent_maps: dict[str, tuple[float, np.ndarray, tuple[int, int] | None]] = {}
        self._maps_lock = threading.Lock()
        self._last_prune_mono = time.monotonic()

    @staticmethod
    def _build_pair_map(
        pairs: list[CameraOverlapPair],
    ) -> dict[str, list[tuple[str, np.ndarray]]]:
        pair_map: dict[str, list[tuple[str, np.ndarray]]] = {}
        for pair in pairs:
            H = np.array(pair.homography, dtype=np.float64)
            if H.shape != (3, 3) or not np.all(np.isfinite(H)):
                logger.warning(
                    "correlator.invalid_homography",
                    camera_a=pair.camera_a,
                    camera_b=pair.camera_b,
                )
                continue
            try:
                H_inv = np.linalg.inv(H)
            except np.linalg.LinAlgError:
                logger.warning(
                    "correlator.singular_homography",
                    camera_a=pair.camera_a,
                    camera_b=pair.camera_b,
                )
                continue
            if not np.all(np.isfinite(H_inv)):
                logger.warning(
                    "correlator.nonfinite_inverse_homography",
                    camera_a=pair.camera_a,
                    camera_b=pair.camera_b,
                )
                continue
            pair_map.setdefault(pair.camera_a, []).append((pair.camera_b, H))
            pair_map.setdefault(pair.camera_b, []).append((pair.camera_a, H_inv))
        return pair_map

    def update(
        self,
        camera_id: str,
        anomaly_map: np.ndarray | None,
        timestamp: float,
        frame_size: tuple[int, int] | None = None,
    ) -> None:
        """Store the latest anomaly map (and optional source frame size) for a camera."""
        if anomaly_map is None:
            return
        should_prune = False
        now_mono = time.monotonic()
        with self._maps_lock:
            self._recent_maps[camera_id] = (timestamp, anomaly_map, frame_size)
            if now_mono - self._last_prune_mono >= self._PRUNE_INTERVAL_SECONDS:
                self._last_prune_mono = now_mono
                should_prune = True
        if should_prune:
            self.prune_stale()

    def check(
        self,
        camera_id: str,
        anomaly_location: tuple[int, int],
        timestamp: float,
        max_age_seconds: float = 5.0,
    ) -> CorrelationResult:
        """Check if an anomaly is corroborated by partner cameras."""
        partners = self._pairs.get(camera_id, [])
        if not partners:
            return CorrelationResult(corroborated=True, status="no_partner")

        src_point = np.array([[anomaly_location]], dtype=np.float64)

        observed_normal_partner: str | None = None
        observed_normal_score: float = 0.0
        outside_overlap_partner: str | None = None

        for partner_id, H in partners:
            with self._maps_lock:
                partner_data = self._recent_maps.get(partner_id)
            if partner_data is None:
                continue

            partner_time, partner_map, partner_frame_size = partner_data
            if partner_map is None or partner_map.size == 0 or partner_map.ndim < 2:
                continue
            if timestamp - partner_time > max_age_seconds:
                continue

            denom = float(
                H[2, 0] * anomaly_location[0]
                + H[2, 1] * anomaly_location[1]
                + H[2, 2]
            )
            if not np.isfinite(denom) or abs(denom) < 1e-9:
                if outside_overlap_partner is None:
                    outside_overlap_partner = partner_id
                continue

            dst_point = cv2.perspectiveTransform(src_point, H)
            tx = float(dst_point[0, 0, 0])
            ty = float(dst_point[0, 0, 1])
            if not (np.isfinite(tx) and np.isfinite(ty)):
                if outside_overlap_partner is None:
                    outside_overlap_partner = partner_id
                continue

            h, w = partner_map.shape[:2]
            if h <= 0 or w <= 0:
                continue

            if (
                partner_frame_size is not None
                and len(partner_frame_size) == 2
                and partner_frame_size[0] > 0
                and partner_frame_size[1] > 0
            ):
                scale_x = w / float(partner_frame_size[0])
                scale_y = h / float(partner_frame_size[1])
                px_f = tx * scale_x
                py_f = ty * scale_y
                if not (np.isfinite(px_f) and np.isfinite(py_f)):
                    if outside_overlap_partner is None:
                        outside_overlap_partner = partner_id
                    continue
                px, py = int(px_f), int(py_f)
                r_x = max(1, int(round(25 * scale_x)))
                r_y = max(1, int(round(25 * scale_y)))
            else:
                px, py = int(tx), int(ty)
                r_x = 25
                r_y = 25

            if 0 <= px < w and 0 <= py < h:
                y1, y2 = max(0, py - r_y), min(h, py + r_y + 1)
                x1, x2 = max(0, px - r_x), min(w, px + r_x + 1)
                region = partner_map[y1:y2, x1:x2]
                if region.size == 0:
                    continue
                region_score = float(region.max())

                if region_score > self._corroboration_threshold:
                    return CorrelationResult(
                        corroborated=True,
                        partner_camera=partner_id,
                        partner_score_at_location=region_score,
                        status="corroborated",
                    )

                if (
                    observed_normal_partner is None
                    or region_score > observed_normal_score
                ):
                    observed_normal_partner = partner_id
                    observed_normal_score = region_score
            elif outside_overlap_partner is None:
                outside_overlap_partner = partner_id

        if observed_normal_partner is not None:
            return CorrelationResult(
                corroborated=False,
                partner_camera=observed_normal_partner,
                partner_score_at_location=observed_normal_score,
                status="partner_observed_normal",
            )
        if outside_overlap_partner is not None:
            return CorrelationResult(
                corroborated=False,
                partner_camera=outside_overlap_partner,
                partner_score_at_location=0.0,
                status="outside_overlap",
            )
        return CorrelationResult(
            corroborated=False,
            partner_camera=partners[0][0] if partners else None,
            partner_score_at_location=0.0,
            status="partner_unavailable",
        )

    def update_pairs(
        self,
        pairs: list[CameraOverlapPair],
        corroboration_threshold: float | None = None,
    ) -> None:
        """Replace the camera-pair mapping at runtime.

        Builds the new bidirectional lookup in a local variable, then
        swaps it in with a single reference assignment (atomic in CPython).
        """
        self._pairs = self._build_pair_map(pairs)

        if corroboration_threshold is not None:
            self._corroboration_threshold = corroboration_threshold

        logger.info(
            "correlator.pairs_updated",
            pairs=len(pairs),
            threshold=self._corroboration_threshold,
        )

    def prune_stale(self, max_age: float = 30.0) -> None:
        """Remove stale anomaly maps."""
        now = time.time()
        with self._maps_lock:
            stale = [
                k for k, entry in self._recent_maps.items()
                if now - entry[0] > max_age
            ]
            for k in stale:
                del self._recent_maps[k]
