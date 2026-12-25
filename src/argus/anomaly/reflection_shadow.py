"""Shadow-only evidence for persistent changes on glass or displays.

Two registered images of an empty scene define the known background range.
Compatibility with that range never proves the absence of an object.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from argus.anomaly.persistent_change import PersistentChangeCandidate

# Diagnostic parameters for the 1080p development recordings, in source pixels.
_DELTA = 28
_MIN_AREA = 250
_PAD = 3
_LOCAL_WINDOW = 16
_MIN_EDGE_PIXELS = 20
_MIN_ENCLOSED = 64


def _max_channel(image: np.ndarray) -> np.ndarray:
    y, cr, cb = cv2.split(image)
    return cv2.max(cv2.max(y, cr), cb)


def _largest_component(mask: np.ndarray) -> int:
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0


def _boundary_evidence(
    blurred: list[np.ndarray],
    margin: tuple[slice, slice],
    *,
    low: int,
    high: int,
) -> tuple[float, float, int]:
    """Measure closed area separately from the convex hull of an open trace."""
    edges, a, b = (cv2.Canny(p, low, high) for p in blurred)
    distance = cv2.distanceTransform(((a | b) == 0).astype(np.uint8), cv2.DIST_L2, 3)
    novel = ((edges > 0) & (distance > 2.0))[margin].astype(np.uint8)
    contours, _ = cv2.findContours(novel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = max((cv2.contourArea(cv2.convexHull(c)) for c in contours), default=0.0)
    enclosed = max((cv2.contourArea(c) for c in contours), default=0.0)
    # A single straight edge through a 16x16 window is weak evidence on its own.
    peak = cv2.boxFilter(
        novel,
        cv2.CV_16U,
        (_LOCAL_WINDOW, _LOCAL_WINDOW),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    return hull, enclosed, int(peak.max())


def _smooth_interior(patch: np.ndarray) -> int:
    """Protect a relatively flat foreground surface with a contrasting surround.

    Restrict centers to complete 15px neighborhoods. The surrounding 25px
    neighborhood can extend to the edge of the crop but never outside the frame.
    """
    if min(patch.shape[:2]) < 15:
        return 0
    image = cv2.GaussianBlur(patch, (3, 3), 0)

    def spread(size: int) -> np.ndarray:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
        return _max_channel(cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel))

    support = (spread(15) <= 5) & (spread(25) >= 18)
    return _largest_component(support[7:-7, 7:-7])


def compare_candidate(
    current: np.ndarray,
    reference: np.ndarray,
    alternate: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> dict:
    """Compare BGR frames at an xyxy box in reference coordinates.

    Retain a margin for edges exactly on the box boundary. A new connected
    contour protects an object whose brightness lies between the two empty
    states. Colour residuals also protect isoluminant changes.
    """
    frames = (current, reference, alternate)
    if (
        current.ndim != 3
        or current.shape[2] != 3
        or any(f.shape != current.shape or f.dtype != np.uint8 for f in frames)
    ):
        raise ValueError("expected equally sized uint8 BGR images")
    h, w = current.shape[:2]
    x, y, right, bottom = bbox
    if not (0 <= x < right <= w and 0 <= y < bottom <= h):
        raise ValueError("candidate outside reference image")

    x0, y0 = max(0, x - _PAD), max(0, y - _PAD)
    patches = [f[y0 : bottom + _PAD, x0 : right + _PAD] for f in frames]
    inner = np.s_[y - y0 : bottom - y0, x - x0 : right - x0]
    now, first, second = (
        cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_BGR2YCrCb), (5, 5), 0)[inner] for p in patches
    )
    baseline_delta = float(_max_channel(cv2.absdiff(now, first)).mean())
    # Saturating uint8 subtraction clips negative distances to zero. Avoid
    # allocating several signed, three-channel arrays on the live path.
    below = cv2.subtract(cv2.min(first, second), now)
    above = cv2.subtract(now, cv2.max(first, second))
    channels = cv2.max(below, above)
    residual = _max_channel(channels)
    excess = float(residual.mean())
    area = _largest_component(residual > _DELTA)
    compatible = (
        baseline_delta >= _DELTA
        and excess <= _DELTA / 2
        and area < _MIN_AREA
        and (right - x) * (bottom - y) >= _MIN_AREA
    )
    area_strong = area_faint = enclosed = peak = core = smooth = chroma = None
    state = "unverified"
    if (right - x) * (bottom - y) >= _MIN_AREA and baseline_delta >= _DELTA / 2:
        blurred = [
            cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), (3, 3), 0) for p in patches
        ]
        # Include one pixel outside the box for step edges localized by Canny.
        margin = np.s_[
            max(0, y - y0 - 1) : bottom - y0 + 1,
            max(0, x - x0 - 1) : right - x0 + 1,
        ]
        area_strong, enclosed, peak = _boundary_evidence(blurred, margin, low=40, high=100)
        # Grayscale edges can entirely disappear on an isoluminant colour patch.
        if compatible or peak < _MIN_EDGE_PIXELS:
            chroma_delta = cv2.max(channels[:, :, 1], channels[:, :, 2])
            chroma = int(cv2.erode(chroma_delta, np.ones((5, 5), np.uint8), borderValue=0).max())
        if compatible:
            area_faint, faint_closed, _ = _boundary_evidence(blurred, margin, low=20, high=50)
            # A faint matte patch on an otherwise untextured panel can vanish
            # at both thresholds. Only use the noise-sensitive pass when both
            # empty references are flat and there is no existing contour.
            if (
                not area_faint
                and np.ptp(blurred[1]) < 10
                and np.ptp(blurred[2]) < 10
                and np.ptp(blurred[0]) >= 8
            ):
                _, faint_closed, _ = _boundary_evidence(blurred, margin, low=8, high=20)
            # Retain the original area floors for strong and faint contours.
            closed = enclosed >= 125 or faint_closed >= _MIN_ENCLOSED
            enclosed = max(enclosed, faint_closed)
            # Even a small, dense residual can belong to a real object. Screen
            # text often has more pixels overall but no solid core.
            core = int(cv2.erode(residual, np.ones((7, 7), np.uint8), borderValue=0).max())
            # A smooth panel already present in the alternate empty view
            # is not a new surface. Require byte equality including the
            # padded boundary so even a faint new patch stays protected.
            smooth = 0 if np.array_equal(patches[0], patches[2]) else _smooth_interior(patches[0])
            state = (
                "background"
                if (not closed and core <= 40 and chroma <= 20 and smooth < 16)
                else "protected"
            )
        elif peak < _MIN_EDGE_PIXELS and enclosed < _MIN_ENCLOSED and chroma <= 20:
            # Weak structure outside the empty range is inconclusive. Do not
            # label it a reflection or remove it from the live detector.
            state = "weak_boundary"
        else:
            state = "foreground_evidence"
    return {
        "matches_background": state == "background",
        "review_state": state,
        "local_edge_peak_px": peak,
        "enclosed_area_px": enclosed,
        "residual_core": core,
        "chroma_core": chroma,
        "smooth_interior_area_px": smooth,
        "photometric_match": compatible,
        "primary_difference": round(baseline_delta, 3),
        "outside_range_mean": round(excess, 3),
        "largest_residual_area_px": area,
        "novel_contour_area_px": area_strong,
        "low_threshold_contour_area_px": area_faint,
    }


def review_observations(
    frame: np.ndarray,
    reference: np.ndarray,
    alternate: np.ndarray,
    observations: list[tuple[int | None, tuple[int, ...] | list[int]]],
    *,
    max_pixels: int | None = None,
) -> dict:
    """Evaluate fresh (track ID, xywh) observations in registered coordinates."""
    if not observations:
        return {"state": "not_observed", "candidates": []}
    if (
        not isinstance(frame, np.ndarray)
        or frame.shape != reference.shape
        or frame.dtype != np.uint8
        or alternate.shape != reference.shape
    ):
        return {"state": "unverified_geometry", "candidates": []}
    # Check the entire batch before reading any pixels. A partial result could
    # hide the one foreground object in an otherwise compatible group.
    boxes = []
    required_pixels = 0
    for track_id, box in observations:
        if (
            not isinstance(box, (list, tuple))
            or len(box) != 4
            or any(type(value) is not int for value in box)
            or (track_id is not None and type(track_id) is not int)
        ):
            return {"state": "unverified_geometry", "candidates": []}
        x, y, width, height = box
        if not (0 <= x < x + width <= frame.shape[1] and 0 <= y < y + height <= frame.shape[0]):
            return {"state": "unverified_geometry", "candidates": []}
        boxes.append((track_id, (x, y, x + width, y + height)))
        required_pixels += width * height
    if max_pixels is not None and required_pixels > max_pixels:
        return {
            "state": "budget_exceeded",
            "candidates": [],
            "required_pixels": required_pixels,
        }
    results = [
        {
            "track_id": track_id,
            "bbox": list(bounds),
            **compare_candidate(frame, reference, alternate, bounds),
        }
        for track_id, bounds in boxes
    ]
    return {"state": "reviewed", "candidates": results}


class ReflectionShadow:
    """Keep a frozen pair of empty views for a single camera and scene."""

    def __init__(
        self,
        reference: np.ndarray,
        alternate: np.ndarray,
        *,
        max_pixels: int | None = None,
    ) -> None:
        if max_pixels is not None and (type(max_pixels) is not int or max_pixels <= 0):
            raise ValueError("max_pixels must be a positive integer")
        if (
            not isinstance(reference, np.ndarray)
            or not isinstance(alternate, np.ndarray)
            or reference.ndim != 3
            or reference.shape[2] != 3
            or reference.size == 0
            or reference.shape != alternate.shape
            or reference.dtype != np.uint8
            or alternate.dtype != np.uint8
        ):
            raise ValueError("expected equally sized nonempty uint8 BGR images")
        if np.array_equal(reference, alternate):
            raise ValueError("reflection reference must differ from the scene reference")
        self._reference = reference.copy()
        self._alternate = alternate.copy()
        self._reference.setflags(write=False)
        self._alternate.setflags(write=False)
        self._max_pixels = max_pixels

    def observe(
        self,
        frame: np.ndarray,
        candidates: list[PersistentChangeCandidate],
    ) -> dict:
        """Inspect the unmasked confirmation image, already aligned by the pipeline."""
        observations = [
            (candidate.track_id, candidate.bbox)
            for candidate in candidates
            if candidate.observed_this_frame is True
        ]
        return review_observations(
            frame,
            self._reference,
            self._alternate,
            observations,
            max_pixels=self._max_pixels,
        )
