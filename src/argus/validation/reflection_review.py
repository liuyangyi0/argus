"""Offline evidence for static candidates on changing glass or displays.

Use two explicit, registered images of the same empty scene. A match means
that the candidate is compatible with known background variation. It cannot
prove the absence of an object and never changes a live or replayed alert.
"""

from __future__ import annotations

import cv2
import numpy as np

from argus.anomaly.reflection_shadow import compare_candidate, review_observations
from argus.validation.scene_profile_baseline import _normalize_alignable_frame
from argus.validation.spatial_review import _project_box, _vector

__all__ = ["compare_candidate", "review_frame"]


def _registered_frame(raw: np.ndarray, reference: np.ndarray, record: dict) -> np.ndarray | None:
    """Reproduce the unmasked confirmation image with only applied transformations."""
    if raw.shape != reference.shape:
        return None
    guard = record.get("scene_guard") or {}
    frame = raw
    if guard.get("geometry_normalization_applied"):
        matrix = guard.get("homography")
        height, width = raw.shape[:2]
        if _project_box((0, 0, width, height), matrix) is None:
            return None
        frame = _normalize_alignable_frame(raw, reference, np.asarray(matrix))
    if "alignment_shift_px" in record:
        shift = record["alignment_shift_px"]
        if not _vector(shift, 2):
            return None
        dx, dy = shift
        frame = cv2.warpAffine(
            frame, np.float64([[1, 0, -dx], [0, 1, -dy]]),
            (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REPLICATE,
        )
    return frame


def review_frame(
    raw: np.ndarray, reference: np.ndarray, alternate: np.ndarray, record: dict,
) -> dict:
    """Use only new observations from the original persistent-change stage."""
    if not record.get("score_eligible"):
        return {"state": "excluded", "candidates": []}
    if (record.get("scene_guard") or {}).get("usable") is not True:
        return {"state": "scene_blocked", "candidates": []}
    observations = [
        (obj.get("track_id"), obj.get("bbox"))
        for entry in record.get("candidate_records") or []
        if entry.get("candidate_type") == "persistent_change"
        and entry.get("decision") == "candidate"
        for obj in (entry.get("evidence") or {}).get("candidates") or []
        if obj.get("observed_this_frame") is True
    ]
    if not observations:
        return {"state": "not_observed", "candidates": []}
    current = _registered_frame(raw, reference, record)
    if current is None:
        return {"state": "unverified_geometry", "candidates": []}
    return review_observations(current, reference, alternate, observations)
