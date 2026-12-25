"""Compare fast-motion proposals on replay, independently of alert grading."""

from __future__ import annotations

import math
from collections import Counter


# Experimental settings in source pixels. These are not release thresholds.
REVIEW_FLOOR = 0.50
MIN_STEP_PX = 4.0
MIN_SPEED_PX_S = 240.0
MAX_STEP_PX = 120.0  # same association radius as FastMotionDetector


def _nearest(point: dict, others: list[dict]) -> int | None:
    distances = [
        math.dist(point["centroid"], other["centroid"]) for other in others
    ]
    nearest = min(distances, default=MAX_STEP_PX)
    if nearest >= MAX_STEP_PX or distances.count(nearest) != 1:
        return None
    return distances.index(nearest)


def _area(proposal: dict) -> int:
    x1, y1, x2, y2 = proposal["bbox"]
    return (x2 - x1) * (y2 - y1)


def _compare(previous: list[dict], current: list[dict], dt: float) -> list[dict]:
    """One-to-one mutual nearest neighbours. A single bright streak has no speed."""
    forward = [_nearest(old, current) for old in previous]
    results = []
    for i, item in enumerate(current):
        entry = {**item, "motion": "unmatched"}
        results.append(entry)
        j = _nearest(item, previous)
        if j is None or forward[j] != i:
            continue
        old = previous[j]
        if not 0.5 <= _area(item) / _area(old) <= 2.0:
            entry["motion"] = "size_change"
            continue
        distance = math.dist(item["centroid"], old["centroid"])
        speed = distance / dt
        moved = distance >= MIN_STEP_PX and speed >= MIN_SPEED_PX_S
        entry.update(
            motion="displaced" if moved else "below_motion_threshold",
            previous_index=j,
            displacement_px=round(distance, 3),
            speed_px_per_sec=round(speed, 2),
        )
    return results


def review_frame(
    stage: dict | None, record: dict, previous: dict | None, fps: float | None,
) -> dict:
    """Consume only the immediately preceding eligible frame from this replay."""
    if not record["score_eligible"]:
        return {"state": "excluded"}
    if stage is None:
        return {"state": "not_observed"}
    proposals = (stage.get("metadata") or {}).get("review_candidates")
    if proposals is None:
        return {"state": stage.get("skip_reason") or "not_observed"}
    if fps is None or not math.isfinite(fps) or fps <= 0:
        return {"state": "unknown_fps", "proposals": proposals}
    if not previous or previous["frame_index"] + 1 != record["frame_index"]:
        return {"state": "start_or_gap", "proposals": proposals}
    prior = previous.get("fast_motion_review") or {}
    dt = record["timestamp_sec"] - previous["timestamp_sec"]
    if (
        prior.get("state") not in {"start_or_gap", "compared"}
        or not 0.95 / fps <= dt <= 1.05 / fps
    ):
        return {"state": "start_or_gap", "proposals": proposals}
    return {
        "state": "compared",
        "proposals": _compare(prior["proposals"], proposals, dt),
    }


def summarize_motion_review(
    records: list[dict], *, floor: float, source_fps: float | None, sample_every: int,
) -> dict:
    """Frame counts, never interpreted as emitted alerts or event recall."""
    states: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for record in records:
        review = record["fast_motion_review"]
        states[review["state"]] += 1
        proposals = review.get("proposals", [])
        selected = any(p["selected"] for p in proposals)
        displaced = any(p.get("motion") == "displaced" for p in proposals)
        counts["selected_frames"] += int(selected)
        counts["displaced_frames"] += int(displaced)
        counts["additional_motion_frames"] += int(displaced and not selected)
        if record["label"] == 0:
            counts["negative_selected_frames"] += int(selected)
            counts["negative_displaced_frames"] += int(displaced)
    return {
        "mode": "diagnostic_only",
        "confidence_floor": floor,
        "min_displacement_px": MIN_STEP_PX,
        "min_speed_px_per_sec": MIN_SPEED_PX_S,
        "max_step_px_exclusive": MAX_STEP_PX,
        "time_source": "frame_index/reported_fps" if source_fps else "unavailable",
        "full_rate_59fps": bool(source_fps and source_fps >= 59 and sample_every == 1),
        "states": dict(states),
        **counts,
    }
