"""Offline location review for a narrow hanging object split across tracks."""

from __future__ import annotations

from collections import Counter
from itertools import combinations


# Diagnostic settings for the 1080p development clips. Distance is in source pixels.
_MAX_GAP = 40
_MIN_WIDTH_OVERLAP = 0.20
_MIN_ASPECT = 3
_MAX_ONSET_SPREAD_S = 0.4
_MIN_FILL = 0.15


def _observed(item: dict) -> bool:
    if item.get("observed") is not True:
        return False
    box = item.get("bbox")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    if not all(type(x) is int and 0 <= x < 2**31 for x in box):
        return False
    left, top, right, bottom = box
    area = item.get("area_px")
    duration = item.get("persistence_seconds")
    return (
        left < right and top < bottom
        and type(area) in (int, float) and 0 < area <= (right - left) * (bottom - top)
        and type(duration) in (int, float) and 0 <= duration < 2**53
    )


def _same_onset(a: dict, b: dict) -> bool:
    # These durations end at the same frame. Account for subtraction roundoff.
    return abs(a["persistence_seconds"] - b["persistence_seconds"]) <= _MAX_ONSET_SPREAD_S + 1e-9


def _adjacent(upper: dict, lower: dict) -> bool:
    x1, y1, x2, y2 = upper["bbox"]
    u1, v1, u2, v2 = lower["bbox"]
    width, other_width = x2 - x1, u2 - u1
    return (
        0 <= v1 - y2 <= _MAX_GAP
        and min(x2, u2) - max(x1, u1) >= _MIN_WIDTH_OVERLAP * min(width, other_width)
        and (y2 - y1 >= _MIN_ASPECT * width or v2 - v1 >= _MIN_ASPECT * other_width)
        and _same_onset(upper, lower)
    )


def group_static_fragments(candidates: list[dict]) -> list[dict]:
    """Return additional xyxy envelopes for one frame of static observations.

    Each group must form an unambiguous vertical chain. Never carry boxes
    across frames or count the gaps as changed pixels. Original observations
    remain the only candidates available to tracking and alert grading.
    """
    entries = [
        item for item in candidates
        if isinstance(item, dict) and type(item.get("track_id")) is int and item["track_id"] >= 0
    ]
    counts = Counter(item["track_id"] for item in entries)
    rows = sorted(
        (item for item in entries if counts[item["track_id"]] == 1 and _observed(item)),
        key=lambda item: (item["bbox"][1], item["track_id"]),
    )
    links = [set() for _ in rows]
    for i, j in combinations(range(len(rows)), 2):
        if _adjacent(rows[i], rows[j]):
            links[i].add(j)
            links[j].add(i)

    groups = []
    visited = set()
    for i, neighbours in enumerate(links):
        if not neighbours or i in visited:
            continue
        component = set()
        pending = [i]
        while pending:
            j = pending.pop()
            if j not in component:
                component.add(j)
                pending.extend(links[j] - component)
        visited.update(component)
        chain = [rows[j] for j in sorted(component)]
        # Two alternatives at one height, or gradually drifting start times,
        # must not bridge otherwise unrelated changes.
        if not all(_adjacent(a, b) for a, b in zip(chain, chain[1:])):
            continue
        by_duration = sorted(chain, key=lambda item: item["persistence_seconds"])
        if not _same_onset(by_duration[0], by_duration[-1]):
            continue
        left = min(item["bbox"][0] for item in chain)
        right = max(item["bbox"][2] for item in chain)
        top, bottom = chain[0]["bbox"][1], chain[-1]["bbox"][3]
        if sum(item["area_px"] for item in chain) < _MIN_FILL * (right - left) * (bottom - top):
            continue
        groups.append({
            "bbox": [left, top, right, bottom],
            "track_ids": sorted(item["track_id"] for item in chain),
            "kind": "fragment_group",
        })
    return groups
