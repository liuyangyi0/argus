"""Causal, per-stream event decisions over graded reports.

Used by both the live comparison and archive replay. One step per source
frame, including empty frames. No wall clock, dispatch, video or grader state.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace

from argus.alerts.projectile_incidents import ProjectileIncidents

_LEVEL = {"info": 0, "low": 1, "medium": 2, "high": 3}
_STATIC_HEADS = {"static_foreign", "simplex_static"}


@dataclass(frozen=True)
class _Static:
    uid: str
    frame: int
    time: float
    scope: tuple[str, str]
    head: str
    track: int | str
    level: int
    start: float
    box: tuple[float, ...]
    peer_track: int | str | None = None


def _static(a, frame, now, shape):
    """Only associate a single localized, independently observed target."""
    if a["type"] != "persistent_change" or len(a.get("objects", ())) != 1:
        return None
    obj = a["objects"][0]
    box = obj.get("bbox")
    scope = a.get("camera_id"), a.get("zone_id")
    age = obj.get("persistence_seconds")
    track = obj.get("track_id")
    if (
        not all(isinstance(x, str) and x for x in scope)
        or obj.get("class_name") not in _STATIC_HEADS
        or obj.get("observed", True) is not True
        or obj.get("object_safety_alert_contributed") is not False
        or obj.get("independent_visual_alert_eligible") is not True
        or type(track) not in (int, str)
        or track == ""
        or a.get("severity") not in _LEVEL
        or not isinstance(box, (list, tuple))
        or len(box) != 4
        or a.get("boxes") != [box]
        or not all(type(x) in (int, float) and math.isfinite(x) for x in box)
        or not (0 <= box[0] < box[2] <= shape[1] and 0 <= box[1] < box[3] <= shape[0])
        or type(age) not in (float, int)
        or not math.isfinite(age)
        or age <= 0
    ):
        return None
    return _Static(
        a["id"],
        frame,
        now,
        scope,
        obj["class_name"],
        track,
        _LEVEL[a["severity"]],
        now - age,
        tuple(box),
    )


def _overlap(a, b):
    x, y, r, d = a
    u, v, s, t = b
    area = max(0, min(r, s) - max(x, u)) * max(0, min(d, t) - max(y, v))
    return area / ((r - x) * (d - y) + (s - u) * (t - v) - area)


def _same_object(first: _Static, item: _Static) -> bool:
    # Same position alone never establishes continuity. The later track must
    # have been alive when the earlier report was issued. Same-head ID changes
    # and unresolved geometries are left separate.
    return (
        first.scope == item.scope
        and first.frame < item.frame
        and item.start <= first.time
        and (
            first.track == item.track
            if first.head == item.head
            else first.peer_track is None or first.peer_track == item.track
        )
        and _overlap(first.box, item.box) >= 0.80
    )


class MultiFrameDecisions:
    """One bounded, forward-only state per camera/session and decision lane."""

    def __init__(
        self,
        *,
        horizon_seconds: float = 60.0,
        strict_consecutive_frames: bool = False,
        max_frame_gap_seconds: float = 1.0,
    ):
        if not math.isfinite(horizon_seconds) or horizon_seconds <= 0:
            raise ValueError("invalid association horizon")
        if not math.isfinite(max_frame_gap_seconds) or max_frame_gap_seconds <= 0:
            raise ValueError("invalid frame gap limit")
        self.horizon = horizon_seconds
        self._strict_consecutive_frames = bool(strict_consecutive_frames)
        self._max_frame_gap_seconds = float(max_frame_gap_seconds)
        self._fast = ProjectileIncidents(
            strict_consecutive_frames=self._strict_consecutive_frames,
        )
        self.reset()

    def reset(self):
        self._static: list[_Static] = []
        self._fast.reset()
        self._last = None

    def step(self, alerts, *, frame, timestamp, shape, stream, usable=True, reviews=None):
        """Return every graded input and the proposed action, in source order.

        Optional review rows are joined by exact input equality, including
        rejected reports. A rejection must never seed a later merge.
        """
        if type(frame) is not int or not math.isfinite(timestamp) or min(shape[:2]) <= 0:
            self.reset()
            raise ValueError("invalid frame metadata")
        ids = [a["id"] for a in alerts]
        if any(not isinstance(uid, str) or not uid for uid in ids) or len(set(ids)) != len(ids):
            raise ValueError("invalid or duplicate report id")
        if reviews is not None:
            if len(reviews) != len(alerts) or any(
                r["i"] != frame or r["alert"] != a or type(r["keep"]) is not bool
                for a, r in zip(alerts, reviews, strict=True)
            ):
                raise ValueError("input/review mismatch")
        if self._last is not None:
            i, t, key, size = self._last
            frame_step = frame - i
            dt = timestamp - t
            if (
                frame_step <= 0
                or (self._strict_consecutive_frames and frame_step != 1)
                or not 0 < dt <= self._max_frame_gap_seconds
                or stream != key
                or tuple(shape[:2]) != size
            ):
                self.reset()
        if not usable:
            self.reset()
            if alerts:
                raise ValueError("unavailable frame has reports")
            return []
        self._last = (frame, timestamp, stream, tuple(shape[:2]))
        passed = (
            alerts
            if reviews is None
            else [a for a, r in zip(alerts, reviews, strict=True) if r["keep"]]
        )
        _, links = self._fast.group(passed, frame=frame, timestamp=timestamp, shape=shape)
        parents = {r["id"]: r for r in links}
        self._static = [s for s in self._static if timestamp - s.time <= self.horizon]
        static = [s for a in passed if (s := _static(a, frame, timestamp, shape))]
        matches = {item.uid: [s for s in self._static if _same_object(s, item)] for item in static}
        demand = Counter(s.uid for candidates in matches.values() for s in candidates)
        for item in static:
            candidates = matches[item.uid]
            if len(candidates) == 1 and demand[candidates[0].uid] == 1:
                first = candidates[0]
                upgrade = item.level > first.level
                parents[item.uid] = dict(
                    first_id=first.uid,
                    first_frame=first.frame,
                    reason="severity_upgrade" if upgrade else "overlapping_static_observations",
                )
                if upgrade or (item.head != first.head and first.peer_track is None):
                    # Keep the initial identity and deadline. Do not turn
                    # repeated evidence into an indefinitely sliding cooldown.
                    self._static[self._static.index(first)] = replace(
                        first,
                        level=max(first.level, item.level),
                        peer_track=item.track if item.head != first.head else first.peer_track,
                    )
            else:
                self._static.append(item)

        out = []
        for idx, alert in enumerate(alerts):
            review = reviews[idx] if reviews is not None else None
            link = parents.get(alert["id"])
            if review is not None and not review["keep"]:
                action, reason = "reject", review["reason"]
            elif link:
                reason = link["reason"]
                action = "upgrade" if reason == "severity_upgrade" else "merge"
            else:
                action, reason = "open", "independent_report"
            out.append(
                dict(
                    alert=alert,
                    action=action,
                    reason=reason,
                    event_id=link["first_id"]
                    if link
                    else alert["id"]
                    if action != "reject"
                    else None,
                    first_frame=link["first_frame"]
                    if link
                    else frame
                    if action != "reject"
                    else None,
                    review=(
                        {k: v for k, v in review.items() if k not in ("alert", "i")}
                        if review is not None
                        else None
                    ),
                )
            )
        return out


def reports(decisions):
    """First reports and escalations in their original frame and coordinates."""
    return [d["alert"] for d in decisions if d["action"] in ("open", "upgrade")]
