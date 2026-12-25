"""Shared wire format for paired, non-dispatching event decisions."""

from __future__ import annotations

from copy import deepcopy

import cv2
import numpy as np

from argus.alerts.event_decision import MultiFrameDecisions


def serialize(alert):
    """Original replay wire fields. Never keep a reference to image buffers."""
    return {
        "id": alert.alert_id,
        "type": str(getattr(alert.detection_type, "value", alert.detection_type)),
        "boxes": [o["bbox"] for o in alert.detected_objects if "bbox" in o],
        "camera_id": alert.camera_id,
        "zone_id": alert.zone_id,
        "score": float(alert.anomaly_score),
        "severity": alert.severity.value,
        "objects": alert.detected_objects,
    }


def with_support(alerts, index, size, *, serializer=serialize):
    """Record the grader's localized map independently of object boxes."""
    if any(a.frame_number != index for a in alerts):
        raise ValueError(f"stale alert at frame {index}")
    events = []
    for alert in alerts:
        item = serializer(alert)
        events.append(item)
        if item["type"] != "anomaly":
            continue
        heat = getattr(alert, "heatmap", None)
        if not isinstance(heat, np.ndarray) or heat.ndim != 2 or not heat.size:
            continue
        support = np.asarray(heat > 0, dtype=np.uint8)
        x, y, w, h = cv2.boundingRect(support)
        if not w or not h:
            continue
        sx, sy = size[0] / heat.shape[1], size[1] / heat.shape[0]
        item["map_support"] = dict(
            bbox=[int(x * sx), int(y * sy), int(np.ceil((x + w) * sx)), int(np.ceil((y + h) * sy))],
            fraction=float(cv2.countNonZero(support) / support.size),
            peak=float(np.max(heat)),
        )
    return {"i": index, "alerts": events}


class EventEvidence:
    """One instance per lane. Only the current frame and active events are retained."""

    def __init__(self):
        self.engine = MultiFrameDecisions()
        self.begin()

    def begin(self):
        self.failed = False
        self.glints = []
        self.merged = []
        self.grades = []
        self.last = None

    def reset(self):
        self.engine.reset()
        self.begin()

    def grade(self, zone, kind, key, score, objects, grade):
        self.grades.append(
            dict(
                zone=zone,
                type=getattr(kind, "value", kind),
                incident_key=key,
                input_score=float(score),
                score=float(grade.score),
                alert_id=grade.alert.alert_id if grade.alert is not None else None,
                suppression=grade.suppression_reason,
                targets=[
                    dict(
                        head=o.get("class_name"),
                        box=o.get("bbox"),
                        track=o.get("track_id"),
                        origin=o.get("recovery_origin") or o.get("shadow_origin"),
                        confidence=o.get("confidence"),
                    )
                    for o in objects
                ],
            )
        )

    def record_merges(self, links, alerts):
        """Only called when primary trajectory recovery merges before dispatch."""
        by_id = {a.alert_id: a for a in alerts}
        for link in links:
            self.merged.append(dict(**link, alert=serialize(by_id[link["id"]])))

    def finish(self, data, alerts, outcome):
        if self.failed:
            raise ValueError("partial grade evidence")
        identity = data.identity
        stream = (
            data.camera_id,
            getattr(identity, "source_runtime", None),
            getattr(identity, "stream_id", None),
            getattr(identity, "source_session_id", None),
            getattr(identity, "source_epoch", 0),
        )
        shape = data.frame.shape[:2]
        raw = with_support(alerts, data.frame_number, shape[::-1])["alerts"]
        events = self.engine.step(
            raw,
            frame=data.frame_number,
            timestamp=data.timestamp,
            shape=shape,
            stream=stream,
            usable=outcome in ("normal", "alert"),
        )
        self.last = deepcopy(dict(grades=self.grades, events=events, stream=stream,
                                  merged_before_delivery=self.merged))
        if self.glints:
            self.last["glints_before_delivery"] = deepcopy(self.glints)
