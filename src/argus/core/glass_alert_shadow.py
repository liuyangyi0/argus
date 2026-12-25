"""An isolated second zone/incident decision, never a second dispatcher.

The production pipeline owns observations. Only the peer's zone grader is
called here: no capture, model load, callbacks, recording, publication or DB.
"""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING

from argus.alerts.grader import DetectionType
from argus.anomaly.detector import AnomalyResult
from argus.anomaly.glass_confirmation import GlassConfirmation
from argus.prefilter.glint_shadow import GlintShadow
from argus.prefilter.material_mask import MaterialGlassMask
from argus.prefilter.motion_scale import reference_factors
from argus.prefilter.shadow_path import ShadowPath
from argus.prefilter.stationary_shadow import StationaryShadow
from argus.prefilter.temporal_projectile import TemporalProjectile

if TYPE_CHECKING:
    from argus.core.pipeline import DetectionPipeline


class GlassAlertShadow:
    def __init__(
        self,
        primary: DetectionPipeline,
        peer: DetectionPipeline,
        *,
        recover_fast=False,
        suppress_glints=False,
        suppress_stationary=False,
        multilight=False,
        short_residue=False,
        normalize_motion=False,
        recover_partial=False,
        temporal_recovery=False,
        glass_regions=None,
    ):
        if primary is peer or primary._alert_grader is peer._alert_grader:
            raise ValueError("shadow must have a separate incident grader")
        if peer.camera_config != primary.camera_config:
            raise ValueError("shadow camera and zone configuration mismatch")
        if peer._alert_grader._config != primary._alert_grader._config:
            raise ValueError("shadow grading configuration mismatch")
        if peer._alert_ring_buffer is not None or peer._on_alert is not None:
            raise ValueError("use an offline, dispatch-free peer")
        if peer._glass_alert_shadow is not None:
            raise ValueError("nested alert shadows are not supported")
        self.peer = peer
        self.glass_regions = (
            glass_regions
            if glass_regions is not None
            else getattr(primary.camera_config, "glass_regions", None)
        )
        self.normalize_motion = normalize_motion
        self.guard = GlassConfirmation()
        if recover_fast and not primary.camera_config.detection_shadow.trajectory:
            raise ValueError("fast recovery requires trajectory observations")
        if suppress_glints and not recover_fast:
            raise ValueError("glint review requires fast recovery for motion protection")
        if recover_partial and not (recover_fast and normalize_motion):
            raise ValueError("partial links require normalized fast recovery")
        if temporal_recovery and not (recover_fast and normalize_motion):
            raise ValueError("temporal recovery requires normalized fast recovery")
        self.temporal = (
            TemporalProjectile(primary.camera_config.fast_motion.diff_threshold)
            if temporal_recovery
            else None
        )
        self.path = ShadowPath(recover_partial=recover_partial) if recover_fast else None
        self.glints = GlintShadow() if suppress_glints else None
        if suppress_stationary and not suppress_glints:
            raise ValueError("stationary review requires glint and trajectory protection")
        if (multilight or short_residue) and not suppress_stationary:
            raise ValueError("multi-light and short residue checks require stationary review")
        self.stationary = (
            StationaryShadow(
                multilight=multilight,
                short_residue=short_residue,
                normalize_motion=normalize_motion,
            )
            if suppress_stationary
            else None
        )
        self.failures = 0
        self.reset()

    def reset(self):
        self.guard.reset()
        if self.temporal is not None:
            self.temporal.reset()
        if self.path is not None:
            self.path.reset()
        if self.glints is not None:
            self.glints.reset()
        if self.stationary is not None:
            self.stationary.reset()
        self.peer._alert_grader.reset()
        if recorder := getattr(self.peer, "_event_evidence", None):
            recorder.reset()
        self.peer._incident_associations.clear()
        self.peer._incident_association_counter = 0
        self._stream = None
        self._origin = None
        self.begin(None)

    def begin(self, data):
        if recorder := getattr(self.peer, "_event_evidence", None):
            recorder.begin()
        self.alerts = []
        self.state = "not_observed"
        self.accepted = None
        self.proposals = []
        self.fast_paths = []
        self.glint_rejections = []
        self.region_decisions = []
        self._deferred_decay = None
        self._graded = False
        self._frame = None if data is None else data.frame_number
        if data is not None:
            identity = getattr(data, "identity", None)
            stream = (
                data.camera_id,
                getattr(identity, "source_runtime", None),
                getattr(identity, "stream_id", None),
                getattr(identity, "source_session_id", None),
                getattr(identity, "source_epoch", 0),
                data.frame.shape,
            )
            if self._stream is not None and self._stream != stream:
                self.reset()
                self._frame = data.frame_number
            self._stream = stream

    def fail(self, exc):
        self.failures += 1
        self.alerts = []
        self.state = f"error:{type(exc).__name__}"
        self._graded = True

    def observe(self, data, frame, candidates, reason):
        if reason and reason != "warming_up":
            self.state = f"skipped:{reason}"
            return
        boxes = [tuple(c.to_detected_object()["bbox"]) for c in candidates if c.observed_this_frame]
        if self._origin is None:
            self._origin = float(data.timestamp)
        # Keep the common persistence check outside glass, too. Bypassing
        # it would promote transient changes at panel edges to alerts.
        scope = {}
        if self.glass_regions is not None:
            inside = set()
            for box in boxes:
                region = self._region(box, frame.shape)
                panel = region["panel"]
                self.region_decisions.append(dict(channel="static", **region))
                if panel is not None:
                    inside.add(box)
            scope["pane_boxes"] = inside
        keep = self.guard.observe(
            frame,
            boxes,
            index=data.frame_number,
            timestamp=float(data.timestamp) - self._origin,
            **scope,
        )
        proposals = self.guard.proposals if not reason else []
        if self.glass_regions is not None:
            proposals = [b for b in proposals if self.glass_regions.contains(b, frame.shape)]
        self.set_observation(boxes, keep, proposals)

    def set_observation(self, boxes, keep, proposals):
        """The registered per-frame decisions can also be replayed from a frozen trace."""
        self.accepted = {tuple(b) for b, ok in zip(boxes, keep, strict=True) if ok}
        self.proposals = list(proposals)
        self.state = "observed"

    def defer_decay(self, camera_id, types):
        self._deferred_decay = (camera_id, types)

    def observe_fast(
        self, index, timestamp, candidates, frame=None, *, reference=None, global_motion=False
    ):
        if self.path is None:
            return
        shape = getattr(frame, "shape", None)
        self.fast_paths = self.path.observe(
            candidates,
            frame_id=index,
            timestamp=timestamp,
            frame_shape=shape if self.normalize_motion else None,
        )
        # Keep trajectories continuous across pane edges. Only the
        # photometric review is restricted to the marked glass.
        review = candidates
        panes = {}
        rims = {}
        if self.glass_regions is not None and candidates is not None:
            review = []
            for row in candidates:
                box = tuple(row["bbox"])
                region = self._region(box, shape)
                panel = region["panel"]
                if self.stationary is not None and region.get("rim") is not None:
                    rims[box] = region["rim"]
                self.region_decisions.append(dict(channel="fast", **region))
                if panel is not None:
                    panes[box] = panel
                    review.append(row)
        if self.glints is not None:
            self.glint_rejections = [
                item
                for item in self.glints.observe(
                    frame,
                    review,
                    frame_id=index,
                    timestamp=timestamp,
                )
                if tuple(item["bbox"]) not in self.path.corroborated
            ]
        if self.stationary is not None:
            protected = self.path.corroborated | {tuple(r["bbox"]) for r in self.glint_rejections}
            decisions = self.stationary.observe(
                frame,
                candidates,
                frame_id=index,
                timestamp=timestamp,
                reference=reference,
                global_motion=global_motion,
            )
            for item in decisions:
                box = tuple(item["bbox"])
                if box in protected:
                    continue
                if (
                    self.glass_regions is None
                    or box in panes
                    # A registered reference patch that is already bright
                    # and unchanged is ordinary stationary evidence.
                    or item["reason"] in {"stationary_contrast", "short_fade", "settled_highlight"}
                ):
                    self.glint_rejections.append(item)
                elif item["reason"] in {"history_highlight_restored", "history_settled_highlight"}:
                    if box in rims:
                        self.glint_rejections.append(item)
                    elif isinstance(self.glass_regions, MaterialGlassMask):
                        boundary = self.glass_regions.history_boundary_id(box, shape)
                        if boundary:
                            item["boundary_panel"] = boundary
                            self.glint_rejections.append(item)
                elif item["reason"] == "highlight_edge":
                    prior = self.stationary.anchored_pane(box, self.glass_regions, shape)
                    if prior:
                        item["prior_panel"] = prior
                        self.glint_rejections.append(item)
        if self.glass_regions is not None:
            for item in self.glint_rejections:
                item["panel"] = panes.get(tuple(item["bbox"]))
                item["rim"] = rims.get(tuple(item["bbox"]))
        if any(p["selected"] for p in (candidates or [])):
            if not self.glint_rejections:
                self.fast_paths = []
            else:
                # A rejected bright spot cannot re-enter through an overlapping
                # weaker box, but a separate moving object may still be present.
                self.fast_paths = [
                    p
                    for p in self.fast_paths
                    if all(not _overlap(p["bbox"], c["bbox"]) for c in candidates if c["selected"])
                ]

        if self.temporal is not None:
            # A locally moving object can fill the ordinary detector's area
            # budget. Its registered image is still useful for history, but
            # never issue an alert on that skipped frame. No image is used
            # across actual gaps, exposure recovery or detector failures.
            extra = self.temporal.observe(
                frame if global_motion or candidates is not None else None,
                index,
                timestamp,
                can_emit=not global_motion and candidates is not None,
            )
            if extra and not self.fast_paths and not any(c["selected"] for c in candidates):
                self.fast_paths.append(extra)
            self.fast_paths = [p for p in self.fast_paths if not self.temporal.repeated(p, shape)]

    def _path_payload(self):
        # Only supplement weak observations. Use the same projectile score
        # policy, zone masks, event grouping and suppression as a strong box.
        cfg = self.peer.camera_config.fast_motion
        return [
            dict(
                path,
                projectile_alert_score=min(1.0, max(cfg.instant_alert_score, path["confidence"])),
            )
            for path in self.fast_paths
        ]

    def _grade_paths(self, data, frame):
        cfg = self.peer.camera_config.fast_motion
        self.peer._evaluate_zones(
            data,
            AnomalyResult(0.0, None, False, cfg.min_confidence),
            frame,
            detection_type=DetectionType.PROJECTILE,
            detected_objects=self._path_payload(),
            decay_detection_types={DetectionType.PROJECTILE.value},
        )
        self.alerts.extend(self.peer._last_zone_alerts)
        if self.temporal is not None:
            self.temporal.remember(self.peer._last_zone_alerts)

    @staticmethod
    def _other_channels(types):
        if types is None:
            types = {t.value for t in DetectionType}
        return set(types) - {DetectionType.PROJECTILE.value}

    def _region(self, box, shape):
        if isinstance(self.glass_regions, MaterialGlassMask):
            return self.glass_regions.route(box, shape)
        panel = self.glass_regions.region_id(box, shape) if shape is not None else None
        rim = None
        if panel is None and shape is not None and self.stationary is not None:
            rim = self.glass_regions.interior_id(box, shape)
        return dict(panel=panel, rim=rim, bbox=list(box))

    def grade(
        self,
        data,
        anomaly,
        frame,
        *,
        detection_type,
        detected_objects,
        classification_label=None,
        classification_confidence=None,
        appearance_result=None,
        incident_support_maps=None,
        decay_detection_types=None,
    ):
        if self._graded or self._frame != data.frame_number:
            return
        self._graded = True
        kind = getattr(detection_type, "value", detection_type)
        fast = kind == DetectionType.PROJECTILE.value
        if not fast and self.fast_paths:
            self._grade_paths(data, frame)
            decay_detection_types = self._other_channels(decay_detection_types)
        payload = copy.deepcopy(detected_objects or [])
        if fast and self.stationary is not None and self.glint_rejections:
            # A single-point speed is only a streak-length estimate. A
            # measured displacement overrides the surface-change veto.
            measured = {
                tuple(obj["bbox"])
                for obj in payload
                if obj.get("class_name") == "fast_projectile"
                and len(obj.get("trajectory_points") or []) >= 2
                and _reference_speed(obj, frame.shape if self.normalize_motion else None) >= 1440
            }
            self.glint_rejections = [
                r
                for r in self.glint_rejections
                if tuple(r["bbox"]) not in measured
                and ("boundary_panel" not in r or _stationary_at_boundary(r, payload))
            ]
        if fast and self.glint_rejections:
            # Always run the peer grader, even with an empty list. This clears
            # the prior frame's alerts and decays unobserved projectile incidents.
            rejected = {tuple(r["bbox"]) for r in self.glint_rejections}
            payload = [
                obj
                for obj in payload
                if obj.get("class_name") != "fast_projectile"
                or tuple(obj.get("bbox", ())) not in rejected
            ]
            payload.extend(self._path_payload())
        # Never alter appearance, simplex, water, plume or allowed object heads.
        if not fast and self.accepted is not None:
            payload = [
                p
                for p in payload
                if p.get("class_name") != "static_foreign"
                or tuple(p.get("bbox", ())) in self.accepted
            ]
            score = float(self.peer.camera_config.persistent_change.alert_score)
            for box in self.proposals:
                payload.append(
                    {
                        "class_name": "static_foreign",
                        "bbox": list(box),
                        "confidence": score,
                        "independent_visual_alert_eligible": True,
                        "independent_visual_score": score,
                        "shadow_origin": "stable_onset",
                    }
                )
        self.peer._evaluate_zones(
            data,
            anomaly,
            frame,
            detection_type=detection_type,
            detected_objects=payload,
            classification_label=classification_label,
            classification_confidence=classification_confidence,
            appearance_result=appearance_result,
            incident_support_maps=incident_support_maps,
            decay_detection_types=decay_detection_types,
        )
        self.alerts.extend(self.peer._last_zone_alerts)
        if fast and self.temporal is not None:
            self.temporal.remember(self.peer._last_zone_alerts)
        self.state = "projectile_bypass" if fast else "graded"
        if fast and self.glint_rejections:
            self.state = "glint_filtered"

    def finish(self, data, eligible):
        if self._graded:
            return
        if eligible and self.proposals and self._frame == data.frame_number:
            self.grade(
                data,
                AnomalyResult(0.0, None, False, 1.0),
                data.frame,
                detection_type=DetectionType.PERSISTENT_CHANGE,
                detected_objects=[],
                decay_detection_types=(
                    self._deferred_decay[1]
                    if self._deferred_decay
                    else {DetectionType.PERSISTENT_CHANGE.value}
                ),
            )
        elif eligible and self.fast_paths and self._frame == data.frame_number:
            self._grade_paths(data, data.frame)
            self.state = "projectile_recovery"
            self._graded = True
            if self._deferred_decay is not None:
                camera, types = self._deferred_decay
                self.peer._decay_all_unobserved_alert_incidents(
                    camera,
                    decay_detection_types=self._other_channels(types),
                )
        elif self._deferred_decay is not None:
            camera, types = self._deferred_decay
            self.peer._decay_all_unobserved_alert_incidents(camera, decay_detection_types=types)


def _stationary_at_boundary(rejection, payload):
    """Keep uncertain motion. A settled highlight can acquire a jittering track."""
    x, y, right, bottom = rejection["bbox"]
    dx, dy = (right - x) / 4, (bottom - y) / 4
    matched = False
    for obj in payload:
        if obj.get("class_name") != "fast_projectile" or tuple(obj["bbox"]) != (
            x,
            y,
            right,
            bottom,
        ):
            continue
        matched = True
        points = obj.get("trajectory_points")
        if not points:
            return False
        if len(points) == 1:
            continue
        # The entire track must stay in the same central half supported by
        # the original mask. Brightening alone never overrides a second point.
        if (
            rejection["reason"] != "history_settled_highlight"
            or not rejection["previous_overlap_frames"]
            or not all(
                x + dx <= p["x"] <= right - dx and y + dy <= p["y"] <= bottom - dy for p in points
            )
        ):
            return False
    return matched


def _reference_speed(obj, shape):
    speed = obj.get("speed_px_per_sec") or 0
    sx, sy = reference_factors(shape)
    if sx == sy:
        return speed * sx
    # Keep the detector's measured speed, rescale it along the direction
    # of the last measured step. Never infer a speed from a single point.
    a, b = obj["trajectory_points"][-2:]
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
    length = math.hypot(dx, dy)
    return speed * math.hypot(dx * sx, dy * sy) / length if length else 0


def _overlap(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])
