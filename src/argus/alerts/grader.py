"""Alert severity grading with temporal confirmation and deduplication.

This module decides whether an anomaly detection result should become an alert,
what severity level it should have, and whether it's a duplicate of a recent alert.
The temporal confirmation filter requires anomalies to persist across multiple
consecutive frames before triggering, which dramatically reduces false positives.
"""

from __future__ import annotations

import math
import random
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np
import structlog

from pathlib import Path

if TYPE_CHECKING:
    from argus.core.alert_ring_buffer import SolidifiedRecording
    from argus.sensors.fusion import SensorFusion

from argus.alerts.evidence import DetectionEvidence
from argus.config.schema import AlertConfig, AlertSeverity, SeverityThresholds, ZonePriority
from argus.contracts.validation import validate_alert
from argus.core.metrics import METRICS

logger = structlog.get_logger()

# UX v2 §5.1: Canonical severity → handling policy mapping
HANDLING_POLICIES: dict[AlertSeverity, str] = {
    AlertSeverity.INFO: "quick",
    AlertSeverity.LOW: "quick",
    AlertSeverity.MEDIUM: "confirm",
    AlertSeverity.HIGH: "detail_required",
}

# F1 early-warning: detection classes that do NOT on their own justify a
# fast-path fire. "Person" intrusions still require CUSUM corroboration because
# a transient person walk-through is expected behaviour in many zones.
_EARLY_WARNING_IGNORED_DETECTION_CLASSES: frozenset[str] = frozenset({"person"})

# Synthetic classical-CV channel payloads cannot self-corroborate early warning
# when require_detection_or_classifier=True.
_EARLY_WARNING_SYNTHETIC_CLASSES: frozenset[str] = frozenset({
    "simplex_static",
    "static_foreign",
    "visible_water_leak",
    "visible_plume",
})

_SEVERITY_RANK: dict[AlertSeverity, int] = {
    AlertSeverity.INFO: 1,
    AlertSeverity.LOW: 2,
    AlertSeverity.MEDIUM: 3,
    AlertSeverity.HIGH: 4,
}


class AlertCategory(str, Enum):
    PROJECTILE = "projectile"
    STATIC_FOREIGN = "static_foreign"
    WATER_LEAK = "water_leak"
    VISIBLE_PLUME = "visible_plume"
    SCENE_CHANGE = "scene_change"
    ENVIRONMENTAL = "environmental"
    PERSON_INTRUSION = "person_intrusion"
    EQUIPMENT_DISPLACEMENT = "equipment_displacement"
    UNKNOWN = "unknown"


@dataclass
class Alert:
    """A graded alert ready for dispatch."""

    alert_id: str
    camera_id: str
    zone_id: str
    severity: AlertSeverity
    anomaly_score: float
    timestamp: float
    frame_number: int
    snapshot: np.ndarray | None = None
    heatmap: np.ndarray | None = None
    # YOLO-005: Semantic detection context
    detection_type: str = "anomaly"  # DetectionType value: "anomaly", "object", "hybrid"
    detected_objects: list[dict] = field(default_factory=list)
    evidence_summary: str = ""
    evidence_json: dict = field(default_factory=dict)
    suppression_reason: str | None = None
    # C3-4: Cross-camera correlation
    corroborated: bool = True
    correlation_partner: str | None = None
    # C4-3: Model version tracking
    model_version_id: str | None = None
    # D1: Open vocabulary classification
    classification_label: str | None = None
    classification_confidence: float | None = None
    severity_adjusted_by_classifier: bool = False
    # Alert category classification
    category: str = "unknown"
    # F1: Single-frame early-warning fast path (bypasses CUSUM evidence wait)
    triggered_by_early_warning: bool = False
    # D2: Instance segmentation
    segmentation_count: int = 0
    segmentation_total_area_px: int = 0
    segmentation_objects: list[dict] = field(default_factory=list)
    # UX v2 §5.1: Severity-based handling policy
    # "quick" (LOW), "confirm" (MEDIUM), "detail_required" (HIGH)
    handling_policy: str = "quick"
    # Alert aggregation: alerts in same camera+zone within a window share this ID
    event_group_id: str | None = None
    event_group_count: int = 1
    # Physics enrichment (phase 1: speed, phase 2: trajectory/localization)
    speed_ms: float | None = None
    speed_px_per_sec: float | None = None
    trajectory_model: str | None = None  # "free_fall", "projectile", or "projectile_drag"
    origin_x_mm: float | None = None
    origin_y_mm: float | None = None
    origin_z_mm: float | None = None
    landing_x_mm: float | None = None
    landing_y_mm: float | None = None
    landing_z_mm: float | None = None
    # Trajectory centroid history for visualization (max 300 points)
    trajectory_points: list[tuple[float, float, float]] | None = None
    # Per-track trajectory fits (primary + others) serialised as JSON for persistence
    trajectories_json: str | None = None
    # Set by pipeline after alert recording is solidified to disk
    _solidified_recording: SolidifiedRecording | None = None


class DetectionType(str, Enum):
    """Type of detection that triggered an alert (YOLO-005)."""

    ANOMALY = "anomaly"  # Anomalib only
    OBJECT = "object"  # YOLO object detection only
    HYBRID = "hybrid"  # Both YOLO and Anomalib agree
    PROJECTILE = "projectile"  # Fast-motion fly-through detector
    PERSISTENT_CHANGE = "persistent_change"  # Fixed-scene added/left-behind object
    WATER_LEAK = "water_leak"  # Visible drip/leak/pooling signs
    PLUME = "plume"  # Visible smoke/steam/dust/mist signs


@dataclass(frozen=True)
class CusumSnapshot:
    """Read-only snapshot of CUSUM evidence state for a zone.

    Exposed via AlertGrader.get_cusum_state() so that CameraInferenceRunner
    can include per-zone evidence in RunnerSnapshot without breaking
    AlertGrader encapsulation.
    """

    evidence: float
    first_seen: float
    last_seen: float
    max_score: float


@dataclass(frozen=True)
class GradeResult:
    """Structured grader outcome for alert and non-alert explanations."""

    should_alert: bool
    severity: str | None
    score: float
    detection_type: str
    evidence: DetectionEvidence
    suppression_reason: str | None = None
    alert: Alert | None = None

    def to_dict(self) -> dict:
        return {
            "should_alert": self.should_alert,
            "severity": self.severity,
            "score": self.score,
            "detection_type": self.detection_type,
            "evidence": self.evidence.to_dict(),
            "suppression_reason": self.suppression_reason,
            "alert_id": self.alert.alert_id if self.alert is not None else None,
        }


@dataclass
class _AnomalyTracker:
    """Tracks anomaly evidence for a specific zone using exponential accumulation."""

    evidence: float = 0.0
    first_seen: float = 0.0
    last_seen: float = 0.0
    max_score: float = 0.0
    historical_peak: float = 0.0
    recent_scores: deque[tuple[float, float]] = field(default_factory=deque)
    prev_anomaly_mask: np.ndarray | None = None


@dataclass(frozen=True)
class _SpatialAlert:
    """A recent localized alert used for incident-aware deduplication."""

    camera_id: str
    zone_key: str
    detection_type: str
    bbox: tuple[float, float, float, float] | None
    incident_key: str | None
    timestamp: float
    severity: AlertSeverity = AlertSeverity.INFO


_SPATIAL_DEDUP_DETECTION_TYPES: frozenset[str] = frozenset({
    DetectionType.OBJECT.value,
    DetectionType.HYBRID.value,
    DetectionType.PROJECTILE.value,
    DetectionType.PERSISTENT_CHANGE.value,
    DetectionType.WATER_LEAK.value,
    DetectionType.PLUME.value,
})
_SPATIAL_DEDUP_IOU_THRESHOLD = 0.30
_HIGH_IOU_DEDUP_THRESHOLD = 0.80


class AlertGrader:
    """Grades anomaly detections into alerts with temporal filtering.

    The grading pipeline:
    1. Apply zone priority multiplier to the raw anomaly score
    2. Map the adjusted score to a severity level via thresholds
    3. Track consecutive detections per zone (temporal confirmation)
    4. Only emit an alert when the anomaly persists for N consecutive frames
    5. Suppress duplicate alerts within configurable time windows
    """

    def __init__(
        self,
        config: AlertConfig,
        node_id: str = "edge",
        calibration_path: Path | None = None,
        sensor_fusion: SensorFusion | None = None,
    ):
        self._config = config
        self._node_id = node_id
        self._sensor_fusion = sensor_fusion
        # Per-grader threshold copy — never mutate shared AlertConfig.severity_thresholds
        self._effective_thresholds: SeverityThresholds = config.severity_thresholds.model_copy()
        self._thresholds_overridden: bool = False
        self._trackers: dict[str, _AnomalyTracker] = defaultdict(_AnomalyTracker)
        # zone/tracker key -> (last_alert_timestamp, last_emitted_severity)
        self._last_alerts: dict[str, tuple[float, AlertSeverity] | float] = {}
        self._last_camera_alerts: dict[str, tuple[float, AlertSeverity] | float] = {}
        self._recent_spatial_alerts: list[_SpatialAlert] = []
        # Alert aggregation: group_key -> (event_group_id, first_alert_time, count)
        self._event_groups: dict[str, tuple[str, float, int]] = {}
        # group_key -> (zone_key, tracking_type, bbox)
        self._event_group_meta: dict[
            str, tuple[str, str, tuple[float, float, float, float] | None]
        ] = {}
        self._aggregation_window = getattr(config, "aggregation_window_seconds", 300.0)  # 5 min
        # Random offset avoids ID collisions across process restarts
        self._alert_counter = random.randint(1000, 9999)
        self._tracker_lock = threading.Lock()
        self._thread_local = threading.local()
        self._eval_count = 0
        self._prune_interval = 1000  # auto-prune every N evaluations

        # Load calibrated thresholds if available and enabled
        if calibration_path and self._config.calibration.enabled:
            self.reload_calibration(calibration_path)

    def reload_calibration(self, calibration_path: Path | None) -> bool:
        """Load or clear conformal severity thresholds without mutating shared config.

        When ``calibration_path`` is ``None`` or calibration is disabled in config,
        any per-grader calibrated override is cleared and thresholds re-sync from
        ``self._config.severity_thresholds``.
        """
        with self._tracker_lock:
            if not calibration_path or not self._config.calibration.enabled:
                self._effective_thresholds = self._config.severity_thresholds.model_copy()
                self._thresholds_overridden = False
                return False

            from argus.alerts.calibration import ConformalCalibrator

            calibrator = ConformalCalibrator()
            try:
                cal = calibrator.load(calibration_path)
            except Exception as exc:
                self._effective_thresholds = self._config.severity_thresholds.model_copy()
                self._thresholds_overridden = False
                logger.warning(
                    "grader.calibration_load_failed",
                    path=str(calibration_path),
                    error=str(exc),
                )
                return False

            if not cal:
                self._effective_thresholds = self._config.severity_thresholds.model_copy()
                self._thresholds_overridden = False
                logger.warning("grader.calibration_not_found", path=str(calibration_path))
                return False

            clamped = self._clamp_severity_thresholds(
                info=cal.info_threshold,
                low=cal.low_threshold,
                medium=cal.medium_threshold,
                high=cal.high_threshold,
            )
            if clamped is not None:
                self._effective_thresholds = clamped
                self._thresholds_overridden = True
                logger.info(
                    "grader.using_calibrated_thresholds",
                    thresholds=str(cal),
                    effective=clamped.model_dump(),
                )
                return True

            self._effective_thresholds = self._config.severity_thresholds.model_copy()
            self._thresholds_overridden = False
            logger.warning(
                "grader.invalid_calibrated_thresholds",
                path=str(calibration_path),
                thresholds=str(cal),
            )
            return False

    @staticmethod
    def _clamp_severity_thresholds(
        *,
        info: float,
        low: float,
        medium: float,
        high: float,
        low_bound: float = 0.1,
        high_bound: float = 0.99,
        min_gap: float = 1e-4,
    ) -> SeverityThresholds | None:
        """Clamp calibrated thresholds into valid SeverityThresholds bounds.

        Preserves strict ordering ``info < low < medium < high`` within
        ``[low_bound, high_bound]`` without raising Pydantic ValidationError.
        Returns None if any input is non-finite.
        """
        raw = [info, low, medium, high]
        try:
            vals = [float(v) for v in raw]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in vals):
            return None

        vals = [min(max(v, low_bound), high_bound) for v in vals]
        for idx in range(1, len(vals)):
            if vals[idx] <= vals[idx - 1]:
                vals[idx] = vals[idx - 1] + min_gap
        if vals[-1] > high_bound:
            vals[-1] = high_bound
            for idx in range(len(vals) - 2, -1, -1):
                if vals[idx] >= vals[idx + 1]:
                    vals[idx] = vals[idx + 1] - min_gap

        return SeverityThresholds(
            info=vals[0],
            low=vals[1],
            medium=vals[2],
            high=vals[3],
        )

    @property
    def effective_thresholds(self) -> SeverityThresholds:
        """Return this grader's active severity thresholds without mutating config."""
        if self._thresholds_overridden:
            return self._effective_thresholds
        cfg_thresholds = self._config.severity_thresholds
        if cfg_thresholds != self._effective_thresholds:
            self._effective_thresholds = cfg_thresholds.model_copy()
        return self._effective_thresholds

    def update_thresholds(self, thresholds: SeverityThresholds | None = None) -> None:
        """Update this grader's effective thresholds without mutating shared config.

        Passing ``None`` clears any per-grader override and re-syncs from
        ``self._config.severity_thresholds``.
        """
        with self._tracker_lock:
            if thresholds is None:
                self._effective_thresholds = self._config.severity_thresholds.model_copy()
                self._thresholds_overridden = False
            else:
                self._effective_thresholds = thresholds.model_copy()
                self._thresholds_overridden = True

    @staticmethod
    def _severity_rank(severity: AlertSeverity | str | None) -> int:
        if severity is None:
            return 0
        if isinstance(severity, AlertSeverity):
            return _SEVERITY_RANK.get(severity, 0)
        try:
            return _SEVERITY_RANK.get(AlertSeverity(str(severity).lower()), 0)
        except ValueError:
            return 0

    @classmethod
    def _is_escalation(
        cls,
        current_severity: AlertSeverity | None,
        last_severity: AlertSeverity | None,
    ) -> bool:
        """Return True iff current_severity strictly exceeds last_severity."""
        if current_severity is None or last_severity is None:
            return False
        return cls._severity_rank(current_severity) > cls._severity_rank(last_severity)

    @staticmethod
    def _unpack_alert_record(
        record: tuple[float, AlertSeverity] | float | None,
    ) -> tuple[float, AlertSeverity | None] | None:
        if record is None:
            return None
        if isinstance(record, tuple):
            return (float(record[0]), record[1])
        return (float(record), None)

    @staticmethod
    def _normalize_incident_key(incident_key: str | None) -> str | None:
        """Normalize an optional upstream incident/track identity."""
        if incident_key is None:
            return None
        normalized = incident_key.strip()
        return normalized or None

    @classmethod
    def _tracking_detection_type(
        cls,
        detection_type: str,
        incident_key: str | None,
    ) -> str:
        """Return the stable temporal family for an emitted detection type.

        Appearance incidents may be emitted as ``hybrid`` on frames where an
        overlapping detector object corroborates the heatmap and ``anomaly``
        on adjacent frames where it does not.  That display/evidence detail
        must not split one physical incident into two CUSUM/cooldown streams.
        Other channel types remain strictly isolated.
        """
        normalized_incident = cls._normalize_incident_key(incident_key)
        if (
            detection_type in {
                DetectionType.ANOMALY.value,
                DetectionType.HYBRID.value,
            }
            and normalized_incident is not None
            and ":appearance_anomaly:" in f":{normalized_incident}:"
        ):
            return DetectionType.ANOMALY.value
        return detection_type

    @classmethod
    def _tracker_key(
        cls,
        zone_key: str,
        detection_type: str,
        incident_key: str | None = None,
    ) -> str:
        """Keep temporal evidence isolated by zone, channel, and incident.

        The legacy anomaly key is preserved for stored state and callers that
        inspect ``camera:zone`` directly. Localized/semantic channels receive
        an explicit suffix, and an upstream incident identity receives a final
        suffix so separate tracks cannot contribute evidence to one another.
        """
        normalized_incident = cls._normalize_incident_key(incident_key)
        tracking_type = cls._tracking_detection_type(
            detection_type,
            normalized_incident,
        )
        if normalized_incident is not None:
            return (
                f"{zone_key}:{tracking_type}:incident:"
                f"{normalized_incident}"
            )
        if tracking_type == DetectionType.ANOMALY.value:
            return zone_key
        return f"{zone_key}:{tracking_type}"

    @classmethod
    def _camera_suppression_key(
        cls,
        camera_id: str,
        zone_key: str,
        detection_type: str,
        incident_key: str | None = None,
    ) -> str:
        """Scope cooldowns so explicit zones cannot suppress one another.

        A camera without configured include zones keeps the historical camera
        key through its ``default`` zone.  Explicit zones are independent
        safety scopes; their same-zone window still deduplicates repeats.
        """
        tracking_type = cls._tracking_detection_type(
            detection_type,
            incident_key,
        )
        type_suffix = (
            "" if tracking_type == DetectionType.ANOMALY.value
            else f":{tracking_type}"
        )
        if zone_key == f"{camera_id}:default":
            suppression_key = f"{camera_id}{type_suffix}"
        else:
            suppression_key = f"{zone_key}{type_suffix}"
        normalized_incident = cls._normalize_incident_key(incident_key)
        if normalized_incident is not None:
            return f"{suppression_key}:incident:{normalized_incident}"
        return suppression_key

    def _evaluate_internal(
        self,
        camera_id: str,
        zone_id: str,
        zone_priority: ZonePriority,
        anomaly_score: float,
        frame_number: int,
        frame: np.ndarray | None = None,
        anomaly_map: np.ndarray | None = None,
        detection_type: str = "anomaly",
        detected_objects: list[dict] | None = None,
        classification_label: str | None = None,
        classification_confidence: float | None = None,
        continuity_map: np.ndarray | None = None,
        *,
        incident_key: str | None = None,
    ) -> tuple[Alert | None, str | None, float, AlertSeverity | None, float, float]:
        """Single locked evaluation path shared by evaluate() and evaluate_with_evidence().

        Returns ``(alert, suppression_reason, adjusted_score, severity,
        zone_multiplier, fusion_multiplier)``.
        """
        detection_type = getattr(detection_type, "value", str(detection_type))
        incident_key = self._normalize_incident_key(incident_key)
        now = time.monotonic()
        zone_key = f"{camera_id}:{zone_id}"
        tracker_key = self._tracker_key(zone_key, detection_type, incident_key)

        # Defense-in-depth: reject NaN/Inf scores
        if not math.isfinite(anomaly_score):
            logger.error(
                "grader.invalid_score",
                zone=zone_key,
                raw_score=str(anomaly_score),
                msg="NaN/Inf score rejected",
            )
            return None, "invalid_score", 0.0, None, 1.0, 1.0

        # Step 1: Apply zone priority multiplier
        multiplier = self._config.zone_multipliers.get(zone_priority.value, 1.0)
        adjusted_score = anomaly_score * multiplier

        # Step 1b: External sensor fusion — bias severity via (camera, zone) signal
        fusion_multiplier = 1.0
        if self._sensor_fusion is not None:
            fusion_multiplier = self._sensor_fusion.get_multiplier(camera_id, zone_id)
            if fusion_multiplier != 1.0:
                adjusted_score *= fusion_multiplier
                logger.debug(
                    "grader.fusion_applied",
                    zone=zone_key,
                    fusion_multiplier=round(fusion_multiplier, 3),
                    adjusted_score=round(adjusted_score, 3),
                )

        adjusted_score = max(0.0, min(adjusted_score, 1.0))

        # Step 2: Determine severity (None if below info threshold)
        severity = self._score_to_severity(adjusted_score)

        # F1: Single-frame early-warning eligibility (pure check)
        ew_cfg = getattr(self._config, "early_warning", None)
        ew_eligible = (
            ew_cfg is not None
            and ew_cfg.enabled
            and severity is not None
            and adjusted_score >= ew_cfg.score_threshold
            and self._early_warning_corroborated(
                ew_cfg, detection_type, detected_objects,
                classification_label, classification_confidence,
            )
        )

        should_prune = False
        alert: Alert | None = None
        suppression_reason: str | None = None
        emitted_severity = severity
        fired_early_warning = False

        with self._tracker_lock:
            self._eval_count += 1
            should_prune = self._eval_count % self._prune_interval == 0

            # F1 fast path: check suppression and emit under the same lock.
            # If suppressed by cooldown, DO NOT fall through into CUSUM so a
            # suppressed spike can never pollute tracker.evidence / max_score.
            if ew_eligible and severity is not None:
                ew_suppression = self._suppression_reason(
                    camera_id=camera_id,
                    zone_key=zone_key,
                    detection_type=detection_type,
                    detected_objects=detected_objects,
                    now=now,
                    incident_key=incident_key,
                    severity=severity,
                    anomaly_map=anomaly_map,
                )
                if ew_suppression is not None:
                    self._clear_suppressed_tracker_peak(
                        tracker_key, adjusted_score, incident_key,
                    )
                    logger.debug(
                        "grader.early_warning_suppressed",
                        zone=zone_key,
                        camera=camera_id,
                        score=round(adjusted_score, 3),
                        reason=ew_suppression,
                    )
                    suppression_reason = ew_suppression
                else:
                    alert = self._emit_alert_locked(
                        camera_id=camera_id,
                        zone_id=zone_id,
                        zone_key=zone_key,
                        tracker_key=tracker_key,
                        final_severity=severity,
                        score=adjusted_score,
                        frame_number=frame_number,
                        frame=frame,
                        anomaly_map=anomaly_map,
                        detection_type=detection_type,
                        detected_objects=detected_objects,
                        classification_label=classification_label,
                        classification_confidence=classification_confidence,
                        now=now,
                        incident_key=incident_key,
                        triggered_by_early_warning=True,
                    )
                    fired_early_warning = True
            elif severity is None:
                # Sub-threshold frame: pure decay, clean up if negligible
                lam = self._config.temporal.evidence_lambda
                tracker = self._trackers.get(tracker_key)
                if tracker is not None:
                    tracker.evidence *= lam
                    if tracker.evidence < 0.01:
                        if incident_key is None:
                            self._trackers[tracker_key] = _AnomalyTracker()
                        else:
                            self._trackers.pop(tracker_key, None)
                    evidence_val = tracker.evidence
                else:
                    evidence_val = 0.0
                logger.debug(
                    "grader.below_threshold",
                    zone=zone_key,
                    score=round(adjusted_score, 3),
                    evidence=round(evidence_val, 3),
                )
                suppression_reason = "score_below_threshold"
            else:
                # Check active cooldown BEFORE CUSUM accumulation so frames
                # suppressed at the same/lower severity never pollute
                # tracker.evidence or plant stale peak scores. Real severity
                # escalations bypass this check and accumulate/fire normally.
                pre_suppression = self._suppression_reason(
                    camera_id=camera_id,
                    zone_key=zone_key,
                    detection_type=detection_type,
                    detected_objects=detected_objects,
                    now=now,
                    incident_key=incident_key,
                    severity=severity,
                    anomaly_map=anomaly_map,
                )
                if pre_suppression is not None:
                    self._clear_suppressed_tracker_peak(
                        tracker_key, adjusted_score, incident_key,
                    )
                    logger.debug(
                        "grader.suppressed",
                        zone=zone_key,
                        camera=camera_id,
                        score=round(adjusted_score, 3),
                        reason=pre_suppression,
                    )
                    suppression_reason = pre_suppression
                else:
                    # Step 3: CUSUM temporal evidence accumulation
                    tracker = self._trackers[tracker_key]
                    max_gap = self._config.temporal.max_gap_seconds
                    lam = self._config.temporal.evidence_lambda
                    gap = now - tracker.last_seen if tracker.last_seen != 0.0 else 0.0

                    # Initialize first_seen on the first above-threshold frame,
                    # or reset completely after a gap timeout.
                    if tracker.evidence == 0.0 and tracker.last_seen == 0.0:
                        tracker.first_seen = now
                        tracker.last_seen = now
                        tracker.max_score = adjusted_score
                        tracker.recent_scores.clear()
                    elif gap > max_gap:
                        tracker.evidence = 0.0
                        tracker.first_seen = now
                        tracker.last_seen = now
                        tracker.max_score = adjusted_score
                        tracker.recent_scores.clear()
                    else:
                        if tracker.first_seen == 0.0 and tracker.last_seen == 0.0:
                            tracker.first_seen = now
                        if (
                            not tracker.recent_scores
                            and tracker.max_score > 0.0
                            and tracker.last_seen != 0.0
                            and (now - tracker.last_seen) <= max_gap
                        ):
                            tracker.recent_scores.append(
                                (tracker.last_seen, tracker.max_score),
                            )

                    tracker.last_seen = now

                    # Step 3b: Spatial continuity check
                    temporal_cfg = self._config.temporal
                    legacy_overlap = temporal_cfg.min_spatial_overlap
                    if getattr(temporal_cfg, "spatial_continuity_enabled", True):
                        sc_threshold = float(
                            getattr(
                                temporal_cfg,
                                "spatial_continuity_iou_threshold",
                                legacy_overlap,
                            )
                        )
                        sc_mode = getattr(temporal_cfg, "spatial_continuity_mode", "reset")
                    else:
                        sc_threshold = legacy_overlap
                        sc_mode = "decay"

                    spatial_mismatched = False
                    explicit_continuity = continuity_map is not None
                    spatial_map = continuity_map if explicit_continuity else anomaly_map
                    if sc_threshold > 0 and spatial_map is not None:
                        if explicit_continuity:
                            curr_mask = (spatial_map > 0.0).astype(np.uint8)
                        else:
                            effective_scale = max(multiplier * fusion_multiplier, 1e-6)
                            mask_thresh = max(
                                1e-6,
                                min(0.5, self.effective_thresholds.info / effective_scale),
                            )
                            curr_mask = (spatial_map >= mask_thresh).astype(np.uint8)
                        if tracker.prev_anomaly_mask is not None:
                            prev_mask = tracker.prev_anomaly_mask
                            if curr_mask.shape != prev_mask.shape:
                                import cv2
                                prev_mask = cv2.resize(
                                    prev_mask, (curr_mask.shape[1], curr_mask.shape[0]),
                                    interpolation=cv2.INTER_NEAREST,
                                )
                                tracker.prev_anomaly_mask = prev_mask
                                logger.debug(
                                    "grader.spatial_resize",
                                    zone=zone_key,
                                    prev_shape=tracker.prev_anomaly_mask.shape,
                                    curr_shape=curr_mask.shape,
                                )
                            intersection = np.count_nonzero(curr_mask & prev_mask)
                            union = np.count_nonzero(curr_mask | prev_mask)
                            if union > 0:
                                iou = intersection / union
                                if iou < sc_threshold:
                                    spatial_mismatched = True
                                    logger.debug(
                                        "grader.spatial_mismatch",
                                        zone=zone_key,
                                        iou=round(iou, 3),
                                        threshold=sc_threshold,
                                        mode=sc_mode,
                                    )
                                    if sc_mode == "reset":
                                        tracker.evidence = 0.0
                                        tracker.first_seen = now
                                        tracker.recent_scores.clear()
                                        tracker.max_score = adjusted_score
                                        try:
                                            METRICS.spatial_continuity_resets.labels(
                                                camera_id=camera_id,
                                            ).inc()
                                        except Exception:
                                            logger.debug(
                                                "grader.spatial_reset_metric_failed",
                                                exc_info=True,
                                            )
                                    else:
                                        tracker.evidence *= 0.5
                                        tracker.recent_scores.clear()
                                        tracker.max_score = adjusted_score
                        tracker.prev_anomaly_mask = curr_mask

                    # Update bounded sliding-window peak score (within max_gap_seconds)
                    # so ancient spikes cannot resurface as HIGH severity later.
                    while (
                        tracker.recent_scores
                        and (now - tracker.recent_scores[0][0]) > max_gap
                    ):
                        tracker.recent_scores.popleft()
                    while (
                        tracker.recent_scores
                        and tracker.recent_scores[-1][1] <= adjusted_score
                    ):
                        tracker.recent_scores.pop()
                    tracker.recent_scores.append((now, adjusted_score))
                    tracker.max_score = tracker.recent_scores[0][1]
                    tracker.historical_peak = max(
                        tracker.historical_peak, adjusted_score,
                    )

                    # Exponential evidence accumulation
                    tracker.evidence = lam * tracker.evidence + adjusted_score

                    if tracker.evidence < self._config.temporal.evidence_threshold:
                        logger.debug(
                            "grader.accumulating_evidence",
                            zone=zone_key,
                            evidence=round(tracker.evidence, 3),
                            threshold=self._config.temporal.evidence_threshold,
                        )
                        suppression_reason = (
                            "spatial_mismatch"
                            if spatial_mismatched
                            else "duration_too_short"
                        )
                    else:
                        final_severity = (
                            self._score_to_severity(tracker.max_score) or severity
                        )
                        post_suppression = self._suppression_reason(
                            camera_id=camera_id,
                            zone_key=zone_key,
                            detection_type=detection_type,
                            detected_objects=detected_objects,
                            now=now,
                            incident_key=incident_key,
                            severity=final_severity,
                            anomaly_map=anomaly_map,
                        )
                        if post_suppression is not None:
                            self._clear_suppressed_tracker_peak(
                                tracker_key, adjusted_score, incident_key,
                            )
                            logger.debug(
                                "grader.suppressed",
                                zone=zone_key,
                                camera=camera_id,
                                score=round(adjusted_score, 3),
                                reason=post_suppression,
                            )
                            suppression_reason = post_suppression
                        else:
                            emitted_severity = final_severity
                            alert = self._emit_alert_locked(
                                camera_id=camera_id,
                                zone_id=zone_id,
                                zone_key=zone_key,
                                tracker_key=tracker_key,
                                final_severity=final_severity,
                                score=tracker.max_score,
                                frame_number=frame_number,
                                frame=frame,
                                anomaly_map=anomaly_map,
                                detection_type=detection_type,
                                detected_objects=detected_objects,
                                classification_label=None,
                                classification_confidence=None,
                                now=now,
                                incident_key=incident_key,
                                triggered_by_early_warning=False,
                            )

        if should_prune:
            self.prune_stale_trackers()

        # Data contract validation at grader→dispatcher boundary (advisory only)
        if alert is not None:
            try:
                validate_alert(alert)
            except Exception:
                logger.debug("grader.contract_validation_failed", exc_info=True)
            if fired_early_warning:
                logger.info(
                    "grader.early_warning_fired",
                    zone=zone_key,
                    camera=camera_id,
                    score=round(adjusted_score, 3),
                    severity=alert.severity.value,
                    detection_type=detection_type,
                    classification_label=classification_label,
                )

        return (
            alert,
            suppression_reason,
            adjusted_score,
            emitted_severity,
            multiplier,
            fusion_multiplier,
        )

    def _clear_suppressed_tracker_peak(
        self,
        tracker_key: str,
        adjusted_score: float,
        incident_key: str | None,
    ) -> None:
        """Prevent suppressed spikes from leaving stale peaks in tracker state."""
        existing = self._trackers.get(tracker_key)
        if existing is None:
            return
        if incident_key is not None:
            self._trackers.pop(tracker_key, None)
            return
        existing.evidence = 0.0
        existing.recent_scores.clear()
        existing.max_score = adjusted_score

    def _emit_alert_locked(
        self,
        *,
        camera_id: str,
        zone_id: str,
        zone_key: str,
        tracker_key: str,
        final_severity: AlertSeverity,
        score: float,
        frame_number: int,
        frame: np.ndarray | None,
        anomaly_map: np.ndarray | None,
        detection_type: str,
        detected_objects: list[dict] | None,
        classification_label: str | None,
        classification_confidence: float | None,
        now: float,
        incident_key: str | None,
        triggered_by_early_warning: bool,
    ) -> Alert:
        """Record suppression state, assign event group, reset tracker, and build Alert.

        Caller MUST hold ``self._tracker_lock``.
        """
        self._alert_counter += 1
        seq = self._alert_counter
        self._last_alerts[tracker_key] = (now, final_severity)
        self._last_camera_alerts[
            self._camera_suppression_key(
                camera_id,
                zone_key,
                detection_type,
                incident_key,
            )
        ] = (now, final_severity)
        self._record_spatial_alert(
            camera_id=camera_id,
            zone_key=zone_key,
            detection_type=detection_type,
            detected_objects=detected_objects,
            now=now,
            incident_key=incident_key,
            severity=final_severity,
            anomaly_map=anomaly_map,
        )

        # Reset tracker after emitting alert
        if incident_key is None:
            self._trackers[tracker_key] = _AnomalyTracker()
        else:
            self._trackers.pop(tracker_key, None)

        ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S%f")
        rnd = random.randint(0, 0xFFFF)
        alert_id = f"ALT-{self._node_id}-{ts}-{seq:04d}-{rnd:04x}"

        bbox = self._incident_bbox(detection_type, detected_objects, anomaly_map)
        event_group_id, event_group_count = self._assign_event_group(
            zone_key,
            alert_id,
            now,
            detection_type=detection_type,
            incident_key=incident_key,
            bbox=bbox,
        )

        return Alert(
            alert_id=alert_id,
            camera_id=camera_id,
            zone_id=zone_id,
            severity=final_severity,
            anomaly_score=score,
            timestamp=time.time(),
            frame_number=frame_number,
            snapshot=frame,
            heatmap=anomaly_map,
            detection_type=detection_type,
            detected_objects=detected_objects or [],
            classification_label=classification_label,
            classification_confidence=classification_confidence,
            handling_policy=HANDLING_POLICIES.get(final_severity, "quick"),
            event_group_id=event_group_id,
            event_group_count=event_group_count,
            triggered_by_early_warning=triggered_by_early_warning,
        )

    def evaluate(
        self,
        camera_id: str,
        zone_id: str,
        zone_priority: ZonePriority,
        anomaly_score: float,
        frame_number: int,
        frame: np.ndarray | None = None,
        anomaly_map: np.ndarray | None = None,
        detection_type: str = "anomaly",
        detected_objects: list[dict] | None = None,
        classification_label: str | None = None,
        classification_confidence: float | None = None,
        continuity_map: np.ndarray | None = None,
        *,
        incident_key: str | None = None,
    ) -> Alert | None:
        """Evaluate an anomaly detection and potentially produce an alert.

        Returns an Alert if the anomaly passes all filters, None otherwise.
        """
        (
            alert,
            suppression_reason,
            adjusted_score,
            severity,
            multiplier,
            fusion_multiplier,
        ) = self._evaluate_internal(
            camera_id=camera_id,
            zone_id=zone_id,
            zone_priority=zone_priority,
            anomaly_score=anomaly_score,
            frame_number=frame_number,
            frame=frame,
            anomaly_map=anomaly_map,
            detection_type=detection_type,
            detected_objects=detected_objects,
            classification_label=classification_label,
            classification_confidence=classification_confidence,
            continuity_map=continuity_map,
            incident_key=incident_key,
        )
        self._thread_local.last_eval = (
            suppression_reason,
            adjusted_score,
            severity,
            multiplier,
            fusion_multiplier,
        )
        return alert

    def evaluate_with_evidence(
        self,
        camera_id: str,
        zone_id: str,
        zone_priority: ZonePriority,
        anomaly_score: float,
        frame_number: int,
        frame: np.ndarray | None = None,
        anomaly_map: np.ndarray | None = None,
        detection_type: str = "anomaly",
        detected_objects: list[dict] | None = None,
        classification_label: str | None = None,
        classification_confidence: float | None = None,
        continuity_map: np.ndarray | None = None,
        *,
        incident_key: str | None = None,
    ) -> GradeResult:
        """Evaluate and return a structured explanation result.

        ``evaluate()`` remains the compatibility API. This method calls it
        exactly once, then attaches evidence to any emitted Alert and returns
        the exact suppression reason captured atomically under ``_tracker_lock``.
        """
        detection_type_value = getattr(detection_type, "value", str(detection_type))
        incident_key = self._normalize_incident_key(incident_key)

        if not math.isfinite(anomaly_score):
            evidence = DetectionEvidence(
                detection_type=detection_type_value,
                score=None,
                camera_id=camera_id,
                zone_id=zone_id,
                frame_number=frame_number,
                features={"raw_score": str(anomaly_score)},
                suppression_reason="invalid_score",
            )
            return GradeResult(
                should_alert=False,
                severity=None,
                score=0.0,
                detection_type=detection_type_value,
                evidence=evidence,
                suppression_reason="invalid_score",
            )

        self._thread_local.last_eval = None
        alert = self.evaluate(
            camera_id=camera_id,
            zone_id=zone_id,
            zone_priority=zone_priority,
            anomaly_score=anomaly_score,
            frame_number=frame_number,
            frame=frame,
            anomaly_map=anomaly_map,
            continuity_map=continuity_map,
            detection_type=detection_type_value,
            detected_objects=detected_objects,
            classification_label=classification_label,
            classification_confidence=classification_confidence,
            incident_key=incident_key,
        )
        eval_ctx = getattr(self._thread_local, "last_eval", None)
        if eval_ctx is not None:
            reason, adjusted_score, severity, multiplier, fusion_multiplier = eval_ctx
        else:
            # Fallback only when evaluate() was replaced by an external test double.
            multiplier = self._config.zone_multipliers.get(zone_priority.value, 1.0)
            adjusted_score = anomaly_score * multiplier
            fusion_multiplier = 1.0
            if self._sensor_fusion is not None:
                fusion_multiplier = self._sensor_fusion.get_multiplier(camera_id, zone_id)
                adjusted_score *= fusion_multiplier
            adjusted_score = max(0.0, min(adjusted_score, 1.0))
            severity = self._score_to_severity(adjusted_score)
            if alert is not None:
                reason = None
            elif severity is None:
                reason = "score_below_threshold"
            else:
                reason = "duration_too_short"

        evidence_features: dict = {
            "zone_priority": zone_priority.value,
            "zone_multiplier": multiplier,
        }
        if fusion_multiplier != 1.0:
            evidence_features["sensor_fusion_multiplier"] = fusion_multiplier
        if detected_objects:
            evidence_features["detected_object_count"] = len(detected_objects)
        if classification_label is not None:
            evidence_features["classification"] = {
                "label": classification_label,
                "confidence": classification_confidence,
            }
        if incident_key is not None:
            evidence_features["incident_key"] = incident_key

        if alert is not None:
            severity_value = alert.severity.value
            evidence = DetectionEvidence(
                detection_type=detection_type_value,
                score=float(alert.anomaly_score),
                camera_id=camera_id,
                zone_id=zone_id,
                frame_number=frame_number,
                severity=severity_value,
                features=evidence_features,
                candidates=detected_objects or [],
                model_version_id=getattr(alert, "model_version_id", None),
            )
            alert.evidence_summary = evidence.evidence_summary()
            alert.evidence_json = evidence.to_dict()
            alert.suppression_reason = None
            return GradeResult(
                should_alert=True,
                severity=severity_value,
                score=float(alert.anomaly_score),
                detection_type=detection_type_value,
                evidence=evidence,
                suppression_reason=None,
                alert=alert,
            )

        if reason is None:
            reason = (
                "score_below_threshold" if severity is None else "duration_too_short"
            )

        evidence = DetectionEvidence(
            detection_type=detection_type_value,
            score=float(adjusted_score),
            camera_id=camera_id,
            zone_id=zone_id,
            frame_number=frame_number,
            severity=severity.value if severity is not None else None,
            features=evidence_features,
            candidates=detected_objects or [],
            suppression_reason=reason,
        )
        return GradeResult(
            should_alert=False,
            severity=severity.value if severity is not None else None,
            score=float(adjusted_score),
            detection_type=detection_type_value,
            evidence=evidence,
            suppression_reason=reason,
        )

    @staticmethod
    def _is_synthetic_detection_object(obj: object) -> bool:
        """Return True if a detection payload represents a channel's own synthetic object."""
        if not isinstance(obj, dict):
            return False
        source = str(obj.get("corroborator_source") or "").strip().lower()
        if source == "synthetic":
            return True
        class_name = str(obj.get("class_name") or "").strip().lower()
        if class_name in _EARLY_WARNING_SYNTHETIC_CLASSES:
            return True
        if "class_id" in obj and obj["class_id"] is not None:
            class_id = obj["class_id"]
            if not isinstance(class_id, int) or isinstance(class_id, bool) or class_id < 0:
                return True
        return False

    @classmethod
    def _is_valid_early_warning_object(cls, obj: object) -> bool:
        """Return True iff obj provides independent corroboration for F1 early warning."""
        if not isinstance(obj, dict):
            return False
        class_name = str(obj.get("class_name") or "").strip().lower()
        if not class_name or class_name in _EARLY_WARNING_IGNORED_DETECTION_CLASSES:
            return False
        source = str(obj.get("corroborator_source") or "").strip().lower()
        if class_name == "fast_projectile":
            if source == "yolo":
                return True
            points = obj.get("trajectory_points")
            if isinstance(points, (list, tuple)) and len(points) >= 2:
                return True
            if obj.get("recovery_origin") or obj.get("shadow_origin"):
                return True
            raw_conf = obj.get("raw_confidence", obj.get("confidence"))
            if (
                isinstance(raw_conf, Real)
                and not isinstance(raw_conf, bool)
                and math.isfinite(float(raw_conf))
                and float(raw_conf) >= 0.75
            ):
                return True
            return False
        if cls._is_synthetic_detection_object(obj):
            return False
        return True

    @classmethod
    def _early_warning_corroborated(
        cls,
        ew_cfg,
        detection_type: str,
        detected_objects: list[dict] | None,
        classification_label: str | None,
        classification_confidence: float | None,
    ) -> bool:
        """Return True if the frame carries enough corroboration to take the F1 fast path.

        With ``require_detection_or_classifier=True`` (default), one of the following
        must hold:
          - ``detected_objects`` contains at least one genuine non-person,
            non-synthetic object detection (or a multi-point ``fast_projectile``
            with ``len(trajectory_points) >= 2``)
          - ``detection_type == "hybrid"`` (YOLO and anomaly both agree) without
            an exclusively synthetic payload
          - A classifier label fired with confidence ≥ ``classifier_min_confidence``

        With the guard disabled, pure anomaly-only frames also qualify.
        """
        if not ew_cfg.require_detection_or_classifier:
            return True

        # Detection corroboration: at least one genuine non-person, non-synthetic object.
        if detected_objects:
            for obj in detected_objects:
                if cls._is_valid_early_warning_object(obj):
                    return True

        # Hybrid mode: both YOLO and anomaly agree, unless all supplied objects
        # are explicitly synthetic self-corroboration payloads.
        if detection_type == "hybrid":
            if not detected_objects or not all(
                cls._is_synthetic_detection_object(obj) for obj in detected_objects
            ):
                return True

        # Classifier corroboration: high-confidence open-vocabulary label.
        if (
            isinstance(classification_label, str)
            and bool(classification_label.strip())
            and isinstance(classification_confidence, Real)
            and not isinstance(classification_confidence, bool)
            and math.isfinite(classification_confidence)
            and 0.0 <= classification_confidence <= 1.0
            and classification_confidence >= ew_cfg.classifier_min_confidence
        ):
            return True

        return False

    def _fire_early_warning(
        self,
        *,
        camera_id: str,
        zone_id: str,
        zone_key: str,
        adjusted_score: float,
        severity: AlertSeverity,
        frame_number: int,
        frame: np.ndarray | None,
        anomaly_map: np.ndarray | None,
        detection_type: str,
        detected_objects: list[dict] | None,
        classification_label: str | None,
        classification_confidence: float | None,
        now: float,
        incident_key: str | None,
    ) -> Alert | None:
        """Build and emit an early-warning alert, honoring suppression windows.

        Compatibility helper kept for direct callers; ``_evaluate_internal``
        executes the same locked path without falling through to CUSUM on
        suppression.
        """
        detection_type = getattr(detection_type, "value", str(detection_type))
        tracker_key = self._tracker_key(zone_key, detection_type, incident_key)
        with self._tracker_lock:
            suppression_reason = self._suppression_reason(
                camera_id=camera_id,
                zone_key=zone_key,
                detection_type=detection_type,
                detected_objects=detected_objects,
                now=now,
                incident_key=incident_key,
                severity=severity,
                anomaly_map=anomaly_map,
            )
            if suppression_reason is not None:
                self._clear_suppressed_tracker_peak(
                    tracker_key, adjusted_score, incident_key,
                )
                logger.debug(
                    "grader.early_warning_suppressed",
                    zone=zone_key,
                    camera=camera_id,
                    score=round(adjusted_score, 3),
                    reason=suppression_reason,
                )
                return None

            alert = self._emit_alert_locked(
                camera_id=camera_id,
                zone_id=zone_id,
                zone_key=zone_key,
                tracker_key=tracker_key,
                final_severity=severity,
                score=adjusted_score,
                frame_number=frame_number,
                frame=frame,
                anomaly_map=anomaly_map,
                detection_type=detection_type,
                detected_objects=detected_objects,
                classification_label=classification_label,
                classification_confidence=classification_confidence,
                now=now,
                incident_key=incident_key,
                triggered_by_early_warning=True,
            )

        try:
            validate_alert(alert)
        except Exception:
            logger.debug("grader.contract_validation_failed", exc_info=True)

        logger.info(
            "grader.early_warning_fired",
            zone=zone_key,
            camera=camera_id,
            score=round(adjusted_score, 3),
            severity=severity.value,
            detection_type=detection_type,
            classification_label=classification_label,
        )
        return alert

    @staticmethod
    def _bbox_from_anomaly_map(
        anomaly_map: np.ndarray | None,
    ) -> tuple[float, float, float, float] | None:
        """Derive a bounding box from hot (> 0.5) pixels of a 2D anomaly map."""
        if anomaly_map is None or not isinstance(anomaly_map, np.ndarray):
            return None
        if anomaly_map.ndim != 2 or anomaly_map.size == 0:
            return None
        ys, xs = np.nonzero(anomaly_map > 0.5)
        if ys.size == 0:
            return None
        x1, y1 = float(xs.min()), float(ys.min())
        x2, y2 = float(xs.max() + 1), float(ys.max() + 1)
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2, y2)

    @classmethod
    def _incident_bbox(
        cls,
        detection_type: str,
        detected_objects: list[dict] | None,
        anomaly_map: np.ndarray | None = None,
    ) -> tuple[float, float, float, float] | None:
        """Return the primary localized incident bbox, if available."""
        if detected_objects:
            for detected_object in detected_objects:
                if not isinstance(detected_object, dict):
                    continue
                bbox = detected_object.get("bbox")
                if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                    continue
                try:
                    x1, y1, x2, y2 = (float(value) for value in bbox)
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
                    continue
                if x2 <= x1 or y2 <= y1:
                    continue
                return (x1, y1, x2, y2)
        if detection_type == DetectionType.ANOMALY.value:
            return cls._bbox_from_anomaly_map(anomaly_map)
        return None

    @staticmethod
    def _bbox_iou(
        first: tuple[float, float, float, float],
        second: tuple[float, float, float, float],
    ) -> float:
        x1 = max(first[0], second[0])
        y1 = max(first[1], second[1])
        x2 = min(first[2], second[2])
        y2 = min(first[3], second[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        first_area = (first[2] - first[0]) * (first[3] - first[1])
        second_area = (second[2] - second[0]) * (second[3] - second[1])
        union = first_area + second_area - intersection
        return intersection / union if union > 0 else 0.0

    def _suppression_reason(
        self,
        *,
        camera_id: str,
        zone_key: str,
        detection_type: str,
        detected_objects: list[dict] | None,
        now: float,
        incident_key: str | None,
        severity: AlertSeverity | None = None,
        anomaly_map: np.ndarray | None = None,
    ) -> str | None:
        """Return the active suppression reason for this candidate, if any."""
        incident_key = self._normalize_incident_key(incident_key)
        incident_bbox = self._incident_bbox(
            detection_type, detected_objects, anomaly_map,
        )
        tracking_type = self._tracking_detection_type(
            detection_type,
            incident_key,
        )
        localized_candidate = detection_type in _SPATIAL_DEDUP_DETECTION_TYPES
        zone_window = self._config.suppression.same_zone_window_seconds
        camera_window = self._config.suppression.same_camera_window_seconds

        if incident_bbox is not None or (
            localized_candidate and incident_key is not None
        ):
            for recent in reversed(self._recent_spatial_alerts):
                if recent.camera_id != camera_id or recent.zone_key != zone_key:
                    continue
                age = now - recent.timestamp
                if age >= max(zone_window, camera_window):
                    continue
                if self._is_escalation(severity, recent.severity):
                    continue

                recent_tracking_type = self._tracking_detection_type(
                    recent.detection_type,
                    recent.incident_key,
                )
                same_channel = recent_tracking_type == tracking_type
                iou = (
                    self._bbox_iou(incident_bbox, recent.bbox)
                    if incident_bbox is not None and recent.bbox is not None
                    else None
                )

                if not same_channel:
                    # Cross-channel high-IoU duplicate suppression on the same
                    # physical box (e.g. anomaly vs simplex_static), while
                    # letting disjoint objects fire independently.
                    if iou is not None and iou >= _HIGH_IOU_DEDUP_THRESHOLD:
                        if age < zone_window:
                            return "same_zone_suppression"
                        if age < camera_window:
                            return "same_camera_suppression"
                    continue

                if incident_key is not None and recent.incident_key is not None:
                    if incident_key == recent.incident_key:
                        if age < zone_window:
                            return "same_zone_suppression"
                        if age < camera_window:
                            return "same_camera_suppression"
                        continue
                    # Different incident_key (e.g. flickering track ID) on the
                    # exact same physical bbox (>= 0.80 IoU) is still a duplicate.
                    if iou is not None and iou >= _HIGH_IOU_DEDUP_THRESHOLD:
                        if age < zone_window:
                            return "same_zone_suppression"
                        if age < camera_window:
                            return "same_camera_suppression"
                    continue

                if not localized_candidate:
                    continue

                # Legacy callers without an incident identity retain spatial
                # IoU deduplication (>= 0.30). Distinct boxes fire independently.
                if iou is None or iou < _SPATIAL_DEDUP_IOU_THRESHOLD:
                    continue
                if age < zone_window:
                    return "same_zone_suppression"
                if age < camera_window:
                    return "same_camera_suppression"

            # Bbox-only legacy callers retain spatial-only deduplication so one
            # localized box cannot suppress a disjoint box in the same zone.
            if localized_candidate and incident_key is None:
                return None

        last_alert = self._unpack_alert_record(
            self._last_alerts.get(
                self._tracker_key(zone_key, detection_type, incident_key),
            )
        )
        # Missing history is not an alert at monotonic=0. On recently booted
        # hosts that sentinel suppressed the first real incident for an entire
        # window. A recorded zero is valid and must still start a cooldown.
        if (
            last_alert is not None
            and now - last_alert[0] < zone_window
            and not self._is_escalation(severity, last_alert[1])
        ):
            return "same_zone_suppression"
        last_camera = self._unpack_alert_record(
            self._last_camera_alerts.get(
                self._camera_suppression_key(
                    camera_id,
                    zone_key,
                    detection_type,
                    incident_key,
                ),
            )
        )
        if (
            last_camera is not None
            and now - last_camera[0] < camera_window
            and not self._is_escalation(severity, last_camera[1])
        ):
            return "same_camera_suppression"
        return None

    def _record_spatial_alert(
        self,
        *,
        camera_id: str,
        zone_key: str,
        detection_type: str,
        detected_objects: list[dict] | None,
        now: float,
        incident_key: str | None,
        severity: AlertSeverity = AlertSeverity.INFO,
        anomaly_map: np.ndarray | None = None,
    ) -> None:
        incident_key = self._normalize_incident_key(incident_key)
        bbox = self._incident_bbox(detection_type, detected_objects, anomaly_map)
        if detection_type not in _SPATIAL_DEDUP_DETECTION_TYPES and bbox is None:
            return
        if bbox is None and incident_key is None:
            return
        self._recent_spatial_alerts.append(_SpatialAlert(
            camera_id=camera_id,
            zone_key=zone_key,
            detection_type=detection_type,
            bbox=bbox,
            incident_key=incident_key,
            timestamp=now,
            severity=severity,
        ))

    def _assign_event_group(
        self,
        zone_key: str,
        alert_id: str,
        alert_time: float,
        *,
        detection_type: str = "anomaly",
        incident_key: str | None = None,
        bbox: tuple[float, float, float, float] | None = None,
    ) -> tuple[str, int]:
        """Assign an event_group_id scoped by hazard type and object location.

        Same-incident escalations and overlapping repeats within the aggregation
        window reuse the active ``event_group_id``. Concurrent distinct hazard
        types or disjoint localized objects in the same zone receive separate
        event groups instead of being blindly conflated.

        Returns (event_group_id, event_group_count).
        """
        normalized_incident = self._normalize_incident_key(incident_key)
        tracking_type = self._tracking_detection_type(
            detection_type, normalized_incident,
        )

        # 1. Exact incident-scoped or unlocalized key match
        if normalized_incident is not None:
            candidate_key = self._tracker_key(
                zone_key, detection_type, normalized_incident,
            )
            existing = self._event_groups.get(candidate_key)
            if existing is not None and (
                alert_time - existing[1] < self._aggregation_window
            ):
                group_id, first_time, count = existing
                new_count = count + 1
                self._event_groups[candidate_key] = (group_id, first_time, new_count)
                if bbox is not None:
                    self._event_group_meta[candidate_key] = (
                        zone_key, tracking_type, bbox,
                    )
                return group_id, new_count

        # 2. Spatial overlap match within active groups in the same zone
        #    (same-channel IoU >= 0.30, or cross-channel same-box escalation IoU >= 0.80)
        if bbox is not None:
            best_key: str | None = None
            best_iou = 0.0
            for gkey, (_, first_time, _) in self._event_groups.items():
                if alert_time - first_time >= self._aggregation_window:
                    continue
                meta = self._event_group_meta.get(gkey)
                if meta is None:
                    continue
                meta_zone, meta_type, meta_bbox = meta
                if meta_zone != zone_key or meta_bbox is None:
                    continue
                iou = self._bbox_iou(bbox, meta_bbox)
                threshold = (
                    _SPATIAL_DEDUP_IOU_THRESHOLD
                    if meta_type == tracking_type
                    else _HIGH_IOU_DEDUP_THRESHOLD
                )
                if iou >= threshold and iou > best_iou:
                    best_iou = iou
                    best_key = gkey
            if best_key is not None:
                group_id, first_time, count = self._event_groups[best_key]
                new_count = count + 1
                self._event_groups[best_key] = (group_id, first_time, new_count)
                return group_id, new_count

        # 3. Determine group key for creating/updating a group
        if normalized_incident is not None:
            group_key = self._tracker_key(
                zone_key, detection_type, normalized_incident,
            )
        elif bbox is not None and tracking_type != DetectionType.ANOMALY.value:
            # Disjoint localized object without incident_key gets its own group
            group_key = f"{zone_key}:{tracking_type}:box:{alert_id}"
        else:
            base_key = (
                zone_key
                if tracking_type == DetectionType.ANOMALY.value
                else f"{zone_key}:{tracking_type}"
            )
            existing = self._event_groups.get(base_key)
            if existing is not None and (
                alert_time - existing[1] < self._aggregation_window
            ):
                meta = self._event_group_meta.get(base_key)
                meta_bbox = meta[2] if meta is not None else None
                if (
                    bbox is not None
                    and meta_bbox is not None
                    and self._bbox_iou(bbox, meta_bbox) < _SPATIAL_DEDUP_IOU_THRESHOLD
                ):
                    group_key = f"{base_key}:box:{alert_id}"
                else:
                    group_id, first_time, count = existing
                    new_count = count + 1
                    self._event_groups[base_key] = (group_id, first_time, new_count)
                    if bbox is not None:
                        self._event_group_meta[base_key] = (
                            zone_key, tracking_type, bbox,
                        )
                    return group_id, new_count
            else:
                group_key = base_key

        group_id = f"EVG-{alert_id}"
        self._event_groups[group_key] = (group_id, alert_time, 1)
        self._event_group_meta[group_key] = (zone_key, tracking_type, bbox)
        return group_id, 1

    def _score_to_severity(self, score: float) -> AlertSeverity | None:
        """Map an anomaly score to a severity level."""
        thresholds = self.effective_thresholds
        if score >= thresholds.high:
            return AlertSeverity.HIGH
        if score >= thresholds.medium:
            return AlertSeverity.MEDIUM
        if score >= thresholds.low:
            return AlertSeverity.LOW
        if score >= thresholds.info:
            return AlertSeverity.INFO
        return None

    def decay_unobserved(
        self,
        camera_id: str,
        zone_id: str,
        observed_incidents: set[tuple[str, str | None]],
        *,
        decay_detection_types: set[str] | None = None,
    ) -> None:
        """Decay active evidence not observed in the current zone frame.

        Each tuple is ``(detection_type, incident_key)``. The same tracker-key
        contract used by :meth:`evaluate` is used here, so a water-only frame
        cannot accidentally preserve stale plume/anomaly evidence, and one
        active track cannot preserve a different track of the same type.

        ``decay_detection_types`` limits decay to channels that were actually
        observed on this frame.  This is required when, for example, YOLO is
        unavailable but independent water/plume heads completed normally: an
        unknown appearance/object incident must be preserved while a known-
        absent independent incident continues to decay.
        """
        zone_key = f"{camera_id}:{zone_id}"
        observed_tracker_keys = {
            self._tracker_key(
                zone_key,
                getattr(detection_type, "value", str(detection_type)),
                incident_key,
            )
            for detection_type, incident_key in observed_incidents
        }
        eligible_types = (
            {
                getattr(detection_type, "value", str(detection_type))
                for detection_type in decay_detection_types
            }
            if decay_detection_types is not None
            else None
        )
        evidence_lambda = self._config.temporal.evidence_lambda

        with self._tracker_lock:
            for tracker_key, tracker in list(self._trackers.items()):
                if not (
                    tracker_key == zone_key
                    or tracker_key.startswith(f"{zone_key}:")
                ):
                    continue
                if tracker_key in observed_tracker_keys:
                    continue
                if eligible_types is not None:
                    if tracker_key == zone_key:
                        tracker_detection_type = DetectionType.ANOMALY.value
                    else:
                        tracker_detection_type = tracker_key[
                            len(zone_key) + 1:
                        ].split(":", 1)[0]
                    if tracker_detection_type not in eligible_types:
                        continue
                if tracker.evidence == 0.0 and tracker.last_seen == 0.0:
                    if ":incident:" in tracker_key:
                        self._trackers.pop(tracker_key, None)
                    continue

                tracker.evidence *= evidence_lambda
                if tracker.evidence < 0.01:
                    if ":incident:" in tracker_key:
                        self._trackers.pop(tracker_key, None)
                    else:
                        self._trackers[tracker_key] = _AnomalyTracker()

    def reset(self, zone_key: str | None = None) -> None:
        """Reset trackers. If zone_key is None, reset all."""
        with self._tracker_lock:
            if zone_key:
                for tracker_key in list(self._trackers):
                    if (
                        tracker_key == zone_key
                        or tracker_key.startswith(f"{zone_key}:")
                    ):
                        self._trackers.pop(tracker_key, None)
                for suppression_key in list(self._last_alerts):
                    if (
                        suppression_key == zone_key
                        or suppression_key.startswith(f"{zone_key}:")
                    ):
                        self._last_alerts.pop(suppression_key, None)
                for group_key in list(self._event_groups):
                    if (
                        group_key == zone_key
                        or group_key.startswith(f"{zone_key}:")
                    ):
                        self._event_groups.pop(group_key, None)
                        self._event_group_meta.pop(group_key, None)
                self._recent_spatial_alerts = [
                    alert for alert in self._recent_spatial_alerts
                    if alert.zone_key != zone_key
                ]
            else:
                self._trackers.clear()
                self._last_alerts.clear()
                self._last_camera_alerts.clear()
                self._recent_spatial_alerts.clear()
                self._event_groups.clear()
                self._event_group_meta.clear()

    def reset_camera_suppression(self, camera_id: str) -> None:
        """Reset camera-level suppression timestamp without clearing zone state."""
        with self._tracker_lock:
            for suppression_key in list(self._last_camera_alerts):
                if (
                    suppression_key == camera_id
                    or suppression_key.startswith(f"{camera_id}:")
                ):
                    self._last_camera_alerts.pop(suppression_key, None)
            self._recent_spatial_alerts = [
                alert for alert in self._recent_spatial_alerts
                if alert.camera_id != camera_id
            ]

    @staticmethod
    def _tracker_to_snapshot(tracker: _AnomalyTracker) -> CusumSnapshot | None:
        """Convert an active tracker to a frozen snapshot, or None if inactive."""
        if tracker.evidence == 0.0 and tracker.last_seen == 0.0:
            return None
        return CusumSnapshot(
            evidence=tracker.evidence,
            first_seen=tracker.first_seen,
            last_seen=tracker.last_seen,
            max_score=tracker.max_score,
        )

    def get_cusum_state(self, zone_key: str) -> CusumSnapshot | None:
        """Return a frozen snapshot of the CUSUM evidence for a zone.

        Args:
            zone_key: Zone key in the format "camera_id:zone_id".

        Returns:
            The strongest active channel snapshot for the zone, or None.
        """
        with self._tracker_lock:
            snapshots = [
                snapshot
                for tracker_key, tracker in self._trackers.items()
                if (
                    tracker_key == zone_key
                    or tracker_key.startswith(f"{zone_key}:")
                )
                if (snapshot := self._tracker_to_snapshot(tracker)) is not None
            ]
            if not snapshots:
                return None
            return max(snapshots, key=lambda snapshot: snapshot.evidence)

    def get_all_cusum_states(self) -> dict[str, CusumSnapshot]:
        """Return snapshots for all active zone trackers."""
        with self._tracker_lock:
            result = {}
            for zone_key, tracker in self._trackers.items():
                snap = self._tracker_to_snapshot(tracker)
                if snap is not None:
                    result[zone_key] = snap
            return result

    def prune_stale_trackers(self, max_age_seconds: float = 3600.0) -> int:
        """Remove zone trackers that haven't been updated in max_age_seconds.

        Prevents memory growth from removed/renamed zones.
        Returns the number of pruned entries.
        """
        now = time.monotonic()
        with self._tracker_lock:
            stale_keys = [
                key for key, tracker in self._trackers.items()
                if tracker.last_seen != 0 and (now - tracker.last_seen) > max_age_seconds
            ]
            for key in stale_keys:
                del self._trackers[key]
                self._last_alerts.pop(key, None)
            # Also prune expired event groups (beyond aggregation window)
            stale_groups = [
                key for key, (_, first_time, _) in self._event_groups.items()
                if (now - first_time) > self._aggregation_window * 2
            ]
            for key in stale_groups:
                del self._event_groups[key]
                self._event_group_meta.pop(key, None)
            spatial_max_age = max(
                self._config.suppression.same_zone_window_seconds,
                self._config.suppression.same_camera_window_seconds,
            )
            # Incident-scoped suppression keys are high-cardinality. Expire
            # their timestamps independently of tracker lifetime so completed
            # tracks cannot accumulate indefinitely.
            for suppression_state in (
                self._last_alerts,
                self._last_camera_alerts,
            ):
                for key, record in list(suppression_state.items()):
                    unpacked = self._unpack_alert_record(record)
                    if unpacked is not None and (now - unpacked[0]) > spatial_max_age:
                        suppression_state.pop(key, None)
            spatial_count_before = len(self._recent_spatial_alerts)
            self._recent_spatial_alerts = [
                alert for alert in self._recent_spatial_alerts
                if (now - alert.timestamp) <= spatial_max_age
            ]
            stale_spatial_count = spatial_count_before - len(self._recent_spatial_alerts)
        pruned = len(stale_keys) + len(stale_groups) + stale_spatial_count
        if pruned:
            logger.debug(
                "grader.pruned_trackers",
                trackers=len(stale_keys),
                event_groups=len(stale_groups),
                spatial_alerts=stale_spatial_count,
            )
        return pruned

    def save_evidence_state(self, path: Path) -> None:
        """Persist CUSUM evidence to disk for crash recovery.

        Saves wall-clock ``saved_at_epoch`` alongside monotonic relative ages
        so ``load_evidence_state()`` can accurately reconstruct monotonic
        timestamps across process restarts.
        """
        import json

        with self._tracker_lock:
            mono_now = time.monotonic()
            saved_at_epoch = time.time()
            state = {}
            for zone_key, tracker in self._trackers.items():
                if tracker.evidence > 0.01:
                    age_last_seen = (
                        max(0.0, mono_now - tracker.last_seen)
                        if tracker.last_seen != 0.0
                        else 0.0
                    )
                    age_first_seen = (
                        max(age_last_seen, mono_now - tracker.first_seen)
                        if tracker.first_seen != 0.0
                        else age_last_seen
                    )
                    state[zone_key] = {
                        "evidence": round(tracker.evidence, 6),
                        "saved_at_epoch": saved_at_epoch,
                        "age_first_seen": round(age_first_seen, 6),
                        "age_last_seen": round(age_last_seen, 6),
                        "first_seen": tracker.first_seen,
                        "last_seen": tracker.last_seen,
                        "max_score": round(tracker.max_score, 6),
                    }

        if not state:
            return

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(state, indent=2))
            logger.debug("grader.evidence_saved", zones=len(state))
        except Exception as e:
            logger.warning("grader.evidence_save_failed", error=str(e))

    def load_evidence_state(self, path: Path) -> int:
        """Restore persisted CUSUM evidence from disk.

        Reconstructs monotonic ``first_seen`` / ``last_seen`` from saved wall-clock
        epoch and relative ages, with fallback support for legacy JSON format.
        Returns the number of zones restored. Skips entries older than
        ``max_gap_seconds`` (or with negative elapsed time).
        """
        import json

        if not path.exists():
            return 0

        try:
            state = json.loads(path.read_text())
        except Exception as e:
            logger.warning("grader.evidence_load_failed", error=str(e))
            return 0

        if not isinstance(state, dict):
            return 0

        now_epoch = time.time()
        mono_now = time.monotonic()
        max_gap = self._config.temporal.max_gap_seconds
        restored = 0

        with self._tracker_lock:
            for zone_key, data in state.items():
                if not isinstance(data, dict):
                    continue
                try:
                    evidence = float(data["evidence"])
                    max_score = float(data["max_score"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not (math.isfinite(evidence) and math.isfinite(max_score)):
                    continue

                if "saved_at_epoch" in data and "age_last_seen" in data:
                    try:
                        saved_at_epoch = float(data["saved_at_epoch"])
                        age_last_seen = max(0.0, float(data["age_last_seen"]))
                        age_first_seen = max(
                            age_last_seen,
                            float(data.get("age_first_seen", age_last_seen)),
                        )
                    except (TypeError, ValueError):
                        continue
                    if not (
                        math.isfinite(saved_at_epoch)
                        and math.isfinite(age_last_seen)
                        and math.isfinite(age_first_seen)
                    ):
                        continue
                    wall_elapsed = now_epoch - saved_at_epoch
                    elapsed = wall_elapsed + age_last_seen
                    if elapsed < 0.0 or elapsed > max_gap:
                        continue
                    first_elapsed = wall_elapsed + age_first_seen
                    last_seen = mono_now - elapsed
                    first_seen = mono_now - max(elapsed, first_elapsed)
                else:
                    # Legacy format fallback: file stored epoch timestamps directly.
                    try:
                        raw_last = float(data["last_seen"])
                        raw_first = float(data.get("first_seen", raw_last))
                    except (KeyError, TypeError, ValueError):
                        continue
                    if not (math.isfinite(raw_last) and math.isfinite(raw_first)):
                        continue
                    elapsed = now_epoch - raw_last
                    if elapsed < 0.0 or elapsed > max_gap:
                        continue
                    first_elapsed = max(elapsed, now_epoch - raw_first)
                    last_seen = mono_now - elapsed
                    first_seen = mono_now - first_elapsed

                tracker = _AnomalyTracker(
                    evidence=evidence,
                    first_seen=first_seen,
                    last_seen=last_seen,
                    max_score=max_score,
                    historical_peak=max_score,
                )
                if max_score > 0.0:
                    tracker.recent_scores.append((last_seen, max_score))
                self._trackers[zone_key] = tracker
                restored += 1

        if restored:
            logger.info("grader.evidence_restored", zones=restored)
        return restored
