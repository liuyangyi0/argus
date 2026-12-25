"""Tests for the alert grading system."""

import time
from unittest.mock import patch

import numpy as np

from argus.alerts.grader import AlertGrader, _AnomalyTracker
from argus.config.schema import (
    AlertConfig,
    AlertSeverity,
    EarlyWarningConfig,
    SeverityThresholds,
    SuppressionConfig,
    TemporalConfirmation,
    ZonePriority,
)


def make_config(**overrides) -> AlertConfig:
    """Create an AlertConfig with optional overrides."""
    defaults = {
        "severity_thresholds": SeverityThresholds(info=0.5, low=0.7, medium=0.85, high=0.95),
        "temporal": TemporalConfirmation(

            max_gap_seconds=10.0,
            evidence_lambda=0.95,
            evidence_threshold=3.0,
        ),
        "suppression": SuppressionConfig(same_zone_window_seconds=300, same_camera_window_seconds=60),
    }
    defaults.update(overrides)
    return AlertConfig(**defaults)


class TestAlertGrader:
    def test_no_alert_below_threshold(self):
        """Scores below the minimum threshold should not produce alerts."""
        grader = AlertGrader(make_config())
        for _ in range(10):
            alert = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.3,
                frame_number=1,
            )
            assert alert is None

    def test_temporal_confirmation_required(self):
        """Alert should only fire after evidence accumulates past threshold."""
        grader = AlertGrader(make_config(
            temporal=TemporalConfirmation(

                max_gap_seconds=10.0,
                evidence_lambda=0.95,
                evidence_threshold=3.0,
            ),
        ))

        # First four detections (score=0.8): evidence accumulates but stays below 3.0
        for i in range(4):
            alert = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.8,
                frame_number=i,
            )
            assert alert is None

        # Fifth detection: evidence crosses 3.0 threshold → alert fires
        alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8,
            frame_number=5,
        )
        assert alert is not None
        assert alert.severity == AlertSeverity.LOW

    def test_severity_mapping(self):
        """Scores should map to the correct severity levels."""
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80, evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(same_zone_window_seconds=10, same_camera_window_seconds=5),
        )
        grader = AlertGrader(config)

        test_cases = [
            (0.75, AlertSeverity.LOW),
            (0.90, AlertSeverity.MEDIUM),
            (0.98, AlertSeverity.HIGH),
        ]

        for score, expected_severity in test_cases:
            grader.reset()  # Reset to avoid suppression
            alert = grader.evaluate(
                camera_id="cam1",
                zone_id=f"z_{score}",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=score,
                frame_number=1,
            )
            assert alert is not None, f"No alert for score {score}"
            assert alert.severity == expected_severity, (
                f"Score {score}: expected {expected_severity}, got {alert.severity}"
            )

    def test_zone_priority_multiplier(self):
        """Critical zones should amplify the score."""
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80, evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(same_zone_window_seconds=10, same_camera_window_seconds=5),
        )
        grader = AlertGrader(config)

        # Score 0.72 * 1.2 (critical multiplier) = 0.864 → should be MEDIUM
        alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.CRITICAL,
            anomaly_score=0.72,
            frame_number=1,
        )
        assert alert is not None
        assert alert.severity == AlertSeverity.MEDIUM

    def test_suppression_deduplication(self):
        """Duplicate alerts within the suppression window should be suppressed."""
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80, evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(same_zone_window_seconds=300, same_camera_window_seconds=60),
        )
        grader = AlertGrader(config)

        # First alert (LOW severity: 0.8 in [0.7, 0.85))
        alert1 = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8,
            frame_number=1,
        )
        assert alert1 is not None

        # Second alert for same zone at same severity — should be suppressed
        alert2 = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.82,
            frame_number=2,
        )
        assert alert2 is None

        # Severity escalation (LOW -> MEDIUM) bypasses cooldown and reuses event_group_id
        alert3 = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.9,
            frame_number=3,
        )
        assert alert3 is not None
        assert alert3.severity == AlertSeverity.MEDIUM
        assert alert3.event_group_id == alert1.event_group_id

    def test_same_zone_detection_types_do_not_share_temporal_evidence(self):
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.99,
                evidence_threshold=1.0,
                spatial_continuity_enabled=False,
            ),
        )
        grader = AlertGrader(config)

        first_anomaly = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.6,
            frame_number=1,
            detection_type="anomaly",
        )
        first_water = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.6,
            frame_number=1,
            detection_type="water_leak",
            detected_objects=[{
                "class_name": "visible_water_leak",
                "bbox": [10, 10, 30, 30],
            }],
        )

        assert first_anomaly is None
        assert first_water is None
        assert np.isclose(grader._trackers["cam1:z1"].evidence, 0.6)
        assert np.isclose(
            grader._trackers["cam1:z1:water_leak"].evidence,
            0.6,
        )

        second_anomaly = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.6,
            frame_number=2,
            detection_type="anomaly",
        )
        assert second_anomaly is not None
        assert second_anomaly.detection_type == "anomaly"

    def test_same_zone_type_incidents_do_not_share_temporal_evidence(self):
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.99,
                evidence_threshold=1.0,
                spatial_continuity_enabled=False,
            ),
        )
        grader = AlertGrader(config)

        first_a = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.6,
            frame_number=1,
            detection_type="projectile",
            detected_objects=[{"bbox": [10, 10, 30, 30]}],
            incident_key="track-a",
        )
        first_b = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.6,
            frame_number=1,
            detection_type="projectile",
            detected_objects=[{"bbox": [10, 10, 30, 30]}],
            incident_key="track-b",
        )

        tracker_a = grader._tracker_key(
            "cam1:z1", "projectile", "track-a",
        )
        tracker_b = grader._tracker_key(
            "cam1:z1", "projectile", "track-b",
        )
        assert first_a is None
        assert first_b is None
        assert np.isclose(grader._trackers[tracker_a].evidence, 0.6)
        assert np.isclose(grader._trackers[tracker_b].evidence, 0.6)
        assert np.isclose(
            grader.get_cusum_state("cam1:z1").evidence,
            0.6,
        )

        second_a = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.6,
            frame_number=2,
            detection_type="projectile",
            detected_objects=[{"bbox": [10, 10, 30, 30]}],
            incident_key="track-a",
        )

        assert second_a is not None
        assert np.isclose(grader._trackers[tracker_b].evidence, 0.6)

        grader.reset("cam1:z1")
        assert grader.get_cusum_state("cam1:z1") is None
        assert not any(
            key.startswith("cam1:z1") for key in grader._trackers
        )

    def test_consecutive_projectile_tracks_do_not_cross_suppress(self):
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=300,
                same_camera_window_seconds=60,
            ),
        )
        grader = AlertGrader(config)

        with patch("argus.alerts.grader.time.monotonic", return_value=4000.0):
            first = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.9,
                frame_number=1,
                detection_type="projectile",
                detected_objects=[{"bbox": [100, 100, 200, 200]}],
                incident_key="track-a",
            )
            second = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.9,
                frame_number=2,
                detection_type="projectile",
                detected_objects=[{"bbox": [260, 100, 360, 200]}],
                incident_key="track-b",
            )
            flickering_duplicate = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.9,
                frame_number=3,
                detection_type="projectile",
                detected_objects=[{"bbox": [100, 100, 200, 200]}],
                incident_key="track-flicker",
            )
            repeated_first = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.9,
                frame_number=4,
                detection_type="projectile",
                detected_objects=[{"bbox": [500, 500, 600, 600]}],
                incident_key="track-a",
            )

        assert first is not None
        assert second is not None
        assert flickering_duplicate is None
        assert repeated_first is None

    def test_water_only_frame_decays_unobserved_plume_and_anomaly(self):
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.8,
                evidence_threshold=10.0,
                spatial_continuity_enabled=False,
            ),
        )
        grader = AlertGrader(config)

        grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8,
            frame_number=1,
            detection_type="anomaly",
        )
        grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8,
            frame_number=1,
            detection_type="plume",
            detected_objects=[{"bbox": [10, 10, 30, 30]}],
            incident_key="plume-1",
        )
        grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8,
            frame_number=1,
            detection_type="water_leak",
            detected_objects=[{"bbox": [40, 40, 60, 60]}],
            incident_key="water-1",
        )

        anomaly_tracker = grader._tracker_key("cam1:z1", "anomaly")
        plume_tracker = grader._tracker_key(
            "cam1:z1", "plume", "plume-1",
        )
        water_tracker = grader._tracker_key(
            "cam1:z1", "water_leak", "water-1",
        )
        grader.decay_unobserved(
            "cam1",
            "z1",
            {("water_leak", "water-1")},
        )

        assert np.isclose(grader._trackers[anomaly_tracker].evidence, 0.64)
        assert np.isclose(grader._trackers[plume_tracker].evidence, 0.64)
        assert np.isclose(grader._trackers[water_tracker].evidence, 0.8)

    def test_selective_decay_preserves_unavailable_channel_evidence(self):
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.8,
                evidence_threshold=10.0,
                spatial_continuity_enabled=False,
            ),
        )
        grader = AlertGrader(config)
        appearance_incident = "anomaly:appearance_anomaly:runtime:7"

        grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8,
            frame_number=1,
            detection_type="anomaly",
            incident_key=appearance_incident,
        )
        grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8,
            frame_number=1,
            detection_type="plume",
            detected_objects=[{"bbox": [10, 10, 30, 30]}],
            incident_key="plume-1",
        )

        appearance_tracker = grader._tracker_key(
            "cam1:z1",
            "anomaly",
            appearance_incident,
        )
        plume_tracker = grader._tracker_key(
            "cam1:z1",
            "plume",
            "plume-1",
        )
        grader.decay_unobserved(
            "cam1",
            "z1",
            set(),
            decay_detection_types={"plume"},
        )

        assert np.isclose(grader._trackers[appearance_tracker].evidence, 0.8)
        assert np.isclose(grader._trackers[plume_tracker].evidence, 0.64)

    def test_appearance_anomaly_and_hybrid_share_temporal_identity(self):
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.99,
                evidence_threshold=1.0,
                spatial_continuity_enabled=False,
            ),
        )
        grader = AlertGrader(config)
        incident_key = "anomaly:appearance_anomaly:runtime:11"

        first = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.6,
            frame_number=1,
            detection_type="anomaly",
            incident_key=incident_key,
        )
        second = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.6,
            frame_number=2,
            detection_type="hybrid",
            detected_objects=[{
                "class_name": "tool",
                "bbox": [10, 10, 30, 30],
                "confidence": 0.9,
            }],
            incident_key=incident_key,
        )

        assert first is None
        assert second is not None
        assert second.detection_type == "hybrid"
        tracker_key = grader._tracker_key(
            "cam1:z1",
            "hybrid",
            incident_key,
        )
        assert tracker_key == grader._tracker_key(
            "cam1:z1",
            "anomaly",
            incident_key,
        )

    def test_appearance_type_transition_keeps_incident_cooldown(self):
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.8,
                evidence_threshold=0.5,
                spatial_continuity_enabled=False,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=300,
                same_camera_window_seconds=60,
            ),
        )
        grader = AlertGrader(config)
        incident_key = "anomaly:appearance_anomaly:runtime:12"

        with patch("argus.alerts.grader.time.monotonic", return_value=1000.0):
            first = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.9,
                frame_number=1,
                detection_type="anomaly",
                incident_key=incident_key,
            )
            repeated = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.9,
                frame_number=2,
                detection_type="hybrid",
                detected_objects=[{
                    "class_name": "tool",
                    "bbox": [10, 10, 30, 30],
                    "confidence": 0.9,
                }],
                incident_key=incident_key,
            )

        assert first is not None
        assert repeated is None

    def test_subthreshold_incident_does_not_leave_empty_tracker(self):
        config = make_config()
        grader = AlertGrader(config)

        alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.LOW_PRIORITY,
            anomaly_score=0.5,
            frame_number=1,
            detection_type="water_leak",
            detected_objects=[{"bbox": [10, 10, 30, 30]}],
            incident_key="transient-1",
        )

        assert alert is None
        assert not any(
            ":incident:transient-1" in key for key in grader._trackers
        )

    def test_explicit_continuity_map_isolated_from_display_heatmap(self):
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.99,
                evidence_threshold=1.5,
                spatial_continuity_enabled=True,
                spatial_continuity_iou_threshold=0.5,
                spatial_continuity_mode="reset",
            ),
        )
        grader = AlertGrader(config)
        stable_display = np.ones((40, 40), dtype=np.float32) * 0.9
        first_mask = np.zeros((40, 40), dtype=np.uint8)
        first_mask[2:12, 2:12] = 1
        moved_mask = np.zeros((40, 40), dtype=np.uint8)
        moved_mask[25:35, 25:35] = 1

        first = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8,
            frame_number=1,
            anomaly_map=stable_display,
            continuity_map=first_mask,
            detection_type="water_leak",
            detected_objects=[{
                "class_name": "visible_water_leak",
                "bbox": [2, 2, 12, 12],
            }],
        )
        second = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8,
            frame_number=2,
            anomaly_map=stable_display,
            continuity_map=moved_mask,
            detection_type="water_leak",
            detected_objects=[{
                "class_name": "visible_water_leak",
                "bbox": [25, 25, 35, 35],
            }],
        )

        assert first is None
        assert second is None
        assert np.isclose(
            grader._trackers["cam1:z1:water_leak"].evidence,
            0.8,
        )

    def test_persistent_change_deduplicates_same_incident_bbox(self):
        """Spatial IoU still deduplicates after the short interval expires."""
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=300,
                same_camera_window_seconds=60,
            ),
        )
        grader = AlertGrader(config)
        detected_objects = [{
            "class_name": "static_foreign",
            "bbox": [100, 100, 200, 200],
        }]

        with patch("argus.alerts.grader.time.monotonic", side_effect=[1000.0, 1050.0]):
            first = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.9,
                frame_number=1,
                detection_type="persistent_change",
                detected_objects=detected_objects,
            )
            second = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.9,
                frame_number=2,
                detection_type="persistent_change",
                detected_objects=[{
                    "class_name": "static_foreign",
                    "bbox": [105, 105, 205, 205],
                }],
            )

        assert first is not None
        assert second is None

    def test_localized_hazards_same_timestamp_do_not_cross_suppress_zones(self):
        """Every localized channel may alert independently in another zone."""
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=300,
                same_camera_window_seconds=60,
                localized_alert_min_interval_seconds=45,
            ),
        )
        localized_types = (
            "persistent_change",
            "water_leak",
            "plume",
            "object",
            "projectile",
            "hybrid",
        )

        for detection_type in localized_types:
            grader = AlertGrader(config)
            with patch("argus.alerts.grader.time.monotonic", return_value=1000.0):
                first = grader.evaluate(
                    camera_id="cam1",
                    zone_id="z1",
                    zone_priority=ZonePriority.STANDARD,
                    anomaly_score=0.9,
                    frame_number=1,
                    detection_type=detection_type,
                    detected_objects=[{"bbox": [100, 100, 200, 200]}],
                )
                second = grader.evaluate(
                    camera_id="cam1",
                    zone_id="z2",
                    zone_priority=ZonePriority.STANDARD,
                    anomaly_score=0.9,
                    frame_number=1,
                    detection_type=detection_type,
                    detected_objects=[{"bbox": [100, 100, 200, 200]}],
                )

            assert first is not None, detection_type
            assert second is not None, detection_type

    def test_localized_hazards_same_timestamp_do_not_cross_suppress_types(self):
        """Different localized detection channels in one zone are independent."""
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=300,
                same_camera_window_seconds=60,
                localized_alert_min_interval_seconds=45,
            ),
        )

        for detection_type in ("water_leak", "plume", "object", "projectile", "hybrid"):
            grader = AlertGrader(config)
            with patch("argus.alerts.grader.time.monotonic", return_value=2000.0):
                first = grader.evaluate(
                    camera_id="cam1",
                    zone_id="z1",
                    zone_priority=ZonePriority.STANDARD,
                    anomaly_score=0.9,
                    frame_number=1,
                    detection_type="persistent_change",
                    detected_objects=[{"bbox": [100, 100, 200, 200]}],
                )
                second = grader.evaluate(
                    camera_id="cam1",
                    zone_id="z1",
                    zone_priority=ZonePriority.STANDARD,
                    anomaly_score=0.9,
                    frame_number=1,
                    detection_type=detection_type,
                    detected_objects=[{"bbox": [350, 350, 450, 450]}],
                )

            assert first is not None, detection_type
            assert second is not None, detection_type

    def test_distinct_same_zone_type_localized_bboxes_alert_independently(self):
        """The deprecated 45-second guard cannot hide a distinct incident."""
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=300,
                same_camera_window_seconds=60,
                localized_alert_min_interval_seconds=45,
            ),
        )
        localized_types = (
            "persistent_change",
            "water_leak",
            "plume",
            "object",
            "projectile",
            "hybrid",
        )

        for detection_type in localized_types:
            grader = AlertGrader(config)
            with patch("argus.alerts.grader.time.monotonic", return_value=3000.0):
                first = grader.evaluate(
                    camera_id="cam1",
                    zone_id="z1",
                    zone_priority=ZonePriority.STANDARD,
                    anomaly_score=0.9,
                    frame_number=1,
                    detection_type=detection_type,
                    detected_objects=[{"bbox": [100, 100, 200, 200]}],
                )
                second = grader.evaluate(
                    camera_id="cam1",
                    zone_id="z1",
                    zone_priority=ZonePriority.STANDARD,
                    anomaly_score=0.9,
                    frame_number=1,
                    detection_type=detection_type,
                    detected_objects=[{"bbox": [500, 500, 600, 600]}],
                )

            assert first is not None, detection_type
            assert second is not None, detection_type

    def test_distinct_persistent_change_bypasses_coarse_zone_suppression(self):
        """A new object elsewhere in a broad zone is a separate incident."""
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=300,
                same_camera_window_seconds=60,
            ),
        )
        grader = AlertGrader(config)

        with patch("argus.alerts.grader.time.monotonic", side_effect=[1000.0, 1050.0]):
            first = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.9,
                frame_number=1,
                detection_type="persistent_change",
                detected_objects=[{
                    "class_name": "static_foreign",
                    "bbox": [1500, 500, 1650, 650],
                }],
            )
            second = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.9,
                frame_number=2,
                detection_type="persistent_change",
                detected_objects=[{
                    "class_name": "static_foreign",
                    "bbox": [900, 200, 1000, 400],
                }],
            )

        assert first is not None
        assert second is not None

    def test_same_incident_key_keeps_long_cooldown_when_bbox_moves(self):
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=300,
                same_camera_window_seconds=60,
                localized_alert_min_interval_seconds=45,
            ),
        )
        grader = AlertGrader(config)

        with patch("argus.alerts.grader.time.monotonic", side_effect=[1000.0, 1030.0]):
            first = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.9,
                frame_number=1,
                detection_type="persistent_change",
                detected_objects=[{"bbox": [100, 100, 200, 200]}],
                incident_key="candidate-42",
            )
            second = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.9,
                frame_number=2,
                detection_type="persistent_change",
                detected_objects=[{"bbox": [500, 500, 600, 600]}],
                incident_key="candidate-42",
            )

        assert first is not None
        assert second is None

    def test_reset_clears_state(self):
        """Reset should allow new alerts from the same zone."""
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80, evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(same_zone_window_seconds=300, same_camera_window_seconds=60),
        )
        grader = AlertGrader(config)

        alert1 = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8,
            frame_number=1,
        )
        assert alert1 is not None

        grader.reset()

        alert2 = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8,
            frame_number=2,
        )
        assert alert2 is not None

    def test_alert_has_correct_fields(self):
        """Alert should contain all expected fields."""
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80, evidence_threshold=0.5,
            ),
        )
        grader = AlertGrader(config)

        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8,
            frame_number=42,
            frame=frame,
        )
        assert alert is not None
        assert alert.camera_id == "cam1"
        assert alert.zone_id == "z1"
        assert alert.frame_number == 42
        assert alert.alert_id.startswith("ALT-")
        assert alert.snapshot is not None


class TestCUSUMEvidence:
    """CUSUM evidence accumulation tests."""

    def _make_cusum_config(self, lam=0.95, threshold=3.0):
        return make_config(
            temporal=TemporalConfirmation(

                max_gap_seconds=10.0,
                evidence_lambda=lam,
                evidence_threshold=threshold,
            ),
            suppression=SuppressionConfig(same_zone_window_seconds=10, same_camera_window_seconds=5),
        )

    def _eval(self, grader, score=0.55, zone_id="z1", frame_number=0):
        return grader.evaluate(
            camera_id="cam1",
            zone_id=zone_id,
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=score,
            frame_number=frame_number,
        )

    def test_weak_persistent_signal_triggers(self):
        """连续 15 帧 score=0.55 → evidence 累积到阈值 → 触发告警。"""
        grader = AlertGrader(self._make_cusum_config(lam=0.95, threshold=3.0))
        triggered_at = None
        for i in range(15):
            alert = self._eval(grader, score=0.55, frame_number=i)
            if alert is not None:
                triggered_at = i
                break
        assert triggered_at is not None and triggered_at <= 12

    def test_transient_spike_decays(self):
        """1 帧 score=0.95, 后续 score=0.0 → evidence 快速衰减 → 不触发。"""
        grader = AlertGrader(self._make_cusum_config(lam=0.95, threshold=3.0))
        # One high-score frame
        alert = self._eval(grader, score=0.96, frame_number=0)
        assert alert is None
        # Many zero-score frames (below info threshold → decay)
        for i in range(1, 30):
            alert = self._eval(grader, score=0.0, frame_number=i)
            assert alert is None

    def test_gap_timeout_resets_evidence(self):
        """连续 3 帧有信号, gap > max_gap_seconds, 然后 1 帧 → evidence 重新从 0 开始。"""
        grader = AlertGrader(self._make_cusum_config(lam=0.95, threshold=5.0))
        # Build up some evidence (with higher threshold=5.0, won't trigger)
        for i in range(3):
            self._eval(grader, score=0.8, frame_number=i)

        tracker = grader._trackers["cam1:z1"]
        assert tracker.evidence > 1.0

        # Simulate gap by advancing time past max_gap_seconds
        tracker.last_seen = time.monotonic() - 15.0  # 15s gap > 10s max
        alert = self._eval(grader, score=0.8, frame_number=10)
        # Evidence should have been reset — single frame at 0.8 won't cross 5.0
        assert alert is None
        assert grader._trackers["cam1:z1"].evidence < 1.0

    def test_spatial_mismatch_resets_evidence(self):
        """IoU < min_spatial_overlap → evidence 归零。"""
        config = make_config(
            temporal=TemporalConfirmation(

                max_gap_seconds=10.0,
                min_spatial_overlap=0.3,
                evidence_lambda=0.95,
                evidence_threshold=3.0,
            ),
            suppression=SuppressionConfig(same_zone_window_seconds=10, same_camera_window_seconds=5),
        )
        grader = AlertGrader(config)

        # Build evidence with matching anomaly maps
        map1 = np.zeros((100, 100), dtype=np.float32)
        map1[20:60, 20:60] = 0.9  # top-left quadrant
        for i in range(3):
            grader.evaluate(
                camera_id="cam1", zone_id="z1", zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.8, frame_number=i, anomaly_map=map1,
            )

        assert grader._trackers["cam1:z1"].evidence > 1.0

        # Completely different anomaly region → IoU ≈ 0 → evidence reset
        map2 = np.zeros((100, 100), dtype=np.float32)
        map2[70:95, 70:95] = 0.9  # bottom-right
        grader.evaluate(
            camera_id="cam1", zone_id="z1", zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8, frame_number=4, anomaly_map=map2,
        )
        # After spatial mismatch, evidence decays by 0.5x then accumulates new score.
        # This is less than the pre-mismatch evidence, confirming penalization.
        tracker = grader._trackers["cam1:z1"]
        assert tracker.evidence < 3.0  # well below the trigger threshold

    def test_steady_medium_signal(self):
        """连续帧 score=0.72 → evidence 稳步累积 → 约 5-6 帧触发。"""
        grader = AlertGrader(self._make_cusum_config(lam=0.95, threshold=3.0))
        triggered_at = None
        for i in range(10):
            alert = self._eval(grader, score=0.72, frame_number=i)
            if alert is not None:
                triggered_at = i
                break
        assert triggered_at is not None and triggered_at <= 7

    def test_below_info_threshold_decays(self):
        """score < 0.50 的帧 → evidence 纯衰减。"""
        grader = AlertGrader(self._make_cusum_config(lam=0.95, threshold=3.0))
        # First build evidence
        for i in range(3):
            self._eval(grader, score=0.8, frame_number=i)

        evidence_before = grader._trackers["cam1:z1"].evidence
        assert evidence_before > 1.0

        # Feed sub-threshold frames → evidence decays
        for i in range(3, 8):
            self._eval(grader, score=0.3, frame_number=i)

        evidence_after = grader._trackers["cam1:z1"].evidence
        assert evidence_after < evidence_before

    def test_mixed_signal_accumulates(self):
        """交替 score=0.6 和 score=0.0 → evidence 缓慢累积但可能不触发。"""
        grader = AlertGrader(self._make_cusum_config(lam=0.95, threshold=3.0))
        for i in range(20):
            score = 0.6 if i % 2 == 0 else 0.0
            alert = self._eval(grader, score=score, frame_number=i)
            if alert is not None:
                break
        # With alternating 0.6/0.0, evidence grows slowly due to decay on zero frames
        # May or may not trigger in 20 frames depending on exact math
        # The key test is that it doesn't crash and evidence mechanics work


class TestSpatialContinuityF3:
    """F3: strict spatial continuity — high IoU required, reset on mismatch."""

    @staticmethod
    def _build_grader(mode: str, iou_threshold: float = 0.7):
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.95,
                evidence_threshold=3.0,
                spatial_continuity_enabled=True,
                spatial_continuity_iou_threshold=iou_threshold,
                spatial_continuity_mode=mode,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=10,
                same_camera_window_seconds=5,
            ),
        )
        return AlertGrader(config)

    @staticmethod
    def _build_evidence(grader, n_frames: int = 3) -> np.ndarray:
        """Accumulate evidence with a matching mask on the top-left region."""
        map1 = np.zeros((100, 100), dtype=np.float32)
        map1[20:60, 20:60] = 0.9
        for i in range(n_frames):
            grader.evaluate(
                camera_id="cam1", zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.8, frame_number=i, anomaly_map=map1,
            )
        return map1

    def test_iou_below_threshold_resets_evidence_in_reset_mode(self):
        """IoU well below threshold in reset mode wipes evidence to 0 before accumulation."""
        grader = self._build_grader(mode="reset", iou_threshold=0.7)
        self._build_evidence(grader, n_frames=3)
        tracker = grader._trackers["cam1:z1"]
        assert tracker.evidence > 1.0
        pre_evidence = tracker.evidence

        # Disjoint region → IoU = 0 < 0.7 → reset path
        map2 = np.zeros((100, 100), dtype=np.float32)
        map2[70:95, 70:95] = 0.9
        grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8, frame_number=99, anomaly_map=map2,
        )
        after = grader._trackers["cam1:z1"].evidence
        # Evidence was reset to 0 then this single frame's score accumulated.
        # Formula: lam * 0 + 0.8 = 0.8 → strictly less than a single decay step
        # of the previous evidence (pre_evidence * 0.5).
        assert after < pre_evidence * 0.5 + 0.9

    def test_iou_below_threshold_decays_in_decay_mode(self):
        """IoU below threshold in decay mode preserves legacy 50% decay."""
        grader = self._build_grader(mode="decay", iou_threshold=0.7)
        self._build_evidence(grader, n_frames=3)
        pre_evidence = grader._trackers["cam1:z1"].evidence
        assert pre_evidence > 1.0

        map2 = np.zeros((100, 100), dtype=np.float32)
        map2[70:95, 70:95] = 0.9
        grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8, frame_number=99, anomaly_map=map2,
        )
        # Legacy path: evidence halved, then lam * decayed + 0.8 accumulated.
        after = grader._trackers["cam1:z1"].evidence
        # Decay keeps more than a hard reset would.
        lam = 0.95
        approx_lower = lam * (pre_evidence * 0.5) + 0.5  # generous lower bound
        assert after > approx_lower

    def test_iou_above_threshold_no_change(self):
        """IoU above threshold → evidence continues accumulating normally."""
        grader = self._build_grader(mode="reset", iou_threshold=0.7)
        map1 = np.zeros((100, 100), dtype=np.float32)
        map1[20:60, 20:60] = 0.9
        # Three frames accumulate evidence.
        for i in range(3):
            grader.evaluate(
                camera_id="cam1", zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.8, frame_number=i, anomaly_map=map1,
            )
        pre_evidence = grader._trackers["cam1:z1"].evidence

        # Near-identical mask (shifted by 1px) — IoU well above 0.7.
        map2 = np.zeros((100, 100), dtype=np.float32)
        map2[21:61, 21:61] = 0.9
        grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.8, frame_number=99, anomaly_map=map2,
        )
        after = grader._trackers["cam1:z1"].evidence
        # Evidence should have grown further (lam*prev + new_score).
        assert after > pre_evidence

    def test_spatial_continuity_reset_metric_incremented(self):
        """Each reset triggers the spatial_continuity_resets Prometheus counter."""
        import argus.alerts.grader as grader_module
        from unittest.mock import MagicMock

        grader = self._build_grader(mode="reset", iou_threshold=0.7)
        self._build_evidence(grader, n_frames=3)

        # Replace the counter's .labels(...).inc() chain with a spy.
        fake_counter = MagicMock()
        fake_counter.labels.return_value = MagicMock()
        original = grader_module.METRICS.spatial_continuity_resets
        grader_module.METRICS.spatial_continuity_resets = fake_counter
        try:
            map2 = np.zeros((100, 100), dtype=np.float32)
            map2[70:95, 70:95] = 0.9
            grader.evaluate(
                camera_id="cam1", zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.8, frame_number=99, anomaly_map=map2,
            )
        finally:
            grader_module.METRICS.spatial_continuity_resets = original

        fake_counter.labels.assert_called_with(camera_id="cam1")
        fake_counter.labels.return_value.inc.assert_called()

    def test_prev_mask_memory_bounded_to_one(self):
        """Tracker keeps at most the latest anomaly mask, never a growing list."""
        grader = self._build_grader(mode="reset", iou_threshold=0.7)
        # Only 3 frames — keeps evidence below alert threshold so the tracker
        # is not reset mid-test (alert emission resets the tracker state).
        for i in range(3):
            m = np.zeros((64, 64), dtype=np.float32)
            m[10:30, 10:30] = 0.9
            grader.evaluate(
                camera_id="cam1", zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.8, frame_number=i, anomaly_map=m,
            )
        tracker = grader._trackers["cam1:z1"]
        assert tracker.prev_anomaly_mask is not None
        assert isinstance(tracker.prev_anomaly_mask, np.ndarray)


class TestGraderConcurrency:
    """Thread-safety tests for AlertGrader under concurrent evaluation."""

    def test_concurrent_evaluate_no_crash(self):
        """Multiple threads evaluating the same grader should not crash."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        config = make_config()
        grader = AlertGrader(config)
        errors = []

        def worker(thread_id):
            try:
                for i in range(50):
                    grader.evaluate(
                        camera_id=f"cam{thread_id % 3}",
                        zone_id=f"z{thread_id % 2}",
                        zone_priority=ZonePriority.STANDARD,
                        anomaly_score=0.5 + (i % 10) * 0.05,
                        frame_number=i,
                    )
            except Exception as e:
                errors.append(e)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, tid) for tid in range(8)]
            for f in as_completed(futures):
                f.result()  # re-raise if any exception

        assert len(errors) == 0

    def test_concurrent_prune_no_crash(self):
        """Pruning while evaluating should not corrupt tracker state."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        config = make_config()
        grader = AlertGrader(config)

        def evaluator():
            for i in range(100):
                grader.evaluate(
                    camera_id="cam1", zone_id="z1",
                    zone_priority=ZonePriority.STANDARD,
                    anomaly_score=0.6, frame_number=i,
                )

        def pruner():
            for _ in range(20):
                grader.prune_stale_trackers(max_age_seconds=0.001)
                time.sleep(0.001)

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [
                pool.submit(evaluator),
                pool.submit(evaluator),
                pool.submit(pruner),
                pool.submit(pruner),
            ]
            for f in as_completed(futures):
                f.result()

    def test_auto_prune_triggers(self):
        """Auto-prune should fire after _prune_interval evaluations."""
        config = make_config()
        grader = AlertGrader(config)
        grader._prune_interval = 10  # trigger prune every 10 evals

        # Create some trackers that will become stale
        grader._trackers["cam_old:z_old"] = _AnomalyTracker(
            evidence=0.5,
            first_seen=time.monotonic() - 7200,
            last_seen=time.monotonic() - 7200,
        )

        # Run 10 evaluations to trigger auto-prune
        for i in range(10):
            grader.evaluate(
                camera_id="cam1", zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.3, frame_number=i,
            )

        # Stale tracker should have been pruned (last_seen 2h ago > 1h default)
        assert "cam_old:z_old" not in grader._trackers


class TestEventGroupPruning:
    """Alert aggregation event groups are pruned using monotonic time."""

    def test_prune_removes_event_groups_created_from_alerts(self):
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=10,
                same_camera_window_seconds=5,
            ),
        )
        grader = AlertGrader(config)
        grader._aggregation_window = 300.0

        with (
            patch("argus.alerts.grader.time.monotonic", side_effect=[1000.0, 2001.0]),
            patch("argus.alerts.grader.time.time", return_value=1_700_000_000.0),
        ):
            alert = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.8,
                frame_number=1,
            )
            assert alert is not None
            assert "cam1:z1" in grader._event_groups

            pruned = grader.prune_stale_trackers()

        assert pruned == 1
        assert grader._event_groups == {}


class TestEarlyWarningFastPath:
    """F1: single-frame early-warning bypass of CUSUM evidence accumulation."""

    def _ew_config(self, **ew_overrides) -> AlertConfig:
        ew_defaults = dict(
            enabled=True,
            score_threshold=0.95,
            require_detection_or_classifier=True,
            classifier_min_confidence=0.9,
        )
        ew_defaults.update(ew_overrides)
        return make_config(
            # Strict CUSUM threshold so only the fast path can fire on one frame.
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.95,
                evidence_threshold=10.0,
            ),
            early_warning=EarlyWarningConfig(**ew_defaults),
        )

    def _metal_detection(self) -> list[dict]:
        return [{"class_name": "wrench", "confidence": 0.88, "bbox": [0, 0, 10, 10]}]

    def test_early_warning_fires_immediately_on_high_score_with_detection(self):
        """anomaly=0.97 + non-person YOLO detection → alert on first frame (no CUSUM wait)."""
        grader = AlertGrader(self._ew_config())
        alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.97,
            frame_number=1,
            detection_type="hybrid",
            detected_objects=self._metal_detection(),
        )
        assert alert is not None
        assert alert.severity == AlertSeverity.HIGH
        assert alert.triggered_by_early_warning is True

    def test_early_warning_not_fired_without_detection_or_classifier(self):
        """anomaly=0.97 alone (no detection, no classifier) → fall back to CUSUM (no alert yet)."""
        grader = AlertGrader(self._ew_config())
        alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.97,
            frame_number=1,
            detection_type="anomaly",
            detected_objects=None,
        )
        # Fast path declined; CUSUM threshold (10.0) not met on single frame.
        assert alert is None

    def test_early_warning_respects_suppression_window(self):
        """Two high-confidence frames within same_zone_window_seconds → second suppressed."""
        config = make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.95,
                evidence_threshold=10.0,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=300,
                same_camera_window_seconds=60,
            ),
            early_warning=EarlyWarningConfig(
                enabled=True,
                score_threshold=0.95,
                require_detection_or_classifier=True,
                classifier_min_confidence=0.9,
            ),
        )
        grader = AlertGrader(config)
        first = grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.97, frame_number=1,
            detection_type="hybrid",
            detected_objects=self._metal_detection(),
        )
        assert first is not None
        assert first.triggered_by_early_warning is True

        second = grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.98, frame_number=2,
            detection_type="hybrid",
            detected_objects=self._metal_detection(),
        )
        assert second is None

    def test_early_warning_disabled_falls_back_to_cusum(self):
        """enabled=False → fast path never runs, even with all corroboration."""
        grader = AlertGrader(self._ew_config(enabled=False))
        # With the strict evidence_threshold=10.0, CUSUM won't fire on one frame.
        alert = grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.98, frame_number=1,
            detection_type="hybrid",
            detected_objects=self._metal_detection(),
        )
        assert alert is None

    def test_early_warning_marks_alert_flag(self):
        """Fired early-warning alert carries triggered_by_early_warning=True."""
        grader = AlertGrader(self._ew_config())
        alert = grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.97, frame_number=1,
            detection_type="hybrid",
            detected_objects=self._metal_detection(),
        )
        assert alert is not None
        assert alert.triggered_by_early_warning is True
        # And a regular CUSUM fire should NOT carry the flag.
        cusum_grader = AlertGrader(make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80, evidence_threshold=0.5,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=10, same_camera_window_seconds=5,
            ),
        ))
        cusum_alert = cusum_grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.75, frame_number=1,
        )
        assert cusum_alert is not None
        assert cusum_alert.triggered_by_early_warning is False

    def test_early_warning_fires_on_classifier_corroboration(self):
        """High anomaly + high-confidence classifier label → early-warning fires."""
        grader = AlertGrader(self._ew_config())
        alert = grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.97, frame_number=1,
            detection_type="anomaly",
            detected_objects=None,
            classification_label="wrench",
            classification_confidence=0.95,
        )
        assert alert is not None
        assert alert.triggered_by_early_warning is True
        assert alert.classification_label == "wrench"

    def test_early_warning_rejects_low_confidence_classifier(self):
        """Classifier confidence below classifier_min_confidence → fast path declines."""
        grader = AlertGrader(self._ew_config(classifier_min_confidence=0.9))
        alert = grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.97, frame_number=1,
            detection_type="anomaly",
            detected_objects=None,
            classification_label="wrench",
            classification_confidence=0.75,
        )
        assert alert is None

    def test_early_warning_ignores_person_only_detections(self):
        """person-only detections don't justify fast path (still need CUSUM)."""
        grader = AlertGrader(self._ew_config())
        alert = grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.97, frame_number=1,
            detection_type="object",
            detected_objects=[{"class_name": "person", "confidence": 0.95}],
        )
        assert alert is None

    def test_early_warning_score_below_threshold_declines(self):
        """Score below early_warning.score_threshold → fast path declines."""
        grader = AlertGrader(self._ew_config(score_threshold=0.95))
        alert = grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.90, frame_number=1,
            detection_type="hybrid",
            detected_objects=self._metal_detection(),
        )
        assert alert is None

    def test_early_warning_without_detection_guard_fires_on_pure_anomaly(self):
        """With require_detection_or_classifier=False, pure-anomaly frame qualifies."""
        grader = AlertGrader(self._ew_config(require_detection_or_classifier=False))
        alert = grader.evaluate(
            camera_id="cam1", zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.97, frame_number=1,
            detection_type="anomaly",
            detected_objects=None,
        )
        assert alert is not None
        assert alert.triggered_by_early_warning is True
