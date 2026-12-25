"""Regression tests for verified Alerts subsystem bug fixes."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from argus.alerts.calibration import ConformalCalibrator
from argus.alerts.dispatcher import AlertDispatcher
from argus.alerts.event_decision import MultiFrameDecisions, reports
from argus.alerts.grader import Alert, AlertGrader, DetectionType
from argus.alerts.projectile_incidents import ProjectileIncidents
from argus.config.schema import (
    AlertConfig,
    AlertSeverity,
    CalibrationConfig,
    EarlyWarningConfig,
    SeverityThresholds,
    SuppressionConfig,
    TemporalConfirmation,
    WebhookConfig,
    ZonePriority,
)
from argus.storage.database import Database


def _make_config(**overrides) -> AlertConfig:
    defaults = {
        "severity_thresholds": SeverityThresholds(
            info=0.50, low=0.70, medium=0.85, high=0.95,
        ),
        "temporal": TemporalConfirmation(
            max_gap_seconds=10.0,
            evidence_lambda=0.95,
            evidence_threshold=3.0,
            spatial_continuity_enabled=False,
        ),
        "suppression": SuppressionConfig(
            same_zone_window_seconds=300.0,
            same_camera_window_seconds=60.0,
        ),
        "early_warning": EarlyWarningConfig(
            enabled=True,
            score_threshold=0.95,
            require_detection_or_classifier=True,
            classifier_min_confidence=0.90,
        ),
    }
    defaults.update(overrides)
    return AlertConfig(**defaults)


# ---------------------------------------------------------------------------
# Bug 1: F1 Early-Warning Self-Corroboration
# ---------------------------------------------------------------------------


class TestEarlyWarningSelfCorroborationFix:
    @pytest.mark.parametrize(
        "class_name,det_type",
        [
            ("simplex_static", DetectionType.PERSISTENT_CHANGE.value),
            ("static_foreign", DetectionType.PERSISTENT_CHANGE.value),
            ("visible_water_leak", DetectionType.WATER_LEAK.value),
            ("visible_plume", DetectionType.PLUME.value),
        ],
    )
    def test_synthetic_channel_classes_cannot_self_corroborate(
        self, class_name: str, det_type: str,
    ) -> None:
        grader = AlertGrader(_make_config())
        alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.98,
            frame_number=1,
            detection_type=det_type,
            detected_objects=[
                {"class_name": class_name, "confidence": 0.98, "bbox": [10, 10, 80, 80]}
            ],
        )
        # Must NOT bypass CUSUM (threshold=3.0) on a single frame.
        assert alert is None

    def test_explicit_synthetic_corroborator_source_rejected(self) -> None:
        grader = AlertGrader(_make_config())
        alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.98,
            frame_number=1,
            detection_type="hybrid",
            detected_objects=[
                {
                    "class_name": "wrench",
                    "corroborator_source": "synthetic",
                    "bbox": [10, 10, 80, 80],
                }
            ],
        )
        assert alert is None

    def test_negative_class_id_rejected(self) -> None:
        grader = AlertGrader(_make_config())
        alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.98,
            frame_number=1,
            detection_type="object",
            detected_objects=[{"class_name": "foreign_blob", "class_id": -1}],
        )
        assert alert is None

    @pytest.mark.parametrize(
        "trajectory_points",
        [None, [], [{"t": 1.0, "x": 100.0, "y": 100.0}]],
    )
    def test_single_point_fast_projectile_cannot_self_corroborate(
        self, trajectory_points,
    ) -> None:
        grader = AlertGrader(_make_config())
        obj: dict = {"class_name": "fast_projectile", "bbox": [95, 95, 105, 105]}
        if trajectory_points is not None:
            obj["trajectory_points"] = trajectory_points
        alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.97,
            frame_number=1,
            detection_type=DetectionType.PROJECTILE.value,
            detected_objects=[obj],
        )
        assert alert is None

    def test_multipoint_fast_projectile_corroborates_early_warning(self) -> None:
        grader = AlertGrader(_make_config())
        alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.97,
            frame_number=1,
            detection_type=DetectionType.PROJECTILE.value,
            detected_objects=[
                {
                    "class_name": "fast_projectile",
                    "bbox": [175, 95, 185, 105],
                    "trajectory_points": [
                        {"t": 1.0, "x": 100.0, "y": 100.0},
                        {"t": 1.033, "x": 180.0, "y": 100.0},
                    ],
                }
            ],
        )
        assert alert is not None
        assert alert.triggered_by_early_warning is True

    def test_genuine_yolo_and_classifier_corroborate_early_warning(self) -> None:
        grader = AlertGrader(_make_config())
        yolo_alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z1",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.97,
            frame_number=1,
            detection_type="object",
            detected_objects=[
                {
                    "class_id": 43,
                    "class_name": "knife",
                    "corroborator_source": "yolo",
                    "bbox": [10, 10, 50, 50],
                }
            ],
        )
        assert yolo_alert is not None
        assert yolo_alert.triggered_by_early_warning is True

        cls_alert = grader.evaluate(
            camera_id="cam1",
            zone_id="z2",
            zone_priority=ZonePriority.STANDARD,
            anomaly_score=0.97,
            frame_number=1,
            detection_type="anomaly",
            classification_label="wrench",
            classification_confidence=0.94,
        )
        assert cls_alert is not None
        assert cls_alert.triggered_by_early_warning is True


# ---------------------------------------------------------------------------
# Bug 2: Stale Peak Resurfacing After Cooldown Expiry
# ---------------------------------------------------------------------------


class TestStalePeakResurfacingFix:
    def test_suppressed_early_warning_does_not_pollute_cusum(self) -> None:
        grader = AlertGrader(_make_config())
        yolo = [{"class_id": 43, "class_name": "knife", "bbox": [10, 10, 50, 50]}]

        with patch("argus.alerts.grader.time.monotonic", side_effect=[1000.0, 1005.0]):
            first = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.98,
                frame_number=1,
                detection_type="hybrid",
                detected_objects=yolo,
            )
            assert first is not None and first.triggered_by_early_warning is True

            # Suppressed early-warning spike during cooldown must NOT fall through into CUSUM.
            suppressed = grader.evaluate_with_evidence(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.99,
                frame_number=2,
                detection_type="hybrid",
                detected_objects=yolo,
            )
            assert suppressed.should_alert is False
            assert suppressed.suppression_reason == "same_zone_suppression"

        snap = grader.get_cusum_state("cam1:z1")
        assert snap is None

    def test_ancient_peak_does_not_resurface_after_cooldown_expiry(self) -> None:
        config = _make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.95,
                evidence_threshold=1.5,
                spatial_continuity_enabled=False,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=300.0,
                same_camera_window_seconds=60.0,
            ),
        )
        grader = AlertGrader(config)

        # t=1000..1001: initial HIGH alert fires
        with patch("argus.alerts.grader.time.monotonic", side_effect=[1000.0, 1001.0]):
            assert grader.evaluate("cam1", "z1", ZonePriority.STANDARD, 0.96, 1) is None
            initial = grader.evaluate("cam1", "z1", ZonePriority.STANDARD, 0.96, 2)
            assert initial is not None
            assert initial.severity == AlertSeverity.HIGH

        # t=1002..1299: spike at 1002 (0.96) + mild INFO frames (0.60) every 5s during cooldown
        cooldown_times = [1002.0] + [float(t) for t in range(1007, 1300, 5)]
        with patch("argus.alerts.grader.time.monotonic", side_effect=cooldown_times):
            assert grader.evaluate("cam1", "z1", ZonePriority.STANDARD, 0.96, 3) is None
            for idx, _ in enumerate(cooldown_times[1:], start=4):
                assert grader.evaluate("cam1", "z1", ZonePriority.STANDARD, 0.60, idx) is None

        # t=1305..1308: cooldown expired; mild INFO frames (0.60) must emit INFO, NOT HIGH!
        with patch(
            "argus.alerts.grader.time.monotonic",
            side_effect=[1305.0, 1306.0, 1307.0, 1308.0],
        ):
            emitted = None
            for fno in range(200, 204):
                emitted = grader.evaluate("cam1", "z1", ZonePriority.STANDARD, 0.60, fno)
                if emitted is not None:
                    break
            assert emitted is not None
            assert emitted.severity == AlertSeverity.INFO
            assert emitted.anomaly_score == pytest.approx(0.60)

    def test_windowed_max_score_expires_stale_peak_during_long_accumulation(self) -> None:
        config = _make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.95,
                evidence_threshold=4.0,
                spatial_continuity_enabled=False,
            ),
        )
        grader = AlertGrader(config)

        # Frame 1 at t=1000: high spike 0.97; then every 4s (gap=4 < max_gap=10)
        # mild 0.60 frames arrive until evidence crosses 4.0 at t >= 1020 (>10s after spike).
        times = [1000.0 + 4.0 * i for i in range(12)]
        scores = [0.97] + [0.60] * 11
        emitted = None
        with patch("argus.alerts.grader.time.monotonic", side_effect=times):
            for idx, score in enumerate(scores, start=1):
                emitted = grader.evaluate("cam1", "z1", ZonePriority.STANDARD, score, idx)
                if emitted is not None:
                    break

        assert emitted is not None
        assert emitted.severity == AlertSeverity.INFO
        assert emitted.anomaly_score == pytest.approx(0.60)


# ---------------------------------------------------------------------------
# Bug 3: Severity Escalation Bypass & Event Group Reuse
# ---------------------------------------------------------------------------


class TestSeverityEscalationFix:
    def test_info_to_high_escalation_bypasses_cooldown_and_reuses_group(self) -> None:
        config = _make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
                spatial_continuity_enabled=False,
            ),
        )
        grader = AlertGrader(config)

        with patch(
            "argus.alerts.grader.time.monotonic",
            side_effect=[1000.0, 1005.0, 1010.0, 1015.0],
        ):
            info_alert = grader.evaluate("cam1", "z1", ZonePriority.STANDARD, 0.55, 1)
            assert info_alert is not None
            assert info_alert.severity == AlertSeverity.INFO
            assert info_alert.event_group_count == 1

            high_alert = grader.evaluate("cam1", "z1", ZonePriority.STANDARD, 0.97, 2)
            assert high_alert is not None
            assert high_alert.severity == AlertSeverity.HIGH
            assert high_alert.event_group_id == info_alert.event_group_id
            assert high_alert.event_group_count == 2

            # Same severity (HIGH) and lower severity (MEDIUM) remain suppressed.
            dup_high = grader.evaluate_with_evidence("cam1", "z1", ZonePriority.STANDARD, 0.98, 3)
            assert dup_high.should_alert is False
            assert dup_high.suppression_reason == "same_zone_suppression"

            lower_med = grader.evaluate_with_evidence("cam1", "z1", ZonePriority.STANDARD, 0.90, 4)
            assert lower_med.should_alert is False
            assert lower_med.suppression_reason == "same_zone_suppression"


# ---------------------------------------------------------------------------
# Bug 4: High-IoU Cross-Channel Duplicate Suppression & Event Group Scoping
# ---------------------------------------------------------------------------


class TestCrossChannelHighIouAndEventGroupsFix:
    def test_cross_channel_same_box_suppresses_anomaly_vs_simplex(self) -> None:
        config = _make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
                spatial_continuity_enabled=False,
            ),
        )
        grader = AlertGrader(config)
        heat = np.zeros((300, 300), dtype=np.float32)
        heat[100:200, 100:200] = 0.90

        with patch("argus.alerts.grader.time.monotonic", side_effect=[1000.0, 1005.0, 1010.0]):
            first = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.90,
                frame_number=1,
                anomaly_map=heat,
                detection_type="anomaly",
            )
            assert first is not None

            # Simplex static on the exact same physical box (IoU=1.0 >= 0.80) is suppressed.
            dup_simplex = grader.evaluate_with_evidence(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.90,
                frame_number=2,
                detection_type=DetectionType.PERSISTENT_CHANGE.value,
                detected_objects=[{"class_name": "simplex_static", "bbox": [100, 100, 200, 200]}],
                incident_key="simplex-1",
            )
            assert dup_simplex.should_alert is False
            assert dup_simplex.suppression_reason == "same_zone_suppression"

            # Disjoint simplex static object (IoU=0 < 0.30) fires independently with its own group!
            disjoint = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.90,
                frame_number=3,
                detection_type=DetectionType.PERSISTENT_CHANGE.value,
                detected_objects=[{"class_name": "simplex_static", "bbox": [10, 10, 60, 60]}],
                incident_key="simplex-2",
            )
            assert disjoint is not None
            assert disjoint.event_group_id != first.event_group_id

    def test_cross_channel_same_box_allows_severity_escalation(self) -> None:
        config = _make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
                spatial_continuity_enabled=False,
            ),
        )
        grader = AlertGrader(config)

        with patch("argus.alerts.grader.time.monotonic", side_effect=[1000.0, 1005.0]):
            first = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.75,  # LOW
                frame_number=1,
                detection_type=DetectionType.PERSISTENT_CHANGE.value,
                detected_objects=[{"class_name": "simplex_static", "bbox": [100, 100, 200, 200]}],
            )
            assert first is not None and first.severity == AlertSeverity.LOW

            heat = np.zeros((300, 300), dtype=np.float32)
            heat[100:200, 100:200] = 0.97
            escalated = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.97,  # HIGH
                frame_number=2,
                anomaly_map=heat,
                detection_type="anomaly",
            )
            assert escalated is not None
            assert escalated.severity == AlertSeverity.HIGH
            assert escalated.event_group_id == first.event_group_id

    def test_distinct_hazard_types_and_disjoint_objects_get_distinct_event_groups(self) -> None:
        config = _make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
                spatial_continuity_enabled=False,
            ),
        )
        grader = AlertGrader(config)

        with patch("argus.alerts.grader.time.monotonic", return_value=2000.0):
            water = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.80,
                frame_number=1,
                detection_type=DetectionType.WATER_LEAK.value,
                detected_objects=[{"class_name": "visible_water_leak", "bbox": [10, 10, 60, 60]}],
                incident_key="water-1",
            )
            plume = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.80,
                frame_number=1,
                detection_type=DetectionType.PLUME.value,
                detected_objects=[{"class_name": "visible_plume", "bbox": [200, 200, 260, 260]}],
                incident_key="plume-1",
            )
            static_a = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.80,
                frame_number=1,
                detection_type=DetectionType.PERSISTENT_CHANGE.value,
                detected_objects=[{"class_name": "static_foreign", "bbox": [300, 10, 360, 60]}],
            )
            static_b = grader.evaluate(
                camera_id="cam1",
                zone_id="z1",
                zone_priority=ZonePriority.STANDARD,
                anomaly_score=0.80,
                frame_number=1,
                detection_type=DetectionType.PERSISTENT_CHANGE.value,
                detected_objects=[{"class_name": "static_foreign", "bbox": [10, 300, 60, 360]}],
            )

        assert all(a is not None for a in (water, plume, static_a, static_b))
        group_ids = {a.event_group_id for a in (water, plume, static_a, static_b) if a is not None}
        assert len(group_ids) == 4


# ---------------------------------------------------------------------------
# Bug 5: tracker.first_seen Initialization & Locked evaluate_with_evidence()
# ---------------------------------------------------------------------------


class TestFirstSeenAndLockedEvaluateFix:
    def test_first_seen_initialized_on_first_above_threshold_frame(self) -> None:
        grader = AlertGrader(_make_config())
        with patch("argus.alerts.grader.time.monotonic", side_effect=[1234.5, 1235.5]):
            assert grader.evaluate("cam1", "z1", ZonePriority.STANDARD, 0.8, 1) is None
            snap1 = grader.get_cusum_state("cam1:z1")
            assert snap1 is not None
            assert snap1.first_seen == pytest.approx(1234.5)
            assert snap1.last_seen == pytest.approx(1234.5)

            assert grader.evaluate("cam1", "z1", ZonePriority.STANDARD, 0.8, 2) is None
            snap2 = grader.get_cusum_state("cam1:z1")
            assert snap2 is not None
            assert snap2.first_seen == pytest.approx(1234.5)
            assert snap2.last_seen == pytest.approx(1235.5)

    def test_evaluate_with_evidence_reports_spatial_mismatch_and_camera_suppression(self) -> None:
        config = _make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.95,
                evidence_threshold=3.0,
                spatial_continuity_enabled=True,
                spatial_continuity_iou_threshold=0.7,
                spatial_continuity_mode="reset",
            ),
        )
        grader = AlertGrader(config)
        map1 = np.zeros((50, 50), dtype=np.float32)
        map1[5:20, 5:20] = 0.9
        map2 = np.zeros((50, 50), dtype=np.float32)
        map2[30:45, 30:45] = 0.9

        r1 = grader.evaluate_with_evidence(
            "cam1", "z1", ZonePriority.STANDARD, 0.8, 1, anomaly_map=map1,
        )
        assert r1.should_alert is False
        assert r1.suppression_reason == "duration_too_short"

        r2 = grader.evaluate_with_evidence(
            "cam1", "z1", ZonePriority.STANDARD, 0.8, 2, anomaly_map=map2,
        )
        assert r2.should_alert is False
        assert r2.suppression_reason == "spatial_mismatch"

        # Camera suppression when zone window < camera window (artificial config)
        cam_cfg = _make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.80,
                evidence_threshold=0.5,
                spatial_continuity_enabled=False,
            ),
            suppression=SuppressionConfig(
                same_zone_window_seconds=10.0,
                same_camera_window_seconds=60.0,
            ),
        )
        cam_grader = AlertGrader(cam_cfg)
        with patch("argus.alerts.grader.time.monotonic", side_effect=[1000.0, 1020.0]):
            first = cam_grader.evaluate_with_evidence(
                "cam1", "default", ZonePriority.STANDARD, 0.8, 1,
            )
            assert first.should_alert is True
            second = cam_grader.evaluate_with_evidence(
                "cam1", "default", ZonePriority.STANDARD, 0.8, 2,
            )
            assert second.should_alert is False
            assert second.suppression_reason == "same_camera_suppression"

    def test_evaluate_with_evidence_single_monotonic_read_and_thread_safety(self) -> None:
        grader = AlertGrader(_make_config())
        with patch("argus.alerts.grader.time.monotonic", return_value=500.0) as mock_mono:
            grader.evaluate_with_evidence("cam1", "z1", ZonePriority.STANDARD, 0.8, 1)
        assert mock_mono.call_count == 1

        # Concurrent evaluate_with_evidence calls never raise or lose lock safety.
        def worker(tid: int) -> None:
            for i in range(40):
                res = grader.evaluate_with_evidence(
                    f"cam{tid % 2}",
                    f"z{tid % 3}",
                    ZonePriority.STANDARD,
                    0.4 + (i % 6) * 0.1,
                    i,
                )
                if not res.should_alert:
                    assert res.suppression_reason is not None

        with ThreadPoolExecutor(max_workers=6) as pool:
            for fut in [pool.submit(worker, i) for i in range(6)]:
                fut.result()


# ---------------------------------------------------------------------------
# Bug 6: Shared Config Isolation & Calibrated Threshold Bounds
# ---------------------------------------------------------------------------


class TestCalibrationIsolationAndBoundsFix:
    def test_calibrated_graders_do_not_mutate_shared_config(self, tmp_path) -> None:
        shared_config = _make_config(calibration=CalibrationConfig(enabled=True))
        orig_thresholds = shared_config.severity_thresholds.model_copy()

        cal1_path = tmp_path / "cam1_cal.json"
        cal1_path.write_text(json.dumps({
            "info": 0.25, "low": 0.40, "medium": 0.60, "high": 0.80,
            "n_samples": 100, "target_fprs": {},
        }))
        cal2_path = tmp_path / "cam2_cal.json"
        cal2_path.write_text(json.dumps({
            "info": 0.55, "low": 0.65, "medium": 0.75, "high": 0.90,
            "n_samples": 100, "target_fprs": {},
        }))

        g1 = AlertGrader(shared_config, calibration_path=cal1_path)
        g2 = AlertGrader(shared_config, calibration_path=cal2_path)
        g3 = AlertGrader(shared_config)

        # Shared config object must remain untouched.
        assert shared_config.severity_thresholds == orig_thresholds
        assert g1.effective_thresholds.high == pytest.approx(0.80)
        assert g2.effective_thresholds.high == pytest.approx(0.90)
        assert g3.effective_thresholds == orig_thresholds

        # Per-grader update_thresholds must not mutate shared config either.
        g3.update_thresholds(SeverityThresholds(info=0.3, low=0.5, medium=0.7, high=0.88))
        assert g3.effective_thresholds.high == pytest.approx(0.88)
        assert shared_config.severity_thresholds == orig_thresholds

    @pytest.mark.parametrize(
        "payload",
        [
            {"info": 0.01, "low": 0.02, "medium": 0.03, "high": 0.04},
            {"info": 0.98, "low": 0.99, "medium": 1.00, "high": 1.01},
            {"info": 0.99, "low": 1.00, "medium": 1.01, "high": 1.02},
        ],
    )
    def test_out_of_bounds_calibrated_thresholds_clamped_without_crash(
        self, tmp_path, payload: dict,
    ) -> None:
        cal_path = tmp_path / "oob_cal.json"
        cal_path.write_text(json.dumps({**payload, "n_samples": 100, "target_fprs": {}}))
        cfg = _make_config(calibration=CalibrationConfig(enabled=True))

        grader = AlertGrader(cfg, calibration_path=cal_path)
        t = grader.effective_thresholds
        assert 0.1 <= t.info < t.low < t.medium < t.high <= 0.99

    def test_conformal_calibrator_caps_high_threshold_at_099(self) -> None:
        scores = np.linspace(0.95, 0.995, 100)
        result = ConformalCalibrator().calibrate(scores)
        assert (
            result.info_threshold
            < result.low_threshold
            < result.medium_threshold
            < result.high_threshold
            <= 0.99
        )


# ---------------------------------------------------------------------------
# Bug 7: save_evidence_state() / load_evidence_state() Timebase
# ---------------------------------------------------------------------------


class TestEvidenceStatePersistenceTimebaseFix:
    def test_save_and_load_across_restarted_monotonic_timebase(self, tmp_path) -> None:
        state_path = tmp_path / "evidence.json"
        config = _make_config(
            temporal=TemporalConfirmation(
                max_gap_seconds=10.0,
                evidence_lambda=0.95,
                evidence_threshold=2.0,
                spatial_continuity_enabled=False,
            ),
        )
        grader1 = AlertGrader(config)

        # Process 1 accumulates evidence at monotonic=5000..5001, wall=1700000000
        with (
            patch("argus.alerts.grader.time.monotonic", side_effect=[5000.0, 5001.0, 5002.0]),
            patch("argus.alerts.grader.time.time", return_value=1_700_000_000.0),
        ):
            assert grader1.evaluate("cam1", "z1", ZonePriority.STANDARD, 0.8, 1) is None
            assert grader1.evaluate("cam1", "z1", ZonePriority.STANDARD, 0.8, 2) is None
            grader1.save_evidence_state(state_path)

        saved = json.loads(state_path.read_text())
        assert "saved_at_epoch" in saved["cam1:z1"]
        assert saved["cam1:z1"]["age_last_seen"] == pytest.approx(1.0)
        assert saved["cam1:z1"]["age_first_seen"] == pytest.approx(2.0)

        # Process 2 restarts 3 seconds later with completely different monotonic clock (120.0).
        grader2 = AlertGrader(config)
        with (
            patch("argus.alerts.grader.time.monotonic", side_effect=[120.0, 121.0]),
            patch("argus.alerts.grader.time.time", return_value=1_700_000_003.0),
        ):
            restored = grader2.load_evidence_state(state_path)
            assert restored == 1
            snap = grader2.get_cusum_state("cam1:z1")
            assert snap is not None
            # elapsed = (3s wall) + (1s age_last_seen) = 4s -> last_seen = 120 - 4 = 116
            assert snap.last_seen == pytest.approx(116.0)
            assert snap.first_seen == pytest.approx(115.0)

            # Next frame at mono=121 (gap=5s <= 10s) resumes and crosses threshold=2.0!
            alert = grader2.evaluate("cam1", "z1", ZonePriority.STANDARD, 0.8, 3)
            assert alert is not None

    def test_load_skips_expired_and_supports_legacy_format(self, tmp_path) -> None:
        config = _make_config(
            temporal=TemporalConfirmation(max_gap_seconds=10.0),
        )
        grader = AlertGrader(config)

        expired_path = tmp_path / "expired.json"
        expired_path.write_text(json.dumps({
            "cam1:z_old": {
                "evidence": 2.0,
                "saved_at_epoch": 1_700_000_000.0,
                "age_first_seen": 2.0,
                "age_last_seen": 1.0,
                "max_score": 0.8,
            },
            "cam1:z_future": {
                "evidence": 2.0,
                "saved_at_epoch": 1_700_000_100.0,
                "age_first_seen": 0.0,
                "age_last_seen": 0.0,
                "max_score": 0.8,
            },
        }))
        with (
            patch("argus.alerts.grader.time.time", return_value=1_700_000_020.0),
            patch("argus.alerts.grader.time.monotonic", return_value=500.0),
        ):
            assert grader.load_evidence_state(expired_path) == 0

        legacy_path = tmp_path / "legacy.json"
        legacy_path.write_text(json.dumps({
            "cam1:z_legacy": {
                "evidence": 1.5,
                "first_seen": 1_700_000_017.0,
                "last_seen": 1_700_000_018.0,
                "max_score": 0.75,
            }
        }))
        with (
            patch("argus.alerts.grader.time.time", return_value=1_700_000_020.0),
            patch("argus.alerts.grader.time.monotonic", return_value=500.0),
        ):
            assert grader.load_evidence_state(legacy_path) == 1
            snap = grader.get_cusum_state("cam1:z_legacy")
            assert snap is not None
            assert snap.last_seen == pytest.approx(498.0)


# ---------------------------------------------------------------------------
# Bug 8: AlertDispatcher Concurrency, DB Retry, Image Write Safety & Webhook
# ---------------------------------------------------------------------------


def _make_alert(
    alert_id: str = "ALT-AUDIT-001",
    *,
    snapshot: np.ndarray | None = None,
    heatmap: np.ndarray | None = None,
) -> Alert:
    return Alert(
        alert_id=alert_id,
        camera_id="cam_01",
        zone_id="z1",
        severity=AlertSeverity.HIGH,
        anomaly_score=0.96,
        timestamp=time.time(),
        frame_number=10,
        snapshot=snapshot,
        heatmap=heatmap,
    )


class TestAlertDispatcherHardeningFix:
    def test_outbox_drain_lock_prevents_concurrent_double_broadcast(self, tmp_path) -> None:
        db = Database(database_url=f"sqlite:///{tmp_path / 'outbox.db'}")
        db.initialize()
        d = AlertDispatcher(config=AlertConfig(), database=db, alerts_dir=tmp_path / "alerts")
        try:
            # Persist alert while WS broadcaster is not wired yet so outbox row stays pending.
            d.dispatch(_make_alert("ALT-ONCE"))
            d.flush_db_queue()
            assert len(db.get_pending_outbox_events()) == 1

            delivered_events: list[str] = []
            delivered_lock = threading.Lock()
            barrier = threading.Barrier(4)

            def slow_broadcaster(topic, payload, **metadata):
                if topic == "alerts":
                    time.sleep(0.03)
                    with delivered_lock:
                        delivered_events.append(metadata["event_id"])
                return True

            d._on_alert_ws = slow_broadcaster

            def drain_worker() -> int:
                barrier.wait()
                return d._drain_alert_outbox()

            with ThreadPoolExecutor(max_workers=4) as pool:
                counts = [f.result() for f in [pool.submit(drain_worker) for _ in range(4)]]

            assert sum(counts) == 1
            assert len(delivered_events) == 1
            assert db.get_pending_outbox_events() == []
        finally:
            d.close()
            db.close()

    def test_db_dispatch_retries_transient_lock_and_succeeds(self, tmp_path) -> None:
        db = Database(database_url=f"sqlite:///{tmp_path / 'retry.db'}")
        db.initialize()
        d = AlertDispatcher(config=AlertConfig(), database=db, alerts_dir=tmp_path / "alerts")
        try:
            real_save = db.save_alert
            attempts = {"count": 0}

            def flaky_save(*args, **kwargs):
                attempts["count"] += 1
                if attempts["count"] < 3:
                    raise RuntimeError("sqlite3.OperationalError: database is locked")
                return real_save(*args, **kwargs)

            with patch.object(db, "save_alert", side_effect=flaky_save):
                d._dispatch_database(_make_alert("ALT-RETRY-OK"), None, None, False)

            assert attempts["count"] == 3
            saved = db.get_alerts()
            assert len(saved) == 1
            assert saved[0].alert_id == "ALT-RETRY-OK"
        finally:
            d.close()
            db.close()

    def test_imwrite_failure_returns_none_and_marks_evidence_unavailable(self, tmp_path) -> None:
        db = Database(database_url=f"sqlite:///{tmp_path / 'imgfail.db'}")
        db.initialize()
        captured: list[tuple[str, dict]] = []
        d = AlertDispatcher(
            config=AlertConfig(),
            database=db,
            alerts_dir=tmp_path / "alerts",
            on_alert=lambda topic, payload: captured.append((topic, payload)),
        )
        try:
            alert = _make_alert(
                "ALT-IMG-FAIL",
                snapshot=np.zeros((64, 64, 3), dtype=np.uint8),
                heatmap=np.full((64, 64), 0.8, dtype=np.float32),
            )
            with patch("argus.alerts.dispatcher.cv2.imwrite", return_value=False):
                d.dispatch(alert)
            d.flush_db_queue()

            payload = next(p for t, p in captured if t == "alerts")
            assert payload["evidence_unavailable"] is True
            assert "snapshot_path" not in payload
            assert "heatmap_path" not in payload
        finally:
            d.close()
            db.close()

    def test_save_heatmap_sanitizes_nan_inf_and_out_of_range_values(self, tmp_path) -> None:
        db = Database(database_url=f"sqlite:///{tmp_path / 'heat.db'}")
        db.initialize()
        d = AlertDispatcher(config=AlertConfig(), database=db, alerts_dir=tmp_path / "alerts")
        try:
            dirty = np.array(
                [
                    [float("nan"), float("inf"), float("-inf")],
                    [-0.5, 0.5, 1.8],
                ],
                dtype=np.float32,
            )
            alert = _make_alert("ALT-DIRTY-HEAT", heatmap=dirty)
            captured_uint8: list[np.ndarray] = []

            import cv2 as real_cv2

            orig_apply_colormap = real_cv2.applyColorMap

            def spy_colormap(src, code):
                captured_uint8.append(src.copy())
                return orig_apply_colormap(src, code)

            with patch("argus.alerts.dispatcher.cv2.applyColorMap", side_effect=spy_colormap):
                saved_path = d._save_heatmap(alert)

            assert saved_path is not None
            assert len(captured_uint8) == 1
            arr = captured_uint8[0]
            assert arr.dtype == np.uint8
            # nan -> 0, +inf -> 255, -inf -> 0, -0.5 -> 0, 0.5 -> 127, 1.8 -> 255
            assert arr[0, 0] == 0
            assert arr[0, 1] == 255
            assert arr[0, 2] == 0
            assert arr[1, 0] == 0
            assert arr[1, 1] == 127
            assert arr[1, 2] == 255
        finally:
            d.close()
            db.close()

    def test_webhook_sends_idempotency_key_and_checks_circuit_breaker_in_worker(
        self, tmp_path,
    ) -> None:
        db = Database(database_url=f"sqlite:///{tmp_path / 'wh.db'}")
        db.initialize()
        config = AlertConfig(
            webhook=WebhookConfig(enabled=True, url="http://localhost:9999/alerts"),
            circuit_breaker_threshold=1,
            circuit_breaker_timeout=60.0,
        )
        d = AlertDispatcher(config=config, database=db, alerts_dir=tmp_path / "alerts")
        try:
            mock_client = MagicMock()
            ok_resp = MagicMock()
            ok_resp.raise_for_status = MagicMock()
            mock_client.post.return_value = ok_resp
            d._http_client = mock_client

            d.dispatch(_make_alert("ALT-IDEMP-1"))
            deadline = time.monotonic() + 3.0
            while mock_client.post.call_count < 1 and time.monotonic() < deadline:
                time.sleep(0.02)

            assert mock_client.post.call_count == 1
            headers = mock_client.post.call_args.kwargs["headers"]
            assert headers["Idempotency-Key"] == "ALT-IDEMP-1"

            # Now simulate CB opening while items are already queued in _webhook_queue:
            # worker must check allow_request() before sending dequeued payloads.
            mock_client.post.reset_mock()
            d._circuit_breaker.record_failure()
            assert d._circuit_breaker.allow_request() is False

            d._webhook_queue.put_nowait({"alert_id": "ALT-BLOCKED-IN-WORKER"})
            deadline = time.monotonic() + 2.0
            while not d._webhook_queue.empty() and time.monotonic() < deadline:
                time.sleep(0.02)
            time.sleep(0.05)

            mock_client.post.assert_not_called()
        finally:
            d.close()
            db.close()


# ---------------------------------------------------------------------------
# Bug 9: ProjectileIncidents & MultiFrameDecisions Dropped-Frame Tolerance
# ---------------------------------------------------------------------------


class TestDroppedFrameContinuityFix:
    @staticmethod
    def _proj(uid: str, x: float, *, single: bool = False) -> dict:
        pts = [
            {"t": i / 30.0, "x": x + i * 80.0, "y": 250.0}
            for i in ([0] if single else [-2, -1, 0])
        ]
        return {
            "id": uid,
            "type": "projectile",
            "camera_id": "cam",
            "zone_id": "z",
            "severity": "high",
            "objects": [{"class_name": "fast_projectile", "trajectory_points": pts}],
        }

    @staticmethod
    def _static(uid: str, *, level: str = "medium", track: int = 1) -> dict:
        box = [20, 10, 60, 60]
        return {
            "id": uid,
            "type": "persistent_change",
            "camera_id": "cam",
            "zone_id": "z",
            "severity": level,
            "boxes": [box],
            "objects": [
                {
                    "class_name": "static_foreign",
                    "track_id": track,
                    "bbox": box,
                    "persistence_seconds": 5.0,
                    "independent_visual_alert_eligible": True,
                    "object_safety_alert_contributed": False,
                }
            ],
        }

    def test_projectile_incidents_tolerate_1_frame_drop_for_single_and_3pt(self) -> None:
        merger = ProjectileIncidents()
        a = self._proj("a", 400)
        assert merger.group([a], frame=10, timestamp=10 / 30, shape=(1080, 1920)) == ([a], [])

        # Frame 11 dropped; frame 12 arrives (dt = 2/30s <= 0.5s) as single continuation.
        b = self._proj("b", 400 + 2 * 80, single=True)
        kept, links = merger.group([b], frame=12, timestamp=12 / 30, shape=(1080, 1920))
        assert kept == []
        assert len(links) == 1
        assert links[0]["first_id"] == "a"
        assert links[0]["reason"] == "single_continuation"

    def test_multiframe_decisions_tolerate_1_frame_drop_and_preserve_upgrade(self) -> None:
        engine = MultiFrameDecisions()
        a = self._static("a", level="medium")
        assert reports(
            engine.step([a], frame=10, timestamp=10 / 30, shape=(1080, 1920), stream="cam")
        ) == [a]

        # Frame 11 dropped; frame 12 escalates severity to HIGH -> upgrade linked to "a".
        b = self._static("b", level="high")
        out = engine.step([b], frame=12, timestamp=12 / 30, shape=(1080, 1920), stream="cam")
        assert len(out) == 1
        assert out[0]["action"] == "upgrade"
        assert out[0]["event_id"] == "a"
        assert out[0]["first_frame"] == 10

        # Non-monotonic frame (frame <= previous) still resets!
        c = self._static("c", level="high")
        out_rewind = engine.step(
            [c], frame=12, timestamp=13 / 30, shape=(1080, 1920), stream="cam",
        )
        assert out_rewind[0]["action"] == "open"
        assert out_rewind[0]["event_id"] == "c"
