"""Multi-channel alert dispatcher.

Routes graded alerts to multiple destinations: database persistence,
webhook (HTTP POST), and WebSocket push. Each channel operates independently
so a failure in one channel doesn't block others.

Webhook dispatch runs in a background thread to avoid blocking the
camera processing thread during HTTP timeouts.
"""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue
from typing import Callable

import cv2
import numpy as np
import structlog

from argus.alerts.grader import Alert
from argus.config.schema import AlertConfig, AudioAlertConfig
from argus.core.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from argus.core.error_channel import (
    SEVERITY_CRITICAL,
    SEVERITY_ERROR,
    get_error_channel,
)
from argus.storage.database import Database

logger = structlog.get_logger()

_DB_RETRY_BACKOFFS: tuple[float, ...] = (0.05, 0.15)


class _CircuitBreakerOpenError(Exception):
    """Internal signal that a worker skipped delivery because the CB is open."""


class AlertDispatcher:
    """Dispatches alerts to all configured channels.

    Channels:
    - Database: Always active, persists all alerts to SQLite
    - Webhook: HTTP POST to configured URL (e.g., plant DCS), runs in background thread
    - WebSocket: Real-time dashboard push

    Each alert's snapshot and heatmap are saved to disk before
    dispatching to ensure the images are available for review.
    """

    def __init__(
        self,
        config: AlertConfig,
        database: Database,
        alerts_dir: str | Path = "data/alerts",
        on_alert: Callable[..., bool | None] | None = None,
        audio_config: AudioAlertConfig | None = None,
    ):
        self._config = config
        self._db = database
        self._alerts_dir = Path(alerts_dir)
        self._on_alert_ws = on_alert
        self._audio_config = audio_config or AudioAlertConfig()
        self._alerts_dir.mkdir(parents=True, exist_ok=True)
        self._config_lock = threading.Lock()
        self._http_client = None
        self._http_client_timeout: float | None = None
        self._shutdown = threading.Event()
        self._outbox_lock = threading.Lock()
        # M3: Cache disk space check to avoid frequent syscalls
        self._disk_space_ok: bool = True
        self._disk_space_checked_at: float | None = None

        # DET-009: Circuit breaker for webhook dispatch
        cb_config = CircuitBreakerConfig(
            failure_threshold=config.circuit_breaker_threshold,
            recovery_timeout_seconds=config.circuit_breaker_timeout,
            fallback_file=self._alerts_dir / "circuit_breaker_state.json",
        )
        self._circuit_breaker = CircuitBreaker(cb_config)

        # HIGH-13: Non-daemon threads so queued alerts are not discarded on shutdown
        # Background database dispatch thread — keeps DB writes off the pipeline thread
        self._db_queue: Queue = Queue(maxsize=200)
        self._db_thread = threading.Thread(
            target=self._db_worker,
            name="argus-db",
            daemon=False,
        )
        self._db_thread.start()

        # Background webhook dispatch thread
        self._webhook_queue: Queue = Queue(maxsize=100)
        self._webhook_thread: threading.Thread | None = None
        if self._config.webhook.enabled:
            self.ensure_webhook_worker()

    def ensure_webhook_worker(self) -> bool:
        """Start the webhook worker thread on demand if webhook dispatch is enabled."""
        with self._config_lock:
            if self._shutdown.is_set() or not self._config.webhook.enabled:
                return False
            if self._webhook_thread is None or not self._webhook_thread.is_alive():
                self._webhook_thread = threading.Thread(
                    target=self._webhook_worker,
                    name="argus-webhook",
                    daemon=False,
                )
                self._webhook_thread.start()
            return True

    def update_config(
        self,
        alert_config: AlertConfig,
        audio_config: AudioAlertConfig | None = None,
    ) -> None:
        """Hot-update AlertConfig (and optional AudioAlertConfig) on the live dispatcher.

        Starts the webhook worker thread immediately if webhook dispatch was
        enabled at runtime, and resets the cached HTTP client when timeout changes.
        """
        old_client = None
        with self._config_lock:
            old_timeout = getattr(getattr(self._config, "webhook", None), "timeout", None)
            self._config = alert_config
            if audio_config is not None:
                self._audio_config = audio_config
            new_timeout = getattr(getattr(alert_config, "webhook", None), "timeout", None)
            if self._http_client is not None and (
                old_timeout != new_timeout
                or (
                    self._http_client_timeout is not None
                    and self._http_client_timeout != new_timeout
                )
            ):
                old_client = self._http_client
                self._http_client = None
                self._http_client_timeout = None

        if old_client is not None:
            try:
                old_client.close()
            except Exception:
                logger.debug("dispatcher.http_client_close_failed", exc_info=True)

        if self._config.webhook.enabled:
            self.ensure_webhook_worker()

    def update_audio_config(self, audio_config: AudioAlertConfig | None) -> None:
        """Hot-update per-severity audio alert configuration."""
        with self._config_lock:
            self._audio_config = audio_config or AudioAlertConfig()

    @staticmethod
    def _alert_to_dict(
        alert: Alert,
        snapshot_path: str | None = None,
        heatmap_path: str | None = None,
        evidence_unavailable: bool = False,
    ) -> dict:
        """Convert an alert to a dict payload for dispatch channels."""
        detection_type = getattr(alert.detection_type, "value", alert.detection_type)
        payload = {
            "alert_id": alert.alert_id,
            "timestamp": datetime.fromtimestamp(alert.timestamp, tz=timezone.utc).isoformat(),
            "camera_id": alert.camera_id,
            "zone_id": alert.zone_id,
            "severity": alert.severity.value,
            "anomaly_score": round(alert.anomaly_score, 4),
            "frame_number": alert.frame_number,
            "detection_type": detection_type,
            "detected_objects": alert.detected_objects,
            "evidence_summary": getattr(alert, "evidence_summary", "") or None,
            "evidence_json": getattr(alert, "evidence_json", None) or None,
            "suppression_reason": getattr(alert, "suppression_reason", None),
            "corroborated": alert.corroborated,
            "handling_policy": alert.handling_policy,
            "event_group_count": alert.event_group_count,
        }
        recording = getattr(alert, "_solidified_recording", None)
        has_recording = getattr(alert, "_has_recording", None)
        replay_ready = getattr(alert, "_replay_ready", None)
        unavailable_reason = getattr(alert, "_recording_unavailable_reason", None)
        recording_status = getattr(alert, "_recording_status", None)
        if recording_status is None and recording is not None:
            status = getattr(recording, "status", None)
            recording_status = getattr(status, "value", status)
        if has_recording is None:
            # Legacy/direct dispatch callers attach the successfully persisted
            # recording without the newer availability flags.  Preserve an
            # explicit False from the pipeline while retaining that fallback.
            has_recording = recording is not None or bool(replay_ready)
        if replay_ready is None:
            replay_ready = bool(has_recording)
        payload["has_recording"] = bool(has_recording)
        payload["replay_ready"] = bool(replay_ready)
        payload["recording_status"] = recording_status
        payload["recording_unavailable_reason"] = unavailable_reason
        if snapshot_path is not None:
            payload["snapshot_path"] = snapshot_path
        if heatmap_path is not None:
            payload["heatmap_path"] = heatmap_path
        if evidence_unavailable:
            payload["evidence_unavailable"] = True
        # Optional fields — only include when set to keep payload lean
        if alert.correlation_partner is not None:
            payload["correlation_partner"] = alert.correlation_partner
        if alert.model_version_id is not None:
            payload["model_version_id"] = alert.model_version_id
        if alert.classification_label is not None:
            payload["classification_label"] = alert.classification_label
        if alert.classification_confidence is not None:
            payload["classification_confidence"] = round(alert.classification_confidence, 4)
        if alert.severity_adjusted_by_classifier:
            payload["severity_adjusted_by_classifier"] = True
        if alert.segmentation_count > 0:
            payload["segmentation_count"] = alert.segmentation_count
            payload["segmentation_total_area_px"] = alert.segmentation_total_area_px
            payload["segmentation_objects"] = alert.segmentation_objects
        if alert.event_group_id is not None:
            payload["event_group_id"] = alert.event_group_id
        if alert.speed_ms is not None:
            payload["speed_ms"] = alert.speed_ms
        if alert.speed_px_per_sec is not None:
            payload["speed_px_per_sec"] = alert.speed_px_per_sec
        if alert.trajectory_model is not None:
            payload["trajectory_model"] = alert.trajectory_model
        if getattr(alert, "category", None):
            payload["category"] = alert.category
        if alert.origin_x_mm is not None:
            payload["origin_x_mm"] = alert.origin_x_mm
        if alert.origin_y_mm is not None:
            payload["origin_y_mm"] = alert.origin_y_mm
        if alert.origin_z_mm is not None:
            payload["origin_z_mm"] = alert.origin_z_mm
        if alert.landing_x_mm is not None:
            payload["landing_x_mm"] = alert.landing_x_mm
        if alert.landing_y_mm is not None:
            payload["landing_y_mm"] = alert.landing_y_mm
        if alert.landing_z_mm is not None:
            payload["landing_z_mm"] = alert.landing_z_mm
        trajectories_json = getattr(alert, "trajectories_json", None)
        if trajectories_json:
            import json as _json
            try:
                payload["trajectories"] = _json.loads(trajectories_json)
            except Exception:
                pass
        if alert.trajectory_points:
            payload["trajectory_points"] = [
                {"t": round(t, 4), "x": round(x, 1), "y": round(y, 1)}
                for t, x, y in alert.trajectory_points
            ]
        return payload

    def set_websocket_broadcaster(
        self,
        broadcaster: Callable[..., bool | None] | None,
    ) -> None:
        """Wire (or rewire) the WebSocket broadcaster after construction.

        The dispatcher is built before the dashboard FastAPI app — and thus
        before ``ws_manager`` exists — so production code constructs the
        dispatcher with ``on_alert=None`` and calls this setter once the app
        is up. Without this hookup alerts are never pushed to the dashboard
        in real time (P1 audit finding 2026-05).
        """
        self._on_alert_ws = broadcaster
        if broadcaster is not None:
            try:
                self._drain_alert_outbox()
            except Exception as exc:
                logger.warning(
                    "dispatch.outbox_drain_failed",
                    context="set_websocket_broadcaster",
                    error=str(exc),
                )

    def dispatch(self, alert: Alert) -> None:
        """Send an alert to all configured channels."""
        evidence_unavailable = bool(getattr(alert, "_recording_evidence_unavailable", False))

        # Check disk space before writing images
        if not self._check_disk_space():
            logger.error(
                "dispatch.disk_full",
                alert_id=alert.alert_id,
                msg="Disk space critically low, skipping image save",
            )
            snapshot_path = None
            heatmap_path = None
            evidence_unavailable = True
        else:
            snapshot_path = self._save_snapshot(alert)
            heatmap_path = self._save_heatmap(alert)
            if alert.snapshot is not None and snapshot_path is None:
                evidence_unavailable = True
            if alert.heatmap is not None and heatmap_path is None:
                evidence_unavailable = True

        # Channel 1: Database (non-blocking, queued to background thread)
        db_data = {
            "alert": alert,
            "snapshot_path": snapshot_path,
            "heatmap_path": heatmap_path,
            "evidence_unavailable": evidence_unavailable,
        }
        try:
            self._db_queue.put_nowait(db_data)
        except Exception:
            logger.error(
                "dispatch.db_queue_full",
                alert_id=alert.alert_id,
                msg="Alert DB persistence lost — queue overflow, attempting sync fallback",
            )
            # Fallback: synchronous write so the alert is never silently lost.
            # 这里必须用 *_strict 版本 —— 普通 _dispatch_database 在写库失败时
            # 会吞异常(因为后台 worker 线程不能因为单条告警挂掉),但 fallback
            # 路径如果再静默吃掉就真的丢告警了。所以这里要求把异常上抛,让
            # 调用方(或上层 except)能感知到 alert 真的没落到任何持久层。
            try:
                self._dispatch_database_strict(
                    alert,
                    snapshot_path,
                    heatmap_path,
                    evidence_unavailable,
                )
            except Exception as exc:
                logger.error(
                    "dispatch.fallback_db_failed",
                    alert_id=alert.alert_id,
                    camera_id=alert.camera_id,
                    severity=alert.severity.value,
                    error_type=type(exc).__name__,
                    error=str(exc),
                    msg="Alert dropped: queue overflow + fallback failed",
                )
                get_error_channel().emit(
                    severity=SEVERITY_CRITICAL,
                    source="dispatcher",
                    code="db_overflow_fallback_failed",
                    message=(
                        f"告警丢失:DB 队列溢出且同步回退也失败 "
                        f"(alert_id={alert.alert_id})"
                    ),
                    context={
                        "alert_id": alert.alert_id,
                        "camera_id": alert.camera_id,
                        "severity": alert.severity.value,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
                # 同步 fallback 又挂了,告警实际上已经丢了。把溢出事件落到
                # _record_dispatch_failure(目前是日志兜底;若以后接入了 metrics
                # 模块,会自动打 counter)。
                self._record_dispatch_failure(alert, "db_queue_overflow_and_fallback_failed")
                raise RuntimeError(
                    f"Alert dropped: queue overflow + fallback failed "
                    f"(alert_id={alert.alert_id}, original={exc!s})"
                ) from exc

        # Channel 2: Webhook (non-blocking, queued to background thread, with circuit breaker DET-009)
        if self._config.webhook.enabled:
            self.ensure_webhook_worker()
            if self._circuit_breaker.can_request():
                payload = self._alert_to_dict(
                    alert, snapshot_path, heatmap_path, evidence_unavailable,
                )
                try:
                    self._webhook_queue.put_nowait(payload)
                except Exception:
                    logger.error(
                        "dispatch.webhook_queue_full",
                        alert_id=alert.alert_id,
                        msg="Alert webhook delivery lost — queue overflow",
                    )
                    # P6: Persist overflow event so no alert is silently lost
                    self._record_dispatch_failure(alert, "webhook_queue_overflow")
            else:
                logger.warning(
                    "dispatch.circuit_open",
                    alert_id=alert.alert_id,
                    msg="Circuit breaker open, webhook skipped",
                )

        # WebSocket + audio are intentionally emitted by
        # _dispatch_database_strict *after* the alert transaction commits.
        # This guarantees a client can fetch details immediately after a
        # created event without racing the background DB queue.

        dispatch_latency_ms = (time.time() - alert.timestamp) * 1000
        logger.info(
            "alert.dispatched",
            alert_id=alert.alert_id,
            severity=alert.severity.value,
            camera_id=alert.camera_id,
            score=round(alert.anomaly_score, 3),
            latency_ms=round(dispatch_latency_ms, 1),
        )

    def _dispatch_database(
        self,
        alert: Alert,
        snapshot_path: str | None,
        heatmap_path: str | None,
        evidence_unavailable: bool = False,
    ) -> None:
        """Persist alert to database (worker-safe; retries transient DB errors).

        后台 _db_worker 线程会循环调用本方法。遇到短暂 SQLite 锁或瞬时 DB 错误时
        做有界重试（最多 3 次，退避 0.05s / 0.15s），全部失败后再吞掉异常以防
        worker 线程退出。如果调用方需要在写失败时感知到失败（例如同步 fallback 路径），
        应改用 ``_dispatch_database_strict``。
        """
        max_attempts = len(_DB_RETRY_BACKOFFS) + 1
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                self._dispatch_database_strict(
                    alert,
                    snapshot_path,
                    heatmap_path,
                    evidence_unavailable,
                )
                return
            except Exception as e:
                last_exc = e
                if attempt < max_attempts:
                    delay = _DB_RETRY_BACKOFFS[attempt - 1]
                    logger.warning(
                        "dispatch.db_retry",
                        alert_id=alert.alert_id,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        backoff_seconds=delay,
                        error=str(e),
                    )
                    time.sleep(delay)

        assert last_exc is not None
        logger.error(
            "dispatch.db_failed",
            alert_id=alert.alert_id,
            error=str(last_exc),
            attempts=max_attempts,
        )
        get_error_channel().emit(
            severity=SEVERITY_ERROR,
            source="dispatcher",
            code="db_failed",
            message=f"后台 worker 写库失败 (alert_id={alert.alert_id})",
            context={
                "alert_id": alert.alert_id,
                "camera_id": alert.camera_id,
                "severity": alert.severity.value,
                "error_type": type(last_exc).__name__,
                "error": str(last_exc),
                "attempts": max_attempts,
            },
        )

    def _dispatch_database_strict(
        self,
        alert: Alert,
        snapshot_path: str | None,
        heatmap_path: str | None,
        evidence_unavailable: bool = False,
    ) -> None:
        """Persist alert to database; raises on failure.

        给 dispatch() 的同步 fallback 路径用 —— 那条路径已经因为 queue
        溢出走到了"最后一根稻草",再吞错就真丢告警了。
        """
        # Only forward segmentation fields when the segmenter actually
        # produced objects — keeps the DB column NULL for alerts where
        # the segmenter is off or returned an empty result.
        seg_count = getattr(alert, "segmentation_count", 0)
        seg_total_area = getattr(alert, "segmentation_total_area_px", 0)
        seg_objects = getattr(alert, "segmentation_objects", None)
        has_segmentation = bool(seg_count)
        import json as _json

        traj_json = None
        if alert.trajectory_points:
            traj_json = _json.dumps(
                [{"t": round(t, 4), "x": round(x, 1), "y": round(y, 1)}
                 for t, x, y in alert.trajectory_points]
            )

        payload = self._alert_to_dict(
            alert,
            snapshot_path,
            heatmap_path,
            evidence_unavailable,
        )
        payload.setdefault("workflow_status", "new")
        payload.setdefault("acknowledged", False)
        payload.setdefault("false_positive", False)
        event_id = str(uuid.uuid4())

        self._db.save_alert(
            alert_id=alert.alert_id,
            timestamp=datetime.fromtimestamp(alert.timestamp, tz=timezone.utc),
            camera_id=alert.camera_id,
            zone_id=alert.zone_id,
            severity=alert.severity.value,
            anomaly_score=alert.anomaly_score,
            snapshot_path=snapshot_path,
            heatmap_path=heatmap_path,
            detection_type=getattr(
                getattr(alert, "detection_type", None),
                "value",
                getattr(alert, "detection_type", None),
            ),
            evidence_summary=getattr(alert, "evidence_summary", None),
            evidence_json=getattr(alert, "evidence_json", None),
            suppression_reason=getattr(alert, "suppression_reason", None),
            event_group_id=getattr(alert, "event_group_id", None),
            event_group_count=getattr(alert, "event_group_count", 1),
            speed_ms=alert.speed_ms,
            speed_px_per_sec=alert.speed_px_per_sec,
            trajectory_model=alert.trajectory_model,
            origin_x_mm=alert.origin_x_mm,
            origin_y_mm=alert.origin_y_mm,
            origin_z_mm=alert.origin_z_mm,
            landing_x_mm=alert.landing_x_mm,
            landing_y_mm=alert.landing_y_mm,
            landing_z_mm=alert.landing_z_mm,
            trajectories_json=getattr(alert, "trajectories_json", None),
            classification_label=alert.classification_label,
            classification_confidence=alert.classification_confidence,
            corroborated=getattr(alert, "corroborated", None),
            correlation_partner=getattr(alert, "correlation_partner", None),
            segmentation_count=seg_count if has_segmentation else None,
            segmentation_total_area_px=seg_total_area if has_segmentation else None,
            segmentation_objects=seg_objects if has_segmentation else None,
            category=getattr(alert, "category", None),
            severity_adjusted_by_classifier=getattr(alert, "severity_adjusted_by_classifier", None),
            trajectory_points=traj_json,
            model_version_id=getattr(alert, "model_version_id", None),
            outbox_event={
                "event_id": event_id,
                "topic": "alerts",
                "event_type": "created",
                "resource_id": alert.alert_id,
                "payload": {
                    "type": "created",
                    "resource_id": alert.alert_id,
                    **payload,
                },
            },
        )
        try:
            self._drain_alert_outbox()
        except Exception as exc:
            # The alert + outbox row are already committed; do not re-raise and
            # cause a duplicate save_alert() retry. The next worker tick will
            # replay pending outbox rows.
            logger.warning(
                "dispatch.outbox_drain_failed",
                alert_id=alert.alert_id,
                error=str(exc),
            )

    def _publish_persisted_alert(
        self,
        alert: Alert,
        snapshot_path: str | None,
        heatmap_path: str | None,
        evidence_unavailable: bool,
    ) -> None:
        """Compatibility hook: committed events are now replayed from outbox."""
        self._drain_alert_outbox()

    @staticmethod
    def _broadcaster_accepts_metadata(broadcaster: Callable[..., object]) -> bool:
        """Return whether a callback supports the versioned WS keyword fields."""
        import inspect

        try:
            parameters = inspect.signature(broadcaster).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            or parameter.name == "event_id"
            for parameter in parameters
        )

    def _drain_alert_outbox(self, limit: int = 100) -> int:
        """Publish committed alert events in order and retain failures."""
        with self._outbox_lock:
            broadcaster = self._on_alert_ws
            if broadcaster is None:
                return 0

            delivered = 0
            supports_metadata = self._broadcaster_accepts_metadata(broadcaster)
            for event in self._db.get_pending_outbox_events(limit=limit):
                item = event.to_dict()
                payload = item["payload"]
                try:
                    if supports_metadata:
                        accepted = broadcaster(
                            item["topic"],
                            payload,
                            event_type=item["event_type"],
                            resource_id=item["resource_id"],
                            event_id=item["event_id"],
                            occurred_at=item["created_at"],
                        )
                    else:
                        # Test doubles and legacy integrations can remain two-arg;
                        # preserve the durable id inside data for observability.
                        accepted = broadcaster(
                            item["topic"],
                            {"outbox_event_id": item["event_id"], **payload},
                        )
                    if accepted is False:
                        raise RuntimeError("websocket broadcaster did not accept event")
                    if not self._db.mark_outbox_published(item["event_id"]):
                        raise RuntimeError("outbox event disappeared before acknowledgement")
                    delivered += 1
                except Exception as exc:
                    try:
                        self._db.mark_outbox_failed(item["event_id"], str(exc))
                    except Exception as mark_exc:
                        logger.warning(
                            "dispatch.outbox_mark_failed_error",
                            event_id=item["event_id"],
                            resource_id=item["resource_id"],
                            error=str(mark_exc),
                        )
                    logger.warning(
                        "dispatch.outbox_delivery_failed",
                        event_id=item["event_id"],
                        resource_id=item["resource_id"],
                        error=str(exc),
                    )
                    # Preserve transaction order. A later retry will continue from
                    # this event instead of showing clients a newer state first.
                    break

                if item["topic"] == "alerts" and item["event_type"] == "created":
                    self._publish_audio_alert(payload)
            return delivered

    def _publish_audio_alert(self, payload: dict) -> None:
        """Publish the non-durable audio hint after the alert event is accepted."""
        if self._on_alert_ws is None:
            return
        try:
            severity = str(payload.get("severity", ""))
            with self._config_lock:
                audio_config = self._audio_config
            sev_audio = getattr(audio_config, severity, None)
            if sev_audio is not None and not getattr(sev_audio, "enabled", True):
                return
            audio_msg = {
                "type": "audio_alert",
                "severity": payload["severity"],
                "alert_id": payload["alert_id"],
                "camera_id": payload["camera_id"],
            }
            if sev_audio is not None:
                audio_msg["sound"] = sev_audio.sound
                audio_msg["voice_template"] = sev_audio.voice_template
            self._on_alert_ws("audio_alert", audio_msg)
        except Exception as exc:
            logger.warning(
                "dispatch.audio_alert_failed",
                alert_id=payload.get("alert_id"),
                error=str(exc),
            )

    def _dispatch_with_retry(
        self,
        queue: Queue,
        send_fn: Callable[[dict], None],
        channel: str,
        max_retries: int = 3,
    ) -> None:
        """Shared retry loop for background dispatch workers.

        Polls the queue, retries each payload up to max_retries with
        exponential backoff, and logs dropped payloads at ERROR level.

        On shutdown, performs a best-effort drain of any remaining queued
        payloads (single attempt each, no backoff) so the process can exit
        without dropping items that were already queued before shutdown.
        """
        pending_on_shutdown: dict | None = None
        while not self._shutdown.is_set():
            try:
                data = queue.get(timeout=5.0)
            except Empty:
                continue

            backoff = 1.0
            for attempt in range(1, max_retries + 1):
                if self._shutdown.is_set():
                    pending_on_shutdown = data
                    break
                try:
                    send_fn(data)
                    logger.debug(
                        f"dispatch.{channel}_ok",
                        alert_id=data.get("alert_id"),
                    )
                    break
                except _CircuitBreakerOpenError:
                    break
                except Exception as e:
                    if attempt >= max_retries:
                        logger.error(
                            f"dispatch.{channel}_dropped",
                            alert_id=data.get("alert_id"),
                            error=str(e),
                            attempts=attempt,
                        )
                    else:
                        logger.warning(
                            f"dispatch.{channel}_retry",
                            alert_id=data.get("alert_id"),
                            error=str(e),
                            attempt=attempt,
                        )
                        if self._shutdown.wait(timeout=min(backoff, 30.0)):
                            pending_on_shutdown = data
                            break
                        backoff = min(backoff * 2, 30.0)

        # Drain phase: single attempt per item, no retry/backoff. The DB
        # already has the alert (dispatch_database ran before queueing), so
        # losing a webhook here is a delivery failure — not an audit loss.
        drained = 0
        failed = 0
        while True:
            if pending_on_shutdown is not None:
                data = pending_on_shutdown
                pending_on_shutdown = None
            else:
                try:
                    data = queue.get_nowait()
                except Empty:
                    break
            try:
                send_fn(data)
                drained += 1
            except _CircuitBreakerOpenError:
                logger.warning(
                    f"dispatch.{channel}_dropped_on_shutdown",
                    alert_id=data.get("alert_id"),
                    reason="circuit_open",
                )
                continue
            except Exception as e:
                failed += 1
                logger.error(
                    f"dispatch.{channel}_dropped_on_shutdown",
                    alert_id=data.get("alert_id"),
                    error=str(e),
                )
        if drained or failed:
            logger.info(
                f"{channel}_worker.drain_complete",
                drained=drained,
                failed=failed,
            )

    def _db_worker(self) -> None:
        """Background thread that persists alerts to the database.

        After shutdown is signalled, drains any remaining items in the
        queue before exiting so buffered alerts are written to the DB
        rather than silently dropped.
        """
        logger.info("db_worker.started")
        try:
            self._drain_alert_outbox()
        except Exception as exc:
            logger.warning(
                "dispatch.outbox_drain_failed",
                context="db_worker_startup",
                error=str(exc),
            )
        while not self._shutdown.is_set():
            try:
                data = self._db_queue.get(timeout=1.0)
            except Empty:
                try:
                    self._drain_alert_outbox()
                except Exception as exc:
                    logger.warning(
                        "dispatch.outbox_drain_failed",
                        context="db_worker_poll",
                        error=str(exc),
                    )
                continue
            try:
                self._dispatch_database(
                    data["alert"],
                    data["snapshot_path"],
                    data["heatmap_path"],
                    data.get("evidence_unavailable", False),
                )
            finally:
                self._db_queue.task_done()

        # Drain remaining items. _dispatch_database swallows its own exceptions
        # (see its try/except), so failures here are logged, not raised.
        drained = 0
        while True:
            try:
                data = self._db_queue.get_nowait()
            except Empty:
                break
            try:
                self._dispatch_database(
                    data["alert"],
                    data["snapshot_path"],
                    data["heatmap_path"],
                    data.get("evidence_unavailable", False),
                )
            finally:
                self._db_queue.task_done()
            drained += 1
        if drained:
            logger.info("db_worker.drain_complete", drained=drained)

    def _webhook_worker(self) -> None:
        """Background thread that sends webhook HTTP POST requests."""
        logger.info("webhook_worker.started", url=self._config.webhook.url)

        def send(payload: dict) -> None:
            old_client = None
            with self._config_lock:
                webhook_cfg = self._config.webhook
                if not webhook_cfg.enabled or not webhook_cfg.url:
                    return
                if not self._circuit_breaker.allow_request():
                    logger.warning(
                        "dispatch.circuit_open_in_worker",
                        alert_id=payload.get("alert_id"),
                        msg="Circuit breaker open in webhook worker, skipping delivery",
                    )
                    raise _CircuitBreakerOpenError()
                url = webhook_cfg.url
                timeout = webhook_cfg.timeout
                if self._http_client is None or (
                    self._http_client_timeout is not None
                    and self._http_client_timeout != timeout
                ):
                    old_client = self._http_client
                    import httpx
                    self._http_client = httpx.Client(timeout=timeout)
                    self._http_client_timeout = timeout
                client = self._http_client
            if old_client is not None:
                try:
                    old_client.close()
                except Exception:
                    logger.debug("dispatcher.http_client_close_failed", exc_info=True)
            headers: dict[str, str] = {}
            alert_id = payload.get("alert_id")
            if alert_id:
                headers["Idempotency-Key"] = str(alert_id)
            response = client.post(
                url,
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            self._circuit_breaker.record_success()

        def send_with_cb(payload: dict) -> None:
            try:
                send(payload)
            except _CircuitBreakerOpenError:
                raise
            except Exception:
                self._circuit_breaker.record_failure()
                raise

        self._dispatch_with_retry(self._webhook_queue, send_with_cb, "webhook")

    def _record_dispatch_failure(self, alert: Alert, reason: str) -> None:
        """Log dispatch failure so no alert is silently lost.

        The alert is already persisted to DB by _dispatch_database() before
        queue submission. This records the delivery failure for review.
        """
        logger.error(
            "dispatch.delivery_lost",
            alert_id=alert.alert_id,
            camera_id=alert.camera_id,
            severity=alert.severity.value,
            reason=reason,
            msg=f"ALERT DELIVERY FAILED: {alert.alert_id} — {reason}",
        )

    def _save_snapshot(self, alert: Alert) -> str | None:
        """Save the alert snapshot frame to disk with anomaly region annotations (DET-007)."""
        if alert.snapshot is None:
            return None

        try:
            date_dir = self._alerts_dir / _date_folder(alert.timestamp) / alert.camera_id
            date_dir.mkdir(parents=True, exist_ok=True)

            # DET-007: Annotate snapshot with red rectangles around anomaly regions
            annotated = self._annotate_snapshot(
                alert.snapshot, alert.heatmap, alert.anomaly_score
            )

            filename = f"{alert.alert_id}_snapshot.jpg"
            path = date_dir / filename
            ok = cv2.imwrite(str(path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                logger.error(
                    "dispatch.snapshot_write_failed",
                    alert_id=alert.alert_id,
                    path=str(path),
                )
                return None
            return str(path)
        except Exception as e:
            logger.error("dispatch.snapshot_save_failed", error=str(e))
            return None

    @staticmethod
    def _annotate_snapshot(
        frame: np.ndarray,
        heatmap: np.ndarray | None,
        score: float,
    ) -> np.ndarray:
        """Draw red rectangles around anomaly regions with score labels (DET-007)."""
        annotated = frame.copy()
        if heatmap is None or heatmap.size == 0:
            return annotated

        from argus.core.anomaly_postprocess import AnomalyMapProcessor

        h, w = frame.shape[:2]
        clean_heatmap = np.nan_to_num(
            np.asarray(heatmap, dtype=np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        )
        heatmap_resized = cv2.resize(clean_heatmap, (w, h))

        processor = AnomalyMapProcessor(min_contour_area=100)
        regions = processor.extract_regions(heatmap_resized, threshold=0.5)

        for r in regions:
            cv2.rectangle(annotated, (r.x, r.y), (r.x + r.width, r.y + r.height), (0, 0, 255), 2)
            label = f"{score:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(annotated, (r.x, r.y - th - 6), (r.x + tw + 4, r.y), (0, 0, 255), -1)
            cv2.putText(
                annotated, label, (r.x + 2, r.y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
            )

        return annotated

    def _save_heatmap(self, alert: Alert) -> str | None:
        """Save the anomaly heatmap to disk as a colored overlay."""
        if alert.heatmap is None:
            return None

        try:
            date_dir = self._alerts_dir / _date_folder(alert.timestamp) / alert.camera_id
            date_dir.mkdir(parents=True, exist_ok=True)

            # Sanitize and clip normalized heatmap (0-1) to prevent NaN/Inf/wraparound
            clean_heatmap = np.clip(
                np.nan_to_num(alert.heatmap, nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            )
            heatmap_uint8 = (clean_heatmap * 255).astype(np.uint8)
            colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

            filename = f"{alert.alert_id}_heatmap.jpg"
            path = date_dir / filename
            ok = cv2.imwrite(str(path), colored, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                logger.error(
                    "dispatch.heatmap_write_failed",
                    alert_id=alert.alert_id,
                    path=str(path),
                )
                return None
            return str(path)
        except Exception as e:
            logger.error("dispatch.heatmap_save_failed", error=str(e))
            return None

    def _check_disk_space(self, min_free_mb: int = 500) -> bool:
        """Check if enough disk space is available for alert images.

        Returns True if at least min_free_mb megabytes are available.
        Results are cached for 30 seconds to avoid frequent syscalls.
        """
        import shutil

        now = time.monotonic()
        if (
            self._disk_space_checked_at is not None
            and now - self._disk_space_checked_at < 30.0
        ):
            return self._disk_space_ok

        try:
            usage = shutil.disk_usage(self._alerts_dir)
            free_mb = usage.free / (1024 * 1024)
            self._disk_space_ok = free_mb >= min_free_mb
            self._disk_space_checked_at = now
            if not self._disk_space_ok:
                logger.warning(
                    "dispatch.low_disk_space",
                    free_mb=round(free_mb, 1),
                    threshold_mb=min_free_mb,
                    path=str(self._alerts_dir),
                )
            return self._disk_space_ok
        except OSError as e:
            logger.error("dispatch.disk_check_failed", error=str(e))
            return False  # Fail-closed: skip image save if check fails (DB record still written)

    def flush_db_queue(self, timeout: float = 5.0) -> None:
        """Block until the DB dispatch queue is fully processed. Used for testing."""
        deadline = time.monotonic() + timeout
        with self._db_queue.all_tasks_done:
            while self._db_queue.unfinished_tasks > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._db_queue.all_tasks_done.wait(timeout=remaining)

    def get_circuit_breaker_status(self) -> dict:
        """Get circuit breaker status for dashboard display (DET-009)."""
        return self._circuit_breaker.get_status()

    def close(self) -> None:
        """Clean up resources, draining queues before shutdown (HIGH-13).

        Signals shutdown, then waits for worker threads to drain their queues.
        Non-daemon threads ensure this method is always reached before process exit.
        """
        logger.info(
            "dispatcher.closing",
            db_pending=self._db_queue.qsize(),
            webhook_pending=self._webhook_queue.qsize(),
        )
        self._shutdown.set()

        # Wait for threads to finish processing remaining items
        if self._db_thread.is_alive():
            self._db_thread.join(timeout=10.0)
            if self._db_thread.is_alive():
                logger.warning("dispatcher.db_drain_timeout")
        if self._webhook_thread and self._webhook_thread.is_alive():
            self._webhook_thread.join(timeout=10.0)
            if self._webhook_thread.is_alive():
                logger.warning("dispatcher.webhook_drain_timeout")

        # Log any items still in queues after drain
        remaining_db = self._db_queue.qsize()
        remaining_webhook = self._webhook_queue.qsize()
        if remaining_db > 0 or remaining_webhook > 0:
            logger.error(
                "dispatcher.alerts_lost_on_shutdown",
                db_remaining=remaining_db,
                webhook_remaining=remaining_webhook,
            )

        if self._http_client:
            self._http_client.close()
        logger.info("dispatcher.closed")


def _date_folder(timestamp: float) -> str:
    """Generate a date-based folder name from an epoch timestamp."""
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d")
