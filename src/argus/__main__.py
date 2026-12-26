"""CLI entry point for the Argus detection system."""

from __future__ import annotations

import argparse
import inspect
import ipaddress
import logging
import signal
import sys
import threading
import time
from pathlib import Path

import structlog

from argus.alerts.dispatcher import AlertDispatcher
from argus.alerts.grader import Alert
from argus.capture.manager import CameraManager
from argus.config.loader import load_config
from argus.core.event_bus import EventBus
from argus.core.health import HealthMonitor, runtime_detection_health
from argus.core.metrics import METRICS
from argus.core.scheduler import (
    TaskScheduler,
    create_backbone_retraining_task,
    create_maintenance_tasks,
    create_retraining_task,
)
from argus.dashboard.app import create_app
from argus.dashboard.tasks import TaskManager
from argus.runtime.logging_setup import (
    RESET as _RESET,
    SEVERITY_COLORS as _SEVERITY_COLORS,
    log_gpu_environment as _log_gpu_environment,
    setup_file_logging as _setup_file_logging,
)
from argus.runtime.dev_video import DEV_VIDEO_MOTIONS
from argus.runtime.training_job_wiring import (
    register_training_job_processing as _register_training_job_processing,
)
from argus.storage.audit import AuditLogger
from argus.storage.backup import BackupManager
from argus.storage.alert_recording import AlertRecordingStore
from argus.storage.database import Database
from argus.storage.inference_buffer import InferenceBuffer
from argus.storage.inference_store import InferenceRecordStore

logger = structlog.get_logger()


def _is_loopback_dashboard_host(host: str | None) -> bool:
    """Return True only for explicit local-only dashboard bind addresses."""
    value = (host or "").strip().lower()
    if value == "localhost":
        return True
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    try:
        return ipaddress.ip_address(value).is_loopback
    except ValueError:
        return False


def _dashboard_exposed_without_auth(config: object) -> bool:
    """Return whether Dashboard is externally reachable while auth is disabled."""
    dashboard = getattr(config, "dashboard", None)
    if dashboard is None:
        return False

    auth = getattr(config, "auth", None)
    auth_enabled = bool(getattr(auth, "enabled", False))
    host = getattr(dashboard, "host", "")
    return not auth_enabled and not _is_loopback_dashboard_host(str(host))


def _warn_if_dashboard_exposed_without_auth(config: object) -> None:
    """Log a non-blocking warning for unsafe production-facing auth config."""
    if not _dashboard_exposed_without_auth(config):
        return

    dashboard = getattr(config, "dashboard", None)
    logger.warning(
        "dashboard.auth_disabled_external_bind",
        host=getattr(dashboard, "host", ""),
        port=getattr(dashboard, "port", ""),
        msg=(
            "Dashboard is bound to a non-loopback address while auth is disabled; "
            "enable auth before external or production exposure."
        ),
    )


def _dashboard_thread_alive(dashboard_thread: threading.Thread | None) -> bool:
    """Return whether the dashboard server thread can still accept recovery actions."""
    return dashboard_thread is not None and dashboard_thread.is_alive()


def _stop_dashboard_training(app, server, dashboard_thread, *, timeout=10) -> bool:
    """Run lifespan shutdown before DB disposal; retry bounded training cleanup.

    A false result never asserts that a worker exited. Its durable execution
    remains subject to conservative orphan reconciliation on the next start.
    """
    if server is not None:
        server.should_exit = True
    if dashboard_thread is not None and dashboard_thread is not threading.current_thread():
        dashboard_thread.join(timeout=timeout)
    runtime = getattr(app.state, "task_training_runtime", None) if app is not None else None
    if runtime is not None:
        try:
            if runtime.close(timeout=5) is not True:
                logger.error("shutdown.task_training_cleanup_unconfirmed")
                return False
        except Exception:
            logger.error("shutdown.task_training_cleanup_failed", exc_info=True)
            return False
    if app is not None:
        from argus.runtime.task_training_resources import training_compute_exclusion_required
        if training_compute_exclusion_required(None, getattr(app.state, "database", None)):
            logger.error("shutdown.task_training_owner_unresolved")
            return False
    return not _dashboard_thread_alive(dashboard_thread)


def _should_continue_main_loop(
    running: bool,
    manager: CameraManager,
    dashboard_thread: threading.Thread | None,
) -> bool:
    """Keep the process alive while cameras run, or while Dashboard can recover them."""
    return running and (manager.is_running or _dashboard_thread_alive(dashboard_thread))


def _wire_dashboard_publishers(app: object | None, manager: CameraManager) -> None:
    """Wire degradation and error-channel WS publishers before cameras start.

    Because ``CameraManager.set_degradation_publisher()`` persists the
    publisher, wiring it before ``start_all()`` ensures startup model-load
    degradations and future camera restarts all emit to the dashboard banner.
    """
    if app is None:
        return
    ws_mgr = getattr(app.state, "ws_manager", None)
    if ws_mgr is None:
        return

    from argus.dashboard.degradation_bridge import publish_pipeline_degradation

    degradation_manager = getattr(app.state, "degradation_manager", None)

    def _publish_pipeline_degradation(topic: str, payload: dict) -> None:
        publish_pipeline_degradation(
            ws_mgr,
            degradation_manager,
            topic,
            payload,
        )

    failures = manager.set_degradation_publisher(_publish_pipeline_degradation)
    for cam_id, error in failures.items():
        logger.warning(
            "main.degradation_publisher_wire_failed",
            camera_id=cam_id,
            error=error,
        )

    try:
        from argus.core.error_channel import get_error_channel

        get_error_channel().set_publisher(ws_mgr.broadcast)
    except Exception as exc:
        logger.warning(
            "main.error_channel_wire_failed",
            error=str(exc),
        )


def _shutdown_subsystems(
    *,
    app=None,
    dashboard_server=None,
    dashboard_thread=None,
    scheduler=None,
    manager=None,
    go2rtc=None,
    recording_manager=None,
    retention_manager=None,
    record_store=None,
    inference_buffer=None,
    dispatcher=None,
    db=None,
    compute_ownership=None,
    startup_compute_owner=None,
) -> bool:
    """Clean up runtime subsystems in dependency-safe order.

    Stops ``manager.stop_all()`` BEFORE closing ``go2rtc`` so live pipelines do
    not storm reconnects while tearing down, closes ``go2rtc`` even under
    ``--no-dashboard`` (when ``app`` is ``None``), and flushes/stops all
    background workers before closing the database.
    """
    dashboard_clean = _stop_dashboard_training(app, dashboard_server, dashboard_thread)
    if not dashboard_clean:
        logger.error("shutdown.dashboard_cleanup_unconfirmed")

    if scheduler is not None:
        try:
            scheduler.stop()
        except Exception:
            logger.debug("shutdown.scheduler_stop_failed", exc_info=True)

    if manager is not None:
        try:
            manager.stop_all()
        except Exception:
            logger.error("shutdown.manager_stop_failed", exc_info=True)

    # Stop go2rtc AFTER cameras stop reading from it, including --no-dashboard.
    go2rtc_target = (
        getattr(app.state, "go2rtc", None) if app is not None else None
    ) or go2rtc
    if go2rtc_target is not None:
        try:
            go2rtc_target.close()
        except Exception:
            logger.debug("shutdown.go2rtc_close_failed", exc_info=True)

    if manager is not None:
        if dashboard_clean and not manager.close_compute_ownership():
            logger.info("shutdown.compute_ownership_retained")
    if (
        compute_ownership is not None
        and startup_compute_owner is not None
        and (manager is None or getattr(manager, "_compute_ownership", None) is None)
    ):
        try:
            compute_ownership.release(startup_compute_owner)
        except Exception:
            logger.debug("shutdown.compute_ownership_release_failed", exc_info=True)

    # Stop continuous recording AFTER cameras (no more frames to push)
    if recording_manager is not None:
        try:
            recording_manager.stop_all()
        except Exception:
            logger.debug("shutdown.recording_manager_stop_failed", exc_info=True)
    if retention_manager is not None:
        try:
            retention_manager.stop()
        except Exception:
            logger.debug("shutdown.retention_manager_stop_failed", exc_info=True)
    if record_store is not None:
        try:
            record_store.stop()
        except Exception:
            logger.debug("shutdown.record_store_stop_failed", exc_info=True)
    if inference_buffer is not None:
        try:
            inference_buffer.stop()  # flush remaining records before DB close
        except Exception:
            logger.debug("shutdown.inference_buffer_stop_failed", exc_info=True)
    if dispatcher is not None:
        try:
            dispatcher.close()
        except Exception:
            logger.debug("shutdown.dispatcher_close_failed", exc_info=True)
    if db is not None and dashboard_clean:
        try:
            db.close()
        except Exception:
            logger.debug("shutdown.db_close_failed", exc_info=True)
    return dashboard_clean


def _apply_dev_video_source(config, cameras, video_path: Path, motion: str = "settle"):
    """Switch selected cameras to a deterministic local file source."""

    if not cameras:
        return cameras

    from argus.runtime.dev_video import create_dev_video

    resolution = tuple(int(v) for v in cameras[0].resolution)
    width, height = resolution
    fps = max(1, int(round(float(cameras[0].fps_target or 10))))
    meta = create_dev_video(
        video_path,
        width=width,
        height=height,
        fps=fps,
        seconds=20,
        anomaly_start_s=6.0,
        motion=motion,
    )

    selected_ids = {camera.camera_id for camera in cameras}
    updated_by_id = {
        camera.camera_id: camera.model_copy(
            update={
                "source": str(video_path),
                "protocol": "file",
            },
        )
        for camera in cameras
    }
    config.cameras = [
        updated_by_id.get(camera.camera_id, camera)
        for camera in config.cameras
    ]
    if getattr(config, "dashboard", None) is not None:
        config.dashboard.go2rtc_enabled = False

    logger.info(
        "dev_video.enabled",
        path=str(video_path),
        cameras=sorted(selected_ids),
        width=meta["width"],
        height=meta["height"],
        fps=meta["fps"],
        frames=meta["frames"],
        motion=meta["motion"],
    )
    return [updated_by_id[camera.camera_id] for camera in cameras]


def main():
    parser = argparse.ArgumentParser(
        prog="argus",
        description="Argus - industrial facility foreign object visual detection system",
    )
    parser.add_argument(
        "--config", "-c",
        default="configs/default.yaml",
        help="Path to configuration YAML file",
    )
    parser.add_argument(
        "--camera",
        help="Run only the specified camera ID (default: all cameras)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Disable the web dashboard",
    )
    parser.add_argument(
        "--dev-video",
        action="store_true",
        help="Use a generated deterministic file camera for local development",
    )
    parser.add_argument(
        "--dev-video-path",
        type=Path,
        default=Path("data/dev/demo_camera.avi"),
        help="Path for --dev-video output (default: data/dev/demo_camera.avi)",
    )
    parser.add_argument(
        "--dev-video-motion",
        choices=DEV_VIDEO_MOTIONS,
        default="settle",
        help=(
            "Generated --dev-video pattern. Use stable for no-alert checks, "
            "book to simulate a book being placed on an empty table, or "
            "projectile to simulate a small fast fly-through object."
        ),
    )
    parser.add_argument(
        "--dev-fast-training",
        action="store_true",
        help="Use a deterministic no-ML trainer for local development smoke tests",
    )
    args = parser.parse_args()

    # Configure structured logging with file rotation
    log_level = logging.DEBUG if args.verbose else logging.INFO

    # Console output always enabled (cache_logger_on_first_use=False so
    # module-level loggers switch cleanly to stdlib+file routing once
    # _setup_file_logging() runs after config load).
    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.dev.ConsoleRenderer(colors=True),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        cache_logger_on_first_use=False,
    )

    # Load config
    try:
        config = load_config(args.config)
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    # Set up file logging with rotation (after config is loaded)
    _setup_file_logging(config, log_level)
    _warn_if_dashboard_exposed_without_auth(config)

    # Filter cameras if specified
    cameras = config.cameras
    if args.camera:
        cameras = [c for c in cameras if c.camera_id == args.camera]
        if not cameras:
            print(f"Error: Camera '{args.camera}' not found in config", file=sys.stderr)
            sys.exit(1)

    if not cameras:
        print("Error: No cameras configured", file=sys.stderr)
        sys.exit(1)

    if args.dev_video:
        try:
            cameras = _apply_dev_video_source(
                config,
                cameras,
                args.dev_video_path,
                args.dev_video_motion,
            )
        except Exception as exc:
            print(f"Error: Failed to prepare dev video source: {exc}", file=sys.stderr)
            sys.exit(1)

    # Claim before starting streams, executors or creating CUDA diagnostics.
    # A rejected second instance must not leave background services behind.
    from argus.runtime.compute_ownership import ComputeOwnership
    compute_ownership, startup_compute_owner = ComputeOwnership(), object()
    if not compute_ownership.acquire(startup_compute_owner):
        print("Error: another Argus instance owns local compute resources", file=sys.stderr)
        sys.exit(2)
    if config.task_training.enabled and args.no_dashboard:
        compute_ownership.release(startup_compute_owner)
        print("Error: validation task training requires the Dashboard-owned scheduler", file=sys.stderr)
        sys.exit(2)

    resources: dict[str, object] = {
        "compute_ownership": compute_ownership,
        "startup_compute_owner": startup_compute_owner,
    }
    health_ref: list[HealthMonitor] = []
    entered_main_loop = False
    try:
        entered_main_loop = _run_runtime(args, config, cameras, resources, health_ref)
    finally:
        _shutdown_subsystems(**resources)
        if entered_main_loop and health_ref:
            h = health_ref[0].get_health()
            print("\nSession summary:")
            print(f"  Uptime:    {h.uptime_seconds:.0f}s")
            print(f"  Cameras:   {len(h.cameras)}")
            print(f"  Alerts:    {h.total_alerts}")
            for cam in h.cameras:
                print(
                    f"  {cam.camera_id}: {cam.frames_captured} frames, "
                    f"{cam.avg_latency_ms:.1f}ms avg"
                )


def _run_runtime(args, config, cameras, resources: dict[str, object], health_ref: list[HealthMonitor]) -> bool:
    compute_ownership = resources["compute_ownership"]
    startup_compute_owner = resources["startup_compute_owner"]

    METRICS.ensure_initialized()
    METRICS.app_info.info({"version": "0.2.0", "node_id": config.node_id})

    event_bus = EventBus()

    # Initialize subsystems
    db = Database(database_url=config.storage.database_url)
    db.initialize()
    resources["db"] = db
    from argus.runtime.task_training_resources import training_compute_exclusion_required
    training_maintenance = training_compute_exclusion_required(config, db)
    if training_maintenance and args.no_dashboard:
        print("Error: unresolved training ownership requires Dashboard reconciliation", file=sys.stderr)
        sys.exit(2)

    # Create default admin user if no users exist
    if db.user_count() == 0:
        from argus.dashboard.auth import hash_password
        db.create_user("admin", hash_password("admin"), "admin", "管理员")
        logger.info("auth.default_user_created", username="admin", msg="Default admin user created (password: admin)")

    # Write-behind buffer for batched inference record DB persistence
    inference_buffer = InferenceBuffer(database=db, flush_seconds=60, max_size=1000)
    inference_buffer.start()
    resources["inference_buffer"] = inference_buffer

    # Training/baseline singletons — shared by TrainingJobExecutor (queued
    # jobs triggered via the dashboard), FeedbackManager, Dashboard routes,
    # and create_retraining_task (scheduled retraining loop).  Wiring one
    # shared BaselineLifecycle unconditionally (including --no-dashboard)
    # enforces Active-baseline immutability and audit trails everywhere.
    from argus.anomaly.baseline import BaselineManager
    from argus.anomaly.baseline_lifecycle import BaselineLifecycle
    from argus.anomaly.trainer import ModelTrainer

    audit_log = AuditLogger(database=db)
    baseline_lifecycle = BaselineLifecycle(db, audit=audit_log)
    baseline_manager = BaselineManager(
        baselines_dir=config.storage.baselines_dir,
        lifecycle=baseline_lifecycle,
    )
    trainer_cls = ModelTrainer
    if args.dev_fast_training:
        from argus.runtime.dev_training import DevFastModelTrainer

        trainer_cls = DevFastModelTrainer
        logger.info("dev_fast_training.enabled")
    trainer_kwargs: dict[str, object] = {
        "baseline_manager": baseline_manager,
        "models_dir": config.storage.models_dir,
        "exports_dir": config.storage.exports_dir,
    }
    if "lifecycle" in inspect.signature(trainer_cls.__init__).parameters:
        trainer_kwargs["lifecycle"] = baseline_lifecycle
    model_trainer = trainer_cls(**trainer_kwargs)

    health = HealthMonitor()
    health_ref.append(health)

    dispatcher = AlertDispatcher(
        config=config.alerts,
        database=db,
        alerts_dir=config.storage.alerts_dir,
        audio_config=getattr(config.dashboard, "audio_alerts", None),
    )
    resources["dispatcher"] = dispatcher
    from argus.alerts.feedback import FeedbackManager
    from argus.config.schema import FeedbackConfig

    feedback_cfg = getattr(config, "feedback", None) or FeedbackConfig()
    feedback_kwargs: dict[str, object] = {
        "database": db,
        "baselines_dir": str(config.storage.baselines_dir),
        "alerts_dir": str(config.storage.alerts_dir),
        "config": feedback_cfg,
    }
    if "lifecycle" in inspect.signature(FeedbackManager.__init__).parameters:
        feedback_kwargs["lifecycle"] = baseline_lifecycle
    feedback_manager = FeedbackManager(**feedback_kwargs)

    def on_alert(alert: Alert):
        # Console output
        color = _SEVERITY_COLORS.get(alert.severity, "")
        print(
            f"{color}[ALERT] {alert.alert_id} | "
            f"{alert.severity.value.upper():6s} | "
            f"Camera: {alert.camera_id} | "
            f"Zone: {alert.zone_id} | "
            f"Score: {alert.anomaly_score:.3f}"
            f"{_RESET}"
        )
        # Persist and dispatch
        dispatcher.dispatch(alert)
        health.record_alert()

    # 5.2: InferenceRecord persistence for audit trail
    record_store = InferenceRecordStore(
        base_dir=config.storage.inference_records_dir,
    )
    record_store.start()
    resources["record_store"] = record_store

    recordings_dir = str(Path(config.storage.alerts_dir).parent / "recordings")
    # Get video encoding config from first camera's ring_buffer config
    _rb_cfg = config.cameras[0].ring_buffer if config.cameras else None
    alert_recording_store = AlertRecordingStore(
        archive_dir=recordings_dir,
        video_crf=_rb_cfg.video_crf if _rb_cfg else 23,
        video_preset=_rb_cfg.video_preset if _rb_cfg else "veryfast",
    )

    # Repair recordings with broken PTS timestamps in background
    def _bg_repair():
        try:
            repaired = alert_recording_store.repair_all()
            if repaired > 0:
                logger.info("startup.recordings_repaired", count=repaired)
        except Exception:
            logger.warning("startup.recording_repair_failed", exc_info=True)

    threading.Thread(target=_bg_repair, name="recording-repair", daemon=True).start()

    # ── go2rtc frame-source redirection (Frigate-style architecture) ──
    # USB cameras are exclusive devices — only one process can open them.
    # We let go2rtc own the USB device and re-stream via RTSP so the
    # pipeline reads from go2rtc instead of opening the device directly.
    # This also gives the browser WebRTC/MSE playback without MJPEG fallback.
    _go2rtc = None
    _stream_registry = None
    _camera_orchestrator = None
    dashboard_cfg = getattr(config, "dashboard", None)
    if dashboard_cfg and dashboard_cfg.go2rtc_enabled:
        from argus.streaming.go2rtc_manager import Go2RTCManager
        from argus.streaming.stream_registry import StreamRegistry

        _go2rtc = Go2RTCManager(
            api_port=dashboard_cfg.go2rtc_api_port,
            rtsp_port=dashboard_cfg.go2rtc_rtsp_port,
            webrtc_port=dashboard_cfg.go2rtc_webrtc_port,
            webrtc_listen_host=dashboard_cfg.go2rtc_webrtc_listen_host,
            binary_path=dashboard_cfg.go2rtc_binary,
            config_dir=dashboard_cfg.go2rtc_config_dir,
            replace_stale_process=dashboard_cfg.go2rtc_replace_stale_process,
        )
        _stream_registry = StreamRegistry(_go2rtc)
        setattr(_go2rtc, "_stream_registry", _stream_registry)
        try:
            _stream_registry.reconcile(cameras)
            resources["go2rtc"] = _go2rtc
        except Exception as exc:
            logger.warning("go2rtc.start_failed", error=str(exc))
            try:
                _go2rtc.close()
            except Exception:
                logger.debug("go2rtc.start_cleanup_failed", exc_info=True)
            _go2rtc = None
            _stream_registry = None
            if any(getattr(camera, "protocol", None) == "usb" for camera in cameras):
                raise RuntimeError(
                    "go2rtc is required for configured USB cameras; refusing "
                    "to compete for the device through direct capture"
                ) from exc

    def _resolve_camera_source(cam_config):
        usb_camera = getattr(cam_config, "protocol", None) == "usb"
        if _go2rtc is None or not _go2rtc.running:
            if usb_camera:
                raise RuntimeError(
                    "USB camera requires the owned go2rtc capture path"
                )
            return cam_config
        try:
            if _camera_orchestrator is not None:
                return _camera_orchestrator.runtime_camera_config(cam_config)
            if _stream_registry is None:
                return cam_config
            resolution = _stream_registry.ensure_registered(
                cam_config,
                start_if_needed=False,
            )
        except Exception as exc:
            logger.warning(
                "go2rtc.runtime_source_resolve_failed",
                camera_id=getattr(cam_config, "camera_id", None),
                error=str(exc),
            )
            if usb_camera:
                raise RuntimeError(
                    "USB runtime source resolution failed closed"
                ) from exc
            return cam_config
        if resolution is None:
            if usb_camera:
                raise RuntimeError("USB camera has no go2rtc source resolution")
            return cam_config
        if usb_camera and getattr(resolution, "go2rtc_managed", False) is not True:
            raise RuntimeError("USB camera go2rtc registration is not active")
        return _stream_registry.runtime_camera_config(cam_config, resolution)

    # Active learning sampler — subscribes to FrameAnalyzed events and
    # pushes high-uncertainty frames to the labeling queue for operators.
    from argus.core.active_learning import ActiveLearningSampler, ActiveLearningConfig
    active_learning_sampler = ActiveLearningSampler(
        config=ActiveLearningConfig(enabled=True),
        event_bus=event_bus,
        database=db,
    )
    # Attach sampler to event_bus so pipeline can buffer frames for saving
    event_bus._active_sampler = active_learning_sampler  # type: ignore[attr-defined]

    # External sensor fusion — shared between CameraManager (for grader)
    # and create_app (for HTTP API). Build it here so both sides point at
    # the same in-memory store.
    from argus.sensors.fusion import SensorFusion, SensorFusionHead
    fusion_cfg = getattr(config, "sensor_fusion", None)
    sensor_fusion = SensorFusion(
        enabled=bool(getattr(fusion_cfg, "enabled", False)),
        default_valid_for_s=float(getattr(fusion_cfg, "default_valid_for_s", 60.0)),
        head=SensorFusionHead.from_config(fusion_cfg),
    )

    # Start camera manager with all cameras
    manager = CameraManager(
        cameras=cameras,
        alert_config=config.alerts,
        on_alert=on_alert,
        cross_camera_config=config.cross_camera,
        segmenter_config=config.segmenter,
        classifier_config=config.classifier,
        physics_config=config.physics,
        imaging_config=config.imaging,
        health_monitor=health,
        audit_logger=audit_log,
        record_store=record_store,
        database=db,
        alert_recording_store=alert_recording_store,
        event_bus=event_bus,
        sensor_fusion=sensor_fusion,
        inference_buffer=inference_buffer,
        source_resolver=_resolve_camera_source if _go2rtc is not None else None,
        baselines_dir=config.storage.baselines_dir,
    )
    if not compute_ownership.transfer(startup_compute_owner, manager):
        try:
            compute_ownership.release(startup_compute_owner)
        except Exception:
            logger.debug("startup.compute_ownership_release_failed", exc_info=True)
        raise RuntimeError("compute startup ownership could not be transferred")
    resources["manager"] = manager
    manager.enable_compute_ownership(compute_ownership, retain_until_exit=True)
    if not training_maintenance:
        # Only the compute owner may initialize CUDA for diagnostics. The
        # training control process must stay CUDA-inert before admission.
        _log_gpu_environment()
    if _stream_registry is not None:
        from argus.camera.orchestrator import CameraOrchestrator

        _camera_orchestrator = CameraOrchestrator(manager, _stream_registry)

    # Graceful shutdown
    running = True

    def signal_handler(sig, frame):
        nonlocal running
        running = False
        print("\nShutting down...")

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # M6: Continuous recording + retention (runs regardless of --no-dashboard
    # and honors the filtered `cameras` list from --camera).
    recording_manager = None
    retention_manager = None
    if config.continuous_recording.enabled:
        from argus.storage.continuous_recorder import ContinuousRecordingManager
        from argus.storage.retention import RetentionManager

        recording_manager = ContinuousRecordingManager(
            output_dir=config.continuous_recording.output_dir,
            segment_duration_hours=config.continuous_recording.segment_duration_hours,
            encoding_crf=config.continuous_recording.encoding_crf,
            encoding_preset=config.continuous_recording.encoding_preset,
            encoding_fps=config.continuous_recording.encoding_fps,
        )
        for cam_cfg in cameras:
            recording_manager.start_camera(cam_cfg.camera_id, cam_cfg.resolution)
        resources["recording_manager"] = recording_manager
        manager._continuous_recording_mgr = recording_manager
        logger.info("main.continuous_recording_started", cameras=len(cameras))

        retention_manager = RetentionManager(
            continuous_recording_dir=config.continuous_recording.output_dir,
            alert_recording_dir=Path(recordings_dir),
            local_retention_days=config.continuous_recording.local_retention_days,
            archive_enabled=config.continuous_recording.archive_enabled,
            archive_path=config.continuous_recording.archive_path,
            archive_retention_days=config.continuous_recording.archive_retention_days,
            cleanup_interval_hours=config.continuous_recording.cleanup_interval_hours,
            database=db,
        )
        retention_manager.start()
        resources["retention_manager"] = retention_manager
        logger.info("main.retention_manager_started")

    # Start dashboard in a background thread
    dashboard_thread = None
    dashboard_server = None
    app = None
    if not args.no_dashboard:
        task_mgr = TaskManager(max_concurrent=2)
        audit_logger = AuditLogger(database=db)
        backup_mgr = BackupManager(
            database_url=config.storage.database_url,
            backup_dir="data/backups",
            max_backups=10,
        )
        app = create_app(
            database=db,
            camera_manager=manager,
            health_monitor=health,
            alerts_dir=config.storage.alerts_dir,
            config=config,
            config_path=args.config,
            task_manager=task_mgr,
            go2rtc_instance=_go2rtc,
            stream_registry=_stream_registry,
            camera_orchestrator=_camera_orchestrator,
            sensor_fusion=sensor_fusion,
            baseline_manager=baseline_manager,
            model_trainer=model_trainer,
            alert_dispatcher=dispatcher,
        )
        resources["app"] = app
        app.state.audit_logger = audit_logger
        app.state.recording_store = alert_recording_store  # FR-033: shared with pipelines
        app.state.active_learning_sampler = active_learning_sampler
        app.state.inference_buffer = inference_buffer
        app.state.feedback_manager = feedback_manager
        baseline_lifecycle._audit = audit_logger
        app.state.baseline_lifecycle = baseline_lifecycle

        # Wire camera status changes → WebSocket broadcast so dashboard
        # updates immediately when cameras start/stop (not just on poll).
        ws_mgr = getattr(app.state, "ws_manager", None)
        if ws_mgr is not None:
            manager._on_status_change = ws_mgr.broadcast
            # P1 fix: same hookup for alert dispatch — without this the
            # dashboard never receives real-time alert pushes (only poll).
            dispatcher.set_websocket_broadcaster(ws_mgr.broadcast)
        app.state.backup_manager = backup_mgr
        app.state.recording_manager = recording_manager
        app.state.retention_manager = retention_manager

        import uvicorn
        dashboard_server = uvicorn.Server(uvicorn.Config(
            app, host=config.dashboard.host, port=config.dashboard.port,
            log_level="warning",
        ))
        resources["dashboard_server"] = dashboard_server

        def run_dashboard():
            dashboard_server.run()

        dashboard_thread = threading.Thread(target=run_dashboard, name="argus-dashboard", daemon=True)
        dashboard_thread.start()
        resources["dashboard_thread"] = dashboard_thread
        logger.info(
            "dashboard.started",
            url=f"http://localhost:{config.dashboard.port}",
        )

    # Start scheduler for maintenance tasks
    scheduler = TaskScheduler()
    scheduler.start()
    resources["scheduler"] = scheduler
    create_maintenance_tasks(
        scheduler,
        database=db,
        health_monitor=health,
        alerts_dir=config.storage.alerts_dir,
        inference_records_dir=config.storage.inference_records_dir,
    )
    _register_training_job_processing(
        scheduler,
        config=config,
        database=db,
        baseline_manager=baseline_manager,
        model_trainer=model_trainer,
        camera_manager=manager,
        interval_seconds=2.0 if args.dev_fast_training else 60.0,
    )

    # Scheduled retraining (C4 + A4: active learning loop)
    if config.retraining.enabled and not training_maintenance:
        from argus.storage.model_registry import ModelRegistry

        model_reg = ModelRegistry(session_factory=db.get_session)
        create_retraining_task(
            scheduler=scheduler,
            config=config,
            camera_configs=cameras,
            trainer=model_trainer,
            model_registry=model_reg,
            baseline_manager=baseline_manager,
            feedback_manager=feedback_manager,
            baseline_lifecycle=baseline_lifecycle,
            database=db,
        )
        create_backbone_retraining_task(
            scheduler=scheduler,
            config=config,
            database=db,
        )

    # Scheduled automatic backup every 6 hours
    if not args.no_dashboard:
        def _scheduled_backup():
            try:
                result = backup_mgr.create_backup(include_models=False)
                logger.info("backup.scheduled_ok", size_mb=result.get("size_mb"), duration=result.get("duration_seconds"))
            except Exception as e:
                logger.error("backup.scheduled_failed", error=str(e))

        scheduler.add_interval_task("auto_backup", _scheduled_backup, hours=6)

    # Wire degradation and error-channel WS publishers BEFORE start_all() so
    # startup model-load fallbacks and future restarts are captured.
    _wire_dashboard_publishers(app, manager)

    # Start cameras
    logger.info("argus.starting", cameras=len(cameras))
    if training_maintenance:
        # App construction latched compute exclusion before the scheduler
        # started. Preview/recording sources remain independent of legacy.
        if manager.enter_training_maintenance() is not True:
            logger.error("main.training_maintenance_not_ready")
            started = []
        else:
            started = [camera.camera_id for camera in cameras if manager.start_source(camera.camera_id)]
    else:
        started = manager.start_all()

    if not started:
        if args.no_dashboard:
            print("Error: No cameras could be started", file=sys.stderr)
            sys.exit(1)
        logger.error(
            "argus.no_cameras_started",
            configured=len(cameras),
            msg="Dashboard remains online so operators can fix camera configuration",
        )
        print(
            "Warning: No cameras could be started; Dashboard remains online for recovery",
            file=sys.stderr,
        )

    logger.info("argus.running", cameras=len(started), msg="Press Ctrl+C to stop")

    _go2rtc_check_counter = 0

    while _should_continue_main_loop(running, manager, dashboard_thread):
        time.sleep(1.0)

        # Update health and Prometheus metrics for each camera
        camera_statuses = manager.get_status()
        health.retain_cameras(status.camera_id for status in camera_statuses)
        for status in camera_statuses:
            try:
                runtime_health = runtime_detection_health(
                    manager.get_scene_guard_status(status.camera_id),
                    manager.get_model_statuses_snapshot(status.camera_id),
                    pipeline_mode=manager.get_pipeline_mode(status.camera_id),
                )
            except Exception:
                logger.debug(
                    "health.runtime_snapshot_failed",
                    camera_id=status.camera_id,
                    exc_info=True,
                )
                runtime_health = runtime_detection_health(None, [])
            health.update_camera(
                camera_id=status.camera_id,
                connected=status.connected,
                frames_captured=status.stats.frames_captured if status.stats else 0,
                avg_latency_ms=status.stats.avg_latency_ms if status.stats else 0,
                **runtime_health,
            )
            METRICS.camera_status.labels(camera_id=status.camera_id).set(
                1.0 if status.connected else 0.0,
            )

        # Check go2rtc health every 10 seconds and auto-restart if crashed
        _go2rtc_check_counter += 1
        if _go2rtc is not None and _go2rtc_check_counter % 10 == 0:
            if not _go2rtc.running:
                logger.error("go2rtc.crashed", msg="Process died, attempting restart")
                try:
                    if _camera_orchestrator is not None:
                        resolutions = _camera_orchestrator.reconcile_streams()
                    elif _stream_registry is not None:
                        resolutions = _stream_registry.reconcile(cameras)
                    else:
                        from argus.streaming.go2rtc_manager import register_go2rtc_streams

                        resolutions = register_go2rtc_streams(_go2rtc, cameras)
                    logger.info(
                        "go2rtc.auto_restarted",
                        streams=len(resolutions),
                    )
                except Exception as e:
                    logger.error("go2rtc.restart_failed", error=str(e))

        # Periodic status in verbose mode
        if args.verbose:
            h = health.get_health()
            connected = sum(1 for c in h.cameras if c.connected)
            logger.info(
                "health",
                status=h.status.value,
                cameras=f"{connected}/{len(h.cameras)}",
                alerts=h.total_alerts,
                uptime=f"{h.uptime_seconds:.0f}s",
            )
    return True


if __name__ == "__main__":
    main()
