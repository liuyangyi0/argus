"""Periodic task scheduler for baseline refresh and model retraining.

Uses APScheduler to run maintenance tasks on configurable intervals:
- Baseline refresh: Capture new normal images from cameras
- Model retraining: Retrain anomaly models with latest baselines
- Stale camera check: Alert on cameras not producing frames
- Database cleanup: Remove old alert records
- Disk space monitoring: Warn when storage is running low
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

from argus.storage.models import TrainingJobRecord, TrainingJobStatus, TrainingJobType, TrainingTriggerType

if TYPE_CHECKING:
    from argus.core.health import HealthMonitor
    from argus.storage.database import Database

logger = structlog.get_logger()

_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _extract_last_image_count(models: list) -> int:
    """Read image_count (or train_count + val_count) from the newest model record."""
    if not models:
        return 0
    raw_params = getattr(models[0], "training_params", None)
    if not isinstance(raw_params, str):
        return 0
    try:
        previous_params = json.loads(raw_params)
    except (ValueError, TypeError):
        return 0
    if not isinstance(previous_params, dict):
        return 0
    recorded_count = previous_params.get("image_count")
    if type(recorded_count) is int:
        return recorded_count
    return sum(
        count
        for key in ("train_count", "val_count")
        if type(count := previous_params.get(key)) is int
    )


def _ensure_utc(dt: datetime) -> datetime:
    """Normalize naive SQLite datetimes to UTC before comparison/subtraction."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class TaskScheduler:
    """Manages periodic maintenance tasks.

    Tasks are lightweight wrappers that can be registered and run
    on configurable intervals. Uses APScheduler if available,
    otherwise falls back to a simple threading.Timer approach.
    """

    def __init__(self):
        self._scheduler = None
        self._tasks: dict[str, dict] = {}

    def start(self) -> None:
        """Start the scheduler."""
        try:
            from apscheduler.schedulers.background import BackgroundScheduler

            self._scheduler = BackgroundScheduler()
            self._scheduler.start()
            logger.info("scheduler.started", backend="apscheduler")
        except ImportError:
            logger.warning("scheduler.apscheduler_not_available", msg="Scheduler disabled")

    def stop(self) -> None:
        """Stop the scheduler."""
        if self._scheduler:
            self._scheduler.shutdown(wait=False)
            logger.info("scheduler.stopped")

    def add_interval_task(
        self,
        task_id: str,
        func: callable,
        hours: float = 0,
        minutes: float = 0,
        seconds: float = 0,
    ) -> None:
        """Add a task that runs at fixed intervals."""
        if not self._scheduler:
            return

        kwargs = {}
        if hours:
            kwargs["hours"] = hours
        if minutes:
            kwargs["minutes"] = minutes
        if seconds:
            kwargs["seconds"] = seconds

        self._scheduler.add_job(
            func,
            trigger="interval",
            id=task_id,
            **kwargs,
            replace_existing=True,
        )
        self._tasks[task_id] = {"type": "interval", **kwargs}
        logger.info("scheduler.task_added", task_id=task_id, **kwargs)

    def remove_task(self, task_id: str) -> None:
        """Remove a scheduled task."""
        if self._scheduler:
            try:
                self._scheduler.remove_job(task_id)
            except Exception as e:
                logger.warning("scheduler.remove_failed", task_id=task_id, error=str(e))
        self._tasks.pop(task_id, None)


def create_maintenance_tasks(
    scheduler: TaskScheduler,
    database: Database | None = None,
    health_monitor: HealthMonitor | None = None,
    alerts_dir: str | Path = "data/alerts",
    retention_days: int = 90,
    inference_records_dir: str | Path = "data/inference_records",
    inference_retention_days: int = 7,
) -> None:
    """Register standard maintenance tasks."""
    alerts_path = Path(alerts_dir)
    inference_path = Path(inference_records_dir)

    # Check for stale cameras every 30 seconds
    if health_monitor:
        def check_stale():
            stale = health_monitor.check_stale_cameras(max_stale_seconds=60.0)
            if stale:
                logger.warning("maintenance.stale_cameras", cameras=stale)

        scheduler.add_interval_task("check_stale_cameras", check_stale, seconds=30)

    # Clean old alerts every 6 hours
    if database:
        def cleanup_alerts():
            try:
                count, image_paths, recording_paths = _delete_old_alerts_with_recording_paths(
                    database,
                    days=retention_days,
                )
                if count > 0:
                    # Delete image files from disk
                    deleted_files = 0
                    for img_path in image_paths:
                        try:
                            p = Path(img_path)
                            if p.exists():
                                p.unlink()
                                deleted_files += 1
                        except OSError as e:
                            logger.warning(
                                "maintenance.file_delete_failed",
                                path=img_path,
                                error=str(e),
                            )

                    deleted_recording_dirs = _delete_recording_paths(recording_paths)

                    # Remove empty date directories
                    _cleanup_empty_dirs(alerts_path)

                    logger.info(
                        "maintenance.cleanup_complete",
                        alerts_deleted=count,
                        files_deleted=deleted_files,
                        recording_dirs_deleted=deleted_recording_dirs,
                        retention_days=retention_days,
                    )
                else:
                    logger.debug("maintenance.cleanup_nothing", retention_days=retention_days)
            except Exception as e:
                logger.error("maintenance.cleanup_failed", error=str(e))

        scheduler.add_interval_task("cleanup_alerts", cleanup_alerts, hours=6)

        def cleanup_inference_records():
            """Clean inference records from both DB and disk.

            Historical bug: this task only cleaned DB rows, never touched
            the date-partitioned directories under inference_records_dir,
            so at 30fps they grew unbounded until the partition hit 100%
            and inference_store.write_failed started firing. Now we also
            prune old date directories (``YYYY-MM-DD`` naming).
            """
            try:
                count = database.delete_old_inference_records(days=inference_retention_days)
                if count > 0:
                    logger.info(
                        "maintenance.inference_cleaned",
                        deleted=count,
                        retention_days=inference_retention_days,
                    )
            except Exception as e:
                logger.error("maintenance.inference_cleanup_failed", error=str(e))

            # Prune old date directories from disk
            if inference_path.is_dir():
                cutoff = (
                    datetime.now(timezone.utc) - timedelta(days=inference_retention_days)
                ).strftime("%Y-%m-%d")
                removed_dirs = 0
                freed_bytes = 0
                for date_dir in inference_path.iterdir():
                    if not date_dir.is_dir() or not _DATE_DIR_RE.match(date_dir.name):
                        continue
                    if date_dir.name >= cutoff:
                        continue
                    try:
                        size = sum(f.stat().st_size for f in date_dir.rglob("*") if f.is_file())
                        shutil.rmtree(date_dir, ignore_errors=True)
                        freed_bytes += size
                        removed_dirs += 1
                    except OSError as e:
                        logger.warning(
                            "maintenance.inference_dir_delete_failed",
                            path=str(date_dir),
                            error=str(e),
                        )
                if removed_dirs > 0:
                    logger.info(
                        "maintenance.inference_dirs_cleaned",
                        dirs=removed_dirs,
                        freed_mb=round(freed_bytes / (1024 * 1024), 1),
                        cutoff=cutoff,
                    )

        scheduler.add_interval_task("cleanup_inference", cleanup_inference_records, hours=6)

    # Monitor disk space every 5 minutes
    def check_disk_space():
        try:
            probe_path = alerts_path.resolve()
            while not probe_path.exists() and probe_path != probe_path.parent:
                probe_path = probe_path.parent
            usage = shutil.disk_usage(probe_path)
            free_mb = usage.free / (1024 * 1024)
            used_pct = (usage.used / usage.total) * 100
            if free_mb < 1000:  # Less than 1GB
                logger.error(
                    "maintenance.disk_critical",
                    free_mb=round(free_mb, 1),
                    used_pct=round(used_pct, 1),
                    path=str(alerts_path),
                )
            elif free_mb < 5000:  # Less than 5GB
                logger.warning(
                    "maintenance.disk_low",
                    free_mb=round(free_mb, 1),
                    used_pct=round(used_pct, 1),
                    path=str(alerts_path),
                )
        except OSError as e:
            logger.error("maintenance.disk_check_failed", error=str(e))

    scheduler.add_interval_task("check_disk_space", check_disk_space, minutes=5)


_GRADE_RANK = {"A": 4, "B": 3, "C": 2, "F": 1}


def create_job_processing_task(
    scheduler: TaskScheduler,
    job_executor,
    *,
    interval_seconds: float = 60.0,
) -> None:
    """Register a periodic task that processes queued training jobs.

    Jobs must be confirmed by a human before they enter 'queued' status.
    This task picks up queued jobs and executes them.
    """
    def _process_jobs():
        try:
            processed = job_executor.process_queued_jobs()
            if processed > 0:
                logger.info("scheduler.jobs_processed", count=processed)
        except Exception as e:
            logger.error("scheduler.job_processing_failed", error=str(e))

    scheduler.add_interval_task("process_training_jobs", _process_jobs, seconds=interval_seconds)
    logger.info("scheduler.job_processing_registered")


def create_backbone_retraining_task(
    scheduler: TaskScheduler,
    config,
    database,
) -> None:
    """Register periodic backbone retraining check.

    Creates a pending TrainingJob when the backbone is due for retraining.
    Does NOT auto-execute — requires human confirmation.
    """
    retrain_cfg = config.retraining
    if not retrain_cfg.enabled:
        return

    interval_days = retrain_cfg.backbone_retrain_interval_days

    def _backbone_check():
        try:
            active_backbone = database.get_active_backbone()
            if active_backbone and active_backbone.created_at is not None:
                age_days = (
                    datetime.now(timezone.utc) - _ensure_utc(active_backbone.created_at)
                ).days
                if age_days < interval_days:
                    logger.debug(
                        "scheduler.backbone_not_due",
                        age_days=age_days,
                        interval=interval_days,
                    )
                    return

            existing = database.list_training_jobs(
                status=TrainingJobStatus.PENDING_CONFIRMATION.value,
                job_type=TrainingJobType.SSL_BACKBONE.value,
                limit=1,
            )
            if existing:
                return

            job_id = str(uuid.uuid4())[:12]
            record = TrainingJobRecord(
                job_id=job_id,
                job_type=TrainingJobType.SSL_BACKBONE.value,
                trigger_type=TrainingTriggerType.SCHEDULED.value,
                triggered_by="scheduler",
                confirmation_required=True,
                status=TrainingJobStatus.PENDING_CONFIRMATION.value,
                hyperparameters=json.dumps({
                    "backbone_type": retrain_cfg.backbone_type,
                    "epochs": 5,
                }),
            )
            database.save_training_job(record)
            logger.info(
                "scheduler.backbone_job_created",
                job_id=job_id,
                reason="backbone age exceeded interval",
            )

        except Exception as e:
            logger.error("scheduler.backbone_check_failed", error=str(e))

    scheduler.add_interval_task("backbone_retraining_check", _backbone_check, hours=24)
    logger.info(
        "scheduler.backbone_check_registered",
        interval_days=interval_days,
    )


def _resolve_dataset_selection_for_retrain(
    *,
    strategy: str,
    camera_id: str,
    zone_id: str,
    baseline_lifecycle,
    database,
    lookback_days: int | None,
):
    """Build a DatasetSelection for the requested ``dataset_strategy``.

    Returns ``None`` for ``current_only`` (legacy single-version path) or when
    a multi-version strategy is requested but the supporting infrastructure
    (lifecycle / database) is not wired in. Each unsupported case logs once
    so operators can see why their config did not take effect.
    """
    if strategy == "current_only":
        return None

    if baseline_lifecycle is None:
        logger.warning(
            "retraining.dataset_strategy_unwired",
            camera_id=camera_id,
            requested=strategy,
            reason="baseline_lifecycle not provided",
            fallback="current_only",
        )
        return None

    since: datetime | None = None
    if strategy == "since_last_train":
        if database is None:
            logger.warning(
                "retraining.dataset_strategy_unwired",
                camera_id=camera_id,
                requested=strategy,
                reason="database not provided",
                fallback="current_only",
            )
            return None
        try:
            records = database.get_training_history(camera_id=camera_id, limit=5)
        except AttributeError:
            # Older database stub without get_training_history — fail soft.
            logger.warning(
                "retraining.dataset_strategy_unwired",
                camera_id=camera_id,
                requested=strategy,
                reason="database.get_training_history missing",
                fallback="current_only",
            )
            return None
        last_complete = next(
            (r for r in records if (getattr(r, "status", "") or "").upper() == "COMPLETE"),
            None,
        )
        if last_complete is not None:
            raw_since = getattr(last_complete, "trained_at", None)
            if isinstance(raw_since, datetime):
                since = _ensure_utc(raw_since)
        # Optional lookback cap
        if lookback_days is not None and lookback_days > 0:
            cap = datetime.now(timezone.utc) - timedelta(days=lookback_days)
            if since is None or since < cap:
                since = cap
    elif strategy != "all_active":
        logger.warning(
            "retraining.dataset_strategy_unknown",
            camera_id=camera_id,
            requested=strategy,
            fallback="current_only",
        )
        return None

    eligible = baseline_lifecycle.get_eligible_versions(
        camera_id, zone_id, since=since,
    )
    if not eligible:
        logger.info(
            "retraining.dataset_strategy_no_eligible_versions",
            camera_id=camera_id,
            strategy=strategy,
            since=since.isoformat() if since else None,
        )
        return None

    from argus.anomaly.dataset_selection import (
        DatasetSelection,
        DatasetSelectionItem,
    )
    items = [
        DatasetSelectionItem(camera_id=camera_id, zone_id=zone_id, version=rec.version)
        for rec in eligible
    ]
    return DatasetSelection(items=items)


def create_retraining_task(
    scheduler: TaskScheduler,
    config,
    camera_configs: list,
    trainer,
    model_registry,
    baseline_manager,
    feedback_manager=None,
    baseline_lifecycle=None,
    database=None,
) -> None:
    """Register a scheduled retraining task that closes the active learning loop.

    For each camera, checks if enough new baseline images have been added
    (e.g. from false-positive feedback) and triggers retraining if threshold met.
    Optionally registers a high-quality candidate for operator release review.

    ``auto_deploy`` is retained as a compatibility configuration name, but the
    scheduler never activates or promotes a model.  Non-interactive release
    would bypass the evidence, approval, runtime-prepare and atomic-commit
    guarantees owned by ``ModelReleaseService``.

    The ``dataset_strategy`` config knob controls which baseline versions are
    fed into each retraining run:
    - ``current_only``: legacy single-version path (uses the active baseline).
    - ``all_active``: merge every VERIFIED + ACTIVE version for this
      camera/zone — requires ``baseline_lifecycle``.
    - ``since_last_train``: like ``all_active`` but only versions captured
      after the most recent successful TrainingRecord — requires both
      ``baseline_lifecycle`` and ``database``.
    """
    if not config.retraining.enabled:
        return

    from argus.anomaly.trainer import ModelTrainer

    if issubclass(type(trainer), ModelTrainer) and model_registry is not None:
        trainer.bind_model_registry(model_registry)

    retrain_cfg = config.retraining
    min_grade_rank = _GRADE_RANK.get(retrain_cfg.auto_deploy_min_grade, 3)

    def _retraining_check():
        for cam in camera_configs:
            camera_id = cam.camera_id
            try:
                current_count = baseline_manager.count_images(camera_id, "default")
                if current_count < retrain_cfg.min_new_baselines:
                    logger.debug(
                        "retraining.skip_insufficient",
                        camera_id=camera_id,
                        images=current_count,
                        required=retrain_cfg.min_new_baselines,
                    )
                    continue

                # Check last training record to see if images have grown
                models = model_registry.list_models(camera_id=camera_id)
                last_image_count = _extract_last_image_count(models)

                new_images = current_count - last_image_count
                if new_images < retrain_cfg.min_new_baselines:
                    logger.debug(
                        "retraining.skip_no_new",
                        camera_id=camera_id,
                        new_images=new_images,
                        required=retrain_cfg.min_new_baselines,
                    )
                    continue

                # 痛点 2: dataset_strategy decides which baseline versions feed
                # this retraining run. We resolve the selection (or None for
                # the legacy single-version path) and let trainer.train pick up
                # baseline_dir_override / image_count_override so the merge
                # is identical to a manual multi-version training job.
                strategy = getattr(retrain_cfg, "dataset_strategy", "current_only")
                selection = _resolve_dataset_selection_for_retrain(
                    strategy=strategy,
                    camera_id=camera_id,
                    zone_id="default",
                    baseline_lifecycle=baseline_lifecycle,
                    database=database,
                    lookback_days=getattr(retrain_cfg, "dataset_lookback_days", None),
                )

                logger.info(
                    "retraining.triggered",
                    camera_id=camera_id,
                    new_images=new_images,
                    total_images=current_count,
                    dataset_strategy=strategy,
                    selection_size=(len(selection.items) if selection else 0),
                )

                backend = getattr(cam.anomaly, "inference_backend", "auto")
                torch_backend = backend in {"torch-cuda", "torch-cpu"}
                train_kwargs = dict(
                    camera_id=camera_id,
                    zone_id="default",
                    model_type=cam.anomaly.model_type,
                    image_size=cam.anomaly.image_size[0]
                    if isinstance(cam.anomaly.image_size, (list, tuple))
                    else cam.anomaly.image_size,
                    export_format="torch" if torch_backend else "openvino",
                    quantization="fp32" if torch_backend else cam.anomaly.quantization,
                    anomaly_config=cam.anomaly,
                )

                if selection is not None and selection.items:
                    # Multi-version path: merge versions into a tmp dir via the
                    # same _DatasetMerger used by the manual training UI.
                    from argus.anomaly.trainer import (
                        _DatasetMerger,
                        _build_merger_items,
                    )
                    resolved_dirs = baseline_manager.resolve_dataset_dirs(selection)
                    image_count = baseline_manager.count_images_multi(resolved_dirs)
                    merger_items = _build_merger_items(selection, resolved_dirs)
                    with _DatasetMerger(merger_items) as merged_root:
                        result = trainer.train(
                            **train_kwargs,
                            baseline_dir_override=merged_root,
                            image_count_override=image_count,
                            baseline_versions_label=selection.version_summary(),
                        )
                else:
                    # Single-version legacy path
                    result = trainer.train(**train_kwargs)

                grade = getattr(getattr(result, "quality_report", None), "grade", None)
                if not isinstance(grade, str):
                    grade = getattr(result, "quality_grade", "F")
                if not isinstance(grade, str):
                    grade = "F"
                logger.info(
                    "retraining.complete",
                    camera_id=camera_id,
                    grade=grade,
                    status=getattr(result, "status", None),
                )

                status_obj = getattr(result, "status", None)
                status_value = getattr(status_obj, "value", status_obj)
                result_complete = str(status_value).lower() == "complete"
                model_version_for_feedback = getattr(result, "model_version_id", None)
                if not isinstance(model_version_for_feedback, str) or not model_version_for_feedback:
                    model_version_for_feedback = None

                # Register a release candidate if the legacy auto_deploy
                # quality gate is enabled and the training run completed.
                if (
                    retrain_cfg.auto_deploy
                    and _GRADE_RANK.get(grade, 0) >= min_grade_rank
                    and result_complete
                ):
                    version_id = model_version_for_feedback
                    try:
                        if version_id is None:
                            from argus.anomaly.artifacts import artifact_metadata, exported_artifact

                            if selection is not None and selection.items:
                                raise ValueError(
                                    "Merged-dataset training must register before its temporary dataset is removed"
                                )
                            model_path = getattr(result, "model_path", None)
                            if not isinstance(model_path, str) or not model_path:
                                raise ValueError("Training did not return a deployable artifact")
                            artifact = Path(model_path)
                            formats = {".pt": "torch", ".xml": "openvino", ".onnx": "onnx"}
                            if not artifact.is_file() or artifact.suffix not in formats:
                                raise ValueError("Training did not return an exact runtime model file")
                            if torch_backend and artifact.suffix != ".pt":
                                raise ValueError("Torch runtime requires a model.pt artifact")
                            artifact = exported_artifact(artifact.parent, formats[artifact.suffix], artifact)
                            actual_quantization = getattr(result, "actual_quantization", None)
                            if not isinstance(actual_quantization, str):
                                actual_quantization = (
                                    train_kwargs["quantization"] if artifact.suffix == ".xml" else "fp32"
                                )
                            version_id = model_registry.register(
                                camera_id=camera_id,
                                model_type=cam.anomaly.model_type,
                                model_path=artifact,
                                baseline_dir=baseline_manager.get_baseline_dir(camera_id, "default"),
                                training_params={
                                    "zone_id": "default",
                                    "image_count": current_count,
                                    "quality_grade": grade,
                                    "export_format": formats[artifact.suffix],
                                    "quantization": actual_quantization,
                                    "artifact_manifest": artifact_metadata(artifact),
                                },
                                registered_by="scheduled_retraining",
                            )
                        model_version_for_feedback = version_id
                        # Fail closed after candidate registration.  This task
                        # has no authenticated operator approval or two-phase
                        # runtime transaction and therefore must never call the
                        # low-level registry activation/promotion APIs.
                        release_required = (
                            "Automatic activation is disabled; candidate must "
                            "use ModelReleaseService (shadow → canary → "
                            "production) with baseline v3 and trusted soak "
                            "evidence."
                        )
                        logger.warning(
                            "retraining.release_required",
                            camera_id=camera_id,
                            version_id=version_id,
                            grade=grade,
                            msg=release_required,
                        )
                        audit = (
                            getattr(scheduler, "_audit_logger", None)
                            or getattr(scheduler, "audit_logger", None)
                        )
                        if audit is not None:
                            try:
                                audit.log(
                                    user="auto_retrain",
                                    action="auto_retrain_release_required",
                                    target_type="model_version",
                                    target_id=str(version_id),
                                    detail=release_required[:200],
                                )
                            except Exception:  # noqa: BLE001
                                pass
                    except Exception as e:
                        logger.error(
                            "retraining.deploy_failed",
                            camera_id=camera_id,
                            version_id=version_id,
                            error=str(e),
                        )
                elif retrain_cfg.auto_deploy:
                    logger.info(
                        "retraining.skip_deploy",
                        camera_id=camera_id,
                        grade=grade,
                        min_grade=retrain_cfg.auto_deploy_min_grade,
                    )

                # Mark pending feedback only when we have the actual model
                # version ID that consumed it. Failed/unregistered runs stay
                # pending so they can feed the next successful retrain.
                if feedback_manager is not None:
                    try:
                        pending = feedback_manager.get_pending_for_training(
                            camera_id=camera_id,
                        )
                        if pending and model_version_for_feedback and result_complete:
                            ids = [fb.feedback_id for fb in pending]
                            count = feedback_manager.mark_batch_processed(
                                ids, model_version_for_feedback,
                            )
                            logger.info(
                                "retraining.feedback_processed",
                                camera_id=camera_id,
                                feedback_count=count,
                                model_version_id=model_version_for_feedback,
                            )
                        elif pending:
                            logger.warning(
                                "retraining.feedback_not_processed",
                                camera_id=camera_id,
                                feedback_count=len(pending),
                                reason=(
                                    "model_version_id unavailable"
                                    if result_complete else "training incomplete"
                                ),
                            )
                    except Exception as e:
                        logger.warning(
                            "retraining.feedback_processing_failed",
                            camera_id=camera_id,
                            error=str(e),
                        )

            except Exception as e:
                logger.error(
                    "retraining.camera_failed",
                    camera_id=camera_id,
                    error=str(e),
                )

        # Camera group retraining
        for group in getattr(config, "camera_groups", []):
            try:
                group_dir = baseline_manager.get_group_baseline_dir(
                    group.group_id, group.zone_id
                )
                if not group_dir.is_dir():
                    continue
                group_images = (
                    len(list(group_dir.glob("*.png")))
                    + len(list(group_dir.glob("*.jpg")))
                    + len(list(group_dir.glob("*.jpeg")))
                )
                if group_images < retrain_cfg.min_new_baselines:
                    continue

                group_camera_id = f"group:{group.group_id}"
                group_models = model_registry.list_models(camera_id=group_camera_id)
                group_last_count = _extract_last_image_count(group_models)
                group_new_images = group_images - group_last_count
                if group_new_images < retrain_cfg.min_new_baselines:
                    logger.debug(
                        "retraining.group_skip_no_new",
                        group_id=group.group_id,
                        new_images=group_new_images,
                        required=retrain_cfg.min_new_baselines,
                    )
                    continue

                logger.info(
                    "retraining.group_triggered",
                    group_id=group.group_id,
                    new_images=group_new_images,
                    images=group_images,
                )
                # Use first member camera's anomaly config for model type
                group_cam = next(
                    (c for c in camera_configs if c.camera_id in group.camera_ids),
                    None,
                )
                if group_cam is None:
                    continue

                group_backend = getattr(group_cam.anomaly, "inference_backend", "auto")
                group_torch_backend = group_backend in {"torch-cuda", "torch-cpu"}
                group_result = trainer.train(
                    camera_id=group_camera_id,
                    zone_id=group.zone_id,
                    model_type=group_cam.anomaly.model_type,
                    image_size=group_cam.anomaly.image_size[0]
                    if isinstance(group_cam.anomaly.image_size, (list, tuple))
                    else group_cam.anomaly.image_size,
                    export_format="torch" if group_torch_backend else "openvino",
                    quantization="fp32" if group_torch_backend else group_cam.anomaly.quantization,
                    anomaly_config=group_cam.anomaly,
                    group_id=group.group_id,
                )
                group_grade = getattr(getattr(group_result, "quality_report", None), "grade", None)
                if not isinstance(group_grade, str):
                    group_grade = getattr(group_result, "quality_grade", "F")
                logger.info(
                    "retraining.group_complete",
                    group_id=group.group_id,
                    grade=group_grade,
                    status=getattr(group_result, "status", None),
                )
            except Exception as e:
                logger.error(
                    "retraining.group_failed",
                    group_id=group.group_id,
                    error=str(e),
                )

    scheduler.add_interval_task(
        "scheduled_retraining",
        _retraining_check,
        hours=retrain_cfg.interval_hours,
    )
    logger.info(
        "scheduler.retraining_registered",
        interval_hours=retrain_cfg.interval_hours,
        auto_deploy=retrain_cfg.auto_deploy,
        min_grade=retrain_cfg.auto_deploy_min_grade,
    )


def _cleanup_empty_dirs(base_dir: Path) -> None:
    """Remove empty subdirectories under base_dir."""
    if not base_dir.exists():
        return
    for child in sorted(base_dir.rglob("*"), reverse=True):
        if child.is_dir():
            try:
                child.rmdir()  # Only succeeds if empty
            except OSError:
                pass  # Not empty, skip


def _delete_recording_paths(recording_paths: list[str]) -> int:
    """Remove alert recording directories returned by database cleanup."""
    deleted = 0
    cleanup_roots: set[Path] = set()
    for recording_path in recording_paths:
        try:
            path = Path(recording_path)
            if path.is_dir():
                cleanup_roots.add(path.parents[2] if len(path.parents) > 2 else path.parent)
                shutil.rmtree(path)
                deleted += 1
            elif path.exists():
                cleanup_roots.add(path.parent)
                path.unlink()
                deleted += 1
        except OSError as e:
            logger.warning(
                "maintenance.recording_delete_failed",
                path=recording_path,
                error=str(e),
            )

    for root in cleanup_roots:
        _cleanup_empty_dirs(root)
    return deleted


def _delete_old_alerts_with_recording_paths(database, days: int) -> tuple[int, list[str], list[str]]:
    """Call delete_old_alerts with recording path support when available."""
    delete_fn = database.delete_old_alerts
    try:
        from inspect import signature

        supports_recording_paths = "include_recording_paths" in signature(delete_fn).parameters
    except (TypeError, ValueError):
        supports_recording_paths = False

    if supports_recording_paths:
        count, image_paths, recording_paths = delete_fn(
            days=days,
            include_recording_paths=True,
        )
        return count, image_paths, recording_paths

    count, image_paths = delete_fn(days=days)
    return count, image_paths, []
