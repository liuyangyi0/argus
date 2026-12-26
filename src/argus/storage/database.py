"""Database initialization and session management."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import structlog
from sqlalchemy import create_engine, event as sa_event, func as sa_func, inspect as sa_inspect, select, text, update
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.orm.attributes import flag_modified

from argus.storage.models import (
    AlertRecord,
    AlertRecordingRecord,
    AlertWorkflowStatus,
    BackboneRecord,
    Base,
    FeedbackRecord,
    FeedbackStatus,
    InferenceRecord,
    LabelingQueueRecord,
    LabelingQueueStatus,
    OutboxEvent,
    Region,
    TrainingJobRecord,
    TrainingRecord,
    User,
)

logger = structlog.get_logger()

# Fields on User that update_user() is allowed to set. Must match the actual
# attribute names on the User model (see storage/models.py:User) — mismatches
# here silently drop the kwarg because of the `hasattr(user, key)` guard below.
_USER_UPDATABLE_FIELDS = {
    "display_name",
    "role",
    "password_hash",
    "active",
    "last_login",
}

_REGION_UPDATABLE_FIELDS = {
    "name",
    "owner",
    "phone",
}

# Module-level so tests can import it and verify every (table, column) pair has
# a matching ORM declaration in models.py — see tests/lint/test_orm_auto_migrate.py.
# When you add a new column to an ORM model, append it here AND keep this in sync
# with the SQL type. Tuple shape: (table_name, column_name, column_sql_type).
_AUTO_MIGRATIONS: list[tuple[str, str, str]] = [
    # These additive tables are created by metadata on first use. Explicit
    # entries also repair interrupted/partial upgrades without fabricating
    # task provenance, release approval or training success for old rows.
    ("task_events", "task_id", "VARCHAR(64)"),
    ("task_events", "camera_id", "VARCHAR(64)"),
    ("task_events", "bundle_id", "VARCHAR(64)"),
    ("task_events", "task_revision", "INTEGER"),
    ("task_events", "deployment_revision", "INTEGER"),
    ("task_events", "execution_id", "VARCHAR(64)"),
    ("task_events", "source_session_id", "VARCHAR(128)"),
    ("task_events", "source_epoch", "INTEGER"),
    ("task_events", "frame_index", "INTEGER"),
    ("task_events", "occurred_at", "DATETIME"),
    ("task_events", "mode", "VARCHAR(20) DEFAULT 'validation' NOT NULL"),
    ("task_events", "status", "VARCHAR(24) DEFAULT 'new' NOT NULL"),
    ("task_events", "revision", "INTEGER DEFAULT 1 NOT NULL"),
    ("task_events", "payload_json", "TEXT"),
    ("task_events", "evidence_status", "VARCHAR(24) DEFAULT 'unavailable'"),
    ("task_events", "evidence_path", "VARCHAR(500)"),
    ("task_events", "evidence_sha256", "VARCHAR(64)"),
    ("task_events", "alert_id", "VARCHAR(64)"),
    ("task_events", "notes", "TEXT"),
    ("task_events", "reviewed_by", "VARCHAR(100)"),
    ("task_events", "reviewed_at", "DATETIME"),
    ("task_events", "created_at", "DATETIME"),
    ("task_releases", "task_id", "VARCHAR(64)"),
    ("task_releases", "revision", "INTEGER"),
    ("task_releases", "document_json", "TEXT"),
    ("task_releases", "document_sha256", "VARCHAR(64)"),
    ("task_releases", "created_by", "VARCHAR(100)"),
    ("task_releases", "created_at", "DATETIME"),
    ("task_releases", "updated_at", "DATETIME"),
    ("task_training_executions", "task_id", "VARCHAR(64)"),
    ("task_training_executions", "workflow_id", "VARCHAR(64)"),
    ("task_training_executions", "revision", "INTEGER DEFAULT 1 NOT NULL"),
    ("task_training_executions", "status", "VARCHAR(32)"),
    ("task_training_executions", "request_json", "TEXT"),
    ("task_training_executions", "request_sha256", "VARCHAR(64)"),
    ("task_training_executions", "result_json", "TEXT"),
    ("task_training_executions", "created_by", "VARCHAR(100)"),
    ("task_training_executions", "created_at", "DATETIME"),
    ("task_training_executions", "updated_at", "DATETIME"),
    ("analysis_tasks", "archived", "BOOLEAN DEFAULT 0 NOT NULL"),
    ("analysis_tasks", "created_by", "VARCHAR(100)"),
    ("analysis_tasks", "updated_at", "DATETIME"),
    ("task_datasets", "manifest_sha256", "VARCHAR(64)"),
    ("task_deployments", "desired_bundle_id", "VARCHAR(64)"),
    ("task_deployments", "applied_bundle_id", "VARCHAR(64)"),
    ("task_deployments", "previous_bundle_id", "VARCHAR(64)"),
    ("task_deployments", "desired_state", "VARCHAR(20) DEFAULT 'stopped' NOT NULL"),
    ("task_deployments", "deployment_revision", "INTEGER DEFAULT 0 NOT NULL"),
    ("task_deployments", "applied_deployment_revision", "INTEGER"),
    ("task_deployments", "current_operation_id", "VARCHAR(64)"),
    ("task_deployments", "failure_code", "VARCHAR(80)"),
    ("alerts", "workflow_status", "VARCHAR(20) DEFAULT 'new'"),
    ("alerts", "assigned_to", "VARCHAR(100)"),
    ("alerts", "resolved_at", "DATETIME"),
    # NOTE: an entry for ("training_records", "group_id", "VARCHAR(100)") was
    # removed after tests/lint/test_orm_auto_migrate.py flagged it as orphaned —
    # no ORM column or query references training_records.group_id. Existing
    # SQLite databases that received the migration retain the column harmlessly.
    # If a future feature needs to track baseline group on training records,
    # add the field to TrainingRecord *and* re-add the migration entry here.
    # Phase 1: real-labeled P/R/F1/AUROC/PR-AUC metrics
    ("training_records", "val_precision", "REAL"),
    ("training_records", "val_recall", "REAL"),
    ("training_records", "val_f1", "REAL"),
    ("training_records", "val_auroc", "REAL"),
    ("training_records", "val_pr_auc", "REAL"),
    ("training_records", "val_confusion_matrix", "TEXT"),
    ("training_records", "val_real_sample_count", "INTEGER"),
    # Phase 2: raw per-sample scores/labels for threshold slider
    ("training_records", "val_scores_json", "TEXT"),
    ("training_records", "val_labels_json", "TEXT"),
    # 痛点 2 (multi-version dataset selection)
    ("training_records", "baseline_versions", "TEXT"),
    ("training_jobs", "dataset_selection", "TEXT"),
    ("models", "backbone_version_id", "VARCHAR(128)"),
    # Model release pipeline
    ("models", "stage", "VARCHAR(20) DEFAULT 'candidate'"),
    ("models", "component_type", "VARCHAR(20) DEFAULT 'full'"),
    ("models", "model_path", "VARCHAR(500)"),
    ("models", "canary_camera_id", "VARCHAR(50)"),
    ("models", "release_evidence_json", "TEXT"),
    ("models", "release_evidence_sha256", "VARCHAR(64)"),
    ("models", "release_revision", "INTEGER DEFAULT 0 NOT NULL"),
    ("model_release_operations", "desired_state_json", "TEXT"),
    # Alert recording MP4 migration (d47d70f)
    ("alert_recordings", "video_codec", "VARCHAR(10) DEFAULT 'h264'"),
    ("alert_recordings", "width", "INTEGER"),
    ("alert_recordings", "height", "INTEGER"),
    # Alert aggregation
    ("alerts", "detection_type", "VARCHAR(50)"),
    ("alerts", "evidence_summary", "TEXT"),
    ("alerts", "evidence_json", "TEXT"),
    ("alerts", "suppression_reason", "VARCHAR(100)"),
    ("alerts", "event_group_id", "VARCHAR(64)"),
    ("alerts", "event_group_count", "INTEGER DEFAULT 1"),
    # Physics enrichment (speed, trajectory, localization)
    ("alerts", "speed_ms", "REAL"),
    ("alerts", "speed_px_per_sec", "REAL"),
    ("alerts", "trajectory_model", "VARCHAR(20)"),
    ("alerts", "origin_x_mm", "REAL"),
    ("alerts", "origin_y_mm", "REAL"),
    ("alerts", "origin_z_mm", "REAL"),
    ("alerts", "landing_x_mm", "REAL"),
    ("alerts", "landing_y_mm", "REAL"),
    ("alerts", "landing_z_mm", "REAL"),
    # Multi-track trajectory fits (JSON with per-track mm + px fields)
    ("alerts", "trajectories_json", "TEXT"),
    # Classification enrichment
    ("alerts", "classification_label", "VARCHAR(100)"),
    ("alerts", "classification_confidence", "REAL"),
    # Cross-camera corroboration
    ("alerts", "corroborated", "BOOLEAN"),
    ("alerts", "correlation_partner", "VARCHAR(50)"),
    # Segmentation enrichment (D2 — SAM2 instance segmentation).
    # segmentation_objects stores JSON text: bbox/area/centroid/conf
    # per object, masks are NOT persisted.
    ("alerts", "segmentation_count", "INTEGER"),
    ("alerts", "segmentation_total_area_px", "INTEGER"),
    ("alerts", "segmentation_objects", "TEXT"),
    ("alerts", "category", "VARCHAR(30)"),
    ("alerts", "severity_adjusted_by_classifier", "BOOLEAN"),
    ("alerts", "trajectory_points", "TEXT"),
    # Model lineage — lets us answer "which model fired this alert?"
    # after a model switch.
    ("alerts", "model_version_id", "VARCHAR(128)"),
    # Inference record enrichment (deployment stage + zone)
    ("inference_records", "deployment_stage", "VARCHAR(20)"),
    ("inference_records", "zone_id", "VARCHAR(50) DEFAULT 'default' NOT NULL"),
    # Baseline version enrichment (secondary verifier + group)
    ("baseline_versions", "verified_by_secondary", "VARCHAR(100)"),
    ("baseline_versions", "group_id", "VARCHAR(100)"),
    # NOTE: ("regions", "notification_template_ids", ...) was removed in 2026-05
    # along with the entire email-notification surface. Existing SQLite databases
    # retain the column harmlessly — SQLite cannot DROP COLUMN, so the legacy
    # data stays in the file but is no longer mapped or read by the ORM.
]

# Index migrations are deliberately separate from column migrations.  SQLite
# partial indexes cannot be represented as an ``ALTER TABLE`` column addition,
# and existing installations need the same invariant as a fresh database.
_AUTO_INDEX_MIGRATIONS: list[tuple[str, str]] = [
    (
        "uq_models_active_production_per_camera",
        "CREATE UNIQUE INDEX uq_models_active_production_per_camera "
        "ON models(camera_id) "
        "WHERE stage = 'production' AND is_active = 1",
    ),
]

# P0-P2 tables are additive and are created by Base.metadata.create_all(); no
# existing ORM column is changed. Keep their index migration separate from the
# legacy model-production invariant, whose tests deliberately inspect models.
_ANALYSIS_TASK_INDEX_MIGRATIONS: list[tuple[str, str]] = [
    ("ix_task_events_task_created", "CREATE INDEX ix_task_events_task_created "
     "ON task_events(task_id, created_at)"),
    ("ix_task_releases_task_created", "CREATE INDEX ix_task_releases_task_created "
     "ON task_releases(task_id, created_at)"),
    ("ix_task_training_task_created", "CREATE INDEX ix_task_training_task_created "
     "ON task_training_executions(task_id, created_at)"),
    (
        "uq_analysis_tasks_legacy_per_camera",
        "CREATE UNIQUE INDEX uq_analysis_tasks_legacy_per_camera "
        "ON analysis_tasks(camera_id) "
        "WHERE authority = 'legacy' AND template_id = 'legacy_anomaly.v1'",
    ),
    (
        "uq_analysis_task_revision",
        "CREATE UNIQUE INDEX uq_analysis_task_revision "
        "ON analysis_task_revisions(task_id, revision)",
    ),
    (
        "uq_analysis_task_operation_key",
        "CREATE UNIQUE INDEX uq_analysis_task_operation_key "
        "ON analysis_task_operations(idempotency_key)",
    ),
    ("ix_task_workflows_task_created", "CREATE INDEX ix_task_workflows_task_created "
     "ON task_workflows(task_id, created_at)"),
    ("ix_task_datasets_task_created", "CREATE INDEX ix_task_datasets_task_created "
     "ON task_datasets(task_id, created_at)"),
    ("uq_task_deployment_operation_key", "CREATE UNIQUE INDEX uq_task_deployment_operation_key "
     "ON task_deployment_operations(idempotency_key)"),
    ("uq_task_deployment_operation_revision", "CREATE UNIQUE INDEX uq_task_deployment_operation_revision "
     "ON task_deployment_operations(task_id, deployment_revision)"),
    ("ix_task_deployment_pending", "CREATE INDEX ix_task_deployment_pending "
     "ON task_deployment_operations(status, created_at)"),
]

# Immutability is enforced for ordinary SQL as well as ORM writes. These are
# initial-version tables, so no data is rewritten or interpreted as a new
# approval during schema creation. Unknown/corrupt existing rows fail reads.
_ANALYSIS_TASK_TRIGGER_MIGRATIONS: list[tuple[str, str]] = [
    (
        f"immutable_{table}_{operation.lower()}",
        f"CREATE TRIGGER IF NOT EXISTS immutable_{table}_{operation.lower()} "
        f"BEFORE {operation} ON {table} "
        "BEGIN SELECT RAISE(ABORT, 'immutable analysis identity'); END",
    )
    for table in (
        "analysis_task_revisions", "model_artifacts", "task_models",
        "task_execution_bundles", "analysis_task_operations", "task_datasets",
    )
    for operation in ("UPDATE", "DELETE")
]

# Tables that were dropped in code and should be removed from any pre-existing
# SQLite database on next startup. Idempotent — DROP TABLE IF EXISTS.
_DROP_TABLES: list[str] = [
    "notification_templates",
]

class Database:
    """SQLite database manager for alert persistence.

    Handles schema creation, session management, and provides
    convenience methods for alert CRUD operations.
    """

    def __init__(self, database_url: str = "sqlite:///data/db/argus.db"):
        self._database_url = database_url
        self._engine = None
        self._session_factory = None

    def initialize(self) -> None:
        """Create the database and tables if they don't exist."""
        # Ensure the directory exists for SQLite file databases
        if self._database_url.startswith("sqlite:///"):
            db_path = self._database_url.replace("sqlite:///", "")
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._engine = create_engine(self._database_url, echo=False)

        # Apply per-connection SQLite PRAGMAs on every pooled connection.
        if self._database_url.startswith("sqlite"):
            @sa_event.listens_for(self._engine, "connect")
            def _set_sqlite_pragmas(dbapi_connection, _connection_record):
                cursor = dbapi_connection.cursor()
                try:
                    cursor.execute("PRAGMA busy_timeout=5000")
                    cursor.execute("PRAGMA synchronous=NORMAL")
                    cursor.execute("PRAGMA cache_size=-64000")
                    cursor.execute("PRAGMA temp_store=MEMORY")
                finally:
                    cursor.close()

        Base.metadata.create_all(self._engine)
        self._session_factory = sessionmaker(bind=self._engine)

        # Enable WAL mode (persistent per-database setting) and verify integrity.
        if self._database_url.startswith("sqlite"):
            with self._engine.connect() as conn:
                conn.execute(text("PRAGMA journal_mode=WAL"))
                conn.commit()

            # Quick integrity check on startup — validates B-tree structure
            # without reading all data pages (10-100x faster than full integrity_check).
            # Fail closed on corruption instead of booting on a damaged database.
            try:
                with self._engine.connect() as conn:
                    result = conn.execute(text("PRAGMA quick_check")).scalar()
            except Exception as e:
                logger.critical("database.integrity_check_error", error=str(e))
                self.close()
                raise RuntimeError(f"SQLite integrity check failed: {e}") from e
            if result != "ok":
                logger.critical(
                    "database.integrity_check_failed",
                    result=result,
                    msg="SQLite database failed PRAGMA quick_check; refusing to boot on a corrupt database",
                )
                self.close()
                raise RuntimeError(f"SQLite database integrity check failed: {result}")
            logger.info("database.integrity_check_passed")

        # Auto-migrate: add missing columns + drop deprecated tables
        self._auto_migrate()
        self._auto_migrate_indexes()
        self._auto_migrate_analysis_task_guards()
        self._drop_deprecated_tables()

        logger.info("database.initialized", url=self._database_url)

    def _drop_deprecated_tables(self) -> None:
        """Idempotently DROP TABLE for surfaces that were retired (e.g. the
        email notification template system in 2026-05). Required so an old
        SQLite file does not keep orphan tables around forever."""
        if not _DROP_TABLES:
            return
        with self._engine.connect() as conn:
            existing_tables = set(sa_inspect(conn).get_table_names())
            for table in _DROP_TABLES:
                if table not in existing_tables:
                    continue
                try:
                    conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
                    conn.commit()
                    existing_tables.discard(table)
                    logger.info("database.dropped_deprecated_table", table=table)
                except Exception as e:
                    logger.warning(
                        "database.drop_deprecated_table_failed",
                        table=table, error=str(e),
                    )

    def _auto_migrate(self) -> None:
        """Add missing columns to existing SQLite tables (lightweight migration).

        失败语义:
        - "已存在"类错误(列/索引/表已存在)是正常情况(数据库已经迁移过),
          降到 warning 并跳过本条迁移,继续后续迁移。
        - 其它错误(SQL 语法错、约束冲突、磁盘 I/O 错等)必须 raise
          RuntimeError,带足够的上下文(表/列/原始错误)给运维定位,
          避免 schema 不一致的 DB 静默进入运行时。
        """
        migrations = list(_AUTO_MIGRATIONS)
        with self._engine.connect() as conn:
            inspector = sa_inspect(conn)
            existing_columns_by_table: dict[str, set[str]] = {}
            for table, column, col_type in migrations:
                existing_columns = existing_columns_by_table.get(table)
                if existing_columns is None:
                    existing_columns = {item["name"] for item in inspector.get_columns(table)}
                    existing_columns_by_table[table] = existing_columns
                if column in existing_columns:
                    continue
                try:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}"))
                    conn.commit()
                    existing_columns.add(column)
                    logger.info("database.migration", table=table, column=column)
                except Exception as e:
                    err_msg = str(e).lower()
                    if self._is_already_exists_error(err_msg):
                        # Idempotent re-run: 已经迁过了。warning 比 debug 显眼,
                        # 方便启动期肉眼看到"为什么这条没跑",但不影响进程。
                        logger.warning(
                            "database.migration_skipped_already_exists",
                            table=table,
                            column=column,
                            reason="column/index/table already exists",
                        )
                    else:
                        logger.error(
                            "database.migration_failed",
                            table=table, column=column, error=str(e),
                            exc_info=True,
                        )
                        # 启动期通常 ws_manager 还没就绪 —— ErrorChannel 会把
                        # 该事件缓冲下来,等 dashboard 启动后注入 publisher 时
                        # 再 flush。即使最后 RuntimeError 拉起进程崩溃,这条
                        # 事件已经落入 structlog,这里只是给运维多一条 WS 通道。
                        try:
                            from argus.core.error_channel import (
                                SEVERITY_CRITICAL,
                                get_error_channel,
                            )
                            get_error_channel().emit(
                                severity=SEVERITY_CRITICAL,
                                source="database",
                                code="migration_failed",
                                message=f"自动迁移失败:{table}.{column}",
                                context={
                                    "table": table,
                                    "column": column,
                                    "error_type": type(e).__name__,
                                    "error": str(e),
                                },
                            )
                        except Exception:  # pragma: no cover — defensive
                            # 不能让 emit 自己再炸,启动期一切以日志为准
                            logger.debug(
                                "database.error_channel_emit_failed",
                                exc_info=True,
                            )
                        raise RuntimeError(
                            f"Auto-migration failed on {table}.{column}: {e}. "
                            f"Database schema may be inconsistent. "
                            f"Suggested fix: inspect the SQL above, run the ALTER "
                            f"statement manually, or restore from a known-good "
                            f"backup before restarting."
                        ) from e

    def _auto_migrate_indexes(self) -> None:
        """Create required indexes and fail closed on invariant violations."""

        with self._engine.connect() as conn:
            existing = {
                item["name"]
                for table in sa_inspect(conn).get_table_names()
                for item in sa_inspect(conn).get_indexes(table)
                if item.get("name")
            }
            for name, sql in _AUTO_INDEX_MIGRATIONS + _ANALYSIS_TASK_INDEX_MIGRATIONS:
                if name in existing:
                    continue
                try:
                    conn.execute(text(sql))
                    conn.commit()
                    existing.add(name)
                    logger.info("database.index_migration", index=name)
                except Exception as exc:
                    logger.error(
                        "database.index_migration_failed",
                        index=name,
                        error=str(exc),
                        exc_info=True,
                    )
                    raise RuntimeError(
                        f"Auto-index migration failed for {name}: {exc}. "
                        "Resolve conflicting identity rows before restart."
                    ) from exc

    def _auto_migrate_analysis_task_guards(self) -> None:
        """Install immutable revision/artifact guards for the SQLite store."""
        if not self._database_url.startswith("sqlite"):
            return
        with self._engine.begin() as conn:
            for name, sql in _ANALYSIS_TASK_TRIGGER_MIGRATIONS:
                try:
                    conn.execute(text(sql))
                except Exception as exc:
                    raise RuntimeError(
                        f"Analysis identity guard migration failed for {name}: {exc}"
                    ) from exc

    @staticmethod
    def _is_already_exists_error(err_msg: str) -> bool:
        """保守判定一条 ALTER 失败是否属于"幂等成功"。

        只放过 SQLite / PostgreSQL / MySQL 在"列/索引/表已存在"时的常见消息片段。
        其它错误(语法、I/O、约束)一律视为真错误并上抛。
        """
        # 必须同时包含目标关键词(column/index/table) + 已存在指示词。
        # SQLite: "duplicate column name: foo"
        # SQLite: "table foo already exists" / "index foo already exists"
        # PostgreSQL: 'column "foo" of relation "bar" already exists'
        # MySQL/MariaDB: "Duplicate column name 'foo'"
        already_indicators = ("already exists", "duplicate column")
        if not any(ind in err_msg for ind in already_indicators):
            return False
        # 避免误吞"duplicate key value"这类 UNIQUE 约束冲突
        if "duplicate column" in err_msg:
            return True
        # "already exists" 必须和 column / index / table 一起出现
        scope_indicators = ("column", "index", "table")
        return any(scope in err_msg for scope in scope_indicators)

    def get_session(self) -> Session:
        """Get a new database session."""
        if self._session_factory is None:
            raise RuntimeError("Database not initialized. Call initialize() first.")
        return self._session_factory()

    def save_alert(
        self,
        alert_id: str,
        timestamp: datetime,
        camera_id: str,
        zone_id: str,
        severity: str,
        anomaly_score: float,
        snapshot_path: str | None = None,
        heatmap_path: str | None = None,
        detection_type: str | None = None,
        evidence_summary: str | None = None,
        evidence_json: dict | str | None = None,
        suppression_reason: str | None = None,
        event_group_id: str | None = None,
        event_group_count: int = 1,
        # Physics enrichment (phase 1/2)
        speed_ms: float | None = None,
        speed_px_per_sec: float | None = None,
        trajectory_model: str | None = None,
        origin_x_mm: float | None = None,
        origin_y_mm: float | None = None,
        origin_z_mm: float | None = None,
        landing_x_mm: float | None = None,
        landing_y_mm: float | None = None,
        landing_z_mm: float | None = None,
        # Multi-track trajectory fits (already JSON-encoded by caller)
        trajectories_json: str | None = None,
        # Classification enrichment
        classification_label: str | None = None,
        classification_confidence: float | None = None,
        # Cross-camera corroboration (stage 2.7) — populated by
        # CrossCameraCorrelator when a partner camera with overlapping
        # FoV either confirms or rejects the anomaly at the transformed
        # location. Stays None when cross-camera correlation is disabled.
        corroborated: bool | None = None,
        correlation_partner: str | None = None,
        # Segmentation enrichment — segmentation_objects comes in as a
        # python list[dict] from pipeline.py and is JSON-encoded before
        # hitting the DB. Pass None (or leave default) when the segmenter
        # is disabled or emitted zero objects.
        segmentation_count: int | None = None,
        segmentation_total_area_px: int | None = None,
        segmentation_objects: list[dict] | None = None,
        category: str | None = None,
        severity_adjusted_by_classifier: bool | None = None,
        trajectory_points: str | None = None,
        # Model lineage — supplied by the dispatcher from alert.model_version_id
        # so every alert row points at the model that produced it.
        model_version_id: str | None = None,
        outbox_event: dict | None = None,
        _max_retries: int = 3,
    ) -> AlertRecord:
        """Save an alert to the database with retry on transient failures.

        Uses a threading.Event for non-blocking retry delays so the calling
        thread can be interrupted during shutdown.
        """
        import json as _json
        import threading

        seg_objects_json: str | None = None
        if segmentation_objects:
            try:
                seg_objects_json = _json.dumps(segmentation_objects, ensure_ascii=False)
            except Exception:
                logger.warning(
                    "database.seg_objects_json_failed",
                    alert_id=alert_id,
                    exc_info=True,
                )
                seg_objects_json = None
        evidence_json_text: str | None = None
        if isinstance(evidence_json, str):
            evidence_json_text = evidence_json
        elif evidence_json is not None:
            try:
                evidence_json_text = _json.dumps(evidence_json, ensure_ascii=False)
            except Exception:
                logger.warning(
                    "database.evidence_json_failed",
                    alert_id=alert_id,
                    exc_info=True,
                )
                evidence_json_text = None

        outbox_values: dict[str, str] | None = None
        if outbox_event is not None:
            payload = outbox_event.get("payload", {})
            if not isinstance(payload, dict):
                raise ValueError("outbox_event.payload must be an object")
            try:
                event_id = str(outbox_event["event_id"])
            except KeyError as exc:
                raise ValueError("outbox_event.event_id is required") from exc
            if not event_id:
                raise ValueError("outbox_event.event_id must not be empty")
            resource_id = str(outbox_event.get("resource_id", alert_id))
            if resource_id != alert_id:
                raise ValueError("outbox_event.resource_id must match alert_id")
            outbox_values = {
                "event_id": event_id,
                "topic": str(outbox_event.get("topic", "alerts")),
                "event_type": str(outbox_event.get("event_type", "created")),
                "resource_id": resource_id,
                "payload_json": _json.dumps(payload, ensure_ascii=False),
            }

        last_error = None
        retry_event = threading.Event()
        max_retries = max(1, _max_retries)
        for attempt in range(max_retries):
            commit_started = False
            try:
                with self.get_session() as session:
                    # Keep the inserted ORM values usable after commit without a
                    # post-commit refresh.  A refresh failure must never make the
                    # write loop insert the same alert/outbox pair again.
                    session.expire_on_commit = False
                    record = AlertRecord(
                        alert_id=alert_id,
                        timestamp=timestamp,
                        camera_id=camera_id,
                        zone_id=zone_id,
                        severity=severity,
                        anomaly_score=anomaly_score,
                        snapshot_path=snapshot_path,
                        heatmap_path=heatmap_path,
                        detection_type=detection_type,
                        evidence_summary=evidence_summary,
                        evidence_json=evidence_json_text,
                        suppression_reason=suppression_reason,
                        event_group_id=event_group_id,
                        event_group_count=event_group_count,
                        speed_ms=speed_ms,
                        speed_px_per_sec=speed_px_per_sec,
                        trajectory_model=trajectory_model,
                        origin_x_mm=origin_x_mm,
                        origin_y_mm=origin_y_mm,
                        origin_z_mm=origin_z_mm,
                        landing_x_mm=landing_x_mm,
                        landing_y_mm=landing_y_mm,
                        landing_z_mm=landing_z_mm,
                        trajectories_json=trajectories_json,
                        classification_label=classification_label,
                        classification_confidence=classification_confidence,
                        corroborated=corroborated,
                        correlation_partner=correlation_partner,
                        segmentation_count=segmentation_count,
                        segmentation_total_area_px=segmentation_total_area_px,
                        segmentation_objects=seg_objects_json,
                        category=category,
                        severity_adjusted_by_classifier=severity_adjusted_by_classifier,
                        trajectory_points=trajectory_points,
                        model_version_id=model_version_id,
                    )
                    session.add(record)
                    if outbox_values is not None:
                        session.add(OutboxEvent(**outbox_values))

                    # Flush all deterministic constraint/serialization failures
                    # before entering the ambiguous commit boundary.
                    session.flush()
                    session.refresh(record)
                    commit_started = True
                    session.commit()
                    logger.debug("database.alert_saved", alert_id=alert_id)
                    return record
            except Exception as e:
                last_error = e

                if commit_started:
                    # commit() may raise after the database has durably committed
                    # (for example, a lost acknowledgement).  Resolve that state
                    # by the two idempotency keys before considering another
                    # insert.  A failed recovery read is retried as a read only;
                    # it never falls through to a blind write.
                    committed_alert: AlertRecord | None = None
                    committed_event: OutboxEvent | None = None
                    recovery_error: Exception | None = None
                    for recovery_attempt in range(max_retries):
                        try:
                            committed_alert, committed_event = (
                                self._lookup_alert_commit_outcome(
                                    alert_id,
                                    outbox_values["event_id"] if outbox_values else None,
                                )
                            )
                            recovery_error = None
                            break
                        except Exception as lookup_error:
                            recovery_error = lookup_error
                            if recovery_attempt < max_retries - 1:
                                logger.warning(
                                    "database.save_commit_recovery_retry",
                                    alert_id=alert_id,
                                    event_id=(
                                        outbox_values["event_id"]
                                        if outbox_values
                                        else None
                                    ),
                                    attempt=recovery_attempt + 1,
                                    error=str(lookup_error),
                                )
                                retry_event.wait(timeout=0.5)

                    if recovery_error is not None:
                        raise RuntimeError(
                            "Unable to determine alert commit outcome; refusing "
                            f"to reinsert alert_id={alert_id!r}"
                        ) from recovery_error

                    if outbox_values is None:
                        if committed_alert is not None:
                            logger.warning(
                                "database.alert_commit_recovered",
                                alert_id=alert_id,
                                event_id=None,
                            )
                            return committed_alert
                    elif committed_alert is not None and committed_event is not None:
                        if (
                            committed_event.resource_id != outbox_values["resource_id"]
                            or committed_event.topic != outbox_values["topic"]
                            or committed_event.event_type != outbox_values["event_type"]
                        ):
                            raise RuntimeError(
                                "Recovered outbox event does not match requested alert "
                                f"write: alert_id={alert_id!r}, "
                                f"event_id={outbox_values['event_id']!r}"
                            ) from e
                        logger.warning(
                            "database.alert_commit_recovered",
                            alert_id=alert_id,
                            event_id=outbox_values["event_id"],
                        )
                        return committed_alert
                    elif committed_alert is not None or committed_event is not None:
                        raise RuntimeError(
                            "Alert/outbox atomicity invariant violated while recovering "
                            f"alert_id={alert_id!r}, "
                            f"event_id={outbox_values['event_id']!r}"
                        ) from e

                    # A successful lookup found neither id, so the failed commit
                    # is known not to have persisted and a fresh write is safe.

                if attempt < max_retries - 1:
                    logger.warning(
                        "database.save_retry",
                        alert_id=alert_id,
                        attempt=attempt + 1,
                        error=str(e),
                    )
                    retry_event.wait(timeout=0.5)
        raise last_error  # type: ignore[misc]

    def get_alerts(
        self,
        camera_id: str | None = None,
        severity: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AlertRecord]:
        """Query alerts with optional filters."""
        with self.get_session() as session:
            stmt = select(AlertRecord).order_by(AlertRecord.timestamp.desc())

            if camera_id:
                stmt = stmt.where(AlertRecord.camera_id == camera_id)
            if severity:
                stmt = stmt.where(AlertRecord.severity == severity)

            stmt = stmt.offset(offset).limit(limit)
            return list(session.scalars(stmt).all())

    def get_alert(self, alert_id: str) -> AlertRecord | None:
        """Get a single alert by alert_id."""
        with self.get_session() as session:
            return session.scalar(
                select(AlertRecord).where(AlertRecord.alert_id == alert_id)
            )

    def _lookup_alert_commit_outcome(
        self,
        alert_id: str,
        event_id: str | None,
    ) -> tuple[AlertRecord | None, OutboxEvent | None]:
        """Read both idempotency keys after an ambiguous alert commit.

        This method deliberately performs no writes.  Callers may retry this
        lookup if the database is temporarily unavailable without risking a
        duplicate alert or an orphaned outbox event.
        """
        with self.get_session() as session:
            record = session.scalar(
                select(AlertRecord).where(AlertRecord.alert_id == alert_id)
            )
            event = None
            if event_id is not None:
                event = session.scalar(
                    select(OutboxEvent).where(OutboxEvent.event_id == event_id)
                )
            return record, event

    @staticmethod
    def _append_alert_outbox(
        session: Session,
        record: AlertRecord,
        event_type: str,
    ) -> OutboxEvent:
        """Append an alert event to the caller's still-open transaction."""
        import json as _json
        import uuid

        payload = {
            "type": event_type,
            "resource_id": record.alert_id,
            **record.to_dict(),
        }
        event = OutboxEvent(
            event_id=str(uuid.uuid4()),
            topic="alerts",
            event_type=event_type,
            resource_id=record.alert_id,
            payload_json=_json.dumps(payload, ensure_ascii=False),
        )
        session.add(event)
        return event

    def get_pending_outbox_events(self, limit: int = 100) -> list[OutboxEvent]:
        """Return durable events awaiting delivery, oldest first."""
        with self.get_session() as session:
            stmt = (
                select(OutboxEvent)
                .where(OutboxEvent.status == "pending")
                .order_by(OutboxEvent.id.asc())
                .limit(max(1, min(limit, 1000)))
            )
            return list(session.scalars(stmt).all())

    def mark_outbox_published(self, event_id: str) -> bool:
        """Mark an event delivered after the broadcaster accepted it."""
        with self.get_session() as session:
            event = session.scalar(
                select(OutboxEvent).where(OutboxEvent.event_id == event_id)
            )
            if event is None:
                return False
            event.status = "published"
            event.attempts += 1
            event.last_error = None
            event.published_at = datetime.now(timezone.utc)
            session.commit()
            return True

    def mark_outbox_failed(self, event_id: str, error: str) -> bool:
        """Record a failed delivery while keeping the event replayable."""
        with self.get_session() as session:
            event = session.scalar(
                select(OutboxEvent).where(OutboxEvent.event_id == event_id)
            )
            if event is None:
                return False
            event.attempts += 1
            event.last_error = error[:2000]
            session.commit()
            return True

    @staticmethod
    def _set_alert_status(record: AlertRecord, status: str) -> None:
        """Write the disposition as a unit before serializing its outbox event."""
        record.workflow_status = status
        if status in ("investigating", "resolved", "closed"):
            return  # Administrative transitions preserve the reviewer's decision.
        record.acknowledged = status in ("acknowledged", "confirmed_anomaly")
        record.false_positive = status == "false_positive"
        # Two operators may have read the same initial flags. Otherwise the ORM
        # omits unchanged False values and their updates can leave both flags set.
        for name in ("workflow_status", "acknowledged", "false_positive"):
            flag_modified(record, name)

    def acknowledge_alert(self, alert_id: str, acknowledged_by: str) -> bool:
        """Mark an alert as acknowledged."""
        with self.get_session() as session:
            record = session.scalar(
                select(AlertRecord).where(AlertRecord.alert_id == alert_id)
            )
            if record is None:
                return False
            self._set_alert_status(record, AlertWorkflowStatus.ACKNOWLEDGED.value)
            record.acknowledged_by = acknowledged_by
            self._append_alert_outbox(session, record, "acknowledged")
            session.commit()
            return True

    def mark_false_positive(self, alert_id: str, notes: str | None = None) -> bool:
        """Mark an alert as a false positive (used for retraining feedback)."""
        with self.get_session() as session:
            record = session.scalar(
                select(AlertRecord).where(AlertRecord.alert_id == alert_id)
            )
            if record is None:
                return False
            self._set_alert_status(record, AlertWorkflowStatus.FALSE_POSITIVE.value)
            if notes:
                record.notes = notes
            self._append_alert_outbox(session, record, "false_positive")
            session.commit()
            return True

    def update_alert_workflow(
        self,
        alert_id: str,
        workflow_status: str,
        notes: str | None = None,
        assigned_to: str | None = None,
        acknowledged_by: str | None = None,
    ) -> bool:
        """Transition alert workflow status with optional notes/assignment."""
        valid_statuses = {s.value for s in AlertWorkflowStatus}
        if workflow_status not in valid_statuses:
            return False
        with self.get_session() as session:
            record = session.scalar(
                select(AlertRecord).where(AlertRecord.alert_id == alert_id)
            )
            if record is None:
                return False
            self._set_alert_status(record, workflow_status)
            if notes:
                record.notes = notes
            if assigned_to:
                record.assigned_to = assigned_to
            if workflow_status in ("resolved", "closed"):
                record.resolved_at = datetime.now(timezone.utc)
            if acknowledged_by and workflow_status in (
                "acknowledged", "confirmed_anomaly", "false_positive", "resolved", "closed",
            ):
                record.acknowledged_by = acknowledged_by
            self._append_alert_outbox(session, record, "workflow_changed")
            session.commit()
            return True

    def get_alert_workflow_stats(self) -> dict[str, int]:
        """Return count of alerts grouped by workflow_status."""
        stats = {s.value: 0 for s in AlertWorkflowStatus}
        with self.get_session() as session:
            rows = session.execute(
                select(AlertRecord.workflow_status, sa_func.count())
                .group_by(AlertRecord.workflow_status)
            ).all()
            for status, count in rows:
                stats[status] = count
        return stats

    def get_alert_count(
        self,
        camera_id: str | None = None,
        severity: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> int:
        """Get total alert count with optional filters.

        ``since``/``until`` are compared against ``AlertRecord.timestamp`` and
        are half-open: the range is ``[since, until)``. Either side may be
        ``None`` for an unbounded window on that end.
        """
        with self.get_session() as session:
            stmt = select(sa_func.count()).select_from(AlertRecord)
            if camera_id:
                stmt = stmt.where(AlertRecord.camera_id == camera_id)
            if severity:
                stmt = stmt.where(AlertRecord.severity == severity)
            if since is not None:
                stmt = stmt.where(AlertRecord.timestamp >= since)
            if until is not None:
                stmt = stmt.where(AlertRecord.timestamp < until)
            return session.scalar(stmt) or 0

    def get_wall_status_batch(
        self,
        camera_ids: list[str],
        since: datetime,
        active_statuses: tuple[str, ...] = ("new", "acknowledged", "investigating"),
    ) -> dict[str, dict]:
        """Batch-fetch today's count + latest-alert-if-active for multiple cameras.

        Replaces the previous 2*N per-camera query pattern in the wall_status
        endpoint. Returns ``{camera_id: {"count": int, "active": dict | None}}``
        for every camera in ``camera_ids`` (missing cameras get zero/None).

        Semantics match the previous per-camera ``get_alerts(..., limit=1)``
        behaviour: the latest alert for each camera is fetched, and is only
        reported under ``active`` if its workflow status is still in one of
        the live states. A resolved/closed latest alert hides older active
        alerts for that camera, by design.
        """
        result: dict[str, dict] = {
            cam_id: {"count": 0, "active": None} for cam_id in camera_ids
        }
        if not camera_ids:
            return result

        with self.get_session() as session:
            count_rows = session.execute(
                select(AlertRecord.camera_id, sa_func.count())
                .where(AlertRecord.camera_id.in_(camera_ids))
                .where(AlertRecord.timestamp >= since)
                .group_by(AlertRecord.camera_id)
            ).all()
            for cam_id, cnt in count_rows:
                if cam_id in result:
                    result[cam_id]["count"] = int(cnt or 0)

            rn_col = sa_func.row_number().over(
                partition_by=AlertRecord.camera_id,
                order_by=AlertRecord.timestamp.desc(),
            ).label("rn")
            subq = (
                select(
                    AlertRecord.camera_id.label("camera_id"),
                    AlertRecord.alert_id.label("alert_id"),
                    AlertRecord.severity.label("severity"),
                    AlertRecord.workflow_status.label("workflow_status"),
                    rn_col,
                )
                .where(AlertRecord.camera_id.in_(camera_ids))
                .subquery()
            )
            latest_rows = session.execute(
                select(
                    subq.c.camera_id,
                    subq.c.alert_id,
                    subq.c.severity,
                    subq.c.workflow_status,
                ).where(subq.c.rn == 1)
            ).all()
            for cam_id, alert_id, severity, workflow_status in latest_rows:
                if cam_id not in result:
                    continue
                if workflow_status in active_statuses:
                    result[cam_id]["active"] = {
                        "alert_id": alert_id,
                        "severity": severity,
                    }

        return result

    def delete_alert(self, alert_id: str) -> tuple[bool, list[str]]:
        """Delete a single alert by ID. Returns (success, image_paths).

        Alert recording metadata is deleted in the same transaction so replay
        rows cannot outlive their parent alert. Disk cleanup remains the
        caller's responsibility for backwards compatibility with existing
        routes that use AlertRecordingStore.
        """
        with self.get_session() as session:
            record = session.scalar(
                select(AlertRecord).where(AlertRecord.alert_id == alert_id)
            )
            if record is None:
                return False, []
            recording = session.scalar(
                select(AlertRecordingRecord).where(
                    AlertRecordingRecord.alert_id == alert_id
                )
            )
            image_paths = []
            if record.snapshot_path:
                image_paths.append(record.snapshot_path)
            if record.heatmap_path:
                image_paths.append(record.heatmap_path)
            if recording is not None:
                session.delete(recording)
            self._append_alert_outbox(session, record, "deleted")
            session.delete(record)
            session.commit()
            logger.info("database.alert_deleted", alert_id=alert_id)
            return True, image_paths

    def delete_old_alerts(
        self,
        days: int = 90,
        include_recording_paths: bool = False,
    ) -> tuple[int, list[str]] | tuple[int, list[str], list[str]]:
        """Delete alerts older than N days.

        By default returns ``(count_deleted, image_paths)`` to preserve the
        historical API. When ``include_recording_paths`` is true, returns
        ``(count_deleted, image_paths, recording_paths)`` so scheduled cleanup
        can remove alert recording directories after the DB transaction.
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        with self.get_session() as session:
            old_alerts = list(
                session.scalars(
                    select(AlertRecord).where(AlertRecord.timestamp < cutoff)
                ).all()
            )

            if not old_alerts:
                if include_recording_paths:
                    return 0, [], []
                return 0, []

            # Collect image paths before deleting records
            image_paths = []
            alert_ids = []
            for alert in old_alerts:
                alert_ids.append(alert.alert_id)
                if alert.snapshot_path:
                    image_paths.append(alert.snapshot_path)
                if alert.heatmap_path:
                    image_paths.append(alert.heatmap_path)

            recording_records = []
            for i in range(0, len(alert_ids), 900):
                chunk = alert_ids[i : i + 900]
                recording_records.extend(
                    session.scalars(
                        select(AlertRecordingRecord).where(
                            AlertRecordingRecord.alert_id.in_(chunk)
                        )
                    ).all()
                )
            recording_paths = [
                rec.recording_path for rec in recording_records if rec.recording_path
            ]

            for recording in recording_records:
                session.delete(recording)
            for alert in old_alerts:
                self._append_alert_outbox(session, alert, "deleted")
                session.delete(alert)
            session.commit()

            logger.info(
                "database.alerts_cleaned",
                deleted=len(old_alerts),
                cutoff_days=days,
                images=len(image_paths),
                recordings=len(recording_paths),
            )
            if include_recording_paths:
                return len(old_alerts), image_paths, recording_paths
            return len(old_alerts), image_paths

    # ── Training records ──

    def save_training_record(self, record: TrainingRecord) -> TrainingRecord:
        """Save a training record to the database."""
        with self.get_session() as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            logger.debug("database.training_record_saved", camera_id=record.camera_id)
            return record

    def get_training_history(
        self,
        camera_id: str | None = None,
        zone_id: str | None = None,
        limit: int = 20,
    ) -> list[TrainingRecord]:
        """Query training records with optional filters."""
        with self.get_session() as session:
            stmt = select(TrainingRecord).order_by(TrainingRecord.trained_at.desc())
            if camera_id:
                stmt = stmt.where(TrainingRecord.camera_id == camera_id)
            if zone_id:
                stmt = stmt.where(TrainingRecord.zone_id == zone_id)
            stmt = stmt.limit(limit)
            return list(session.scalars(stmt).all())

    def get_latest_training(
        self, camera_id: str, zone_id: str = "default"
    ) -> TrainingRecord | None:
        """Get the most recent successful training record for a camera/zone."""
        with self.get_session() as session:
            return session.scalar(
                select(TrainingRecord)
                .where(TrainingRecord.camera_id == camera_id)
                .where(TrainingRecord.zone_id == zone_id)
                .where(TrainingRecord.status == "complete")
                .order_by(TrainingRecord.trained_at.desc())
                .limit(1)
            )

    def get_training_record(self, record_id: int) -> TrainingRecord | None:
        """Get a single training record by ID."""
        with self.get_session() as session:
            return session.scalar(
                select(TrainingRecord).where(TrainingRecord.id == record_id)
            )

    # ── Training jobs ──

    def save_training_job(self, record: TrainingJobRecord) -> TrainingJobRecord:
        """Save a training job record."""
        with self.get_session() as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            logger.debug("database.training_job_saved", job_id=record.job_id)
            return record

    def get_training_job(self, job_id: str) -> TrainingJobRecord | None:
        """Get a training job by job_id."""
        with self.get_session() as session:
            return session.scalar(
                select(TrainingJobRecord).where(TrainingJobRecord.job_id == job_id)
            )

    def list_training_jobs(
        self,
        status: str | None = None,
        job_type: str | None = None,
        camera_id: str | None = None,
        limit: int = 50,
    ) -> list[TrainingJobRecord]:
        """List training jobs with optional filters."""
        with self.get_session() as session:
            stmt = select(TrainingJobRecord).order_by(TrainingJobRecord.created_at.desc())
            if status:
                stmt = stmt.where(TrainingJobRecord.status == status)
            if job_type:
                stmt = stmt.where(TrainingJobRecord.job_type == job_type)
            if camera_id:
                stmt = stmt.where(TrainingJobRecord.camera_id == camera_id)
            stmt = stmt.limit(limit)
            return list(session.scalars(stmt).all())

    def update_training_job(
        self, job_id: str, *, expected_status: str | None = None, **kwargs
    ) -> bool:
        """Update training job fields. Returns True if found and updated.

        If *expected_status* is provided, the update only proceeds when
        the current status matches — this provides atomic compare-and-swap
        semantics for status transitions.
        """
        with self.get_session() as session:
            # The status predicate must belong to the UPDATE itself. Selecting
            # first and then flushing an ORM instance allows two readers to
            # both observe the old state and both claim/approve the same job.
            values = {
                key: value for key, value in kwargs.items()
                if key in TrainingJobRecord.__mapper__.column_attrs
            }
            stmt = update(TrainingJobRecord).where(TrainingJobRecord.job_id == job_id)
            if expected_status is not None:
                stmt = stmt.where(TrainingJobRecord.status == expected_status)
            if not values:
                query = select(TrainingJobRecord.job_id).where(TrainingJobRecord.job_id == job_id)
                if expected_status is not None:
                    query = query.where(TrainingJobRecord.status == expected_status)
                return session.scalar(query) is not None
            result = session.execute(stmt.values(**values).execution_options(synchronize_session=False))
            session.commit()
            return result.rowcount == 1

    def count_pending_jobs(self) -> int:
        """Count training jobs pending confirmation."""
        with self.get_session() as session:
            return session.scalar(
                select(sa_func.count()).select_from(TrainingJobRecord)
                .where(TrainingJobRecord.status == "pending_confirmation")
            ) or 0

    # ── Backbones ──

    def complete_backbone_training_job(
        self, record: BackboneRecord, *, job_id: str, completed_at: datetime,
        duration_seconds: float, metrics: str, artifacts_path: str,
    ) -> bool:
        """Fence all backbone side effects with the RUNNING job in one commit."""
        if record.training_job_id != job_id:
            raise ValueError("backbone training job identity does not match")
        with self.get_session() as session:
            completed = session.execute(
                update(TrainingJobRecord).where(
                    TrainingJobRecord.job_id == job_id,
                    TrainingJobRecord.job_type == "ssl_backbone",
                    TrainingJobRecord.status == "running",
                ).values(
                    status="complete", error=None, completed_at=completed_at,
                    duration_seconds=duration_seconds, metrics=metrics,
                    artifacts_path=artifacts_path,
                ).execution_options(synchronize_session=False)
            )
            if completed.rowcount != 1:
                session.rollback()
                return False
            session.execute(
                update(BackboneRecord).where(BackboneRecord.is_active.is_(True))
                .values(is_active=False).execution_options(synchronize_session=False)
            )
            record.is_active = True
            session.add(record)
            session.commit()
            return True

    def save_backbone(self, record: BackboneRecord) -> BackboneRecord:
        """Save a backbone record."""
        with self.get_session() as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            logger.debug("database.backbone_saved", version_id=record.backbone_version_id)
            return record

    def get_active_backbone(self) -> BackboneRecord | None:
        """Get the currently active backbone."""
        with self.get_session() as session:
            return session.scalar(
                select(BackboneRecord).where(BackboneRecord.is_active.is_(True))
            )

    def list_backbones(self, limit: int = 20) -> list[BackboneRecord]:
        """List all backbone records."""
        with self.get_session() as session:
            return list(session.scalars(
                select(BackboneRecord).order_by(BackboneRecord.created_at.desc()).limit(limit)
            ).all())

    def activate_backbone(self, backbone_version_id: str) -> bool:
        """Set a backbone as active (deactivates others).

        Uses a single transaction to atomically deactivate all + activate target,
        preventing race conditions where concurrent calls could leave zero or
        multiple backbones active.
        """
        with self.get_session() as session:
            record = session.scalar(
                select(BackboneRecord).where(
                    BackboneRecord.backbone_version_id == backbone_version_id
                )
            )
            if record is None:
                return False
            # Atomic: deactivate all then activate target in one flush
            session.execute(
                update(BackboneRecord).where(
                    BackboneRecord.is_active.is_(True)
                ).values(is_active=False)
            )
            record.is_active = True
            session.commit()
            return True

    # ── Inference records ──

    def save_inference_batch(self, records: list[InferenceRecord]) -> int:
        """Bulk-insert inference records. Returns count inserted."""
        if not records:
            return 0
        with self.get_session() as session:
            session.add_all(records)
            session.commit()
        return len(records)

    def get_inference_stats(
        self,
        camera_id: str,
        model_version_id: str | None = None,
    ) -> dict:
        """Return score distribution stats for a camera/model."""
        with self.get_session() as session:
            stmt = select(
                sa_func.count(),
                sa_func.avg(InferenceRecord.anomaly_score),
                sa_func.max(InferenceRecord.anomaly_score),
                sa_func.avg(InferenceRecord.inference_latency_ms),
            ).where(InferenceRecord.camera_id == camera_id)
            if model_version_id:
                stmt = stmt.where(InferenceRecord.model_version_id == model_version_id)
            row = session.execute(stmt).one()
            return {
                "total_frames": row[0] or 0,
                "avg_score": round(row[1], 4) if row[1] else 0.0,
                "max_score": round(row[2], 4) if row[2] else 0.0,
                "avg_latency_ms": round(row[3], 2) if row[3] else 0.0,
            }

    def delete_old_inference_records(self, days: int = 30) -> int:
        """Delete inference records older than N days. Returns count deleted."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        with self.get_session() as session:
            # InferenceRecord.timestamp is a float (epoch seconds)
            cutoff_ts = cutoff.timestamp()
            count = (
                session.query(InferenceRecord)
                .filter(InferenceRecord.timestamp < cutoff_ts)
                .delete()
            )
            session.commit()
        if count:
            logger.info("database.inference_cleaned", deleted=count, cutoff_days=days)
        return count

    # ── Feedback entries ──

    def save_feedback(self, record: FeedbackRecord) -> FeedbackRecord:
        """Save a feedback entry to the database."""
        with self.get_session() as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            logger.debug(
                "database.feedback_saved",
                feedback_id=record.feedback_id,
                feedback_type=record.feedback_type,
            )
            return record

    def get_feedback(self, feedback_id: str) -> FeedbackRecord | None:
        """Get a single feedback entry by feedback_id."""
        with self.get_session() as session:
            return session.scalar(
                select(FeedbackRecord).where(FeedbackRecord.feedback_id == feedback_id)
            )

    def get_pending_feedback(
        self,
        camera_id: str | None = None,
        feedback_type: str | None = None,
        limit: int = 500,
    ) -> list[FeedbackRecord]:
        """Get feedback entries with status='pending', optionally filtered."""
        with self.get_session() as session:
            stmt = (
                select(FeedbackRecord)
                .where(FeedbackRecord.status == FeedbackStatus.PENDING)
                .order_by(FeedbackRecord.created_at.asc())
            )
            if camera_id:
                stmt = stmt.where(FeedbackRecord.camera_id == camera_id)
            if feedback_type:
                stmt = stmt.where(FeedbackRecord.feedback_type == feedback_type)
            stmt = stmt.limit(limit)
            return list(session.scalars(stmt).all())

    def mark_feedback_processed(
        self,
        feedback_ids: list[str],
        trained_into: str,
    ) -> int:
        """Bulk-mark feedback entries as processed with the model version they fed into.

        Returns the number of records updated.
        """
        if not feedback_ids:
            return 0
        now = datetime.now(timezone.utc)
        updated = 0
        with self.get_session() as session:
            # Bulk update — chunk to stay within SQLite's 999 variable limit
            for i in range(0, len(feedback_ids), 900):
                chunk = feedback_ids[i : i + 900]
                result = session.execute(
                    update(FeedbackRecord)
                    .where(
                        FeedbackRecord.feedback_id.in_(chunk),
                        FeedbackRecord.status == FeedbackStatus.PENDING,
                    )
                    .values(
                        status=FeedbackStatus.PROCESSED,
                        trained_into=trained_into,
                        processed_at=now,
                    )
                )
                updated += result.rowcount
            session.commit()
        logger.info(
            "database.feedback_batch_processed",
            count=updated,
            trained_into=trained_into,
        )
        return updated

    def skip_feedback(self, feedback_ids: list[str], reason: str | None = None) -> int:
        """Mark feedback entries as skipped (will not be used for training).

        Returns the number of records updated.
        """
        if not feedback_ids:
            return 0
        updated = 0
        with self.get_session() as session:
            for fid in feedback_ids:
                record = session.scalar(
                    select(FeedbackRecord).where(FeedbackRecord.feedback_id == fid)
                )
                if record and record.status == FeedbackStatus.PENDING:
                    record.status = FeedbackStatus.SKIPPED
                    if reason:
                        record.notes = (record.notes or "") + f" [skip: {reason}]"
                    updated += 1
            session.commit()
        return updated

    def get_feedback_summary(self, camera_id: str | None = None) -> dict:
        """Return feedback counts grouped by type and status."""
        with self.get_session() as session:
            stmt = select(
                FeedbackRecord.feedback_type,
                FeedbackRecord.status,
                sa_func.count(),
            ).group_by(FeedbackRecord.feedback_type, FeedbackRecord.status)
            if camera_id:
                stmt = stmt.where(FeedbackRecord.camera_id == camera_id)
            rows = session.execute(stmt).all()

        summary: dict = {"total": 0, "by_type": {}, "by_status": {}}
        for fb_type, status, count in rows:
            summary["total"] += count
            summary["by_type"].setdefault(fb_type, 0)
            summary["by_type"][fb_type] += count
            summary["by_status"].setdefault(status, 0)
            summary["by_status"][status] += count
        return summary

    def list_feedback(
        self,
        camera_id: str | None = None,
        feedback_type: str | None = None,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[FeedbackRecord]:
        """List feedback entries with optional filters."""
        with self.get_session() as session:
            stmt = select(FeedbackRecord).order_by(FeedbackRecord.created_at.desc())
            if camera_id:
                stmt = stmt.where(FeedbackRecord.camera_id == camera_id)
            if feedback_type:
                stmt = stmt.where(FeedbackRecord.feedback_type == feedback_type)
            if status:
                stmt = stmt.where(FeedbackRecord.status == status)
            stmt = stmt.offset(offset).limit(limit)
            return list(session.scalars(stmt).all())

    # ── User management ──

    def create_user(
        self,
        username: str,
        password_hash: str,
        role: str = "viewer",
        display_name: str | None = None,
    ) -> User:
        """Create a new user record."""
        with self.get_session() as session:
            user = User(
                username=username,
                password_hash=password_hash,
                role=role,
                display_name=display_name,
            )
            session.add(user)
            session.commit()
            session.refresh(user)
            logger.info("database.user_created", username=username, role=role)
            return user

    def get_user(self, username: str) -> User | None:
        """Get a user by username."""
        with self.get_session() as session:
            return session.scalar(select(User).where(User.username == username))

    def get_all_users(self) -> list[User]:
        """Return all users ordered by username."""
        with self.get_session() as session:
            return list(session.scalars(select(User).order_by(User.username)).all())

    def update_user(self, username: str, **kwargs) -> bool:
        """Update user fields. Returns True if the user was found and updated."""
        with self.get_session() as session:
            user = session.scalar(select(User).where(User.username == username))
            if user is None:
                return False
            for key, value in kwargs.items():
                if key in _USER_UPDATABLE_FIELDS and hasattr(user, key):
                    setattr(user, key, value)
            session.commit()
            return True

    def delete_user(self, username: str) -> bool:
        """Delete a user. Returns True if deleted."""
        with self.get_session() as session:
            user = session.scalar(select(User).where(User.username == username))
            if user is None:
                return False
            session.delete(user)
            session.commit()
            logger.info("database.user_deleted", username=username)
            return True

    def user_count(self) -> int:
        """Return total number of users."""
        with self.get_session() as session:
            return session.scalar(select(sa_func.count()).select_from(User)) or 0

    # ── Alert recordings ──

    def create_region(
        self,
        name: str,
        owner: str,
        phone: str | None = None,
    ) -> Region:
        """Create a managed region/contact entry."""
        with self.get_session() as session:
            region = Region(name=name, owner=owner, phone=phone)
            session.add(region)
            session.commit()
            session.refresh(region)
            logger.info("database.region_created", region_id=region.id, name=name)
            return region

    def get_region(self, region_id: int) -> Region | None:
        """Get a region by primary key."""
        with self.get_session() as session:
            return session.scalar(select(Region).where(Region.id == region_id))

    def get_region_by_name(self, name: str) -> Region | None:
        """Get a region by unique name."""
        with self.get_session() as session:
            return session.scalar(select(Region).where(Region.name == name))

    def get_regions(
        self,
        *,
        name: str | None = None,
        owner: str | None = None,
        phone: str | None = None,
    ) -> list[Region]:
        """Return regions filtered by fuzzy query fields."""
        with self.get_session() as session:
            stmt = select(Region).order_by(Region.created_at.desc(), Region.id.desc())
            if name:
                stmt = stmt.where(Region.name.like(f"%{name}%"))
            if owner:
                stmt = stmt.where(Region.owner.like(f"%{owner}%"))
            if phone:
                stmt = stmt.where(Region.phone.like(f"%{phone}%"))
            return list(session.scalars(stmt).all())

    def update_region(self, region_id: int, **kwargs) -> bool:
        """Update editable fields on a region."""
        with self.get_session() as session:
            region = session.scalar(select(Region).where(Region.id == region_id))
            if region is None:
                return False
            for key, value in kwargs.items():
                if key in _REGION_UPDATABLE_FIELDS and hasattr(region, key):
                    setattr(region, key, value)
            session.commit()
            return True

    def delete_region(self, region_id: int) -> bool:
        """Delete a region by primary key."""
        with self.get_session() as session:
            region = session.scalar(select(Region).where(Region.id == region_id))
            if region is None:
                return False
            session.delete(region)
            session.commit()
            logger.info("database.region_deleted", region_id=region_id, name=region.name)
            return True

    def save_alert_recording(self, record: AlertRecordingRecord) -> AlertRecordingRecord:
        """Save an alert recording metadata record."""
        with self.get_session() as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            logger.debug(
                "database.alert_recording_saved",
                alert_id=record.alert_id,
            )
            return record

    def get_alert_recording(self, alert_id: str) -> AlertRecordingRecord | None:
        """Get recording metadata for an alert."""
        with self.get_session() as session:
            return session.scalar(
                select(AlertRecordingRecord).where(
                    AlertRecordingRecord.alert_id == alert_id
                )
            )

    def get_alert_recordings_batch(self, alert_ids: list[str]) -> dict[str, AlertRecordingRecord]:
        """Get recording records for multiple alerts in one query.

        Returns dict mapping alert_id -> AlertRecordingRecord.
        """
        if not alert_ids:
            return {}
        with self.get_session() as session:
            records = session.scalars(
                select(AlertRecordingRecord).where(
                    AlertRecordingRecord.alert_id.in_(alert_ids)
                )
            ).all()
            return {r.alert_id: r for r in records}

    def update_alert_recording_status(
        self,
        alert_id: str,
        status: str,
        frame_count: int | None = None,
        end_timestamp: float | None = None,
        file_size_bytes: int | None = None,
    ) -> bool:
        """Update the status (and optional metadata) of an alert recording."""
        with self.get_session() as session:
            record = session.scalar(
                select(AlertRecordingRecord).where(
                    AlertRecordingRecord.alert_id == alert_id
                )
            )
            if record is None:
                return False
            record.status = status
            if frame_count is not None:
                record.frame_count = frame_count
            if end_timestamp is not None:
                record.end_timestamp = end_timestamp
            if file_size_bytes is not None:
                record.file_size_bytes = file_size_bytes
            session.commit()
            return True

    def delete_alert_recording_metadata(self, alert_id: str) -> str | None:
        """Delete recording metadata for one alert and return its path if found."""
        with self.get_session() as session:
            record = session.scalar(
                select(AlertRecordingRecord).where(
                    AlertRecordingRecord.alert_id == alert_id
                )
            )
            if record is None:
                return None
            recording_path = record.recording_path
            session.delete(record)
            session.commit()
            logger.info("database.alert_recording_deleted", alert_id=alert_id)
            return recording_path

    def cleanup_old_recordings(self, max_age_days: int = 30) -> int:
        """Delete recording records older than max_age_days. Returns count."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
        with self.get_session() as session:
            count = (
                session.query(AlertRecordingRecord)
                .filter(AlertRecordingRecord.created_at < cutoff)
                .delete()
            )
            session.commit()
        if count:
            logger.info("database.recordings_cleaned", deleted=count, cutoff_days=max_age_days)
        return count

    # ── Labeling queue (active learning) ──

    def save_labeling_entry(self, record: LabelingQueueRecord) -> LabelingQueueRecord:
        """Save an uncertain frame to the labeling queue."""
        with self.get_session() as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            logger.debug(
                "database.labeling_entry_saved",
                camera_id=record.camera_id,
                frame_number=record.frame_number,
            )
            return record

    def get_labeling_queue(
        self,
        camera_id: str | None = None,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[LabelingQueueRecord]:
        """Get labeling queue entries with optional filters."""
        with self.get_session() as session:
            stmt = select(LabelingQueueRecord).order_by(
                LabelingQueueRecord.entropy.desc(),
                LabelingQueueRecord.created_at.desc(),
            )
            if camera_id:
                stmt = stmt.where(LabelingQueueRecord.camera_id == camera_id)
            if status:
                stmt = stmt.where(LabelingQueueRecord.status == status)
            else:
                stmt = stmt.where(
                    LabelingQueueRecord.status == LabelingQueueStatus.PENDING
                )
            stmt = stmt.offset(offset).limit(limit)
            return list(session.scalars(stmt).all())

    def label_entry(
        self,
        entry_id: int,
        label: str,
        labeled_by: str,
    ) -> LabelingQueueRecord | None:
        """Label an entry in the labeling queue. Returns updated record or None."""
        with self.get_session() as session:
            record = session.scalar(
                select(LabelingQueueRecord).where(LabelingQueueRecord.id == entry_id)
            )
            if record is None:
                return None
            record.label = label
            record.labeled_by = labeled_by
            record.labeled_at = datetime.now(timezone.utc)
            record.status = LabelingQueueStatus.LABELED
            session.commit()
            session.refresh(record)
            return record

    def get_labeling_stats(self, camera_id: str | None = None) -> dict:
        """Return labeling queue statistics."""
        with self.get_session() as session:
            base = select(
                LabelingQueueRecord.status,
                sa_func.count(),
            ).group_by(LabelingQueueRecord.status)
            if camera_id:
                base = base.where(LabelingQueueRecord.camera_id == camera_id)
            rows = session.execute(base).all()

        stats: dict = {"total": 0, "pending": 0, "labeled": 0, "skipped": 0}
        for status_val, count in rows:
            stats["total"] += count
            stats[status_val] = count

        # Count labels by type and untrained labeled entries
        with self.get_session() as session:
            label_stmt = (
                select(LabelingQueueRecord.label, sa_func.count())
                .where(LabelingQueueRecord.status == LabelingQueueStatus.LABELED)
                .group_by(LabelingQueueRecord.label)
            )
            if camera_id:
                label_stmt = label_stmt.where(LabelingQueueRecord.camera_id == camera_id)
            label_rows = session.execute(label_stmt).all()

            untrained_stmt = (
                select(sa_func.count())
                .select_from(LabelingQueueRecord)
                .where(
                    LabelingQueueRecord.status == LabelingQueueStatus.LABELED,
                    LabelingQueueRecord.trained_into.is_(None),
                )
            )
            if camera_id:
                untrained_stmt = untrained_stmt.where(
                    LabelingQueueRecord.camera_id == camera_id
                )
            untrained_labeled = int(session.scalar(untrained_stmt) or 0)

        stats["untrained_labeled"] = untrained_labeled
        stats["by_label"] = {label: count for label, count in label_rows if label}
        return stats

    def get_labeled_entries(
        self,
        camera_id: str | None = None,
        label: str | None = None,
        trained_into: str | None = None,
        limit: int = 500,
        *,
        zone_id: str | None = None,
        single_scope: bool = False,
    ) -> list[LabelingQueueRecord]:
        """Return oldest labels, optionally selecting one camera/zone before limiting.

        A single-scope training job uses the largest eligible group, breaking
        ties by the oldest label. Legacy empty zones belong to "default".
        """
        with self.get_session() as session:
            stmt = (
                select(LabelingQueueRecord)
                .where(LabelingQueueRecord.status == LabelingQueueStatus.LABELED)
            )
            if camera_id:
                stmt = stmt.where(LabelingQueueRecord.camera_id == camera_id)
            if label:
                stmt = stmt.where(LabelingQueueRecord.label == label)
            if trained_into is not None:
                if trained_into == "":
                    stmt = stmt.where(LabelingQueueRecord.trained_into.is_(None))
                else:
                    stmt = stmt.where(LabelingQueueRecord.trained_into == trained_into)
            zone = sa_func.coalesce(sa_func.nullif(LabelingQueueRecord.zone_id, ""), "default")
            if zone_id is not None:
                stmt = stmt.where(zone == (zone_id or "default"))
            if single_scope and (not camera_id or zone_id is None):
                camera = LabelingQueueRecord.camera_id
                best = (
                    stmt.with_only_columns(camera, zone.label("zone_id"))
                    .group_by(camera, zone)
                    .order_by(
                        sa_func.count().desc(),
                        sa_func.min(LabelingQueueRecord.labeled_at),
                        sa_func.min(LabelingQueueRecord.id),
                    )
                    .limit(1)
                    .subquery()
                )
                stmt = stmt.join(best, (camera == best.c.camera_id) & (zone == best.c.zone_id))
            stmt = stmt.order_by(LabelingQueueRecord.labeled_at, LabelingQueueRecord.id).limit(limit)
            return list(session.scalars(stmt).all())

    def mark_labeling_trained(
        self,
        entry_ids: list[int],
        trained_into: str,
    ) -> int:
        """Mark labeled entries as consumed by a training run."""
        if not entry_ids:
            return 0
        updated = 0
        with self.get_session() as session:
            for i in range(0, len(entry_ids), 900):
                chunk = entry_ids[i : i + 900]
                result = session.execute(
                    update(LabelingQueueRecord)
                    .where(
                        LabelingQueueRecord.id.in_(chunk),
                        LabelingQueueRecord.status == LabelingQueueStatus.LABELED,
                    )
                    .values(trained_into=trained_into)
                )
                updated += result.rowcount
            session.commit()
        logger.info(
            "database.labeling_batch_trained",
            count=updated,
            trained_into=trained_into,
        )
        return updated

    def close(self) -> None:
        """Close the database engine."""
        if self._engine:
            self._engine.dispose()
