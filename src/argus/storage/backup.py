"""Database and configuration backup/restore.

Provides automated SQLite backup using the backup API (online, non-blocking),
and manages backup lifecycle including rotation and restore.
"""
from __future__ import annotations

import re
import shutil
import sqlite3
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path

import structlog

logger = structlog.get_logger()

_BACKUP_NAME_RE = re.compile(r"^argus_backup_\d{8}_\d{6}(?:_\d+)?$")


class BackupManager:
    """Manages database and configuration backups."""

    def __init__(
        self,
        database_url: str = "sqlite:///data/db/argus.db",
        backup_dir: str | Path = "data/backups",
        max_backups: int = 10,
    ):
        self._db_path = database_url.replace("sqlite:///", "")
        self._backup_dir = Path(backup_dir)
        self._backup_dir.mkdir(parents=True, exist_ok=True)
        self._max_backups = max_backups

    def _resolve_backup_dir(self, backup_name: str) -> Path | None:
        """Validate backup_name and verify it stays directly inside _backup_dir."""
        if (
            not isinstance(backup_name, str)
            or not _BACKUP_NAME_RE.fullmatch(backup_name)
        ):
            return None
        backup_root = self._backup_dir.resolve()
        candidate = (self._backup_dir / backup_name).resolve()
        if candidate.parent != backup_root:
            return None
        return candidate

    def _allocate_backup_dir(self, ts: str) -> Path:
        """Atomically allocate a unique backup directory for timestamp *ts*."""
        base_name = f"argus_backup_{ts}"
        for suffix in range(1000):
            name = base_name if suffix == 0 else f"{base_name}_{suffix:03d}"
            candidate = self._backup_dir / name
            try:
                candidate.mkdir(parents=True, exist_ok=False)
                return candidate
            except FileExistsError:
                continue
        raise RuntimeError(f"Could not allocate unique backup directory for {ts}")

    def create_backup(self, include_models: bool = False) -> dict:
        """Create a full backup. Returns metadata dict with path, size, duration."""
        start = time.monotonic()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = self._allocate_backup_dir(ts)

        result: dict = {
            "timestamp": ts,
            "name": backup_path.name,
            "path": str(backup_path),
            "files": [],
            "ok": True,
        }

        # 1. SQLite online backup (safe even while database is in use)
        db_backup = backup_path / "argus.db"
        try:
            with (
                closing(sqlite3.connect(self._db_path)) as src,
                closing(sqlite3.connect(str(db_backup))) as dst,
            ):
                src.backup(dst)
            result["files"].append(str(db_backup))
            logger.info("backup.database_ok", path=str(db_backup))
        except Exception as e:
            logger.error("backup.database_failed", error=str(e))
            result["db_error"] = str(e)
            result["ok"] = False
            # Clean up the incomplete backup directory and NEVER rotate out
            # healthy older backups when the new database backup failed.
            shutil.rmtree(backup_path, ignore_errors=True)
            duration = time.monotonic() - start
            result["duration_seconds"] = round(duration, 2)
            result["size_bytes"] = 0
            result["size_mb"] = 0.0
            return result

        # 2. Copy configs
        configs_src = Path("configs")
        if configs_src.exists():
            configs_dst = backup_path / "configs"
            shutil.copytree(configs_src, configs_dst, dirs_exist_ok=True)
            result["files"].append(str(configs_dst))

        # 3. Optionally copy models
        if include_models:
            for src_dir_name in ("data/models", "data/exports"):
                src_dir = Path(src_dir_name)
                if src_dir.exists():
                    dst_dir = backup_path / src_dir_name
                    shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
                    result["files"].append(str(dst_dir))

        duration = time.monotonic() - start
        result["duration_seconds"] = round(duration, 2)

        # Calculate total size
        total_size = sum(f.stat().st_size for f in backup_path.rglob("*") if f.is_file())
        result["size_bytes"] = total_size
        result["size_mb"] = round(total_size / (1024 * 1024), 2)

        logger.info("backup.complete", path=str(backup_path), size_mb=result["size_mb"], duration=f"{duration:.1f}s")

        # Rotate old backups only after a complete backup succeeded
        self._rotate_backups()

        return result

    def restore_database(self, backup_name: str) -> bool:
        """Restore database from a backup using SQLite's online backup API.

        Using ``src_conn.backup(dst_conn)`` replaces pages inside a proper
        SQLite transaction so WAL sidecar files (``-wal`` / ``-shm``) stay
        consistent and cannot replay stale transactions onto the restored DB.
        Returns True on success.
        """
        backup_dir = self._resolve_backup_dir(backup_name)
        if backup_dir is None:
            logger.warning("restore.invalid_backup_name", name=backup_name)
            return False

        backup_path = backup_dir / "argus.db"
        if not backup_path.is_file():
            logger.error("restore.not_found", path=str(backup_path))
            return False

        target = Path(self._db_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Create a safety copy of current db before overwriting
        safety = target.with_suffix(".db.pre_restore")
        try:
            if target.exists():
                try:
                    with (
                        closing(sqlite3.connect(str(target))) as cur_conn,
                        closing(sqlite3.connect(str(safety))) as safe_conn,
                    ):
                        cur_conn.backup(safe_conn)
                except sqlite3.DatabaseError:
                    shutil.copy2(target, safety)

            with (
                closing(sqlite3.connect(str(backup_path))) as src_conn,
                closing(sqlite3.connect(str(target))) as dst_conn,
            ):
                src_conn.backup(dst_conn)
            logger.info("restore.complete", source=str(backup_path), target=str(target))
            return True
        except Exception as e:
            logger.error("restore.failed", error=str(e))
            # Attempt to restore safety copy
            if safety.exists():
                try:
                    with (
                        closing(sqlite3.connect(str(safety))) as safe_conn,
                        closing(sqlite3.connect(str(target))) as dst_conn,
                    ):
                        safe_conn.backup(dst_conn)
                except Exception:
                    logger.warning("restore.safety_rollback_failed", exc_info=True)
            return False

    def list_backups(self) -> list[dict]:
        """List all available backups with metadata."""
        backups = []
        if not self._backup_dir.exists():
            return backups

        for entry in sorted(self._backup_dir.iterdir(), reverse=True):
            if not entry.is_dir() or not entry.name.startswith("argus_backup_"):
                continue
            total_size = sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
            has_db = (entry / "argus.db").exists()
            has_configs = (entry / "configs").exists()
            has_models = (entry / "data" / "models").exists()

            # Parse timestamp from name (supports optional _NNN collision suffix)
            ts_str = entry.name.replace("argus_backup_", "", 1)
            try:
                ts = datetime.strptime(ts_str[:15], "%Y%m%d_%H%M%S")
                created = ts.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                created = ts_str

            backups.append({
                "name": entry.name,
                "created": created,
                "size_mb": round(total_size / (1024 * 1024), 2),
                "has_db": has_db,
                "has_configs": has_configs,
                "has_models": has_models,
            })
        return backups

    def delete_backup(self, backup_name: str) -> bool:
        """Delete a specific backup."""
        path = self._resolve_backup_dir(backup_name)
        if path is None:
            logger.warning("backup.delete_invalid_name", name=backup_name)
            return False
        if not path.exists() or not path.is_dir():
            return False
        shutil.rmtree(path)
        logger.info("backup.deleted", name=backup_name)
        return True

    def _rotate_backups(self) -> None:
        """Remove oldest backups exceeding max_backups."""
        backups = sorted(
            [d for d in self._backup_dir.iterdir() if d.is_dir() and d.name.startswith("argus_backup_")],
            key=lambda p: p.name,
        )
        while len(backups) > self._max_backups:
            oldest = backups.pop(0)
            shutil.rmtree(oldest)
            logger.info("backup.rotated", removed=oldest.name)
