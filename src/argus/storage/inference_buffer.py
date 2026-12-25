"""Write-behind buffer for InferenceRecord DB persistence (Section 7).

Batches per-frame inference results and bulk-inserts them to the
inference_records table at configurable intervals.  This avoids
per-frame DB writes (20 writes/sec at 5 FPS x 4 cameras) and
instead does ~1200-row bulk inserts every 60 seconds.

Works alongside the existing disk-based InferenceRecordStore
which handles JSON + raw frame persistence for audit.
"""

from __future__ import annotations

import threading
import time
from collections import deque

import structlog

from argus.storage.database import Database
from argus.storage.models import InferenceRecord

logger = structlog.get_logger()


def _clone_inference_record(record: InferenceRecord) -> InferenceRecord:
    """Build a fresh transient ORM instance so retries never reuse detached state."""
    if not isinstance(record, InferenceRecord):
        return record
    kwargs = {
        "camera_id": record.camera_id,
        "zone_id": record.zone_id,
        "frame_number": record.frame_number,
        "timestamp": record.timestamp,
        "model_version_id": record.model_version_id,
        "anomaly_score": record.anomaly_score,
        "inference_latency_ms": record.inference_latency_ms,
        "was_alert": record.was_alert,
        "alert_id": record.alert_id,
        "deployment_stage": record.deployment_stage,
    }
    if record.created_at is not None:
        kwargs["created_at"] = record.created_at
    return InferenceRecord(**kwargs)


class InferenceBuffer:
    """Thread-safe write-behind buffer for inference record DB persistence.

    Usage:
        buffer = InferenceBuffer(database, flush_seconds=60, max_size=1000)
        buffer.start()
        ...
        buffer.append(InferenceRecord(...))  # called per-frame from pipeline
        ...
        buffer.stop()  # flushes remaining records
    """

    def __init__(
        self,
        database: Database,
        flush_seconds: int = 60,
        max_size: int = 1000,
    ):
        self._db = database
        self._flush_seconds = flush_seconds
        self._max_size = max_size
        self._buffer: deque[InferenceRecord] = deque()
        self._lock = threading.Lock()
        self._flush_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._total_flushed = 0
        self._last_overflow_warn: float = 0.0

    def start(self) -> None:
        """Start the background flush thread."""
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._flush_loop,
            name="inference-buffer",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "inference_buffer.started",
            flush_seconds=self._flush_seconds,
            max_size=self._max_size,
        )

    def stop(self) -> None:
        """Stop the flush thread, draining remaining records."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=15.0)
            self._thread = None
        # Final flush
        self._flush()

    def append(self, record: InferenceRecord) -> None:
        """Add an inference record to the buffer (thread-safe).

        If the buffer exceeds max_size, the oldest record is dropped
        with a warning log.
        """
        with self._lock:
            if len(self._buffer) >= self._max_size:
                self._buffer.popleft()
                now = time.monotonic()
                # Rate-limit overflow warnings: if drop persists, one line
                # every 5 min is enough to flag the condition without
                # flooding the log (each sustained overflow previously
                # produced ~1 line/min = 55+ identical warnings per hour).
                if now - self._last_overflow_warn > 300.0:
                    self._last_overflow_warn = now
                    logger.warning(
                        "inference_buffer.overflow",
                        size=self._max_size,
                        msg="oldest record dropped — flush may be too slow",
                    )
            self._buffer.append(record)

    def _flush_loop(self) -> None:
        """Background loop that flushes the buffer at intervals."""
        while not self._stop_event.is_set():
            self._stop_event.wait(timeout=self._flush_seconds)
            self._flush()

    def _flush(self) -> None:
        """Drain the buffer and bulk-insert to DB.

        Records are only removed from the buffer after a successful
        DB commit, preventing data loss on transient DB failures.
        """
        with self._flush_lock:
            with self._lock:
                if not self._buffer:
                    return
                batch = list(self._buffer)

            fresh_batch = [_clone_inference_record(rec) for rec in batch]
            try:
                count = self._db.save_inference_batch(fresh_batch)
                # Success — remove only the exact records from this batch,
                # preserving newer unflushed records if append() overflowed
                # max_size while save_inference_batch() was running.
                flushed_ids = {id(rec) for rec in batch}
                with self._lock:
                    while self._buffer and id(self._buffer[0]) in flushed_ids:
                        self._buffer.popleft()
                    self._last_overflow_warn = 0.0
                self._total_flushed += count
                logger.debug(
                    "inference_buffer.flushed",
                    count=count,
                    total=self._total_flushed,
                )
            except Exception:
                logger.error(
                    "inference_buffer.flush_failed",
                    batch_size=len(batch),
                    exc_info=True,
                )
                # Records remain untouched in the buffer for the next flush attempt.

    @property
    def pending_count(self) -> int:
        """Number of records waiting to be flushed."""
        with self._lock:
            return len(self._buffer)

    @property
    def total_flushed(self) -> int:
        """Total records flushed to DB since start."""
        return self._total_flushed
