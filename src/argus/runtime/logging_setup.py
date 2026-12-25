"""Logging + GPU-environment helpers used by ``argus.__main__``.

Extracted out of ``__main__.py`` so the entrypoint stays focused on
orchestration. Public surface:

- :func:`setup_file_logging` — attach a rotating file handler driven by
  the loaded :class:`LoggingConfig`. Console output is configured by the
  caller via ``structlog.configure``; this only adds the file sink.
- :func:`log_gpu_environment` — emit one structured log entry summarising
  PyTorch CUDA + OpenCV CUDA availability at startup, so an operator can
  tell from the log whether inference is GPU- or CPU-bound.
- :data:`SEVERITY_COLORS` / :data:`RESET` — ANSI colour table for the
  console alert banner.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

import structlog

from argus.config.schema import AlertSeverity

SEVERITY_COLORS = {
    AlertSeverity.INFO: "\033[36m",    # cyan
    AlertSeverity.LOW: "\033[33m",     # yellow
    AlertSeverity.MEDIUM: "\033[91m",  # light red
    AlertSeverity.HIGH: "\033[31;1m",  # bold red
}
RESET = "\033[0m"

logger = structlog.get_logger()


def setup_file_logging(config, log_level: int) -> None:
    """Configure structlog + stdlib logging with console and rotating file output.

    Routes all ``structlog.get_logger()`` events through Python's stdlib
    ``logging`` pipeline so both console and ``argus.log`` receive every
    structured event while honouring ``config.logging.log_format``.

    APScheduler is muted to WARNING because it emits two INFO lines per
    fire ("Running job" + "executed successfully"); on a 30s cadence
    across N jobs that dominates steady-state logs with no information
    value.
    """
    log_cfg = config.logging
    log_dir = Path(log_cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    shared_processors = [
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
    ]

    if log_cfg.log_format == "json":
        file_renderer = structlog.processors.JSONRenderer()
        console_renderer = structlog.processors.JSONRenderer()
    else:
        file_renderer = structlog.dev.ConsoleRenderer(colors=False)
        console_renderer = structlog.dev.ConsoleRenderer(colors=True)

    file_formatter = structlog.stdlib.ProcessorFormatter(
        processor=file_renderer,
        foreign_pre_chain=shared_processors,
    )
    console_formatter = structlog.stdlib.ProcessorFormatter(
        processor=console_renderer,
        foreign_pre_chain=shared_processors,
    )

    file_handler = RotatingFileHandler(
        filename=str(log_dir / "argus.log"),
        maxBytes=log_cfg.max_file_size_mb * 1024 * 1024,
        backupCount=log_cfg.backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(file_formatter)
    file_handler._argus_managed = True  # type: ignore[attr-defined]

    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(console_formatter)
    console_handler._argus_managed = True  # type: ignore[attr-defined]

    root_logger = logging.getLogger()
    for existing in list(root_logger.handlers):
        if getattr(existing, "_argus_managed", False):
            root_logger.removeHandler(existing)
            try:
                existing.close()
            except Exception:
                pass
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    root_logger.setLevel(log_level)

    processors = [
        structlog.stdlib.filter_by_level,
        *shared_processors,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.StackInfoRenderer(),
    ]
    if log_cfg.log_format == "json":
        processors.append(structlog.processors.format_exc_info)
    processors.append(structlog.stdlib.ProcessorFormatter.wrap_for_formatter)

    structlog.configure(
        processors=processors,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )

    logging.getLogger("apscheduler.executors.default").setLevel(logging.WARNING)
    logging.getLogger("apscheduler.scheduler").setLevel(logging.WARNING)


def log_gpu_environment() -> None:
    """Log GPU/CUDA availability at startup for operator visibility."""
    import cv2

    # PyTorch / CUDA
    try:
        import torch
        if torch.cuda.is_available():
            dev = torch.cuda.get_device_properties(0)
            logger.info(
                "env.cuda_available",
                device=torch.cuda.get_device_name(0),
                memory_mb=getattr(dev, "total_memory", getattr(dev, "total_mem", 0)) // (1024 * 1024),
                cuda_version=torch.version.cuda,
                torch_version=torch.__version__,
            )
        else:
            logger.warning(
                "env.cuda_unavailable",
                msg="CUDA not available — inference will run on CPU (slow)",
            )
    except ImportError:
        logger.warning(
            "env.torch_missing",
            msg="PyTorch not installed — GPU acceleration disabled",
        )

    # OpenCV CUDA
    cuda_count = cv2.cuda.getCudaEnabledDeviceCount() if hasattr(cv2, "cuda") else 0
    if cuda_count > 0:
        logger.info("env.opencv_cuda", devices=cuda_count)
    else:
        logger.info(
            "env.opencv_cuda_unavailable",
            msg="OpenCV CUDA not available — cv2 ops will use CPU",
        )
