# -*- coding: utf-8 -*-
"""
logger/custom_logger.py

Structured logging, configured once per process.

Design notes:
  - Configuration is idempotent. Every module does
    `CustomLogger().get_logger(__name__)` at import time; the original
    version created a new timestamped log file and rebuilt all handlers
    on each of those calls, leaving one file per import and only the last
    handler set alive.
  - JSON to file always (machine-readable, ships to a log aggregator).
    Human-readable console locally, JSON console in deployed environments
    where stdout is collected.
  - Tracebacks are rendered structurally, so logger.exception() actually
    carries the traceback into the JSON record.
  - Log directory is anchored to the project root, not os.getcwd(), so
    output lands in the same place regardless of where you invoke from.
"""

from __future__ import annotations

import atexit
import logging
import logging.handlers
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import structlog

# Anchor to the project root rather than the working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Process-wide state. Configuration happens exactly once.
_CONFIGURED = False
_LOG_FILE_PATH: Optional[Path] = None


def _resolve_settings() -> tuple[str, Path, bool]:
    """Read log level, directory, and environment from settings if available.

    Falls back to defaults so logging still works before settings exist or
    if settings themselves fail to load — a config error should surface as
    a log line, not as an import-time crash in the logger.
    """
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    log_dir = PROJECT_ROOT / "logs"
    is_local = os.getenv("ENVIRONMENT", "local").lower() == "local"

    try:
        from config.settings import settings

        level = settings.log_level
        is_local = settings.is_local
    except Exception:
        pass

    return level, log_dir, is_local


class CustomLogger:
    """Factory for structured loggers.

    Usage is unchanged from the original:

        logger = CustomLogger().get_logger(__name__)
        logger.info("pdf_parsing_started", pdf_path=str(path), pages=12)
    """

    def __init__(
        self,
        log_dir: Optional[str | Path] = None,
        level: Optional[str] = None,
        json_console: Optional[bool] = None,
        max_bytes: int = 10 * 1024 * 1024,
        backup_count: int = 5,
    ):
        resolved_level, resolved_dir, is_local = _resolve_settings()

        self.level = (level or resolved_level).upper()
        self.log_dir = Path(log_dir) if log_dir else resolved_dir
        self.json_console = (
            json_console if json_console is not None else not is_local
        )
        self.max_bytes = max_bytes
        self.backup_count = backup_count

        self._configure_once()

    # ------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------

    def _configure_once(self) -> None:
        global _CONFIGURED, _LOG_FILE_PATH

        if _CONFIGURED:
            return

        # File logging is best-effort. In a container the log directory
        # may be unwritable (non-root user) and file logs are lost on
        # exit anyway — Docker and CloudWatch capture stdout, which is
        # where container logs belong.
        file_logging = True
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            probe = self.log_dir / ".write_test"
            probe.touch()
            probe.unlink()
        except (PermissionError, OSError):
            file_logging = False

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        _LOG_FILE_PATH = (
            self.log_dir / f"app_{stamp}_{os.getpid()}.log" if file_logging else None
        )

        numeric_level = getattr(logging, self.level, logging.INFO)

        # --- File: rotating, always JSON (skipped when unwritable) ---
        file_handler = None if not file_logging else logging.handlers.RotatingFileHandler(
            _LOG_FILE_PATH,
            maxBytes=self.max_bytes,
            backupCount=self.backup_count,
            encoding="utf-8",
        )
        if file_handler is not None:
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(
            structlog.stdlib.ProcessorFormatter(
                # dict_tracebacks belongs here, not in the shared chain: it
                # emits a structured list that ConsoleRenderer cannot render.
                processors=[
                    structlog.processors.dict_tracebacks,
                    structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                    structlog.processors.JSONRenderer(),
                ],
                foreign_pre_chain=self._shared_processors(),
            )
        )

        # --- Console: readable locally, JSON when deployed ---
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(
            structlog.stdlib.ProcessorFormatter(
                processors=(
                    [
                        structlog.processors.dict_tracebacks,
                        structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                        structlog.processors.JSONRenderer(),
                    ]
                    if self.json_console
                    else [
                        structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                        # ConsoleRenderer formats exc_info itself.
                        structlog.dev.ConsoleRenderer(
                            colors=sys.stdout.isatty()
                        ),
                    ]
                ),
                foreign_pre_chain=self._shared_processors(),
            )
        )

        root = logging.getLogger()
        root.handlers.clear()
        if file_logging:
            root.addHandler(file_handler)
        root.addHandler(console_handler)
        root.setLevel(numeric_level)

        # Third-party libraries are noisy at INFO.
        for noisy in ("pdfminer", "PIL", "urllib3", "httpx", "httpcore"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        structlog.configure(
            processors=[
                structlog.contextvars.merge_contextvars,  # request/trace context
                structlog.stdlib.add_log_level,
                structlog.stdlib.add_logger_name,
                structlog.processors.TimeStamper(
                    fmt="iso", utc=True, key="timestamp"
                ),
                structlog.processors.StackInfoRenderer(),
                # exc_info is left un-rendered here; each handler's
                # ProcessorFormatter renders it in its own format.
                structlog.processors.EventRenamer(to="event"),
                structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
            ],
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=True,
        )

        _CONFIGURED = True
        atexit.register(logging.shutdown)

    @staticmethod
    def _shared_processors() -> list:
        """Applied to records from stdlib loggers in third-party libraries."""
        return [
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
        ]

    # ------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------

    def get_logger(self, name: Optional[str] = None) -> Any:
        """Return a bound structlog logger.

        Pass __name__ for a dotted module path. A __file__ path is
        accepted too and reduced to its basename.
        """
        if name is None:
            name = "app"
        elif name.endswith(".py") or os.sep in name:
            name = Path(name).stem

        return structlog.get_logger(name)

    @property
    def log_file_path(self) -> Optional[Path]:
        return _LOG_FILE_PATH


# ------------------------------------------------------------
# Convenience
# ------------------------------------------------------------

def get_logger(name: Optional[str] = None) -> Any:
    """Shorthand for CustomLogger().get_logger(name)."""
    return CustomLogger().get_logger(name)


def bind_context(**kwargs: Any) -> None:
    """Attach values to every subsequent log line in this context.

    In Phase 3 this is how trace_id, tenant_id, and job_id ride along
    without being passed to every call site:

        bind_context(trace_id=tid, tenant_id=ctx.tenant_id)
    """
    structlog.contextvars.bind_contextvars(**kwargs)


def clear_context() -> None:
    """Drop bound context. Call at the end of a request or task."""
    structlog.contextvars.clear_contextvars()


if __name__ == "__main__":
    log = CustomLogger().get_logger(__name__)

    log.info("logger_smoke_test", component="custom_logger", ok=True)
    log.warning("example_warning", retry_in_seconds=5)

    bind_context(trace_id="abc123", tenant_id="t_demo")
    log.info("context_bound_line", note="trace_id and tenant_id ride along")
    clear_context()

    try:
        raise ValueError("intentional")
    except ValueError:
        log.exception("example_exception", stage="demo")

    print(f"\nLog file: {CustomLogger().log_file_path}")