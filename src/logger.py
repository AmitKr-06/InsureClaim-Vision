"""
Project-wide logging configuration for InsureClaim-Vision.

Usage:
    from src.logger import get_logger

    logger = get_logger(__name__)
    logger.info("Pipeline started")
    logger.debug("Debug details")
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from datetime import datetime
from pathlib import Path
from typing import Optional

# Try to import from_root; fallback to project root detection
try:
    from from_root import from_root
except ImportError:
    def from_root() -> str:
        """Fallback: find project root by looking for params.yaml or .git"""
        current = Path(__file__).resolve()
        for parent in current.parents:
            if (parent / "params.yaml").exists() or (parent / ".git").exists():
                return str(parent)
        return str(current.parents[2])  # src/logger.py -> project root


# ─── Configuration ──────────────────────────────────────────────────────────
LOG_DIR_NAME = "logs"
MAX_LOG_SIZE = 5 * 1024 * 1024        # 5 MB
BACKUP_COUNT = 3                       # keep 3 rotated files
DEFAULT_FILE_LEVEL = logging.DEBUG
DEFAULT_CONSOLE_LEVEL = logging.INFO
DEFAULT_FORMAT = "[%(asctime)s] %(name)s - %(levelname)s - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _resolve_log_dir() -> Path:
    """Resolve log directory, creating if needed."""
    log_dir = Path(from_root()) / LOG_DIR_NAME
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir


def _make_log_filename() -> str:
    """Generate timestamped log filename."""
    return datetime.now().strftime("%m_%d_%Y_%H_%M_%S") + ".log"


# ─── Singleton Logger Setup ─────────────────────────────────────────────────
_logger_configured = False
_root_logger: Optional[logging.Logger] = None


def configure_logger(
    log_dir: Optional[Path] = None,
    log_filename: Optional[str] = None,
    file_level: int = DEFAULT_FILE_LEVEL,
    console_level: int = DEFAULT_CONSOLE_LEVEL,
    fmt: str = DEFAULT_FORMAT,
    datefmt: str = DATE_FORMAT,
    max_bytes: int = MAX_LOG_SIZE,
    backup_count: int = BACKUP_COUNT,
    capture_warnings: bool = True,
) -> logging.Logger:
    """
    Configure the root logger with rotating file + console handlers.
    Safe to call multiple times; subsequent calls are no-ops.
    """
    global _logger_configured, _root_logger

    if _logger_configured:
        return _root_logger

    log_dir = log_dir or _resolve_log_dir()
    log_filename = log_filename or _make_log_filename()
    log_file_path = log_dir / log_filename

    # Root logger
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)  # capture everything; handlers filter

    # Clear any existing handlers (e.g., from notebooks or pytest)
    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(fmt, datefmt=datefmt)

    # ── File handler (rotating) ────────────────────────────────────────────
    file_handler = RotatingFileHandler(
        log_file_path,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(file_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # ── Console handler ───────────────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Capture warnings from warnings.warn()
    if capture_warnings:
        logging.captureWarnings(True)

    _logger_configured = True
    _root_logger = logger

    logger.info(f"Logging initialized — file: {log_file_path}")
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a named logger for a module.
    Ensures root logger is configured on first call.
    """
    if not _logger_configured:
        configure_logger()
    return logging.getLogger(name)


def set_console_level(level: int) -> None:
    """Change console log level at runtime (e.g., for verbose CLI flags)."""
    if not _logger_configured:
        configure_logger()
    for h in logging.getLogger().handlers:
        if isinstance(h, logging.StreamHandler) and h.stream == sys.stdout:
            h.setLevel(level)


def set_file_level(level: int) -> None:
    """Change file log level at runtime."""
    if not _logger_configured:
        configure_logger()
    for h in logging.getLogger().handlers:
        if isinstance(h, RotatingFileHandler):
            h.setLevel(level)


# ─── Convenience: Quick setup for notebooks/scripts ────────────────────────
def setup_notebook_logging(level: int = logging.INFO) -> logging.Logger:
    """
    Minimal setup for Jupyter notebooks — console only, no file rotation.
    Call once at top of notebook.
    """
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    if logger.hasHandlers():
        logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(DEFAULT_FORMAT, datefmt=DATE_FORMAT))
    logger.addHandler(handler)

    return logger


# ─── Auto-configure on import (optional — comment out if not desired) ──────
# configure_logger()


# ─── Exports ────────────────────────────────────────────────────────────────
__all__ = [
    "configure_logger",
    "get_logger",
    "set_console_level",
    "set_file_level",
    "setup_notebook_logging",
]