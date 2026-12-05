"""
logging configuration for InsureClaim-Vision.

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


# Project root = parent of the src/ folder that contains this file
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Constants: log file configuration
LOG_DIR = "logs"
LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"
MAX_LOG_SIZE = 5 * 1024 * 1024   # 5 MB
BACKUP_COUNT = 3                 # number of backup log files to keep

LOGGER_NAME = "insureclaim"
LOG_FORMAT = "[%(asctime)s] %(name)s - %(levelname)s - %(message)s"
_FILE_HANDLER_NAME = "insureclaim_file"
_CONSOLE_HANDLER_NAME = "insureclaim_console"

# Construct log file path
log_dir_path = os.path.join(PROJECT_ROOT, LOG_DIR)
os.makedirs(log_dir_path, exist_ok=True)
log_file_path = os.path.join(log_dir_path, LOG_FILE)


def _to_level(level) -> int:
    """Accepts 10 / 'DEBUG' logging.DEBUG and returns the numeric level."""
    if isinstance(level, str):
        return logging.getLevelName(level.upper())
    return int(level)


def _find_handler(logger: logging.Logger, name: str):
    return next((h for h in logger.handlers if h.get_name() == name), None)


def configure_logger(console_level = logging.INFO, file_level = logging.DEBUG,
                     log_to_file: bool = True) -> logging.Logger:
    """
    Configures the project logger with a rotating file handler and a console handler.
    Safe to call repeatedly (e.g. re-running a notebook cell): handlers are never duplicated.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False             # avoids duplicate lines when root already has handlers (Jupyter, ultralytics)

    formatter = logging.Formatter(LOG_FORMAT)

    # Console handler 
    console_handler = _find_handler(logger, _CONSOLE_HANDLER_NAME)
    if console_handler is None:
        console_handler = logging.StreamHandler()
        console_handler.set_name(_CONSOLE_HANDLER_NAME)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    console_handler.setLevel(_to_level(console_level))

    # File handler with rotation (delay=True: the file is created on the first message)
    file_handler = _find_handler(logger, _FILE_HANDLER_NAME)
    if log_to_file and file_handler is None:
        file_handler = RotatingFileHandler(log_file_path, maxBytes=MAX_LOG_SIZE,
                                           backupCount=BACKUP_COUNT, encoding="utf-8", delay=True)
        file_handler.set_name(_FILE_HANDLER_NAME)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    if file_handler is not None:
        file_handler.setLevel(_to_level(file_level))

    return logger

def get_logger(name: str = None) -> logging.Logger:
    """Returns a child of the project logger, e.g. get_logger(__name___)."""
    base = configure_logger() if not logging.getLogger(LOGGER_NAME).handlers \
        else logging.getLogger(LOGGER_NAME)
    if not name or name == LOGGER_NAME:
        return base
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


def set_console_level(level) -> None:
    handler = _find_handler(configure_logger(), _FILE_HANDLER_NAME)
    if handler is not None:
        handler.setLevel(_to_level(level))


def setup_notebook_logging(level="INFO", log_to_file: bool = False) -> logging.Logger:
    """Call once at the top of a notebook. Console only by default, so no log file per kernel."""
    return configure_logger(console_level=level, log_to_file=log_to_file)


# Configure the logger on import
configure_logger()