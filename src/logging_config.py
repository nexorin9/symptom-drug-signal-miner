"""Logging configuration module.

This module provides centralized logging configuration for the entire project.
Logs are written to both console and file (logs/ directory).
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


# Default log directory
DEFAULT_LOG_DIR = Path("logs")


def setup_logging(
    verbose: bool = False,
    log_dir: Optional[Path] = None,
    module_name: Optional[str] = None,
) -> logging.Logger:
    """Set up logging configuration for the project.

    Args:
        verbose: If True, set log level to DEBUG. Otherwise, INFO.
        log_dir: Directory for log files. If None, uses logs/ in current directory.
        module_name: Name of the module (used for log file naming).

    Returns:
        Configured logger instance.
    """
    if log_dir is None:
        log_dir = DEFAULT_LOG_DIR

    # Create log directory if it doesn't exist
    log_dir.mkdir(parents=True, exist_ok=True)

    # Determine log level
    level = logging.DEBUG if verbose else logging.INFO

    # Create logger
    logger = logging.getLogger(module_name or "symptom_drug_miner")
    logger.setLevel(level)

    # Clear any existing handlers
    logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_format = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File handler
    if module_name:
        log_file = log_dir / f"{module_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    else:
        log_file = log_dir / f"symptom_drug_miner_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_format = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)

    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Get a logger instance.

    Args:
        name: Name of the logger. If None, returns root logger.

    Returns:
        Logger instance.
    """
    if name:
        return logging.getLogger(f"symptom_drug_miner.{name}")
    return logging.getLogger("symptom_drug_miner")


class LogContext:
    """Context manager for temporary log level changes."""

    def __init__(self, logger: logging.Logger, level: int):
        """Initialize with logger and temporary level.

        Args:
            logger: Logger to modify.
            level: Temporary log level.
        """
        self.logger = logger
        self.new_level = level
        self.old_level = logger.level

    def __enter__(self):
        self.logger.setLevel(self.new_level)
        return self.logger

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.logger.setLevel(self.old_level)
        return False


def log_exception(logger: logging.Logger, msg: str, exc: Exception) -> None:
    """Log an exception with full traceback.

    Args:
        logger: Logger instance.
        msg: Message to log.
        exc: Exception to log.
    """
    logger.exception(f"{msg}: {exc}", exc_info=True)


def log_function_call(logger: logging.Logger, func_name: str, **kwargs) -> None:
    """Log a function call with arguments.

    Args:
        logger: Logger instance.
        func_name: Name of the function being called.
        **kwargs: Function arguments.
    """
    args_str = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
    logger.debug(f"Calling {func_name}({args_str})")
