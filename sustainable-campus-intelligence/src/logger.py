"""
src/logger.py
─────────────
Structured logging configuration using loguru.

Provides a single `logger` instance used across all modules.
Console output is human-readable in development; can be switched to
JSON for production log aggregation systems (Datadog, CloudWatch).
"""

import sys

from loguru import logger as _logger

from src.config import settings


def _configure_logger() -> None:
    """
    Remove loguru's default sink and re-add with project configuration.
    Called once at import time.
    """
    _logger.remove()  # Remove the default stderr handler

    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
        "<level>{message}</level>"
    )

    _logger.add(
        sys.stderr,
        format=log_format,
        level=settings.log_level.upper(),
        colorize=True,
        backtrace=True,   # Include full stack traces on exceptions
        diagnose=False,   # Set True in dev for variable values in traces
    )

    # Persistent log file — rotate at 10 MB, retain 7 days
    _logger.add(
        "logs/app.log",
        format=log_format,
        level=settings.log_level.upper(),
        rotation="10 MB",
        retention="7 days",
        compression="gz",
        backtrace=True,
        diagnose=False,
        enqueue=True,     # Thread-safe async logging
    )


_configure_logger()

# Re-export the configured logger as the module's public API
logger = _logger
