"""
Logging configuration for the mokume package.

This module provides functions to configure the logging system for the mokume package.
It should be imported and initialized at the start of the application.
"""

import os
import logging
from typing import Optional

from mokume.core.logger import configure_logging


def initialize_logging(
    level: str = "info",
    log_file: Optional[str] = None,
    log_format: Optional[str] = None,
    date_format: Optional[str] = None,
) -> None:
    """
    Initialize the logging system for the mokume package.

    This function should be called at the start of the application to configure
    the logging system. It sets up console and file logging with appropriate
    formatting.

    Parameters
    ----------
    level : str
        The log level (debug, info, warning, error, critical).
    log_file : str, optional
        Optional path to a log file.
    log_format : str, optional
        Optional format string for log messages.
    date_format : str, optional
        Optional format string for timestamps.
    """
    # Use environment variables if available
    env_level = os.environ.get("MOKUME_LOG_LEVEL", level)
    env_log_file = os.environ.get("MOKUME_LOG_FILE", log_file)

    # Configure logging
    configure_logging(
        level=env_level,
        log_file=env_log_file,
        log_format=log_format,
        date_format=date_format,
    )

    # Log initialization
    logger = logging.getLogger("mokume")
    logger.info("Logging initialized at level %s", env_level.upper())
    if env_log_file:
        logger.info("Log file: %s", env_log_file)
