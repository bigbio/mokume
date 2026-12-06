"""
Logging utilities for the mokume package.

This module provides functions for configuring logging, creating loggers,
and a decorator for logging execution times.
"""

import logging
import os
import sys
from typing import Optional, Dict, Any, Union
from datetime import datetime

# Default log format
DEFAULT_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Log levels dictionary for easy conversion from string
LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
    "critical": logging.CRITICAL,
}


class ContextAdapter(logging.LoggerAdapter):
    """
    A logger adapter that adds context information to log messages.

    This makes logs more useful for debugging by providing additional context.
    """

    def process(self, msg, kwargs):
        if self.extra:
            context_str = " ".join(f"{k}={v}" for k, v in self.extra.items())
            return f"{msg} [{context_str}]", kwargs
        return msg, kwargs


def get_logger(
    name: str, context: Optional[Dict[str, Any]] = None
) -> Union[logging.Logger, logging.LoggerAdapter]:
    """
    Get a logger with the specified name and optional context.

    Parameters
    ----------
    name : str
        The name of the logger.
    context : dict, optional
        Optional dictionary of context values to include in log messages.

    Returns
    -------
    logging.Logger or logging.LoggerAdapter
        A logger or logger adapter with the specified name and context.
    """
    logger = logging.getLogger(name)

    # If context is provided, return a ContextAdapter
    if context:
        return ContextAdapter(logger, context)

    return logger


def configure_logging(
    level: str = "info",
    log_file: Optional[str] = None,
    log_format: str = DEFAULT_LOG_FORMAT,
    date_format: str = DEFAULT_DATE_FORMAT,
    propagate: bool = True,
) -> None:
    """
    Configure the logging system for the application.

    Parameters
    ----------
    level : str
        The log level (debug, info, warning, error, critical).
    log_file : str, optional
        Optional path to a log file.
    log_format : str
        The format string for log messages.
    date_format : str
        The format string for timestamps.
    propagate : bool
        Whether to propagate logs to parent loggers.
    """
    # Convert level string to logging level
    log_level = LOG_LEVELS.get(level.lower(), logging.INFO)

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Remove existing handlers to avoid duplicate logs
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Create formatter
    formatter = logging.Formatter(log_format, date_format)

    # Configure console handler
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Configure file handler if log_file is specified
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    # Configure mokume loggers
    mokume_logger = logging.getLogger("mokume")
    mokume_logger.setLevel(log_level)
    mokume_logger.propagate = propagate


def log_execution_time(
    logger: Union[logging.Logger, logging.LoggerAdapter], level: int = logging.INFO
):
    """
    Decorator to log the execution time of a function.

    Parameters
    ----------
    logger : logging.Logger or logging.LoggerAdapter
        The logger to use.
    level : int
        The log level to use.

    Returns
    -------
    callable
        A decorator that logs the execution time of the decorated function.
    """

    def decorator(func):
        def wrapper(*args, **kwargs):
            start_time = datetime.now()
            logger.log(level, f"Starting {func.__name__}")

            try:
                result = func(*args, **kwargs)
                end_time = datetime.now()
                execution_time = end_time - start_time
                logger.log(level, f"Completed {func.__name__} in {execution_time}")
                return result
            except Exception as e:
                end_time = datetime.now()
                execution_time = end_time - start_time
                logger.exception(
                    f"Error in {func.__name__} after {execution_time}: {str(e)}"
                )
                raise

        return wrapper

    return decorator
