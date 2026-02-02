"""
Logging utilities for the pipeline.
"""
import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Setup logger with console and file handlers.

    Args:
        name: Logger name
        log_file: Path to log file (optional)
        level: Logging level
        format_string: Custom format string

    Returns:
        Configured logger
    """
    if format_string is None:
        format_string = (
            "%(asctime)s - %(name)s - %(levelname)s - "
            "%(filename)s:%(lineno)d - %(message)s"
        )

    formatter = logging.Formatter(format_string)

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()  # Clear existing handlers

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler (optional)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_run_logger(run_name: Optional[str] = None) -> logging.Logger:
    """
    Get logger for a specific training run.

    Args:
        run_name: Optional run name, defaults to timestamp

    Returns:
        Logger for the run
    """
    if run_name is None:
        run_name = datetime.now().strftime("%Y%m%d_%H%M%S")

    log_dir = Path("logs/runs")
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / f"{run_name}.log"

    return setup_logger(
        name=f"run.{run_name}",
        log_file=str(log_file),
        level=logging.INFO
    )


class LoggerContext:
    """Context manager for temporary logging setup."""

    def __init__(self, name: str, log_file: Optional[str] = None):
        self.name = name
        self.log_file = log_file
        self.logger = None
        self.original_handlers = []

    def __enter__(self):
        self.logger = setup_logger(self.name, self.log_file)
        return self.logger

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.logger:
            for handler in self.logger.handlers[:]:
                handler.close()
                self.logger.removeHandler(handler)
