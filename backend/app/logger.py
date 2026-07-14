import logging
import os
from pathlib import Path

# backend/logs/app.log — always absolute, regardless of working directory
_BACKEND_DIR = Path(__file__).resolve().parent.parent   # backend/
_LOG_DIR = _BACKEND_DIR / "logs"
_LOG_FILE = _LOG_DIR / "app.log"


def setup_logger(name: str) -> logging.Logger:
    """
    Setup logger with console and file handlers.
    Logs are always written to backend/logs/app.log using an absolute path
    so the location never changes regardless of the working directory.
    Args:
        name: Logger name (use __name__ from the calling module)
    Returns:
        Configured logger instance
    """

    # Create logs directory if it doesn't exist
    _LOG_DIR.mkdir(parents=True, exist_ok=True)

    # Get or create logger with given name
    # (logging.getLogger returns the same instance for the same name,
    # which is what makes the duplicate-handler check below meaningful)
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if logger already exists
    # (e.g. setup_logger() is called again with the same module name)
    if logger.handlers:
        return logger

    # Set minimum logging level
    logger.setLevel(logging.INFO)

    # Console handler - shows logs in terminal
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # File handler - saves logs to backend/logs/app.log (absolute path)
    file_handler = logging.FileHandler(str(_LOG_FILE))
    file_handler.setLevel(logging.INFO)

    # Log format: timestamp - module - level - message
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    # Attach both handlers so logs go to terminal AND file simultaneously
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger