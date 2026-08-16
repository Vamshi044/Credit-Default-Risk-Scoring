"""Logging setup shared by every script and module."""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-28s | %(message)s"
_DATEFMT = "%H:%M:%S"
_CONFIGURED = False


def setup_logging(level: str = "INFO", log_file: str | Path | None = None) -> None:
    """Configure the root logger once per process."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=_FORMAT,
        datefmt=_DATEFMT,
        handlers=handlers,
        force=True,
    )
    # These libraries are chatty at INFO and drown out our own output.
    for noisy in ("matplotlib", "numexpr", "shap", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)


@contextmanager
def timed(logger: logging.Logger, label: str):
    """Log the wall-clock duration of a block.

    Used liberally in the feature pipeline: on a low-RAM machine the slow
    steps are worth knowing about, and the timings go into the reports.
    """
    logger.info("START  %s", label)
    start = time.perf_counter()
    try:
        yield
    finally:
        logger.info("DONE   %s (%.1fs)", label, time.perf_counter() - start)
