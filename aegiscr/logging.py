"""Structured logging system for AegisCR."""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any


class JsonFormatter(logging.Formatter):
    """Formats log records as structured single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": time.time(),
            "monotonic_ns": time.monotonic_ns(),
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
        }

        # Include custom extra attributes if present
        for key, val in record.__dict__.items():
            if key not in (
                "args", "asctime", "created", "exc_info", "exc_text", "filename",
                "funcName", "id", "levelname", "levelno", "lineno", "module",
                "msecs", "message", "msg", "name", "pathname", "process",
                "processName", "relativeCreated", "stack_info", "thread", "threadName"
            ):
                payload[key] = val

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def setup_logger(
    name: str = "aegiscr",
    level: str = "INFO",
    as_json: bool = True,
) -> logging.Logger:
    """Configures and returns a structured logger."""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    # Avoid duplicate handlers
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        if as_json:
            handler.setFormatter(JsonFormatter())
        else:
            fmt = "%(asctime)s [%(levelname)s] [%(name)s] %(message)s"
            handler.setFormatter(logging.Formatter(fmt))
        logger.addHandler(handler)

    return logger


def get_logger(component: str = "core") -> logging.Logger:
    """Retrieves a namespaced logger for a given component."""
    return logging.getLogger(f"aegiscr.{component}")
