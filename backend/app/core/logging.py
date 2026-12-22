"""Structured server logging with secret redaction and no personal medical data."""

from __future__ import annotations

import logging

from backend.app.core.security import redact_secrets


class _RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        return True


def configure_server_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the ``medclash.backend`` logger with secret redaction."""
    logger = logging.getLogger("medclash.backend")
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        handler.addFilter(_RedactingFilter())
        logger.addHandler(handler)
    return logger
