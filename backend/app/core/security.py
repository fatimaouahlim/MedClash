"""Security helpers: rate limiting and secret redaction."""

from __future__ import annotations

from collections import defaultdict, deque
import re
import threading
import time

_SECRET_PATTERN = re.compile(
    r"(AIza[0-9A-Za-z_-]{10,}|sk-[0-9A-Za-z_-]{10,}|Bearer\s+\S+)",
    re.IGNORECASE,
)


def redact_secrets(text: str) -> str:
    """Remove accidental API keys or bearer tokens from log strings."""
    return _SECRET_PATTERN.sub("[REDACTED]", str(text))


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = float(window_seconds)
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_id: str) -> bool:
        """Return True if ``client_id`` is within its request quota."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            queue = self._hits[client_id]
            while queue and queue[0] < cutoff:
                queue.popleft()
            if len(queue) >= self.max_requests:
                return False
            queue.append(now)
            return True
