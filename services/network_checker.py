"""Small, bounded Internet connectivity checks."""

import socket
import threading
import time

import requests


class NetworkChecker:
    """Check connectivity with a short-lived cache and bounded probes."""

    RXNAV_URL = "https://rxnav.nlm.nih.gov"
    FALLBACK_HOST = ("1.1.1.1", 443)
    CACHE_SECONDS = 5.0

    def __init__(self) -> None:
        """Initialize an empty result cache."""
        self._cached_result: tuple[float, bool] | None = None
        self._cache_lock = threading.Lock()

    def is_online(self, timeout: float = 1.5) -> bool:
        """Return whether a network probe succeeds within the requested budget."""
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or timeout <= 0
        ):
            return False

        now = time.monotonic()
        with self._cache_lock:
            if (
                self._cached_result is not None
                and now < self._cached_result[0]
            ):
                return self._cached_result[1]

        deadline = now + timeout
        online = self._probe_rxnav(deadline) or self._probe_fallback(deadline)

        with self._cache_lock:
            self._cached_result = (
                time.monotonic() + self.CACHE_SECONDS,
                online,
            )
        return online

    @staticmethod
    def _probe_rxnav(deadline: float) -> bool:
        """Probe RxNorm with a HEAD request and the remaining time budget."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            response = requests.head(
                NetworkChecker.RXNAV_URL,
                timeout=(remaining, remaining),
                allow_redirects=True,
            )
        except (requests.RequestException, OSError, ValueError):
            return False
        return response.status_code < 500

    @staticmethod
    def _probe_fallback(deadline: float) -> bool:
        """Fall back to a bounded TCP connection to Cloudflare DNS."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            with socket.create_connection(
                NetworkChecker.FALLBACK_HOST,
                timeout=remaining,
            ):
                return True
        except (OSError, ValueError):
            return False
