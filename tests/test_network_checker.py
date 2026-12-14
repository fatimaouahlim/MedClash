"""Offline tests for bounded network connectivity checks."""

from unittest.mock import Mock, patch

import requests

from services.network_checker import NetworkChecker


def test_is_online_returns_true_when_rxnav_head_succeeds() -> None:
    """A successful RxNorm response avoids the fallback probe."""
    response = Mock(status_code=200)
    checker = NetworkChecker()

    with (
        patch("services.network_checker.requests.head", return_value=response) as head,
        patch("services.network_checker.socket.create_connection") as connect,
    ):
        assert checker.is_online() is True

    head.assert_called_once()
    connect.assert_not_called()


def test_is_online_uses_fallback_when_rxnav_is_offline() -> None:
    """The TCP fallback confirms connectivity when RxNorm is unavailable."""
    checker = NetworkChecker()

    with (
        patch(
            "services.network_checker.requests.head",
            side_effect=requests.ConnectionError("offline"),
        ),
        patch("services.network_checker.socket.create_connection") as connect,
    ):
        assert checker.is_online() is True

    connect.assert_called_once()


def test_is_online_returns_false_when_both_probes_timeout() -> None:
    """Timeouts from both probes are converted to a false result."""
    checker = NetworkChecker()

    with (
        patch(
            "services.network_checker.requests.head",
            side_effect=requests.Timeout("timeout"),
        ),
        patch(
            "services.network_checker.socket.create_connection",
            side_effect=TimeoutError("timeout"),
        ),
    ):
        assert checker.is_online(timeout=0.2) is False


def test_is_online_caches_result_for_five_seconds() -> None:
    """Repeated calls reuse the cached result without probing again."""
    checker = NetworkChecker()
    response = Mock(status_code=204)

    with (
        patch("services.network_checker.requests.head", return_value=response) as head,
        patch(
            "services.network_checker.time.monotonic",
            side_effect=[10.0, 10.1, 12.0, 12.5],
        ),
    ):
        assert checker.is_online() is True
        assert checker.is_online() is True

    head.assert_called_once()
