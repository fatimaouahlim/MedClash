"""Regression tests simulating Android startup (no .env, find_dotenv raises AssertionError)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import flet as ft
import pytest

from services.config import (
    DEFAULT_MEDCLASH_API_BASE_URL,
    is_android_runtime,
    load_config,
    safe_load_dotenv,
)
from services.hybrid_engine import HybridEngine
from services.remote_cloud_client import RemoteCloudClient
from ui.mobile_view import build_mobile_app


def test_load_config_never_calls_find_dotenv_on_android(monkeypatch: pytest.MonkeyPatch) -> None:
    """On Android, load_config/safe_load_dotenv must never call load_dotenv()/find_dotenv()."""
    monkeypatch.setenv("FLET_PLATFORM", "android")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("MEDCLASH_API_BASE_URL", raising=False)

    assert is_android_runtime() is True
    with patch("services.config.load_dotenv", side_effect=AssertionError("find_dotenv crash")) as mock_load:
        assert safe_load_dotenv() is False
        cfg = load_config(reload_env=True)
        mock_load.assert_not_called()

    assert cfg.GEMINI_API_KEY == ""


def test_hybrid_engine_skips_cloud_engine_on_android(monkeypatch: pytest.MonkeyPatch) -> None:
    """HybridEngine on Android must not instantiate CloudEngine or trigger load_dotenv."""
    monkeypatch.setenv("FLET_PLATFORM", "android")
    monkeypatch.delenv("MEDCLASH_API_BASE_URL", raising=False)

    with (
        patch("services.config.load_dotenv", side_effect=AssertionError("find_dotenv crash")),
        patch("services.cloud_engine.CloudEngine", side_effect=AssertionError("CloudEngine must not init")),
    ):
        engine = HybridEngine()

    assert engine.cloud_engine is None
    assert engine.remote_cloud_client is not None
    assert engine.remote_cloud_client.base_url == DEFAULT_MEDCLASH_API_BASE_URL

    # CLOUD with an explicitly empty backend URL returns explicit error without calling LOCAL
    unconfigured_engine = HybridEngine(
        remote_cloud_client=RemoteCloudClient(base_url=""),
    )
    cloud_res = unconfigured_engine.analyze(["Aspirine", "Warfarine"], mode="CLOUD")
    assert cloud_res.success is False
    assert cloud_res.engine_used == "CLOUD"
    assert cloud_res.error_code == "CLOUD_UNAVAILABLE"

    # health_check must also work without CloudEngine
    health = unconfigured_engine.health_check()
    assert health["cloud_available"] is False


def test_build_mobile_app_starts_cleanly_on_android_without_env_or_cloud_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_mobile_app must start cleanly on Android without AssertionError or CloudEngine."""
    monkeypatch.setenv("FLET_PLATFORM", "android")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("MEDCLASH_API_BASE_URL", raising=False)

    mock_page = MagicMock(spec=ft.Page)
    mock_page.services = []
    mock_page.platform = ft.PagePlatform.ANDROID

    with (
        patch("services.config.load_dotenv", side_effect=AssertionError("find_dotenv crash")),
        patch("services.cloud_engine.CloudEngine", side_effect=AssertionError("CloudEngine must not init")),
    ):
        build_mobile_app(mock_page)

    assert mock_page.title == "MedClash"
    mock_page.add.assert_called_once()
    mock_page.update.assert_called_once()
