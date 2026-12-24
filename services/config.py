"""Configuration loader for the MedClash Cloud layer."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash-lite",)
DEFAULT_GEMINI_MAX_RPM = 5
DEFAULT_HTTP_TIMEOUT = (3.0, 8.0)
DEFAULT_MEDCLASH_API_BASE_URL = "https://medclash-api.onrender.com"
_PROJECT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def get_api_base_url() -> str:
    """Return the public MedClash Cloud API base URL (safe to embed on mobile)."""
    env_url = (os.getenv("MEDCLASH_API_BASE_URL") or "").strip().rstrip("/")
    return env_url or DEFAULT_MEDCLASH_API_BASE_URL


def is_android_runtime() -> bool:
    """Return True when running inside an Android runtime (Flet / serious_python)."""
    if (os.getenv("FLET_PLATFORM") or "").strip().lower() == "android":
        return True
    return bool(os.getenv("ANDROID_ARGUMENT") or os.getenv("ANDROID_ROOT"))


def safe_load_dotenv(dotenv_path: Path | None = None) -> bool:
    """Load an explicit ``.env`` file on desktop/server only; never call ``find_dotenv()``."""
    if is_android_runtime():
        return False
    target = dotenv_path if dotenv_path is not None else _PROJECT_ENV_PATH
    try:
        if not target.is_file():
            return False
        return bool(load_dotenv(dotenv_path=target, override=False))
    except (AssertionError, OSError):
        return False


def _parse_int(raw: str | None, default: int, *, minimum: int = 1) -> int:
    if not raw:
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(minimum, value)


def _parse_timeout(raw: str | None) -> tuple[float, float]:
    if not raw:
        return DEFAULT_HTTP_TIMEOUT
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    try:
        if len(parts) == 1:
            val = float(parts[0])
            return (val, val) if val > 0 else DEFAULT_HTTP_TIMEOUT
        if len(parts) >= 2:
            connect_t = float(parts[0])
            read_t = float(parts[1])
            if connect_t > 0 and read_t > 0:
                return (connect_t, read_t)
    except ValueError:
        pass
    return DEFAULT_HTTP_TIMEOUT


def _parse_model_list(raw: str | None, primary: str) -> list[str]:
    models: list[str] = []
    if primary:
        models.append(primary)
    if raw:
        for item in raw.split(","):
            cleaned = item.strip()
            if cleaned and cleaned not in models:
                models.append(cleaned)
    for default_model in DEFAULT_GEMINI_FALLBACK_MODELS:
        if default_model not in models:
            models.append(default_model)
    return models


@dataclass(frozen=True, slots=True)
class CloudConfig:
    """Immutable runtime configuration loaded from environment variables."""

    GEMINI_API_KEY: str
    GEMINI_MODEL: str
    GEMINI_FALLBACK_MODELS: list[str]
    GEMINI_MAX_RPM: int
    OPENFDA_API_KEY: str
    HTTP_TIMEOUT: tuple[float, float]

    def __repr__(self) -> str:
        """Redact API keys from string representations."""
        return (
            f"CloudConfig(GEMINI_API_KEY={'***' if self.GEMINI_API_KEY else '<empty>'}, "
            f"GEMINI_MODEL={self.GEMINI_MODEL!r}, "
            f"GEMINI_FALLBACK_MODELS={self.GEMINI_FALLBACK_MODELS!r}, "
            f"GEMINI_MAX_RPM={self.GEMINI_MAX_RPM}, "
            f"OPENFDA_API_KEY={'***' if self.OPENFDA_API_KEY else '<empty>'}, "
            f"HTTP_TIMEOUT={self.HTTP_TIMEOUT!r})"
        )


def load_config(*, reload_env: bool = True) -> CloudConfig:
    """Load Cloud configuration from ``.env`` (desktop/server only) and environment variables."""
    if reload_env:
        safe_load_dotenv()

    gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    gemini_model = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    fallback_models = _parse_model_list(os.getenv("GEMINI_FALLBACK_MODELS"), gemini_model)
    max_rpm = _parse_int(os.getenv("GEMINI_MAX_RPM"), DEFAULT_GEMINI_MAX_RPM, minimum=1)
    openfda_key = (os.getenv("OPENFDA_API_KEY") or "").strip()
    http_timeout = _parse_timeout(os.getenv("HTTP_TIMEOUT"))

    return CloudConfig(
        GEMINI_API_KEY=gemini_key,
        GEMINI_MODEL=gemini_model,
        GEMINI_FALLBACK_MODELS=fallback_models,
        GEMINI_MAX_RPM=max_rpm,
        OPENFDA_API_KEY=openfda_key,
        HTTP_TIMEOUT=http_timeout,
    )


@lru_cache(maxsize=1)
def get_config() -> CloudConfig:
    """Return cached CloudConfig instance."""
    return load_config()
