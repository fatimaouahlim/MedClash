"""Server-only configuration for the MedClash Cloud FastAPI backend."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os

from dotenv import load_dotenv

from services.config import CloudConfig


@dataclass(frozen=True, slots=True)
class ServerSettings:
    """Immutable server settings loaded exclusively from server environment."""

    service_name: str = "MedClash API"
    version: str = "1.0.0"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_models: tuple[str, ...] = ("gemini-3.5-flash-lite",)
    gemini_max_rpm: int = 5
    openfda_api_key: str = ""
    http_timeout: tuple[float, float] = (3.0, 8.0)
    cache_db_path: str = "data/medclash_server_cache.db"
    cors_origins: tuple[str, ...] = ("*",)
    rate_limit_rpm: int = 60
    max_medications: int = 20
    max_request_bytes: int = 65_536

    def to_cloud_config(self) -> CloudConfig:
        """Build a ``CloudConfig`` for server-side ``CloudEngine``."""
        return CloudConfig(
            GEMINI_API_KEY=self.gemini_api_key,
            GEMINI_MODEL=self.gemini_model,
            GEMINI_FALLBACK_MODELS=list(self.gemini_fallback_models),
            GEMINI_MAX_RPM=self.gemini_max_rpm,
            OPENFDA_API_KEY=self.openfda_api_key,
            HTTP_TIMEOUT=self.http_timeout,
        )

    def __repr__(self) -> str:
        """Redact API keys from string representation."""
        return (
            f"ServerSettings(service_name={self.service_name!r}, "
            f"version={self.version!r}, "
            f"gemini_api_key={'***' if self.gemini_api_key else '<empty>'}, "
            f"gemini_model={self.gemini_model!r})"
        )


@lru_cache(maxsize=1)
def get_server_settings() -> ServerSettings:
    """Load server settings from environment variables (never exposed to clients)."""
    load_dotenv(override=False)

    gemini_model = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    raw_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS") or ""
    fallbacks = [m.strip() for m in raw_fallbacks.split(",") if m.strip()]
    if gemini_model not in fallbacks:
        fallbacks.insert(0, gemini_model)

    raw_cors = os.getenv("MEDCLASH_CORS_ORIGINS") or "*"
    cors = tuple(o.strip() for o in raw_cors.split(",") if o.strip()) or ("*",)

    def _int_env(name: str, default: int, minimum: int = 1) -> int:
        raw = os.getenv(name)
        if not raw:
            return default
        try:
            return max(minimum, int(raw.strip()))
        except ValueError:
            return default

    return ServerSettings(
        gemini_api_key=(os.getenv("GEMINI_API_KEY") or "").strip(),
        gemini_model=gemini_model,
        gemini_fallback_models=tuple(fallbacks),
        gemini_max_rpm=_int_env("GEMINI_MAX_RPM", 5),
        openfda_api_key=(os.getenv("OPENFDA_API_KEY") or "").strip(),
        cache_db_path=(os.getenv("MEDCLASH_CACHE_DB_PATH") or "data/medclash_server_cache.db").strip(),
        cors_origins=cors,
        rate_limit_rpm=_int_env("MEDCLASH_RATE_LIMIT_RPM", 60),
        max_medications=_int_env("MEDCLASH_MAX_MEDICATIONS", 20),
        max_request_bytes=_int_env("MEDCLASH_MAX_REQUEST_BYTES", 65_536, minimum=1024),
    )
