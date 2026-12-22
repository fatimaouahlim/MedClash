"""FastAPI dependency providers."""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, HTTPException, Request, status

from backend.app.core.config import ServerSettings, get_server_settings
from backend.app.core.security import SlidingWindowRateLimiter
from backend.app.services.analysis_service import AnalysisService


@lru_cache(maxsize=1)
def get_rate_limiter() -> SlidingWindowRateLimiter:
    """Return singleton rate limiter configured from server settings."""
    settings = get_server_settings()
    return SlidingWindowRateLimiter(max_requests=settings.rate_limit_rpm, window_seconds=60.0)


@lru_cache(maxsize=1)
def get_analysis_service() -> AnalysisService:
    """Return singleton ``AnalysisService`` for Cloud endpoints."""
    settings = get_server_settings()
    return AnalysisService(settings)


def enforce_rate_limit(
    request: Request,
    limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
    _settings: ServerSettings = Depends(get_server_settings),
) -> None:
    """Reject requests exceeding per-client rate limits with HTTP 429."""
    client_host = request.client.host if request.client else "unknown"
    if not limiter.allow(client_host):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Trop de requêtes. Veuillez réessayer dans une minute.",
        )
