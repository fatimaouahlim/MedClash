"""Health check router."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.dependencies import get_analysis_service
from backend.app.schemas.responses import HealthResponse
from backend.app.services.analysis_service import AnalysisService

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(
    service: AnalysisService = Depends(get_analysis_service),
) -> HealthResponse:
    """Return server health status without exposing secrets."""
    return HealthResponse(**service.health())
