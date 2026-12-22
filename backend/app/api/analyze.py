"""Interaction analysis router."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.dependencies import enforce_rate_limit, get_analysis_service
from backend.app.schemas.requests import AnalyzeRequest
from backend.app.schemas.responses import AnalyzeResponse
from backend.app.services.analysis_service import AnalysisService

router = APIRouter(prefix="/api/v1", tags=["analysis"])


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def analyze_medications(
    payload: AnalyzeRequest,
    service: AnalysisService = Depends(get_analysis_service),
) -> AnalyzeResponse:
    """Analyze confirmed medications using RxNorm, OpenFDA, and Gemini."""
    return service.analyze(payload)
