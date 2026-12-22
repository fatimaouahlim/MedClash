"""Medication resolution router."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.dependencies import enforce_rate_limit, get_analysis_service
from backend.app.schemas.requests import ResolveMedicationRequest
from backend.app.schemas.responses import ResolveMedicationResponse
from backend.app.services.analysis_service import AnalysisService

router = APIRouter(prefix="/api/v1/medications", tags=["medications"])


@router.post(
    "/resolve",
    response_model=ResolveMedicationResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
def resolve_medication(
    payload: ResolveMedicationRequest,
    service: AnalysisService = Depends(get_analysis_service),
) -> ResolveMedicationResponse:
    """Resolve a medication name to normalized RxNorm candidates."""
    return service.resolve_medication(payload)
