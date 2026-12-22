"""Pydantic response schemas aligned with HybridAnalysisResult."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response returned by ``GET /health``."""

    status: Literal["ok", "degraded"] = "ok"
    service: str = "MedClash API"
    version: str = "1.0.0"


class HybridInteractionResponse(BaseModel):
    """Serialized ``HybridInteraction`` returned by the Cloud backend."""

    drug_a: str
    drug_b: str
    severity: Literal["RED", "YELLOW", "GREEN", "UNKNOWN"]
    description: str
    mechanism: str | None = None
    recommendation: str | None = None
    source: str = ""
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    confidence: float | None = None
    engine: Literal["CLOUD"] = "CLOUD"
    kind: Literal["drug_drug", "drug_food"] = "drug_drug"
    title: str | None = None
    pharmacist_questions: list[str] = Field(default_factory=list)
    original_excerpt: str | None = None
    degraded: bool = False


class AnalyzeResponse(BaseModel):
    """Standardized response matching ``HybridAnalysisResult.to_dict()``."""

    success: bool
    engine_used: Literal["CLOUD"] = "CLOUD"
    medications: list[str] = Field(default_factory=list)
    unknown_drugs: list[str] = Field(default_factory=list)
    rxnorm_ids: dict[str, str] = Field(default_factory=dict)
    overall_severity: Literal["RED", "YELLOW", "GREEN", "UNKNOWN"] = "UNKNOWN"
    interactions: list[HybridInteractionResponse] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error: str | None = None
    notice: str | None = None
    analysis_timestamp: str


class ResolveCandidateResponse(BaseModel):
    """Single RxNorm candidate product."""

    rxcui: str
    rxnorm_name: str
    display_name: str
    ingredients: list[str] = Field(default_factory=list)


class ResolveMedicationResponse(BaseModel):
    """Response returned by ``POST /api/v1/medications/resolve``."""

    query: str
    status: Literal["recognized", "ambiguous", "unknown"]
    recognized_name: str | None = None
    normalized_name: str | None = None
    active_ingredient: str | None = None
    rxcui: str | None = None
    confidence: float | None = None
    candidates: list[ResolveCandidateResponse] = Field(default_factory=list)
    message: str | None = None
