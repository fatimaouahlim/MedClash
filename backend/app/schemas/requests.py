"""Pydantic request schemas for the MedClash Cloud API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class MedicationInput(BaseModel):
    """Single medication submitted for analysis."""

    name: str = Field(..., min_length=1, max_length=150, description="Nom du médicament saisi ou confirmé.")
    rxcui: str | None = Field(default=None, max_length=40, description="Identifiant RxNorm optionnel.")
    ingredient: str | None = Field(default=None, max_length=150, description="Substance active confirmée optionnelle.")

    @field_validator("name")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Le nom du médicament ne peut pas être vide.")
        return cleaned


class AnalyzeRequest(BaseModel):
    """Request payload for ``POST /api/v1/analyze``."""

    medications: list[MedicationInput] = Field(
        ...,
        min_length=1,
        max_length=20,
        description="Liste des médicaments confirmés à analyser.",
    )
    foods: list[str] = Field(
        default_factory=list,
        max_length=15,
        description="Aliments ou boissons optionnels.",
    )
    language: Literal["fr"] = Field(default="fr", description="Langue de restitution.")


class ResolveMedicationRequest(BaseModel):
    """Request payload for ``POST /api/v1/medications/resolve``."""

    name: str = Field(..., min_length=1, max_length=150, description="Nom du médicament à résoudre.")
    language: Literal["fr"] = Field(default="fr", description="Langue de restitution.")

    @field_validator("name")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Le nom du médicament ne peut pas être vide.")
        return cleaned
