"""Data models and domain exceptions for the MedClash Cloud layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

InteractionKind = Literal["drug_drug", "drug_food"]
SeverityLevel = Literal["RED", "YELLOW", "GREEN", "UNKNOWN"]


class OcrUnavailableError(Exception):
    """Raised when image OCR fails across Gemini, pytesseract, and local aliases."""


@dataclass(slots=True)
class Drug:
    """Normalized representation of a medication."""

    raw_name: str
    ingredient: str | None
    rxcui: str | None = None
    dose: str | None = None
    confidence: float = 0.0
    source: str = ""


@dataclass(slots=True)
class Interaction:
    """Structured drug-drug or drug-food interaction card."""

    item_a: str
    item_b: str
    kind: InteractionKind
    severity: SeverityLevel
    title: str
    explanation_fr: str
    pharmacist_questions: list[str] = field(default_factory=list)
    source: str = ""
    degraded: bool = False
    original_excerpt: str | None = None
    evidence: list[dict[str, Any]] = field(default_factory=list)
