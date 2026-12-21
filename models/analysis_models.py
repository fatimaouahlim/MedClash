"""Typed domain models for MedClash medication and food interaction analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Literal, TypeAlias

SourceType: TypeAlias = Literal["manual", "prescription_scan", "box_scan"]
SeverityLevel: TypeAlias = Literal["RED", "YELLOW", "GREEN"]
AnalysisMode: TypeAlias = Literal["LOCAL", "CLOUD"]

VALID_SOURCE_TYPES: tuple[SourceType, ...] = (
    "manual",
    "prescription_scan",
    "box_scan",
)
VALID_SEVERITIES: tuple[SeverityLevel, ...] = ("RED", "YELLOW", "GREEN")
VALID_ANALYSIS_MODES: tuple[AnalysisMode, ...] = ("LOCAL", "CLOUD")

COMMON_FOOD_HABITS: tuple[str, ...] = (
    "pamplemousse",
    "thé vert",
    "alcool",
    "produits laitiers",
)


@dataclass(slots=True)
class AnalysisRequest:
    """Input payload submitted by the mobile app to run an interaction check.

    Attributes:
        drugs: Medication names entered manually or extracted via OCR scan.
        foods: Selected dietary habits (e.g., "pamplemousse", "thé vert",
            "alcool", "produits laitiers").
        source_type: Acquisition channel for the medication list.
    """

    drugs: list[str] = field(default_factory=list)
    foods: list[str] = field(default_factory=list)
    source_type: SourceType = "manual"

    def __post_init__(self) -> None:
        if self.source_type not in VALID_SOURCE_TYPES:
            raise ValueError(
                f"Invalid source_type {self.source_type!r}. "
                f"Expected one of {VALID_SOURCE_TYPES}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the request to a JSON-compatible dictionary."""
        return asdict(self)

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize the request to a UTF-8 JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnalysisRequest:
        """Deserialize an ``AnalysisRequest`` from a dictionary."""
        return cls(
            drugs=list(data.get("drugs", [])),
            foods=list(data.get("foods", [])),
            source_type=data.get("source_type", "manual"),
        )


@dataclass(slots=True)
class InteractionItem:
    """Single drug-drug or drug-food interaction reported to the patient.

    Attributes:
        pair: Human-readable interacting pair (e.g., "Warfarine + Aspirine").
        severity: Traffic-light clinical severity ("RED", "YELLOW", "GREEN").
        summary: Concise patient-facing explanation (2 sentences max).
        pharmacist_question: Actionable question the user can ask a pharmacist.
        source: Clinical or regulatory reference supporting the finding.
        mechanism: Optional pharmacological reason explaining why the pair interacts.
        openfda_excerpt: Optional official OpenFDA safety/interaction excerpt.
    """

    pair: str
    severity: SeverityLevel
    summary: str
    pharmacist_question: str
    source: str
    mechanism: str = ""
    openfda_excerpt: str = ""

    def __post_init__(self) -> None:
        if self.severity not in VALID_SEVERITIES:
            raise ValueError(
                f"Invalid severity {self.severity!r}. "
                f"Expected one of {VALID_SEVERITIES}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the interaction item to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InteractionItem:
        """Deserialize an ``InteractionItem`` from a dictionary."""
        return cls(
            pair=str(data["pair"]),
            severity=data["severity"],
            summary=str(data["summary"]),
            pharmacist_question=str(data["pharmacist_question"]),
            source=str(data["source"]),
            mechanism=str(data.get("mechanism", "")),
            openfda_excerpt=str(data.get("openfda_excerpt", "")),
        )


@dataclass(slots=True)
class AnalysisResult:
    """Structured output returned by either the local or cloud analysis engine.

    Attributes:
        mode: Execution backend used ("LOCAL" or "CLOUD").
        normalized_drugs: Active substance names resolved from user inputs.
        interactions: Detected drug-drug and drug-food interactions.
        unknown_drugs: Input medication names that could not be matched.
        rxnorm_ids: Optional mapping of normalized active molecule -> RxNorm RxCUI.
    """

    mode: AnalysisMode
    normalized_drugs: list[str] = field(default_factory=list)
    interactions: list[InteractionItem] = field(default_factory=list)
    unknown_drugs: list[str] = field(default_factory=list)
    rxnorm_ids: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in VALID_ANALYSIS_MODES:
            raise ValueError(
                f"Invalid mode {self.mode!r}. "
                f"Expected one of {VALID_ANALYSIS_MODES}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the analysis result to a JSON-compatible dictionary."""
        return asdict(self)

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize the analysis result to a UTF-8 JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AnalysisResult:
        """Deserialize an ``AnalysisResult`` from a dictionary."""
        raw_interactions = data.get("interactions", [])
        return cls(
            mode=data["mode"],
            normalized_drugs=list(data.get("normalized_drugs", [])),
            interactions=[
                item
                if isinstance(item, InteractionItem)
                else InteractionItem.from_dict(item)
                for item in raw_interactions
            ],
            unknown_drugs=list(data.get("unknown_drugs", [])),
            rxnorm_ids=dict(data.get("rxnorm_ids", {})),
        )


def get_mock_result() -> AnalysisResult:
    """Return a realistic mock ``AnalysisResult`` for testing the mobile UI."""
    return AnalysisResult(
        mode="LOCAL",
        normalized_drugs=["warfarine", "acide acétylsalicylique"],
        interactions=[
            InteractionItem(
                pair="Warfarine + Aspirine",
                severity="RED",
                summary=(
                    "L'association de la warfarine et de l'aspirine augmente "
                    "fortement le risque d'hémorragie grave. "
                    "Ces deux traitements agissent sur la coagulation et "
                    "peuvent provoquer des saignements digestifs ou internes."
                ),
                pharmacist_question=(
                    "Puis-je remplacer l'aspirine par du paracétamol pour la "
                    "douleur, et dois-je contrôler mon INR plus tôt ?"
                ),
                source="ANSM — Thésaurus des interactions médicamenteuses",
            ),
            InteractionItem(
                pair="Warfarine + Thé vert",
                severity="YELLOW",
                summary=(
                    "Le thé vert contient de la vitamine K qui peut diminuer "
                    "l'efficacité de la warfarine s'il est consommé en grande "
                    "quantité. Maintenez une consommation régulière et modérée "
                    "sans variation brutale."
                ),
                pharmacist_question=(
                    "Quelle quantité quotidienne de thé vert reste compatible "
                    "avec l'équilibre de mon traitement anticoagulant ?"
                ),
                source="ANSM / Base médicamenteuse publique",
            ),
        ],
        unknown_drugs=[],
    )


EXAMPLE_PAYLOAD: dict[str, Any] = {
    "request": AnalysisRequest(
        drugs=["Coumadine 5 mg", "Aspirine Protect 100 mg"],
        foods=["thé vert", "alcool"],
        source_type="prescription_scan",
    ).to_dict(),
    "result": get_mock_result().to_dict(),
}

EXAMPLE_PAYLOAD_JSON: str = json.dumps(
    EXAMPLE_PAYLOAD,
    ensure_ascii=False,
    indent=2,
)
