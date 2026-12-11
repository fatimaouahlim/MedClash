"""Offline medication and food interaction engine backed by SQLite."""

from __future__ import annotations

from contextlib import closing
from itertools import combinations
from pathlib import Path
import re
import sqlite3
from typing import Any

from models.analysis_models import AnalysisResult, InteractionItem, SeverityLevel

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "medclash_local.db"
LOCAL_SOURCE_LABEL = "Base locale DDInter 2.0 (Offline)"

SEVERITY_SORT_ORDER: dict[SeverityLevel, int] = {
    "RED": 0,
    "YELLOW": 1,
    "GREEN": 2,
}

PHARMACIST_QUESTIONS: dict[SeverityLevel, str] = {
    "RED": (
        "Cette association ({pair}) présente un risque majeur : existe-t-il "
        "une alternative plus sûre ou une surveillance médicale urgente à prévoir ?"
    ),
    "YELLOW": (
        "Pour l'association {pair}, quelles précautions, adaptations de dose ou "
        "espacements de prise me recommandez-vous ?"
    ),
    "GREEN": (
        "L'association {pair} présente un risque faible : y a-t-il des signes "
        "particuliers à surveiller pendant mon traitement ?"
    ),
}

FOOD_PHARMACIST_QUESTIONS: dict[SeverityLevel, str] = {
    "RED": (
        "L'association {pair} est déconseillée : dois-je supprimer totalement "
        "cet aliment pendant toute la durée du traitement ?"
    ),
    "YELLOW": (
        "Concernant {pair}, quel délai ou quelle quantité maximale dois-je "
        "respecter au quotidien ?"
    ),
    "GREEN": (
        "Pour {pair}, suffit-il d'espacer la prise du médicament par rapport "
        "aux repas ?"
    ),
}

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve database path relative to project root when needed."""
    if db_path is None:
        return DEFAULT_DB_PATH
    candidate = Path(db_path)
    if candidate.is_file() or candidate.is_absolute():
        return candidate
    project_relative = Path(__file__).resolve().parent.parent / candidate
    return project_relative if project_relative.exists() else candidate


def _clean_term(value: str) -> str:
    """Normalize whitespace and casing for database lookups."""
    return " ".join(str(value).strip().lower().split())


def _format_display_name(term: str) -> str:
    """Format a normalized drug or food name for patient-facing display."""
    cleaned = " ".join(term.strip().split())
    return cleaned[:1].upper() + cleaned[1:] if cleaned else ""


def _limit_to_two_sentences(text: str) -> str:
    """Ensure patient-facing summaries contain at most two clear sentences."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    limited = " ".join(sentences[:2])
    if limited and limited[-1] not in ".!?":
        limited += "."
    return limited


def _normalize_drug_name(conn: sqlite3.Connection, raw_name: str) -> tuple[str | None, str]:
    """Resolve a raw drug input to its active molecule name if known in SQLite.

    Returns ``(normalized_generic, cleaned_original)``. If the drug exists in
    neither ``drug_synonyms`` nor ``drug_interactions`` / ``food_interactions``,
    returns ``(None, cleaned_original)``.
    """
    cleaned = _clean_term(raw_name)
    if not cleaned:
        return None, ""

    row = conn.execute(
        "SELECT generic_name FROM drug_synonyms WHERE alias_name = ? LIMIT 1",
        (cleaned,),
    ).fetchone()
    if row is not None:
        return str(row[0]).strip().lower(), cleaned

    # Fallback: check if the term appears directly in interaction tables.
    in_ddi = conn.execute(
        """
        SELECT 1 FROM drug_interactions
        WHERE drug_a = ? OR drug_b = ?
        LIMIT 1
        """,
        (cleaned, cleaned),
    ).fetchone()
    if in_ddi is not None:
        return cleaned, cleaned

    in_food = conn.execute(
        "SELECT 1 FROM food_interactions WHERE drug_name = ? LIMIT 1",
        (cleaned,),
    ).fetchone()
    if in_food is not None:
        return cleaned, cleaned

    return None, " ".join(str(raw_name).strip().split())


def _lookup_drug_pair(
    conn: sqlite3.Connection,
    drug_a: str,
    drug_b: str,
) -> tuple[SeverityLevel, str] | None:
    """Query ``drug_interactions`` in both A+B and B+A directions."""
    row = conn.execute(
        """
        SELECT severity, description
        FROM drug_interactions
        WHERE (drug_a = ? AND drug_b = ?)
           OR (drug_a = ? AND drug_b = ?)
        LIMIT 1
        """,
        (drug_a, drug_b, drug_b, drug_a),
    ).fetchone()
    if row is None:
        return None
    severity = str(row[0]).strip().upper()
    description = str(row[1]).strip()
    if severity not in SEVERITY_SORT_ORDER:
        return None
    return severity, description  # type: ignore[return-value]


def _lookup_food_interaction(
    conn: sqlite3.Connection,
    drug_name: str,
    food_item: str,
) -> tuple[SeverityLevel, str] | None:
    """Query ``food_interactions`` for a given normalized drug and food habit."""
    row = conn.execute(
        """
        SELECT severity, advice
        FROM food_interactions
        WHERE drug_name = ? AND food_item = ?
        LIMIT 1
        """,
        (drug_name, food_item),
    ).fetchone()
    if row is None:
        return None
    severity = str(row[0]).strip().upper()
    advice = str(row[1]).strip()
    if severity not in SEVERITY_SORT_ORDER:
        return None
    return severity, advice  # type: ignore[return-value]


def resolve_medication(
    raw_name: str,
    db_path: str | Path | None = None,
) -> tuple[str, str | None]:
    """Resolve a user-entered medication to ``(display_name, generic_name)``."""
    cleaned_display = " ".join(str(raw_name).strip().split())
    if not cleaned_display:
        return "", None

    resolved_db = _resolve_db_path(db_path)
    if not resolved_db.is_file():
        return _format_display_name(cleaned_display), None

    with closing(sqlite3.connect(resolved_db)) as conn:
        generic, _ = _normalize_drug_name(conn, cleaned_display)
    return _format_display_name(cleaned_display), generic


def analyze(
    request: dict[str, Any],
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run offline drug-drug and drug-food interaction analysis.

    Conforms to the ``AnalysisResult`` contract defined in
    ``models.analysis_models``.
    """
    raw_drugs = request.get("drugs") or []
    raw_foods = request.get("foods") or []

    resolved_db = _resolve_db_path(db_path)
    if not resolved_db.is_file():
        raise FileNotFoundError(
            f"Local database not found at {resolved_db}. "
            "Run scripts/build_local_db.py first."
        )

    normalized_drugs: list[str] = []
    seen_drugs: set[str] = set()
    unknown_drugs: list[str] = []
    seen_unknown: set[str] = set()

    cleaned_foods: list[str] = []
    seen_foods: set[str] = set()
    for food in raw_foods:
        food_clean = _clean_term(food)
        if food_clean and food_clean not in seen_foods:
            seen_foods.add(food_clean)
            cleaned_foods.append(food_clean)

    interactions: list[InteractionItem] = []

    with closing(sqlite3.connect(resolved_db)) as conn:
        for raw_drug in raw_drugs:
            raw_str = " ".join(str(raw_drug).strip().split())
            if not raw_str:
                continue
            generic, fallback_label = _normalize_drug_name(conn, raw_str)
            if generic is None:
                if fallback_label not in seen_unknown:
                    seen_unknown.add(fallback_label)
                    unknown_drugs.append(fallback_label)
                continue
            if generic not in seen_drugs:
                seen_drugs.add(generic)
                normalized_drugs.append(generic)

        # Check all unique pairs of normalized drugs.
        for drug_a, drug_b in combinations(normalized_drugs, 2):
            found = _lookup_drug_pair(conn, drug_a, drug_b)
            if found is None:
                continue
            severity, description = found
            pair_label = f"{_format_display_name(drug_a)} + {_format_display_name(drug_b)}"
            interactions.append(
                InteractionItem(
                    pair=pair_label,
                    severity=severity,
                    summary=_limit_to_two_sentences(description),
                    pharmacist_question=PHARMACIST_QUESTIONS[severity].format(
                        pair=pair_label
                    ),
                    source=LOCAL_SOURCE_LABEL,
                )
            )

        # Check each normalized drug against each selected food habit.
        for drug in normalized_drugs:
            for food in cleaned_foods:
                found_food = _lookup_food_interaction(conn, drug, food)
                if found_food is None:
                    continue
                severity, advice = found_food
                pair_label = f"{_format_display_name(drug)} + {_format_display_name(food)}"
                interactions.append(
                    InteractionItem(
                        pair=pair_label,
                        severity=severity,
                        summary=_limit_to_two_sentences(advice),
                        pharmacist_question=FOOD_PHARMACIST_QUESTIONS[severity].format(
                            pair=pair_label
                        ),
                        source=LOCAL_SOURCE_LABEL,
                    )
                )

    interactions.sort(key=lambda item: SEVERITY_SORT_ORDER[item.severity])

    result = AnalysisResult(
        mode="LOCAL",
        normalized_drugs=normalized_drugs,
        interactions=interactions,
        unknown_drugs=unknown_drugs,
    )
    return result.to_dict()


def search_medications_with_molecules(
    query: str,
    limit: int = 8,
    db_path: str | Path | None = None,
) -> list[tuple[str, str]]:
    """Search ``drug_synonyms`` and ``drug_interactions`` for autocomplete pairs.

    Returns a list of ``(display_name, normalized_molecule)`` tuples,
    prioritizing prefix matches when at least 2 characters are entered.
    """
    cleaned = _clean_term(query)
    if len(cleaned) < 2 or limit <= 0:
        return []

    resolved_db = _resolve_db_path(db_path)
    if not resolved_db.is_file():
        return []

    prefix_pattern = f"{cleaned}%"
    substring_pattern = f"%{cleaned}%"

    with closing(sqlite3.connect(resolved_db)) as conn:
        rows = conn.execute(
            """
            SELECT name, generic_name
            FROM (
                SELECT alias_name AS name, generic_name AS generic_name
                FROM drug_synonyms
                WHERE alias_name LIKE ? OR generic_name LIKE ?
                UNION
                SELECT drug_a AS name, drug_a AS generic_name
                FROM drug_interactions
                WHERE drug_a LIKE ?
                UNION
                SELECT drug_b AS name, drug_b AS generic_name
                FROM drug_interactions
                WHERE drug_b LIKE ?
            )
            GROUP BY name
            ORDER BY
                CASE WHEN name LIKE ? THEN 0 ELSE 1 END,
                LENGTH(name) ASC,
                name ASC
            LIMIT ?
            """,
            (
                substring_pattern,
                substring_pattern,
                substring_pattern,
                substring_pattern,
                prefix_pattern,
                limit,
            ),
        ).fetchall()

    return [(_format_display_name(str(name)), str(generic).strip().lower()) for name, generic in rows]


def search_medications_autocomplete(
    query: str,
    limit: int = 8,
    db_path: str | Path | None = None,
) -> list[str]:
    """Return matching medication names for the UI search autocomplete bar."""
    return [
        display_name
        for display_name, _ in search_medications_with_molecules(
            query,
            limit=limit,
            db_path=db_path,
        )
    ]


class LocalInteractionEngine:
    """Object-oriented facade around the offline SQLite interaction engine."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = db_path

    def analyze(
        self,
        request: dict[str, Any] | list[str],
        foods: list[str] | None = None,
        source_type: str = "manual",
    ) -> dict[str, Any]:
        """Run offline analysis from either a request dict or drug/food lists."""
        if isinstance(request, dict):
            payload = request
        else:
            payload = {
                "drugs": list(request),
                "foods": list(foods or []),
                "source_type": source_type,
            }
        return analyze(payload, db_path=self.db_path)

    def search_medications(self, query: str, limit: int = 8) -> list[tuple[str, str]]:
        """Search matching medications and their normalized active molecules."""
        return search_medications_with_molecules(
            query,
            limit=limit,
            db_path=self.db_path,
        )

    def resolve_medication(self, raw_name: str) -> tuple[str, str | None]:
        """Resolve a medication name to ``(display_name, normalized_molecule)``."""
        return resolve_medication(raw_name, db_path=self.db_path)
