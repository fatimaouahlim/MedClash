"""Offline medication and food interaction engine backed by SQLite."""

from __future__ import annotations

from contextlib import closing
from itertools import combinations
from pathlib import Path
import re
import sqlite3
from typing import Any

from models.analysis_models import AnalysisResult, InteractionItem, SeverityLevel
from services.local_database_manager import LocalDatabaseManager

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "medclash_local.db"
LOCAL_SOURCE_LABEL = "Base locale DDInter 2.0 (Offline)"

DEFAULT_SUMMARIES_BY_SEVERITY: dict[SeverityLevel, str] = {
    "RED": (
        "L'association entre {drug_a} et {drug_b} entraîne une interaction "
        "pharmacologique majeure documentée (addition d'effets toxiques ou "
        "modification importante des concentrations sanguines). Elle présente "
        "un risque clinique élevé et nécessite un avis médical ou pharmaceutique urgent."
    ),
    "YELLOW": (
        "L'association entre {drug_a} et {drug_b} peut modifier l'efficacité "
        "ou la tolérance de l'un des traitements par interférence métabolique "
        "ou cumul d'effets. Une surveillance clinique ou un espacement de prise "
        "peut être nécessaire."
    ),
    "GREEN": (
        "L'association entre {drug_a} et {drug_b} présente une interaction "
        "mineure avec un impact clinique généralement limité. Parlez-en à votre "
        "pharmacien si vous ressentez un effet inhabituel."
    ),
}

DEFAULT_MECHANISMS_BY_SEVERITY: dict[SeverityLevel, str] = {
    "RED": "Interaction pharmacodynamique ou pharmacocinétique majeure documentée (DDInter 2.0)",
    "YELLOW": "Interaction pharmacodynamique ou pharmacocinétique modérée documentée (DDInter 2.0)",
    "GREEN": "Interaction mineure de faible impact clinique documentée (DDInter 2.0)",
}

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

OPENFDA_SEARCH_TERMS: dict[str, tuple[str, ...]] = {
    "acetylsalicylic acid": ("aspirin", "acetylsalicylic", "salicylate", "antiplatelet", "nsaid"),
    "ibuprofen": ("ibuprofen", "nsaid", "nonsteroidal"),
    "naproxen": ("naproxen", "nsaid", "nonsteroidal"),
    "diclofenac": ("diclofenac", "nsaid", "nonsteroidal"),
    "warfarin": ("warfarin", "anticoagulant", "vitamin k"),
    "acetaminophen": ("acetaminophen", "paracetamol"),
    "omeprazole": ("omeprazole", "proton pump", "cyp2c19"),
    "clopidogrel": ("clopidogrel", "antiplatelet", "cyp2c19"),
    "amiodarone": ("amiodarone", "antiarrhythmic", "cyp3a4", "qt"),
    "simvastatin": ("simvastatin", "statin", "hmg-coa"),
    "atorvastatin": ("atorvastatin", "statin", "hmg-coa"),
    "clarithromycin": ("clarithromycin", "macrolide", "cyp3a4"),
    "ciprofloxacin": ("ciprofloxacin", "fluoroquinolone", "quinolone"),
    "fluoxetine": ("fluoxetine", "ssri", "serotonin"),
    "tramadol": ("tramadol", "opioid", "serotonin"),
    "spironolactone": ("spironolactone", "potassium"),
    "ramipril": ("ramipril", "ace inhibitor"),
    "losartan": ("losartan", "angiotensin"),
}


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


def _has_column(conn: sqlite3.Connection, table_name: str, column_name: str) -> bool:
    """Return True if ``table_name`` contains ``column_name``."""
    cols = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return any(str(col[1]).lower() == column_name.lower() for col in cols)


def _has_table(conn: sqlite3.Connection, table_name: str) -> bool:
    """Return True if ``table_name`` exists in the SQLite database."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
        (table_name,),
    ).fetchone()
    return row is not None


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
    *,
    include_mechanism: bool,
) -> tuple[SeverityLevel, str, str] | None:
    """Query ``drug_interactions`` in both A+B and B+A directions."""
    if include_mechanism:
        row = conn.execute(
            """
            SELECT severity, description, mechanism
            FROM drug_interactions
            WHERE (drug_a = ? AND drug_b = ?)
               OR (drug_a = ? AND drug_b = ?)
            LIMIT 1
            """,
            (drug_a, drug_b, drug_b, drug_a),
        ).fetchone()
    else:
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
    mechanism = str(row[2]).strip() if include_mechanism and len(row) > 2 else ""
    if severity not in SEVERITY_SORT_ORDER:
        return None
    return severity, description, mechanism  # type: ignore[return-value]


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


def _load_openfda_cache_rows(
    conn: sqlite3.Connection,
    drugs: list[str],
) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """Load RxNorm RxCUIs and OpenFDA interaction texts for ``drugs``."""
    if not drugs or not _has_table(conn, "openfda_labels"):
        return {}, {}

    placeholders = ",".join("?" for _ in drugs)
    rows = conn.execute(
        f"""
        SELECT drug_name, rxnorm_rxcui, drug_interactions_text, boxed_warning
        FROM openfda_labels
        WHERE drug_name IN ({placeholders})
        """,
        drugs,
    ).fetchall()

    rxnorm_ids: dict[str, str] = {}
    labels: dict[str, tuple[str, str]] = {}
    for drug_name, rxcui, interactions_text, boxed_warning in rows:
        key = str(drug_name).strip().lower()
        if rxcui:
            rxnorm_ids[key] = str(rxcui).strip()
        labels[key] = (str(interactions_text or "").strip(), str(boxed_warning or "").strip())
    return rxnorm_ids, labels


def _extract_openfda_pair_excerpt(
    labels: dict[str, tuple[str, str]],
    drug_a: str,
    drug_b: str,
) -> str:
    """Extract the most relevant OpenFDA label sentence for the interacting pair."""
    if not labels:
        return ""

    for primary, partner in ((drug_a, drug_b), (drug_b, drug_a)):
        text, boxed = labels.get(primary, ("", ""))
        if not text and not boxed:
            continue
        partner_terms = OPENFDA_SEARCH_TERMS.get(partner, (partner,))
        sentences = SENTENCE_SPLIT_RE.split(text) if text else []
        for sentence in sentences:
            lowered = sentence.lower()
            if any(term in lowered for term in partner_terms):
                cleaned = " ".join(sentence.strip().split())
                return cleaned[:280].rstrip() + ("..." if len(cleaned) > 280 else "")

    # Fallback: first concise clinical sentence from either drug's OpenFDA label.
    for drug in (drug_a, drug_b):
        text, boxed = labels.get(drug, ("", ""))
        candidate = text or boxed
        if candidate:
            first = SENTENCE_SPLIT_RE.split(candidate)[0].strip()
            cleaned = " ".join(first.split())
            if cleaned:
                return cleaned[:260].rstrip() + ("..." if len(cleaned) > 260 else "")
    return ""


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
    rxnorm_ids: dict[str, str] = {}

    with closing(sqlite3.connect(resolved_db)) as conn:
        has_mechanism_col = _has_column(conn, "drug_interactions", "mechanism")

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

        rxnorm_ids, openfda_labels = _load_openfda_cache_rows(conn, normalized_drugs)

        # Check all unique pairs of normalized drugs.
        for drug_a, drug_b in combinations(normalized_drugs, 2):
            found = _lookup_drug_pair(
                conn,
                drug_a,
                drug_b,
                include_mechanism=has_mechanism_col,
            )
            if found is None:
                continue
            severity, description, mechanism = found
            if not description:
                description = DEFAULT_SUMMARIES_BY_SEVERITY.get(
                    severity, DEFAULT_SUMMARIES_BY_SEVERITY["YELLOW"]
                ).format(drug_a=drug_a, drug_b=drug_b)
            if not mechanism:
                mechanism = DEFAULT_MECHANISMS_BY_SEVERITY.get(severity, "")
            pair_label = f"{_format_display_name(drug_a)} + {_format_display_name(drug_b)}"
            openfda_excerpt = _extract_openfda_pair_excerpt(
                openfda_labels,
                drug_a,
                drug_b,
            )
            interactions.append(
                InteractionItem(
                    pair=pair_label,
                    severity=severity,
                    summary=_limit_to_two_sentences(description),
                    pharmacist_question=PHARMACIST_QUESTIONS[severity].format(
                        pair=pair_label
                    ),
                    source=LOCAL_SOURCE_LABEL,
                    mechanism=mechanism,
                    openfda_excerpt=openfda_excerpt,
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
                        mechanism="Interaction médicament-aliment documentée (absorption / métabolisme)",
                        openfda_excerpt="",
                    )
                )

    interactions.sort(key=lambda item: SEVERITY_SORT_ORDER[item.severity])

    result = AnalysisResult(
        mode="LOCAL",
        normalized_drugs=normalized_drugs,
        interactions=interactions,
        unknown_drugs=unknown_drugs,
        rxnorm_ids=rxnorm_ids,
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

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        db_manager: LocalDatabaseManager | None = None,
    ) -> None:
        self.db_path = db_path
        self.db_manager = db_manager or (
            LocalDatabaseManager() if db_path is None else None
        )

    def _effective_db_path(self) -> str | Path | None:
        if self.db_path is not None:
            return self.db_path
        if self.db_manager is not None:
            return self.db_manager.ensure_initialized()
        return None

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
        return analyze(payload, db_path=self._effective_db_path())

    def search_medications(self, query: str, limit: int = 8) -> list[tuple[str, str]]:
        """Search matching medications and their normalized active molecules."""
        return search_medications_with_molecules(
            query,
            limit=limit,
            db_path=self._effective_db_path(),
        )

    def resolve_medication(self, raw_name: str) -> tuple[str, str | None]:
        """Resolve a medication name to ``(display_name, normalized_molecule)``."""
        return resolve_medication(raw_name, db_path=self._effective_db_path())
