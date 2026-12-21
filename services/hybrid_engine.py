"""Hybrid orchestration layer combining MedClash Local and Cloud engines."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
import sqlite3
from typing import Any, Literal

from models.analysis_models import AnalysisMode, InteractionItem, VALID_ANALYSIS_MODES
from services.cloud_engine import CloudEngine
from services.local_engine import DEFAULT_DB_PATH, LocalInteractionEngine, _resolve_db_path
from services.models import Drug, Interaction
from services.network_checker import NetworkChecker

logger = logging.getLogger(__name__)

ErrorCode = Literal[
    "NO_DRUGS",
    "INVALID_MODE",
    "SQLITE_UNAVAILABLE",
    "OFFLINE",
    "CLOUD_UNAVAILABLE",
    "UNRECOGNIZED_DRUGS",
    "EMPTY_RESULT",
    "INTERNAL_ERROR",
]

NO_DATA_DISCLAIMER_LOCAL = (
    "Aucune interaction documentée trouvée dans la base locale pour les substances "
    "reconnues. L'absence de données ne garantit pas l'absence d'interaction : "
    "demandez conseil à un professionnel de santé."
)
NO_DATA_DISCLAIMER_CLOUD = (
    "Aucune interaction retournée par les sources Cloud pour cette requête. "
    "L'absence de données ne garantit pas l'absence d'interaction : "
    "demandez conseil à un professionnel de santé."
)


@dataclass(slots=True)
class HybridAnalysisResult:
    """Structured result returned by ``HybridEngine`` for both LOCAL and CLOUD modes.

    Attributes:
        mode: Actual execution mode used (``"LOCAL"`` or ``"CLOUD"``).
        ok: ``True`` when the analysis completed with usable output.
        interactions: Detected interactions. Preserves ``Interaction`` objects in
            Cloud mode and ``InteractionItem`` objects in Local mode.
        drugs: Resolved ``Drug`` objects (populated in Cloud mode).
        normalized_drugs: Active ingredient / molecule names recognized.
        unknown_drugs: Input medication names that could not be recognized.
        rxnorm_ids: Mapping of normalized drug name to RxNorm RxCUI when available.
        error_code: Machine-readable error category when ``ok`` is ``False`` (or warning).
        error_message: Human-readable explanation in French when an error occurs.
        notice: Non-fatal clinical notice (for example when no data is found).
        fallback_used: ``True`` only when an explicit fallback to Local was executed.
        fallback_notice: Explicit message informing the user that Local mode was used.
        raw_local_result: Original dictionary returned by ``LocalInteractionEngine``.
    """

    mode: AnalysisMode
    ok: bool
    interactions: list[Interaction] | list[InteractionItem] = field(default_factory=list)
    drugs: list[Drug] = field(default_factory=list)
    normalized_drugs: list[str] = field(default_factory=list)
    unknown_drugs: list[str] = field(default_factory=list)
    rxnorm_ids: dict[str, str] = field(default_factory=dict)
    error_code: ErrorCode | None = None
    error_message: str | None = None
    notice: str | None = None
    fallback_used: bool = False
    fallback_notice: str | None = None
    raw_local_result: dict[str, Any] | None = None


def _clean_drug_inputs(drugs: list[str] | tuple[str, ...] | None) -> list[str]:
    """Strip whitespace and drop empty entries from raw drug inputs."""
    if not drugs:
        return []
    cleaned: list[str] = []
    for item in drugs:
        if isinstance(item, str):
            text = " ".join(item.strip().split())
            if text:
                cleaned.append(text)
    return cleaned


def _clean_food_inputs(foods: list[str] | tuple[str, ...] | None) -> list[str]:
    """Strip whitespace and drop empty entries from raw food inputs."""
    if not foods:
        return []
    cleaned: list[str] = []
    for item in foods:
        if isinstance(item, str):
            text = " ".join(item.strip().split())
            if text:
                cleaned.append(text)
    return cleaned


class HybridEngine:
    """Explicitly controlled orchestrator over ``LocalInteractionEngine`` and ``CloudEngine``."""

    def __init__(
        self,
        *,
        local_engine: LocalInteractionEngine | None = None,
        cloud_engine: CloudEngine | None = None,
        network_checker: NetworkChecker | None = None,
        local_db_path: str | Path | None = None,
    ) -> None:
        self.local_db_path = local_db_path
        self.local_engine = local_engine or LocalInteractionEngine(db_path=local_db_path)

        if cloud_engine is not None:
            self.cloud_engine = cloud_engine
            self.network_checker = network_checker or getattr(
                cloud_engine, "network_checker", NetworkChecker()
            )
        else:
            self.network_checker = network_checker or NetworkChecker()
            self.cloud_engine = CloudEngine(
                local_db_path=local_db_path,
                network_checker=self.network_checker,
            )

    def analyze(
        self,
        drugs: list[str] | tuple[str, ...],
        foods: list[str] | tuple[str, ...] | None = None,
        *,
        mode: AnalysisMode = "LOCAL",
        source_type: str = "manual",
        allow_explicit_fallback: bool = False,
    ) -> HybridAnalysisResult:
        """Run interaction analysis in the explicitly selected mode (LOCAL or CLOUD).

        Never runs both engines automatically and never falls back silently to LOCAL
        when CLOUD fails. If ``allow_explicit_fallback`` is ``True`` and CLOUD fails,
        a LOCAL analysis is run and ``fallback_used`` / ``fallback_notice`` are set.
        """
        if mode not in VALID_ANALYSIS_MODES:
            return HybridAnalysisResult(
                mode="LOCAL",
                ok=False,
                error_code="INVALID_MODE",
                error_message=(
                    f"Mode d'analyse invalide : {mode!r}. "
                    f"Modes autorisés : {VALID_ANALYSIS_MODES}."
                ),
            )

        if mode == "LOCAL":
            return self.analyze_local(drugs, foods=foods, source_type=source_type)

        cloud_result = self.analyze_cloud(drugs, foods=foods)
        if cloud_result.ok or not allow_explicit_fallback:
            return cloud_result

        if cloud_result.error_code in ("NO_DRUGS",):
            return cloud_result

        local_result = self.analyze_local(drugs, foods=foods, source_type=source_type)
        local_result.fallback_used = True
        local_result.fallback_notice = (
            "Mode Cloud indisponible "
            f"({cloud_result.error_message or 'erreur réseau/service'}). "
            "Analyse effectuée explicitement en mode Local (hors ligne)."
        )
        return local_result

    def analyze_local(
        self,
        drugs: list[str] | tuple[str, ...],
        foods: list[str] | tuple[str, ...] | None = None,
        *,
        source_type: str = "manual",
    ) -> HybridAnalysisResult:
        """Run offline analysis exclusively using ``LocalInteractionEngine`` and SQLite."""
        cleaned_drugs = _clean_drug_inputs(drugs)
        if not cleaned_drugs:
            return HybridAnalysisResult(
                mode="LOCAL",
                ok=False,
                error_code="NO_DRUGS",
                error_message="Aucun médicament saisi pour l'analyse locale.",
            )

        cleaned_foods = _clean_food_inputs(foods)

        try:
            raw = self.local_engine.analyze(
                cleaned_drugs,
                foods=cleaned_foods,
                source_type=source_type,
            )
        except (FileNotFoundError, sqlite3.Error, OSError) as exc:
            logger.warning("Local SQLite engine unavailable: %s", exc)
            return HybridAnalysisResult(
                mode="LOCAL",
                ok=False,
                error_code="SQLITE_UNAVAILABLE",
                error_message=(
                    "La base de données locale SQLite est indisponible ou inaccessible. "
                    "Vérifiez que data/medclash_local.db est présent et valide."
                ),
            )
        except Exception as exc:
            logger.exception("Unexpected error in local analysis: %s", exc)
            return HybridAnalysisResult(
                mode="LOCAL",
                ok=False,
                error_code="INTERNAL_ERROR",
                error_message=f"Erreur inattendue lors de l'analyse locale : {exc}",
            )

        if not isinstance(raw, dict):
            return HybridAnalysisResult(
                mode="LOCAL",
                ok=False,
                error_code="EMPTY_RESULT",
                error_message="Le moteur local a retourné un résultat invalide ou vide.",
            )

        normalized_drugs = list(raw.get("normalized_drugs") or [])
        unknown_drugs = list(raw.get("unknown_drugs") or [])
        rxnorm_ids = dict(raw.get("rxnorm_ids") or {})
        raw_interactions = list(raw.get("interactions") or [])
        interactions = [
            item if isinstance(item, InteractionItem) else InteractionItem.from_dict(item)
            for item in raw_interactions
        ]

        if not normalized_drugs:
            return HybridAnalysisResult(
                mode="LOCAL",
                ok=False,
                interactions=[],
                normalized_drugs=[],
                unknown_drugs=unknown_drugs or cleaned_drugs,
                rxnorm_ids=rxnorm_ids,
                error_code="UNRECOGNIZED_DRUGS",
                error_message=(
                    "Aucun médicament reconnu dans la base locale. "
                    "L'absence de reconnaissance ne signifie pas l'absence d'interaction."
                ),
                raw_local_result=raw,
            )

        notice: str | None = None
        if not interactions:
            notice = NO_DATA_DISCLAIMER_LOCAL
        if unknown_drugs:
            unknown_note = (
                "Médicament(s) non reconnu(s) en base locale : "
                + ", ".join(unknown_drugs)
                + ". Leur sécurité n'a pas pu être vérifiée."
            )
            notice = f"{notice} {unknown_note}".strip() if notice else unknown_note

        return HybridAnalysisResult(
            mode="LOCAL",
            ok=True,
            interactions=interactions,
            normalized_drugs=normalized_drugs,
            unknown_drugs=unknown_drugs,
            rxnorm_ids=rxnorm_ids,
            notice=notice,
            raw_local_result=raw,
        )

    def analyze_cloud(
        self,
        drugs: list[str] | tuple[str, ...],
        foods: list[str] | tuple[str, ...] | None = None,
    ) -> HybridAnalysisResult:
        """Run online analysis using ``CloudEngine`` (RxNorm, OpenFDA, Gemini).

        Never falls back silently to ``LocalInteractionEngine`` when offline or on error.
        """
        cleaned_drugs = _clean_drug_inputs(drugs)
        if not cleaned_drugs:
            return HybridAnalysisResult(
                mode="CLOUD",
                ok=False,
                error_code="NO_DRUGS",
                error_message="Aucun médicament saisi pour l'analyse Cloud.",
            )

        try:
            online = bool(self.network_checker.is_online())
        except Exception as exc:
            logger.warning("Network check failed: %s", exc)
            online = False

        if not online:
            return HybridAnalysisResult(
                mode="CLOUD",
                ok=False,
                error_code="OFFLINE",
                error_message=(
                    "Connexion Internet indisponible. L'analyse Cloud ne peut pas être "
                    "effectuée. Utilisez explicitement le mode Local pour analyser hors ligne."
                ),
            )

        cleaned_foods = _clean_food_inputs(foods)

        try:
            normalized_objs: list[Drug] = [
                self.cloud_engine.normalize_drug(name) for name in cleaned_drugs
            ]
        except Exception as exc:
            logger.warning("CloudEngine.normalize_drug failed: %s", exc)
            return HybridAnalysisResult(
                mode="CLOUD",
                ok=False,
                error_code="CLOUD_UNAVAILABLE",
                error_message=(
                    "Les services Cloud d'identification (RxNorm / Gemini) sont "
                    "indisponibles."
                ),
            )

        recognized_drugs = [d for d in normalized_objs if d.ingredient]
        unknown_drugs = [d.raw_name for d in normalized_objs if not d.ingredient]
        normalized_names: list[str] = []
        rxnorm_ids: dict[str, str] = {}
        for d in recognized_drugs:
            if d.ingredient and d.ingredient not in normalized_names:
                normalized_names.append(d.ingredient)
            if d.ingredient and d.rxcui:
                rxnorm_ids[d.ingredient] = d.rxcui

        if not recognized_drugs:
            return HybridAnalysisResult(
                mode="CLOUD",
                ok=False,
                drugs=normalized_objs,
                normalized_drugs=[],
                unknown_drugs=unknown_drugs or cleaned_drugs,
                rxnorm_ids=rxnorm_ids,
                error_code="UNRECOGNIZED_DRUGS",
                error_message=(
                    "Aucun médicament reconnu par les services Cloud. "
                    "L'absence de reconnaissance ne signifie pas l'absence d'interaction."
                ),
            )

        try:
            interactions = self.cloud_engine.check_interactions(
                recognized_drugs,
                foods=cleaned_foods,
            )
            explained = self.cloud_engine.explain(interactions)
        except Exception as exc:
            logger.warning("CloudEngine interaction/explanation failed: %s", exc)
            return HybridAnalysisResult(
                mode="CLOUD",
                ok=False,
                drugs=normalized_objs,
                normalized_drugs=normalized_names,
                unknown_drugs=unknown_drugs,
                rxnorm_ids=rxnorm_ids,
                error_code="CLOUD_UNAVAILABLE",
                error_message=(
                    "Les services Cloud d'analyse (OpenFDA / Gemini) sont "
                    "temporairement indisponibles."
                ),
            )

        if explained is None:
            return HybridAnalysisResult(
                mode="CLOUD",
                ok=False,
                drugs=normalized_objs,
                normalized_drugs=normalized_names,
                unknown_drugs=unknown_drugs,
                rxnorm_ids=rxnorm_ids,
                error_code="EMPTY_RESULT",
                error_message="Le moteur Cloud n'a retourné aucun résultat exploitable.",
            )

        if explained and all(str(inter.source).startswith("error:") for inter in explained):
            return HybridAnalysisResult(
                mode="CLOUD",
                ok=False,
                interactions=explained,
                drugs=normalized_objs,
                normalized_drugs=normalized_names,
                unknown_drugs=unknown_drugs,
                rxnorm_ids=rxnorm_ids,
                error_code="CLOUD_UNAVAILABLE",
                error_message=(
                    "Les services Cloud d'analyse sont indisponibles pour les paires demandées."
                ),
            )

        notice: str | None = None
        if not explained:
            notice = NO_DATA_DISCLAIMER_CLOUD
        elif any(inter.severity == "UNKNOWN" for inter in explained):
            notice = (
                "Certaines paires n'ont pas de données suffisantes dans les sources Cloud "
                "(statut UNKNOWN). Cela ne garantit pas l'absence d'interaction."
            )
        if unknown_drugs:
            unknown_note = (
                "Médicament(s) non reconnu(s) par le Cloud : "
                + ", ".join(unknown_drugs)
                + ". Leur sécurité n'a pas pu être vérifiée."
            )
            notice = f"{notice} {unknown_note}".strip() if notice else unknown_note

        return HybridAnalysisResult(
            mode="CLOUD",
            ok=True,
            interactions=explained,
            drugs=normalized_objs,
            normalized_drugs=normalized_names,
            unknown_drugs=unknown_drugs,
            rxnorm_ids=rxnorm_ids,
            notice=notice,
        )

    def health_check(self) -> dict[str, Any]:
        """Check availability of Internet, Cloud services (Gemini/RxNorm/OpenFDA), and local SQLite."""
        local_path = _resolve_db_path(
            self.local_db_path if self.local_db_path is not None else getattr(self.local_engine, "db_path", DEFAULT_DB_PATH)
        )
        local_db_available = local_path.is_file()

        try:
            online = bool(self.network_checker.is_online())
        except Exception as exc:
            logger.warning("NetworkChecker.is_online failed during health_check: %s", exc)
            online = False

        if not online:
            return {
                "online": False,
                "cloud_available": False,
                "degraded": False,
                "local_db_available": local_db_available,
                "services": {},
                "error": "Connexion Internet indisponible.",
            }

        try:
            services = self.cloud_engine.health_check()
        except Exception as exc:
            logger.warning("CloudEngine.health_check failed: %s", exc)
            return {
                "online": True,
                "cloud_available": False,
                "degraded": False,
                "local_db_available": local_db_available,
                "services": {},
                "error": f"Impossible de vérifier les services Cloud : {exc}",
            }

        if not isinstance(services, dict) or not services:
            return {
                "online": True,
                "cloud_available": False,
                "degraded": False,
                "local_db_available": local_db_available,
                "services": {},
                "error": "Réponse health_check Cloud vide ou invalide.",
            }

        statuses = [
            str(info.get("status", "unknown")).lower()
            for info in services.values()
            if isinstance(info, dict)
        ]
        all_ok = bool(statuses) and all(s == "ok" for s in statuses)
        any_ok = any(s == "ok" for s in statuses)

        return {
            "online": True,
            "cloud_available": all_ok,
            "degraded": any_ok and not all_ok,
            "local_db_available": local_db_available,
            "services": services,
            "error": None if all_ok else "Un ou plusieurs services Cloud sont indisponibles.",
        }
