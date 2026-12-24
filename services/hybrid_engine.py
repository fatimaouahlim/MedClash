"""Hybrid orchestration layer combining MedClash Local and Cloud engines."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
from typing import Any, Literal

from models.analysis_models import (
    AnalysisMode,
    HybridInteraction,
    HybridSeverity,
    InteractionItem,
    VALID_ANALYSIS_MODES,
)
from services.config import is_android_runtime
from services.local_database_manager import (
    DatabaseCorruptedError,
    IncompatibleSchemaVersionError,
    LocalDatabaseError,
    LocalDatabaseManager,
    MigrationFailedError,
    MissingRequiredTablesError,
)
from services.local_engine import DEFAULT_DB_PATH, LocalInteractionEngine, _resolve_db_path
from services.models import Drug, Interaction
from services.network_checker import NetworkChecker
from services.remote_cloud_client import RemoteCloudClient, RemoteCloudError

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


_OVERALL_SEVERITY_PRIORITY: dict[str, int] = {
    "RED": 0,
    "YELLOW": 1,
    "UNKNOWN": 2,
    "GREEN": 3,
}


def to_hybrid_interaction(
    item: HybridInteraction | Interaction | InteractionItem | dict[str, Any],
    *,
    default_engine: AnalysisMode = "LOCAL",
) -> HybridInteraction:
    """Convert any engine-specific interaction object into ``HybridInteraction``."""
    if isinstance(item, HybridInteraction):
        return item
    if isinstance(item, InteractionItem):
        return HybridInteraction.from_local_item(item)
    if isinstance(item, Interaction):
        return HybridInteraction.from_cloud_interaction(item)
    if isinstance(item, dict):
        if "drug_a" in item and "description" in item:
            return HybridInteraction.from_dict(item)
        if "pair" in item and "summary" in item:
            return HybridInteraction.from_local_item(InteractionItem.from_dict(item))
    raise TypeError(f"Unsupported interaction payload: {type(item)!r}")


def compute_overall_severity(
    interactions: list[HybridInteraction],
    *,
    success: bool,
) -> HybridSeverity:
    """Compute overall severity without ever treating missing data as safe."""
    if not success or not interactions:
        return "UNKNOWN"
    severities = [item.severity for item in interactions]
    return min(severities, key=lambda sev: _OVERALL_SEVERITY_PRIORITY.get(sev, 99))


@dataclass(slots=True)
class HybridAnalysisResult:
    """Structured common result returned by ``HybridEngine`` for LOCAL and CLOUD modes.

    Preserves raw ``Interaction`` / ``InteractionItem`` objects in ``interactions`` for
    backward compatibility while always exposing standardized ``HybridInteraction``
    records in ``standardized_interactions`` and common contract attributes:
    ``medications``, ``overall_severity``, ``engine_used``, ``success``, ``error``,
    ``sources``, and ``analysis_timestamp``.
    """

    mode: AnalysisMode = "LOCAL"
    ok: bool = True
    interactions: list[Any] = field(default_factory=list)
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
    standardized_interactions: list[HybridInteraction] = field(default_factory=list)
    medications: list[str] = field(default_factory=list)
    overall_severity: HybridSeverity | None = None
    engine_used: AnalysisMode | None = None
    success: bool | None = None
    error: str | None = None
    sources: list[str] = field(default_factory=list)
    analysis_timestamp: str = ""

    def __post_init__(self) -> None:
        if self.success is None:
            self.success = self.ok
        else:
            self.ok = self.success

        if self.engine_used is None:
            self.engine_used = self.mode
        else:
            self.mode = self.engine_used

        if self.error is None:
            self.error = self.error_message
        elif self.error_message is None:
            self.error_message = self.error

        if not self.medications and self.normalized_drugs:
            self.medications = list(self.normalized_drugs)
        elif not self.normalized_drugs and self.medications:
            self.normalized_drugs = list(self.medications)

        if not self.standardized_interactions and self.interactions:
            self.standardized_interactions = [
                to_hybrid_interaction(item, default_engine=self.mode)
                for item in self.interactions
            ]

        if not self.sources and self.standardized_interactions:
            seen_sources: set[str] = set()
            collected: list[str] = []
            for item in self.standardized_interactions:
                src = item.source.strip()
                if src and src not in seen_sources:
                    seen_sources.add(src)
                    collected.append(src)
            self.sources = collected

        if self.overall_severity is None:
            self.overall_severity = compute_overall_severity(
                self.standardized_interactions,
                success=bool(self.ok),
            )

        if not self.analysis_timestamp:
            self.analysis_timestamp = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the common hybrid result to a JSON-compatible dictionary."""
        return {
            "success": bool(self.ok),
            "engine_used": self.mode,
            "medications": list(self.medications),
            "unknown_drugs": list(self.unknown_drugs),
            "rxnorm_ids": dict(self.rxnorm_ids),
            "overall_severity": self.overall_severity,
            "interactions": [item.to_dict() for item in self.standardized_interactions],
            "sources": list(self.sources),
            "error_code": self.error_code,
            "error": self.error,
            "notice": self.notice,
            "fallback_used": self.fallback_used,
            "fallback_notice": self.fallback_notice,
            "analysis_timestamp": self.analysis_timestamp,
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize the common hybrid result to a UTF-8 JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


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
        cloud_engine: Any | None = None,
        remote_cloud_client: RemoteCloudClient | None = None,
        network_checker: NetworkChecker | None = None,
        local_db_path: str | Path | None = None,
        use_remote_only: bool | None = None,
    ) -> None:
        self.local_db_path = local_db_path
        self.local_engine = local_engine or LocalInteractionEngine(db_path=local_db_path)

        android_runtime = is_android_runtime()
        remote_only = (
            bool(use_remote_only)
            if use_remote_only is not None
            else (android_runtime or remote_cloud_client is not None)
        )

        if remote_cloud_client is not None:
            self.remote_cloud_client: RemoteCloudClient | None = remote_cloud_client
        elif cloud_engine is None and (
            remote_only or (os.getenv("MEDCLASH_API_BASE_URL") or "").strip()
        ):
            self.remote_cloud_client = RemoteCloudClient()
        else:
            self.remote_cloud_client = None

        if cloud_engine is not None:
            self.cloud_engine: Any | None = cloud_engine
            self.network_checker = network_checker or getattr(
                cloud_engine, "network_checker", NetworkChecker()
            )
        elif remote_only:
            # On Android / remote-backend mode, never initialize CloudEngine or Gemini locally.
            self.network_checker = network_checker or NetworkChecker()
            self.cloud_engine = None
        else:
            from services.cloud_engine import CloudEngine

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
        except LocalDatabaseError as exc:
            logger.warning("Local database manager error: %s", exc)
            if isinstance(exc, DatabaseCorruptedError):
                user_msg = (
                    "La base de données locale SQLite est corrompue ou illisible. "
                    "Réinstallez l'application ou restaurez la base embarquée."
                )
            elif isinstance(exc, MissingRequiredTablesError):
                user_msg = (
                    "La base de données locale est incomplète (tables manquantes)."
                )
            elif isinstance(exc, (IncompatibleSchemaVersionError, MigrationFailedError)):
                user_msg = (
                    "La version de la base de données locale est incompatible "
                    "ou la mise à jour locale a échoué."
                )
            else:
                user_msg = (
                    "La base de données locale SQLite est inaccessible : "
                    f"{exc}"
                )
            return HybridAnalysisResult(
                mode="LOCAL",
                ok=False,
                error_code="SQLITE_UNAVAILABLE",
                error_message=user_msg,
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

        if self.remote_cloud_client is not None and self.remote_cloud_client.is_configured:
            return self._analyze_via_remote_backend(cleaned_drugs, cleaned_foods)

        if self.cloud_engine is None:
            return HybridAnalysisResult(
                mode="CLOUD",
                ok=False,
                error_code="CLOUD_UNAVAILABLE",
                error_message=(
                    "URL du backend Cloud non configurée (MEDCLASH_API_BASE_URL). "
                    "Utilisez explicitement le mode Local pour analyser hors ligne."
                ),
            )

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

    def _analyze_via_remote_backend(
        self,
        cleaned_drugs: list[str],
        cleaned_foods: list[str],
    ) -> HybridAnalysisResult:
        """Delegate CLOUD analysis to the remote HTTPS backend (no local fallback)."""
        assert self.remote_cloud_client is not None
        try:
            data = self.remote_cloud_client.analyze(cleaned_drugs, foods=cleaned_foods)
        except RemoteCloudError as exc:
            error_code: ErrorCode = (
                "EMPTY_RESULT" if exc.code == "EMPTY_RESULT" else "CLOUD_UNAVAILABLE"
            )
            return HybridAnalysisResult(
                mode="CLOUD",
                ok=False,
                error_code=error_code,
                error_message=exc.message,
            )

        try:
            standardized = self.remote_cloud_client.parse_interactions(
                list(data.get("interactions") or [])
            )
        except (TypeError, ValueError) as exc:
            logger.warning("Invalid interaction items from remote backend: %s", exc)
            return HybridAnalysisResult(
                mode="CLOUD",
                ok=False,
                error_code="EMPTY_RESULT",
                error_message="Réponse d'interactions invalide reçue du serveur Cloud.",
            )

        success = bool(data.get("success"))
        raw_error_code = data.get("error_code")
        mapped_code: ErrorCode | None = (
            raw_error_code
            if raw_error_code
            in (
                "NO_DRUGS",
                "INVALID_MODE",
                "SQLITE_UNAVAILABLE",
                "OFFLINE",
                "CLOUD_UNAVAILABLE",
                "UNRECOGNIZED_DRUGS",
                "EMPTY_RESULT",
                "INTERNAL_ERROR",
            )
            else ("CLOUD_UNAVAILABLE" if not success else None)
        )
        return HybridAnalysisResult(
            mode="CLOUD",
            ok=success,
            interactions=standardized,
            standardized_interactions=standardized,
            normalized_drugs=list(data.get("medications") or []),
            unknown_drugs=list(data.get("unknown_drugs") or []),
            rxnorm_ids=dict(data.get("rxnorm_ids") or {}),
            overall_severity=data.get("overall_severity"),
            sources=list(data.get("sources") or []),
            error_code=mapped_code,
            error_message=data.get("error"),
            notice=data.get("notice"),
            analysis_timestamp=str(data.get("analysis_timestamp") or ""),
        )

    def health_check(self) -> dict[str, Any]:
        """Check availability of Internet, Cloud services (Gemini/RxNorm/OpenFDA), and local SQLite."""
        if self.local_db_path is not None:
            local_path = _resolve_db_path(self.local_db_path)
            local_db_available = local_path.is_file()
        else:
            db_manager = getattr(self.local_engine, "db_manager", None)
            if isinstance(db_manager, LocalDatabaseManager):
                try:
                    local_db_available = db_manager.ensure_initialized().is_file()
                except LocalDatabaseError as exc:
                    logger.warning("LocalDatabaseManager health_check failed: %s", exc)
                    local_db_available = False
            else:
                local_path = _resolve_db_path(
                    getattr(self.local_engine, "db_path", DEFAULT_DB_PATH)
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

        if self.remote_cloud_client is not None and self.remote_cloud_client.is_configured:
            remote_health = self.remote_cloud_client.health_check()
            remote_ok = remote_health.get("status") == "ok"
            return {
                "online": True,
                "cloud_available": remote_ok,
                "degraded": False,
                "local_db_available": local_db_available,
                "services": {"backend": remote_health},
                "error": None if remote_ok else remote_health.get("error", "Backend Cloud indisponible."),
            }

        if self.cloud_engine is None:
            return {
                "online": True,
                "cloud_available": False,
                "degraded": False,
                "local_db_available": local_db_available,
                "services": {},
                "error": "URL du backend Cloud non configurée (MEDCLASH_API_BASE_URL).",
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
