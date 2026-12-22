"""Server-side Cloud analysis service orchestrating RxNorm, OpenFDA, and Gemini."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from backend.app.core.config import ServerSettings
from backend.app.core.logging import configure_server_logging
from backend.app.schemas.requests import AnalyzeRequest, ResolveMedicationRequest
from backend.app.schemas.responses import (
    AnalyzeResponse,
    HybridInteractionResponse,
    ResolveCandidateResponse,
    ResolveMedicationResponse,
)
from services.cache import CloudCache
from services.cloud_engine import CloudEngine
from services.hybrid_engine import HybridEngine
from services.ingredient_resolver import IngredientResolver, ResolverError
from services.models import Drug

logger = configure_server_logging()


class AnalysisService:
    """Stateless-friendly facade over ``CloudEngine`` and ``IngredientResolver``."""

    def __init__(
        self,
        settings: ServerSettings,
        *,
        cloud_engine: CloudEngine | None = None,
        resolver: IngredientResolver | None = None,
    ) -> None:
        self.settings = settings
        self.cache = CloudCache(settings.cache_db_path)
        self.cloud_engine = cloud_engine or CloudEngine(
            config=settings.to_cloud_config(),
            cache=self.cache,
        )
        self.resolver = resolver or IngredientResolver(cache_db_path=settings.cache_db_path)
        self.hybrid_engine = HybridEngine(
            cloud_engine=self.cloud_engine,
            network_checker=getattr(self.cloud_engine, "network_checker", None),
        )

    def health(self) -> dict[str, Any]:
        """Return lightweight server health status without exposing secrets."""
        return {
            "status": "ok",
            "service": self.settings.service_name,
            "version": self.settings.version,
        }

    def analyze(self, payload: AnalyzeRequest) -> AnalyzeResponse:
        """Run server-side CLOUD analysis and return standardized response."""
        logger.info("Cloud analysis requested for %d medication(s).", len(payload.medications))
        if len(payload.medications) > self.settings.max_medications:
            return AnalyzeResponse(
                success=False,
                medications=[],
                error_code="TOO_MANY_MEDICATIONS",
                error=f"Nombre maximal de médicaments dépassé ({self.settings.max_medications}).",
                analysis_timestamp=datetime.now(timezone.utc).isoformat(),
            )

        # Preserve pre-confirmed RxCUI/ingredients if supplied by the mobile app
        has_preconfirmed = any(m.rxcui or m.ingredient for m in payload.medications)
        if has_preconfirmed:
            return self._analyze_preconfirmed(payload)

        result = self.hybrid_engine.analyze_cloud(
            [m.name for m in payload.medications],
            foods=payload.foods,
        )
        data = result.to_dict()
        return AnalyzeResponse(
            success=bool(data["success"]),
            engine_used="CLOUD",
            medications=list(data["medications"]),
            unknown_drugs=list(data["unknown_drugs"]),
            rxnorm_ids=dict(data["rxnorm_ids"]),
            overall_severity=data["overall_severity"],
            interactions=[
                HybridInteractionResponse(**inter)
                for inter in data["interactions"]
            ],
            sources=list(data["sources"]),
            error_code=data.get("error_code"),
            error=data.get("error"),
            notice=data.get("notice"),
            analysis_timestamp=data["analysis_timestamp"],
        )

    def _analyze_preconfirmed(self, payload: AnalyzeRequest) -> AnalyzeResponse:
        """Analyze medications when the client already confirmed RxCUI or ingredient."""
        drugs: list[Drug] = []
        for med in payload.medications:
            if med.ingredient:
                drugs.append(
                    Drug(
                        raw_name=med.name,
                        ingredient=med.ingredient.strip().lower(),
                        rxcui=med.rxcui,
                        confidence=1.0,
                        source="user_confirmed",
                    )
                )
            else:
                drugs.append(self.cloud_engine.normalize_drug(med.name))

        recognized = [d for d in drugs if d.ingredient]
        unknown = [d.raw_name for d in drugs if not d.ingredient]
        rxnorm_ids = {
            d.ingredient: d.rxcui
            for d in recognized
            if d.ingredient and d.rxcui
        }
        if not recognized:
            return AnalyzeResponse(
                success=False,
                medications=[],
                unknown_drugs=unknown,
                rxnorm_ids=rxnorm_ids,
                overall_severity="UNKNOWN",
                error_code="UNRECOGNIZED_DRUGS",
                error="Aucun médicament reconnu par les services Cloud.",
                analysis_timestamp=datetime.now(timezone.utc).isoformat(),
            )

        interactions = self.cloud_engine.check_interactions(recognized, foods=payload.foods)
        explained = self.cloud_engine.explain(interactions)

        # Reuse HybridAnalysisResult conversion for exact contract parity
        from services.hybrid_engine import HybridAnalysisResult

        hybrid_res = HybridAnalysisResult(
            mode="CLOUD",
            ok=True,
            interactions=explained,
            drugs=drugs,
            normalized_drugs=[d.ingredient for d in recognized if d.ingredient],
            unknown_drugs=unknown,
            rxnorm_ids=rxnorm_ids,
        )
        data = hybrid_res.to_dict()
        return AnalyzeResponse(
            success=True,
            engine_used="CLOUD",
            medications=list(data["medications"]),
            unknown_drugs=list(data["unknown_drugs"]),
            rxnorm_ids=dict(data["rxnorm_ids"]),
            overall_severity=data["overall_severity"],
            interactions=[
                HybridInteractionResponse(**inter)
                for inter in data["interactions"]
            ],
            sources=list(data["sources"]),
            notice=data.get("notice"),
            analysis_timestamp=data["analysis_timestamp"],
        )

    def resolve_medication(self, payload: ResolveMedicationRequest) -> ResolveMedicationResponse:
        """Resolve a medication name via RxNorm without inventing ingredients."""
        logger.info("Cloud medication resolution requested.")
        try:
            products = self.resolver.resolve(payload.name)
        except ResolverError as exc:
            logger.warning("RxNorm resolver unavailable: %s", exc)
            return ResolveMedicationResponse(
                query=payload.name,
                status="unknown",
                message="Service d'identification RxNorm temporairement indisponible.",
            )

        candidates = [
            ResolveCandidateResponse(
                rxcui=p.rxcui,
                rxnorm_name=p.rxnorm_name,
                display_name=p.display_name_fr,
                ingredients=list(p.ingredients),
            )
            for p in products
        ]
        if len(candidates) == 1:
            only = candidates[0]
            return ResolveMedicationResponse(
                query=payload.name,
                status="recognized",
                recognized_name=only.display_name,
                normalized_name=only.rxnorm_name,
                active_ingredient=", ".join(only.ingredients) if only.ingredients else None,
                rxcui=only.rxcui,
                confidence=1.0,
                candidates=candidates,
            )
        if len(candidates) > 1:
            return ResolveMedicationResponse(
                query=payload.name,
                status="ambiguous",
                candidates=candidates,
                message="Plusieurs correspondances RxNorm trouvées : confirmation requise.",
            )

        # Fallback: exact/validated normalize_drug via CloudEngine (without turning approximate into exact)
        drug = self.cloud_engine.normalize_drug(payload.name)
        if drug.ingredient and drug.rxcui:
            return ResolveMedicationResponse(
                query=payload.name,
                status="recognized",
                recognized_name=drug.raw_name,
                normalized_name=drug.ingredient,
                active_ingredient=drug.ingredient,
                rxcui=drug.rxcui,
                confidence=drug.confidence,
                candidates=[
                    ResolveCandidateResponse(
                        rxcui=drug.rxcui,
                        rxnorm_name=drug.ingredient,
                        display_name=drug.ingredient,
                        ingredients=[drug.ingredient],
                    )
                ],
            )
        if drug.ingredient:
            return ResolveMedicationResponse(
                query=payload.name,
                status="ambiguous",
                normalized_name=drug.ingredient,
                active_ingredient=drug.ingredient,
                confidence=drug.confidence,
                message="Correspondance approximative détectée : confirmation utilisateur requise.",
            )

        return ResolveMedicationResponse(
            query=payload.name,
            status="unknown",
            message="Médicament non reconnu dans RxNorm.",
        )
