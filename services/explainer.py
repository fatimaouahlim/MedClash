"""French interaction explanations: Gemini first, cautious French templates fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


_OPIOID_OR_CNS = {
    "codeine",
    "tramadol",
    "diphenhydramine",
    "diazepam",
    "alprazolam",
    "lorazepam",
    "zolpidem",
    "alcohol",
}
_ANTICOAGULANTS = {"warfarin", "clopidogrel"}
_NSAIDS = {"aspirin", "ibuprofen", "naproxen", "diclofenac"}


@dataclass(frozen=True, slots=True)
class ExplainedInteraction:
    """French explanation and 2 pharmacist questions for one interaction card."""

    explanation: str
    questions: list[str]
    used_gemini: bool
    severity: str | None


def _limit_two_sentences(text: str) -> str:
    """Trim an explanation to at most two clean sentences."""
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return ""
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    if len(parts) <= 2:
        return cleaned
    return " ".join(parts[:2]).strip()


def _looks_english(text: str) -> bool:
    """Heuristic guard to prevent English source text from reaching the French UI."""
    lowered = f" {text.casefold()} "
    english_markers = (
        " may ",
        " increase ",
        " bleeding ",
        " concomitant ",
        " patients ",
        " combined with ",
        " risk of ",
        " avoid ",
        " monitor ",
    )
    return sum(1 for token in english_markers if token in lowered) >= 2


class Explainer:
    """Produce plain-French 2-sentence explanations and 2 pharmacist questions."""

    def __init__(self, gemini_service: Any | None = None) -> None:
        self.gemini_service = gemini_service

    def explain(
        self,
        *,
        drug_a_fr: str,
        drug_b_fr: str,
        drug_a_en: str,
        drug_b_en: str,
        severity: str | None,
        source_description: str | None,
        source_name: str,
        is_food: bool = False,
    ) -> ExplainedInteraction:
        """Generate a French explanation via Gemini, falling back to French templates."""
        if self.gemini_service is not None and source_description:
            gemini_result = self._try_gemini(
                drug_a_fr=drug_a_fr,
                drug_b_fr=drug_b_fr,
                severity=severity,
                source_description=source_description,
                source_name=source_name,
            )
            if gemini_result is not None:
                return gemini_result

        return self._template_fallback(
            drug_a_fr=drug_a_fr,
            drug_b_fr=drug_b_fr,
            drug_a_en=drug_a_en,
            drug_b_en=drug_b_en,
            severity=severity,
            is_food=is_food,
        )

    def _try_gemini(
        self,
        *,
        drug_a_fr: str,
        drug_b_fr: str,
        severity: str | None,
        source_description: str,
        source_name: str,
    ) -> ExplainedInteraction | None:
        payload: dict[str, Any] = {
            "drug_a": drug_a_fr,
            "drug_b": drug_b_fr,
            "severity": severity,
            "evidence": [
                {
                    "source": source_name,
                    "text": source_description[:400],
                }
            ],
        }
        try:
            response = self.gemini_service.explain_interaction(payload)
        except Exception:
            return None

        if not isinstance(response, dict) or response.get("status") not in (
            "success",
            "partial",
        ):
            return None
        data = response.get("data")
        if not isinstance(data, dict):
            return None

        raw_explanation = str(data.get("explanation") or "").strip()
        if not raw_explanation or _looks_english(raw_explanation):
            return None

        explanation = _limit_two_sentences(raw_explanation)
        raw_questions = data.get("pharmacist_questions")
        questions = [
            str(q).strip()
            for q in (raw_questions if isinstance(raw_questions, list) else [])
            if isinstance(q, str) and q.strip() and not _looks_english(q)
        ][:2]
        if len(questions) < 2:
            questions = self._default_questions(drug_a_fr, drug_b_fr, severity)

        return ExplainedInteraction(
            explanation=explanation,
            questions=questions,
            used_gemini=True,
            severity=severity,
        )

    def _template_fallback(
        self,
        *,
        drug_a_fr: str,
        drug_b_fr: str,
        drug_a_en: str,
        drug_b_en: str,
        severity: str | None,
        is_food: bool,
    ) -> ExplainedInteraction:
        pair_en = {drug_a_en.casefold(), drug_b_en.casefold()}
        sev_key = (severity or "").casefold()

        if is_food and "grapefruit" in pair_en:
            explanation = (
                f"Le {drug_b_fr} peut modifier l'élimination de {drug_a_fr} et augmenter le risque d'effets indésirables. "
                "Demandez l'avis d'un pharmacien ou d'un médecin avant de consommer cet aliment avec ce traitement."
            )
        elif is_food:
            explanation = (
                f"Une interaction alimentaire est signalée entre {drug_a_fr} et {drug_b_fr}. "
                "Vérifiez auprès de votre pharmacien si cet aliment doit être évité ou espacé."
            )
        elif pair_en <= _OPIOID_OR_CNS or (
            bool(pair_en & {"codeine", "tramadol"}) and bool(pair_en & _OPIOID_OR_CNS)
        ):
            explanation = (
                f"L'association de {drug_a_fr} et {drug_b_fr} peut additionner leurs effets sédatifs et provoquer une somnolence importante ou un ralentissement respiratoire. "
                "Consultez rapidement un médecin ou un pharmacien avant de les prendre ensemble."
            )
        elif bool(pair_en & _ANTICOAGULANTS) and bool(pair_en & _NSAIDS):
            explanation = (
                f"L'association de {drug_a_fr} et {drug_b_fr} augmente nettement le risque de saignement, notamment digestif. "
                "Ne prenez pas ces deux médicaments ensemble sans avis médical ou pharmaceutique."
            )
        elif len(pair_en & _NSAIDS) >= 2:
            explanation = (
                f"Prendre {drug_a_fr} et {drug_b_fr} ensemble augmente le risque d'irritation gastrique et de saignement, et peut réduire l'effet protecteur de l'aspirine. "
                "Demandez conseil à votre pharmacien avant d'associer ces médicaments."
            )
        elif "major" in sev_key:
            explanation = (
                f"Une interaction majeure est répertoriée entre {drug_a_fr} et {drug_b_fr} dans la base de référence. "
                "Ne les associez pas sans l'avis préalable d'un médecin ou d'un pharmacien."
            )
        elif "moderate" in sev_key:
            explanation = (
                f"Une interaction modérée est répertoriée entre {drug_a_fr} et {drug_b_fr}, nécessitant une prudence particulière. "
                "Demandez à votre pharmacien si une surveillance ou une alternative est préférable."
            )
        elif "minor" in sev_key:
            explanation = (
                f"Une interaction mineure est signalée entre {drug_a_fr} et {drug_b_fr}. "
                "Par précaution, signalez cette association à votre pharmacien."
            )
        else:
            explanation = (
                "Mentionné dans la notice officielle (OpenFDA), gravité inconnue. "
                f"Demandez à votre pharmacien de vérifier l'association entre {drug_a_fr} et {drug_b_fr}."
            )

        return ExplainedInteraction(
            explanation=explanation,
            questions=self._default_questions(drug_a_fr, drug_b_fr, severity),
            used_gemini=False,
            severity=severity,
        )

    @staticmethod
    def _default_questions(
        drug_a_fr: str, drug_b_fr: str, severity: str | None
    ) -> list[str]:
        sev_key = (severity or "").casefold()
        if "major" in sev_key:
            return [
                f"Existe-t-il une alternative plus sûre pour éviter d'associer {drug_a_fr} et {drug_b_fr} ?",
                f"Quels signes d'alerte doivent m'amener à consulter si je prends {drug_a_fr} et {drug_b_fr} ?",
            ]
        return [
            f"Puis-je prendre {drug_a_fr} et {drug_b_fr} le même jour sans risque dans ma situation ?",
            f"Dois-je espacer les prises ou surveiller des effets particuliers entre {drug_a_fr} et {drug_b_fr} ?",
        ]
