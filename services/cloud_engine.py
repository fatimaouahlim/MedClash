"""Orchestration-only Cloud interaction engine backed by RxNorm + SQLite DB."""

from __future__ import annotations

import os
from typing import Any

from services.explainer import Explainer
from services.ingredient_resolver import (
    IngredientResolver,
    ResolvedProduct,
    ResolverError,
    normalize_ingredient,
    to_french_ingredient,
)
from services.interaction_store import InteractionRecord, InteractionStore, StoreUnavailableError

FOOD_TERM_MAP = {
    "pamplemousse": "grapefruit", "grapefruit": "grapefruit",
    "thé vert": "green tea", "the vert": "green tea", "green tea": "green tea",
    "caféine": "caffeine", "cafeine": "caffeine", "caffeine": "caffeine",
    "alcool": "alcohol", "alcohol": "alcohol", "produits laitiers": "dairy", "dairy": "dairy",
}
FOOD_FRENCH_LABELS = {"grapefruit": "Pamplemousse", "green tea": "Thé vert", "caffeine": "Caféine", "alcohol": "Alcool", "dairy": "Produits laitiers"}


def _map_severity(raw_severity: str) -> tuple[str, str]:
    sev = (raw_severity or "").strip().casefold()
    if sev == "major":
        return "RED", "Major"
    return ("YELLOW", "Moderate") if sev == "moderate" else ("YELLOW", "Minor (mineure)")


def _pair_card(
    en_a: str, en_b: str, fr_a: str, fr_b: str, *,
    status: str, color: str, severity: str | None, description: str,
    questions: list[str], sources: list[str], evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "title": f"{fr_a} + {fr_b}", "drug_a": en_a, "drug_b": en_b,
        "display_drug_a": fr_a, "display_drug_b": fr_b,
        "first_active_ingredient": en_a, "second_active_ingredient": en_b,
        "active_ingredients": [en_a, en_b], "status": status, "color": color,
        "severity": severity, "description": description,
        "pharmacist_questions": questions, "sources_consulted": sources, "evidence": evidence,
    }


class CloudEngine:
    """Thin cloud orchestrator: RxNorm resolution -> DB lookup -> French explanation."""

    def __init__(self, resolver: IngredientResolver, store: InteractionStore, explainer: Explainer, openfda: Any | None = None) -> None:
        self.resolver = resolver
        self.store = store
        self.explainer = explainer
        self.openfda = openfda

    def analyze(self, medications: list[str], foods: list[str] | None = None, confirmed_products: dict[str, Any] | None = None) -> dict[str, Any]:
        """Analyze drug-drug and drug-food interactions using structured DB truth."""
        clean_meds = [m.strip() for m in (medications or []) if isinstance(m, str) and m.strip()]
        clean_foods = [f.strip() for f in (foods or []) if isinstance(f, str) and f.strip()]
        confirmed_map = confirmed_products or {}

        med_entries: list[dict[str, Any]] = []
        resolved_products: list[ResolvedProduct] = []
        errors: list[dict[str, str]] = []
        requires_confirmation = False

        for med_name in clean_meds:
            entry, product, err = self._resolve_one(med_name, confirmed_map)
            med_entries.append(entry)
            if err is not None:
                errors.append(err)
            if entry["identity_status"] == "ambiguous":
                requires_confirmation = True
            if product is not None:
                resolved_products.append(product)

        if requires_confirmation:
            return self._build_result("partial", med_entries, clean_foods, [], errors, True, ["RxNorm"])

        pairs, used_sources, store_err = self._evaluate_all_pairs(resolved_products, clean_foods)
        if store_err is not None:
            errors.append(store_err)
            return self._build_result("error", med_entries, clean_foods, [], errors, False, ["RxNorm"])

        status = "partial" if errors else "success"
        return self._build_result(status, med_entries, clean_foods, pairs, errors, False, sorted(used_sources))

    def _resolve_one(
        self, med_name: str, confirmed_map: dict[str, Any]
    ) -> tuple[dict[str, Any], ResolvedProduct | None, dict[str, str] | None]:
        confirmed = confirmed_map.get(med_name) or confirmed_map.get(med_name.casefold())
        if confirmed is not None:
            product = self._coerce_product(med_name, confirmed)
            return self._med_dict(med_name, "matched", product, []), product, None

        try:
            candidates = self.resolver.resolve(med_name)
        except ResolverError as exc:
            return self._med_dict(med_name, "error", None, []), None, {
                "stage": "rxnorm", "code": "resolver_error", "message": str(exc)
            }

        if not candidates:
            return self._med_dict(med_name, "not_found", None, []), None, None

        if len(candidates) > 1:
            cands = [
                {"name": c.display_name_fr, "rxnorm_name": c.rxnorm_name, "rxcui": c.rxcui, "ingredients": c.ingredients}
                for c in candidates
            ]
            return self._med_dict(med_name, "ambiguous", None, cands), None, None

        return self._med_dict(med_name, "matched", candidates[0], []), candidates[0], None

    def _evaluate_all_pairs(
        self, products: list[ResolvedProduct], foods: list[str]
    ) -> tuple[list[dict[str, Any]], set[str], dict[str, str] | None]:
        sources: set[str] = {"RxNorm"}
        prod_sets = [
            {normalize_ingredient(ing) for ing in p.ingredients if normalize_ingredient(ing)}
            for p in products
        ]
        all_ingredients = sorted({ing for s in prod_sets for ing in s})
        pairs: list[dict[str, Any]] = []
        debug = os.getenv("MEDCLASH_DEBUG", "0").strip() == "1"

        try:
            for idx, ing_a in enumerate(all_ingredients):
                for ing_b in all_ingredients[idx + 1 :]:
                    cross = any(
                        ing_a in prod_sets[i] and ing_b in prod_sets[j]
                        for i in range(len(prod_sets))
                        for j in range(len(prod_sets))
                        if i != j
                    )
                    if not cross:
                        if debug:
                            print(f"[DEBUG] SKIP ({ing_a}, {ing_b}): same product only")
                        continue
                    pairs.append(self._evaluate_drug_pair(ing_a, ing_b, sources, debug))

            for ing in all_ingredients:
                for food_raw in foods:
                    food_card = self._evaluate_food_pair(ing, food_raw, sources)
                    if food_card is not None:
                        pairs.append(food_card)
        except StoreUnavailableError as exc:
            return [], sources, {"stage": "database", "code": "store_unavailable", "message": str(exc)}

        return pairs, sources, None

    def _evaluate_drug_pair(
        self, ing_a: str, ing_b: str, sources: set[str], debug: bool
    ) -> dict[str, Any]:
        fr_a = to_french_ingredient(ing_a).capitalize()
        fr_b = to_french_ingredient(ing_b).capitalize()

        record = self.store.get_pair(ing_a, ing_b)
        if record is not None:
            if debug:
                print(f"[DEBUG] HIT ({ing_a}, {ing_b}) -> {record.severity} [{record.source}]")
            return self._record_to_card(record, fr_a, fr_b, ing_a, ing_b, sources, is_food=False)

        if self.store.knows_ingredient(ing_a) and self.store.knows_ingredient(ing_b):
            if debug:
                print(f"[DEBUG] GREEN ({ing_a}, {ing_b}): both known, no row in DB")
            sources.add("DDInter 2.0")
            return _pair_card(
                ing_a, ing_b, fr_a, fr_b, status="no_interaction_found", color="GREEN", severity=None,
                description="Aucune interaction connue dans la base de référence.",
                questions=[f"Puis-je associer {fr_a} et {fr_b} dans ma situation personnelle ?", f"Y a-t-il des précautions particulières avec {fr_a} ou {fr_b} ?"],
                sources=["DDInter 2.0"], evidence=[{"source": "DDInter 2.0", "reference": {"name": "DDInter 2.0"}}],
            )

        if debug:
            print(f"[DEBUG] NOT_COVERED ({ing_a}, {ing_b}): ingredient missing from DB")
        openfda_card = self._try_openfda_supplement(ing_a, ing_b, fr_a, fr_b, sources)
        if openfda_card is not None:
            return openfda_card
        return _pair_card(
            ing_a, ing_b, fr_a, fr_b, status="insufficient_data", color="NOT_COVERED", severity=None,
            description="Au moins une substance n'est pas couverte par la base de référence.",
            questions=[], sources=[], evidence=[],
        )

    def _evaluate_food_pair(self, ing: str, food_raw: str, sources: set[str]) -> dict[str, Any] | None:
        food_key = " ".join(food_raw.strip().casefold().split())
        db_food = FOOD_TERM_MAP.get(food_key, food_key)
        record = self.store.get_food(ing, db_food)
        if record is None:
            return None
        fr_ing = to_french_ingredient(ing).capitalize()
        fr_food = FOOD_FRENCH_LABELS.get(db_food, food_raw.strip().capitalize())
        return self._record_to_card(record, fr_ing, fr_food, ing, db_food, sources, is_food=True)

    def _record_to_card(
        self, record: InteractionRecord, fr_a: str, fr_b: str, en_a: str, en_b: str,
        sources: set[str], *, is_food: bool,
    ) -> dict[str, Any]:
        color, sev_label = _map_severity(record.severity)
        explained = self.explainer.explain(
            drug_a_fr=fr_a, drug_b_fr=fr_b, drug_a_en=en_a, drug_b_en=en_b,
            severity=sev_label, source_description=record.description,
            source_name=record.source, is_food=is_food,
        )
        sources.add(record.source)
        if explained.used_gemini:
            sources.add("Gemini")
        ref = {"name": record.source, **({"id": record.source_id} if record.source_id else {})}
        return _pair_card(
            en_a, en_b, fr_a, fr_b, status="interaction_found", color=color, severity=sev_label,
            description=explained.explanation, questions=explained.questions,
            sources=[record.source], evidence=[{"source": record.source, "reference": ref}],
        )

    def _try_openfda_supplement(
        self, ing_a: str, ing_b: str, fr_a: str, fr_b: str, sources: set[str]
    ) -> dict[str, Any] | None:
        if self.openfda is None:
            return None
        try:
            res = self.openfda.find_pair_evidence(ing_a, ing_a, ing_b)
        except Exception:
            return None
        evidence = res.get("evidence") if isinstance(res, dict) else None
        if not isinstance(evidence, list):
            return None
        valid = [
            ev for ev in evidence
            if isinstance(ev, dict) and ev.get("single_ingredient_label", True)
            and isinstance(ev.get("text"), str) and len(ev["text"]) <= 400
            and ing_a in ev["text"].casefold() and ing_b in ev["text"].casefold()
        ]
        if not valid:
            return None
        sources.add("OpenFDA")
        explained = self.explainer.explain(
            drug_a_fr=fr_a, drug_b_fr=fr_b, drug_a_en=ing_a, drug_b_en=ing_b,
            severity=None, source_description=valid[0]["text"][:400], source_name="OpenFDA", is_food=False,
        )
        return _pair_card(
            ing_a, ing_b, fr_a, fr_b, status="interaction_found", color="À VÉRIFIER", severity=None,
            description="Mentionné dans la notice officielle (OpenFDA), gravité inconnue.",
            questions=explained.questions, sources=["OpenFDA"],
            evidence=[{"source": "OpenFDA", "reference": {"name": "OpenFDA"}}],
        )

    @staticmethod
    def _coerce_product(med_name: str, confirmed: Any) -> ResolvedProduct:
        if isinstance(confirmed, ResolvedProduct):
            return confirmed
        if isinstance(confirmed, dict):
            ings = [normalize_ingredient(x) for x in confirmed.get("ingredients", []) if normalize_ingredient(x)]
            return ResolvedProduct(
                med_name, str(confirmed.get("rxcui") or ""),
                str(confirmed.get("rxnorm_name") or confirmed.get("name") or med_name),
                str(confirmed.get("display_name_fr") or confirmed.get("name") or med_name),
                ings, len(ings) > 1, 1.0,
            )
        return ResolvedProduct(med_name, "", med_name, med_name, [normalize_ingredient(med_name)], False, 1.0)

    @staticmethod
    def _med_dict(original_name: str, identity_status: str, product: ResolvedProduct | None, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "original_name": original_name, "identity_status": identity_status,
            "normalized_name": product.rxnorm_name if product else None,
            "display_name": product.display_name_fr if product else original_name,
            "rxcui": product.rxcui if product else None,
            "active_ingredients": list(product.ingredients) if product else [], "candidates": candidates,
        }

    @staticmethod
    def _build_result(
        status: str, medications: list[dict[str, Any]], foods: list[str],
        pairs: list[dict[str, Any]], errors: list[dict[str, str]],
        requires_confirmation: bool, sources: list[str],
    ) -> dict[str, Any]:
        has_found = any(p.get("status") == "interaction_found" for p in pairs)
        has_green = any(p.get("status") == "no_interaction_found" for p in pairs)
        a_status = "interaction_found" if has_found else ("no_interaction_found" if has_green else "insufficient_data")
        conclusion = (
            "Risque d'interaction identifié" if has_found
            else ("Aucune interaction connue dans la base" if has_green else "Données insuffisantes")
        )
        return {
            "status": status, "mode": "cloud", "source": sources,
            "medications": medications, "foods": foods, "warnings": [],
            "interaction_analysis": {"status": a_status, "conclusion": conclusion, "pairs": pairs, "is_exhaustive": False},
            "errors": errors, "requires_user_confirmation": requires_confirmation, "is_exhaustive": False,
        }
