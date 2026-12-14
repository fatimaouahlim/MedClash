"""RxNorm-based medication resolver and ingredient normalizer."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests


class ResolverError(Exception):
    """Base typed error for medication resolution failures."""


class ResolverOfflineError(ResolverError):
    """Raised when RxNorm cannot be reached due to network/timeout failure."""


class ResolverAPIError(ResolverError):
    """Raised when RxNorm returns an HTTP or malformed payload error."""


class ResolverNotFoundError(ResolverError):
    """Raised when no matching RxNorm product is found."""


SALT_SUFFIXES: tuple[str, ...] = (
    "hydrochloride",
    "dihydrochloride",
    "hcl",
    "phosphate",
    "citrate",
    "sulfate",
    "sulphate",
    "sodium",
    "potassium",
    "calcium",
    "magnesium",
    "tartrate",
    "bitartrate",
    "maleate",
    "fumarate",
    "succinate",
    "mesylate",
    "besylate",
    "tosylate",
    "acetate",
    "bromide",
    "hydrobromide",
    "chloride",
    "nitrate",
    "gluconate",
    "lactate",
    "benzoate",
    "monohydrate",
    "dihydrate",
    "trihydrate",
    "anhydrous",
)

INGREDIENT_SYNONYMS: dict[str, str] = {
    "paracetamol": "acetaminophen",
    "paracétamol": "acetaminophen",
    "acetaminophene": "acetaminophen",
    "acétaminophène": "acetaminophen",
    "apap": "acetaminophen",
    "acetylsalicylic acid": "aspirin",
    "acide acetylsalicylique": "aspirin",
    "acide acétylsalicylique": "aspirin",
    "asa": "aspirin",
    "aspirine": "aspirin",
    "ibuprofene": "ibuprofen",
    "ibuprofène": "ibuprofen",
    "codeine": "codeine",
    "codéine": "codeine",
    "caffeine": "caffeine",
    "caféine": "caffeine",
    "cafeine": "caffeine",
    "diphenhydramine": "diphenhydramine",
    "diphénhydramine": "diphenhydramine",
    "warfarine": "warfarin",
    "naproxene": "naproxen",
    "naproxène": "naproxen",
    "diclofenac": "diclofenac",
    "diclofénac": "diclofenac",
    "omeprazole": "omeprazole",
    "oméprazole": "omeprazole",
    "esomeprazole": "esomeprazole",
    "ésoméprazole": "esomeprazole",
    "metformine": "metformin",
    "amoxicilline": "amoxicillin",
    "atorvastatine": "atorvastatin",
    "simvastatine": "simvastatin",
    "clopidogrel": "clopidogrel",
    "tramadol": "tramadol",
    "paroxetine": "paroxetine",
    "paroxétine": "paroxetine",
    "fluoxetine": "fluoxetine",
    "fluoxétine": "fluoxetine",
    "sertraline": "sertraline",
    "amiodarone": "amiodarone",
    "digoxine": "digoxin",
    "furosemide": "furosemide",
    "furosémide": "furosemide",
    "spironolactone": "spironolactone",
    "lisinopril": "lisinopril",
    "losartan": "losartan",
    "amlodipine": "amlodipine",
    "metoprolol": "metoprolol",
    "métoprolol": "metoprolol",
    "propranolol": "propranolol",
    "alprazolam": "alprazolam",
    "diazepam": "diazepam",
    "diazépam": "diazepam",
    "lorazepam": "lorazepam",
    "lorazépam": "lorazepam",
    "zolpidem": "zolpidem",
    "cetirizine": "cetirizine",
    "cétirizine": "cetirizine",
    "loratadine": "loratadine",
    "prednisone": "prednisone",
    "prednisolone": "prednisolone",
    "levothyroxine": "levothyroxine",
    "lévothyroxine": "levothyroxine",
}

FRENCH_INGREDIENT_NAMES: dict[str, str] = {
    "acetaminophen": "paracétamol",
    "aspirin": "aspirine",
    "caffeine": "caféine",
    "codeine": "codéine",
    "ibuprofen": "ibuprofène",
    "diphenhydramine": "diphénhydramine",
    "warfarin": "warfarine",
    "famotidine": "famotidine",
    "naproxen": "naproxène",
    "diclofenac": "diclofénac",
    "omeprazole": "oméprazole",
    "esomeprazole": "ésoméprazole",
    "metformin": "metformine",
    "amoxicillin": "amoxicilline",
    "atorvastatin": "atorvastatine",
    "simvastatin": "simvastatine",
    "fluoxetine": "fluoxétine",
    "paroxetine": "paroxétine",
    "digoxin": "digoxine",
    "furosemide": "furosémide",
    "metoprolol": "métoprolol",
    "diazepam": "diazépam",
    "lorazepam": "lorazépam",
    "cetirizine": "cétirizine",
    "levothyroxine": "lévothyroxine",
}

_BRACKET_BRAND_RE = re.compile(r"\[([^\[\]]+)\]\s*$")
_PACK_NOISE_RE = re.compile(
    r"\b(?:caplets?|tablets?|capsules?|oral|extended\s+release|extra\s+strength|pain\s+reliever)\b",
    re.IGNORECASE,
)


def normalize_ingredient(name: str) -> str:
    """Normalize an active ingredient name to lowercase canonical English."""
    if not isinstance(name, str):
        return ""
    cleaned = " ".join(name.strip().casefold().split())
    if not cleaned:
        return ""

    # Strip trailing salt forms repeatedly (e.g. "codeine phosphate" -> "codeine")
    changed = True
    while changed:
        changed = False
        for salt in SALT_SUFFIXES:
            suffix = f" {salt}"
            if cleaned.endswith(suffix) and len(cleaned) > len(suffix):
                cleaned = cleaned[: -len(suffix)].strip()
                changed = True
                break

    return INGREDIENT_SYNONYMS.get(cleaned, cleaned)


def to_french_ingredient(name: str) -> str:
    """Return the French display name for a normalized ingredient."""
    normalized = normalize_ingredient(name)
    if not normalized:
        return name.strip() if isinstance(name, str) else ""
    return FRENCH_INGREDIENT_NAMES.get(normalized, normalized)


def format_french_display_name(
    rxnorm_name: str,
    ingredients: list[str],
    fallback_input: str = "",
) -> str:
    """Build a clean French product title without doses, forms, braces, or pack text."""
    fr_ingredients = [to_french_ingredient(ing) for ing in ingredients if ing]
    brand = _extract_clean_brand(rxnorm_name)

    if brand and fr_ingredients:
        return f"{brand} ({', '.join(fr_ingredients)})"
    if fr_ingredients:
        return " + ".join(ing.capitalize() for ing in fr_ingredients)
    if brand:
        return brand
    cleaned_input = " ".join(fallback_input.strip().split())
    return cleaned_input or "Médicament inconnu"


def _extract_clean_brand(rxnorm_name: str) -> str | None:
    """Extract a concise brand name from `[Brand]` if it is not pack/form noise."""
    if not isinstance(rxnorm_name, str):
        return None
    match = _BRACKET_BRAND_RE.search(rxnorm_name.strip())
    if not match:
        return None
    candidate = " ".join(match.group(1).split())
    if not candidate or len(candidate) > 40 or " and " in candidate.casefold():
        return None
    if _PACK_NOISE_RE.search(candidate):
        return None
    return candidate


@dataclass(slots=True)
class ResolvedProduct:
    """Structured medication resolution returned by IngredientResolver."""

    input_name: str
    rxcui: str
    rxnorm_name: str
    display_name_fr: str
    ingredients: list[str] = field(default_factory=list)
    is_combination: bool = False
    confidence: float = 1.0


class IngredientResolver:
    """Resolve free-text medication names to RxNorm products and active ingredients."""

    BASE_URL = "https://rxnav.nlm.nih.gov/REST"

    def __init__(
        self,
        rxnorm_service: Any = None,
        timeout: float = 10.0,
        cache_db_path: str | None = None,
    ) -> None:
        self.rxnorm_service = rxnorm_service
        self.timeout = timeout
        self.cache_db_path = cache_db_path
        self._memory_cache: dict[str, list[ResolvedProduct]] = {}
        self._lock = threading.RLock()
        if self.cache_db_path:
            self._init_sqlite_cache()

    def resolve(self, name: str) -> list[ResolvedProduct]:
        """Return plausible RxNorm product candidates for a medication name."""
        query = " ".join((name or "").strip().split())
        if not query:
            return []

        cache_key = query.casefold()
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached

        candidates = self._fetch_approximate_candidates(query, max_entries=5)
        if not candidates:
            return []

        products: list[ResolvedProduct] = []
        seen_rxcuis: set[str] = set()
        for rxcui, rxnorm_name, score in candidates:
            if not rxcui or rxcui in seen_rxcuis:
                continue
            seen_rxcuis.add(rxcui)

            ingredients = self._fetch_ingredients_for_rxcui(rxcui)
            if not ingredients:
                continue

            display_fr = format_french_display_name(
                rxnorm_name=rxnorm_name,
                ingredients=ingredients,
                fallback_input=query,
            )
            products.append(
                ResolvedProduct(
                    input_name=query,
                    rxcui=rxcui,
                    rxnorm_name=rxnorm_name,
                    display_name_fr=display_fr,
                    ingredients=ingredients,
                    is_combination=len(ingredients) > 1,
                    confidence=score,
                )
            )

        if products:
            self._put_cached(cache_key, products)
        return products

    def resolve_best(self, name: str) -> ResolvedProduct | None:
        """Return the highest-confidence candidate for a medication name, or None."""
        candidates = self.resolve(name)
        if not candidates:
            return None
        return max(candidates, key=lambda item: item.confidence)

    def _fetch_approximate_candidates(
        self, query: str, max_entries: int = 5
    ) -> list[tuple[str, str, float]]:
        """Query RxNorm /approximateTerm.json and return (rxcui, name, confidence)."""
        if self.rxnorm_service is not None and hasattr(
            self.rxnorm_service, "approximate_term"
        ):
            payload = self.rxnorm_service.approximate_term(query, max_entries=max_entries)
        else:
            payload = self._request_json(
                "/approximateTerm.json",
                {"term": query, "maxEntries": str(max_entries)},
            )

        if not isinstance(payload, dict):
            return []
        group = payload.get("approximateGroup")
        if not isinstance(group, dict):
            return []
        raw_candidates = group.get("candidate")
        if not isinstance(raw_candidates, list):
            return []

        results: list[tuple[str, str, float]] = []
        seen: set[str] = set()
        for item in raw_candidates:
            if not isinstance(item, dict):
                continue
            rxcui = str(item.get("rxcui") or "").strip()
            if not rxcui or rxcui in seen:
                continue
            seen.add(rxcui)

            rx_name = str(item.get("name") or "").strip()
            if not rx_name:
                rx_name = self._fetch_concept_name(rxcui) or query
            raw_score = item.get("score")
            confidence = self._parse_confidence(raw_score)
            results.append((rxcui, rx_name, confidence))

        return results

    def _fetch_concept_name(self, rxcui: str) -> str | None:
        """Fetch concept name from /rxcui/{rxcui}/properties.json when omitted."""
        if self.rxnorm_service is not None and hasattr(
            self.rxnorm_service, "get_drug_details"
        ):
            details = self.rxnorm_service.get_drug_details(rxcui)
            if isinstance(details, dict):
                props = details.get("properties", {})
                if isinstance(props, dict) and props.get("RxNorm Name"):
                    return str(props["RxNorm Name"]).strip()
        try:
            payload = self._request_json(f"/rxcui/{rxcui}/properties.json", {})
        except ResolverError:
            return None
        if isinstance(payload, dict):
            props = payload.get("properties")
            if isinstance(props, dict) and isinstance(props.get("name"), str):
                return props["name"].strip()
        return None

    def _fetch_ingredients_for_rxcui(self, rxcui: str) -> list[str]:
        """Collect normalized active ingredients via RxNorm related.json (IN, PIN/MIN, packs)."""
        if self.rxnorm_service is not None and hasattr(
            self.rxnorm_service, "get_active_ingredients"
        ):
            raw = self.rxnorm_service.get_active_ingredients(rxcui)
            normalized = self._normalize_list(raw)
            if normalized:
                return normalized

        # 1. Direct IN lookup (works for SCD, SBD, and most GPCK/BPCK)
        ingredients = self._query_related_ingredients(rxcui, "IN")
        if ingredients:
            return ingredients

        # 2. Fallback to MIN / PIN if IN is empty (space encodes to '+' for RxNorm)
        ingredients = self._query_related_ingredients(rxcui, "MIN PIN")
        if ingredients:
            return ingredients

        # 3. For packs (BPCK/GPCK), resolve component SCD/SBD concepts and collect their INs
        component_rxcuis = self._query_related_rxcuis(rxcui, "SCD SBD")
        collected: list[str] = []
        seen: set[str] = set()
        for comp_id in component_rxcuis:
            for ing in self._query_related_ingredients(comp_id, "IN"):
                if ing not in seen:
                    seen.add(ing)
                    collected.append(ing)
        return collected

    def _query_related_ingredients(self, rxcui: str, tty: str) -> list[str]:
        """Query /rxcui/{rxcui}/related.json?tty=... and normalize ingredient names."""
        payload = self._request_json(f"/rxcui/{rxcui}/related.json", {"tty": tty})
        if not isinstance(payload, dict):
            return []
        related_group = payload.get("relatedGroup")
        if not isinstance(related_group, dict):
            return []
        concept_groups = related_group.get("conceptGroup")
        if not isinstance(concept_groups, list):
            return []

        raw_names: list[str] = []
        for group in concept_groups:
            if not isinstance(group, dict):
                continue
            concepts = group.get("conceptProperties")
            if not isinstance(concepts, list):
                continue
            for concept in concepts:
                if isinstance(concept, dict) and isinstance(concept.get("name"), str):
                    raw_names.append(concept["name"])
        return self._normalize_list(raw_names)

    def _query_related_rxcuis(self, rxcui: str, tty: str) -> list[str]:
        """Return related RxCUIs for pack components."""
        payload = self._request_json(f"/rxcui/{rxcui}/related.json", {"tty": tty})
        if not isinstance(payload, dict):
            return []
        related_group = payload.get("relatedGroup")
        if not isinstance(related_group, dict):
            return []
        concept_groups = related_group.get("conceptGroup")
        if not isinstance(concept_groups, list):
            return []

        ids: list[str] = []
        for group in concept_groups:
            if not isinstance(group, dict):
                continue
            concepts = group.get("conceptProperties")
            if not isinstance(concepts, list):
                continue
            for concept in concepts:
                if isinstance(concept, dict) and concept.get("rxcui"):
                    ids.append(str(concept["rxcui"]).strip())
        return ids

    def _request_json(self, endpoint: str, params: dict[str, str]) -> Any:
        """Perform a bounded HTTP GET against RxNorm and raise typed errors."""
        if self.rxnorm_service is not None and hasattr(
            self.rxnorm_service, "_request_json"
        ):
            try:
                return self.rxnorm_service._request_json(endpoint, params)
            except Exception as exc:
                msg = str(exc)
                if "connect" in msg.casefold() or "timeout" in msg.casefold():
                    raise ResolverOfflineError(msg) from exc
                raise ResolverAPIError(msg) from exc

        try:
            response = requests.get(
                f"{self.BASE_URL}{endpoint}",
                params=params,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise ResolverOfflineError("Impossible de joindre RxNorm.") from exc

        if response.status_code >= 400:
            raise ResolverAPIError(f"RxNorm a retourné HTTP {response.status_code}.")

        try:
            return response.json()
        except ValueError as exc:
            raise ResolverAPIError("Réponse JSON RxNorm invalide.") from exc

    @staticmethod
    def _normalize_list(names: list[str]) -> list[str]:
        """Normalize and deduplicate ingredient names preserving order."""
        result: list[str] = []
        seen: set[str] = set()
        for raw in names:
            for part in str(raw).split("/"):
                norm = normalize_ingredient(part)
                if norm and norm not in seen:
                    seen.add(norm)
                    result.append(norm)
        return result

    @staticmethod
    def _parse_confidence(raw_score: Any) -> float:
        """Convert RxNorm approximateTerm score (0-100) to 0.0-1.0."""
        try:
            value = float(raw_score)
        except (TypeError, ValueError):
            return 0.5
        if value > 1.0:
            return max(0.0, min(1.0, value / 100.0))
        return max(0.0, min(1.0, value))

    def _init_sqlite_cache(self) -> None:
        Path(self.cache_db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with sqlite3.connect(self.cache_db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS rxnorm_cache (
                        query_key TEXT PRIMARY KEY,
                        products_json TEXT NOT NULL
                    )
                    """
                )

    def _get_cached(self, key: str) -> list[ResolvedProduct] | None:
        with self._lock:
            if key in self._memory_cache:
                return list(self._memory_cache[key])
            if not self.cache_db_path:
                return None
            with sqlite3.connect(self.cache_db_path) as conn:
                row = conn.execute(
                    "SELECT products_json FROM rxnorm_cache WHERE query_key = ?",
                    (key,),
                ).fetchone()
            if not row:
                return None
            try:
                items = json.loads(row[0])
                products = [ResolvedProduct(**item) for item in items]
                self._memory_cache[key] = products
                return list(products)
            except (ValueError, TypeError):
                return None

    def _put_cached(self, key: str, products: list[ResolvedProduct]) -> None:
        with self._lock:
            self._memory_cache[key] = list(products)
            if not self.cache_db_path:
                return
            payload = json.dumps(
                [
                    {
                        "input_name": p.input_name,
                        "rxcui": p.rxcui,
                        "rxnorm_name": p.rxnorm_name,
                        "display_name_fr": p.display_name_fr,
                        "ingredients": p.ingredients,
                        "is_combination": p.is_combination,
                        "confidence": p.confidence,
                    }
                    for p in products
                ],
                ensure_ascii=False,
            )
            with sqlite3.connect(self.cache_db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO rxnorm_cache (query_key, products_json)
                    VALUES (?, ?)
                    ON CONFLICT(query_key) DO UPDATE SET products_json = excluded.products_json
                    """,
                    (key, payload),
                )
