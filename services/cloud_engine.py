"""Cloud orchestration engine for MedClash (OCR, normalization, interactions, explanations)."""

from __future__ import annotations

import io
import logging
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from services.cache import CloudCache, TTL_EXPLANATION_DAYS, TTL_OPENFDA_DAYS, TTL_RXNORM_DAYS
from services.config import CloudConfig, get_config
from services.drug_classes import (
    get_direct_synonyms,
    get_search_terms,
    get_verified_class_terms,
    normalize_for_match,
)
from services.gemini_client import GeminiClient
from services.ingredient_resolver import (
    IngredientResolver,
    ResolvedProduct,
    ResolverError,
    normalize_ingredient,
    to_french_ingredient,
)
from services.interaction_store import InteractionRecord, InteractionStore, StoreUnavailableError
from services.models import Drug, Interaction, OcrUnavailableError, SeverityLevel
from services.network_checker import NetworkChecker
from services.openfda_client import OpenFDAClient
from services.rxnorm_client import RxNormClient

logger = logging.getLogger(__name__)

FOOD_TERM_MAP = {
    "pamplemousse": "grapefruit",
    "grapefruit": "grapefruit",
    "thé vert": "green tea",
    "the vert": "green tea",
    "green tea": "green tea",
    "caféine": "caffeine",
    "cafeine": "caffeine",
    "caffeine": "caffeine",
    "alcool": "alcohol",
    "alcohol": "alcohol",
    "produits laitiers": "dairy",
    "dairy": "dairy",
}
FOOD_FRENCH_LABELS = {
    "grapefruit": "Pamplemousse",
    "green tea": "Thé vert",
    "caffeine": "Caféine",
    "alcohol": "Alcool",
    "dairy": "Produits laitiers",
}
FOOD_OPENFDA_TERMS: dict[str, tuple[str, ...]] = {
    "grapefruit": ("grapefruit", "grapefruit juice"),
    "green tea": ("green tea",),
    "caffeine": ("caffeine", "coffee"),
    "alcohol": ("alcohol", "ethanol", "alcoholic"),
    "dairy": ("dairy", "milk", "calcium"),
    "vitamin k": ("vitamin k",),
}

_SEVERITY_ORDER: dict[str, int] = {
    "RED": 0,
    "YELLOW": 1,
    "UNKNOWN": 2,
    "GREEN": 3,
}

_DDINTER_TO_SEVERITY: dict[str, SeverityLevel] = {
    "major": "RED",
    "moderate": "YELLOW",
    "minor": "GREEN",
}

_DRUG_CLASS_HINTS: dict[str, tuple[str, ...]] = {
    "ibuprofen": ("nsaid", "nonsteroidal anti-inflammatory"),
    "aspirin": ("nsaid", "salicylate", "antiplatelet"),
    "naproxen": ("nsaid", "nonsteroidal anti-inflammatory"),
    "warfarin": ("anticoagulant", "vitamin k antagonist"),
    "atorvastatin": ("statin", "hmg-coa reductase", "cyp3a4"),
    "simvastatin": ("statin", "hmg-coa reductase", "cyp3a4"),
    "codeine": ("opioid", "cns depressant"),
    "diphenhydramine": ("antihistamine", "cns depressant", "anticholinergic"),
}


def _map_severity(raw_severity: str) -> tuple[str, str]:
    sev = (raw_severity or "").strip().casefold()
    if sev == "major":
        return "RED", "Major"
    return ("YELLOW", "Moderate") if sev == "moderate" else ("YELLOW", "Minor (mineure)")


def _pair_card(
    en_a: str,
    en_b: str,
    fr_a: str,
    fr_b: str,
    *,
    status: str,
    color: str,
    severity: str | None,
    description: str,
    questions: list[str],
    sources: list[str],
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "title": f"{fr_a} + {fr_b}",
        "drug_a": en_a,
        "drug_b": en_b,
        "display_drug_a": fr_a,
        "display_drug_b": fr_b,
        "first_active_ingredient": en_a,
        "second_active_ingredient": en_b,
        "active_ingredients": [en_a, en_b],
        "status": status,
        "color": color,
        "severity": severity,
        "description": description,
        "pharmacist_questions": questions,
        "sources_consulted": sources,
        "evidence": evidence,
    }


def _resize_image_for_ocr(image_bytes: bytes, max_side: int = 1600, quality: int = 85) -> bytes:
    """Fix EXIF orientation, resize to max_side, and encode as JPEG."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        elif img.mode == "L":
            img = img.convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()


UNKNOWN_EXPLANATION_FR = (
    "Aucune donnée fiable trouvée pour cette association dans nos sources. "
    "Ce n'est pas une garantie d'absence de risque : demandez conseil à votre pharmacien."
)
UNKNOWN_QUESTIONS = [
    "Ces deux médicaments peuvent-ils être pris ensemble ?",
    "Dois-je espacer les prises ou surveiller certains symptômes ?",
    "Y a-t-il une alternative plus sûre ?",
]
_META_GEMINI_PHRASES = (
    "le texte fourni",
    "texte fourni",
    "ne mentionne pas",
    "je ne peux pas",
    "pas mentionne",
    "aucune mention",
    "non mentionne",
)


def _is_meta_gemini_text(text: str) -> bool:
    """Detect meta-responses from Gemini that should be treated as UNKNOWN."""
    norm = normalize_for_match(text)
    return any(phrase in norm for phrase in _META_GEMINI_PHRASES)


def _make_unknown_interaction(
    item_a: str,
    item_b: str,
    *,
    kind: str = "drug_drug",
    source: str = "none",
    degraded: bool = False,
) -> Interaction:
    """Build a standardized UNKNOWN interaction card without Gemini text."""
    return Interaction(
        item_a=item_a,
        item_b=item_b,
        kind=kind,  # type: ignore[arg-type]
        severity="UNKNOWN",
        title=f"{item_a} + {item_b} : non vérifié",
        explanation_fr=UNKNOWN_EXPLANATION_FR,
        pharmacist_questions=list(UNKNOWN_QUESTIONS),
        source=source,
        degraded=degraded,
    )


_SAFETY_SECTION_ORDER: tuple[str, ...] = (
    "drug_interactions",
    "contraindications",
    "boxed_warning",
    "warnings",
    "warnings_and_cautions",
    "precautions",
    "clinical_pharmacology",
    "food_interactions",
    "drug_and_or_laboratory_test_interactions",
)

_INTERACTION_CONTEXT_SIGNALS: tuple[str, ...] = (
    "concomitant",
    "coadministration",
    "co-administration",
    "concurrent",
    "combined",
    "combination",
    "interact",
    "contraindicated",
    "avoid",
    "caution",
    "monitor",
    "risk",
    "increase",
    "decrease",
    "enhance",
    "potentiate",
    "inhibit",
    "induce",
    "reduce",
    "bleeding",
    "hemorrhage",
    "hypotension",
    "hypertension",
    "sedation",
    "respiratory depression",
    "toxicity",
    "serotonin",
    "qt prolongation",
    "ulcer",
    "gastrointestinal",
    "when administered with",
    "when used with",
    "auc",
    "cmax",
    "clearance",
    "metabolism",
    "additive",
    "synergistic",
    "may alter",
    "do not use",
)

_CLINICAL_PHARM_SIGNALS: tuple[str, ...] = (
    "concomitant",
    "coadministration",
    "co-administration",
    "concurrent",
    "interact",
    "inhibit",
    "induce",
    "auc",
    "cmax",
    "clearance",
    "metabolism",
    "potentiate",
    "additive",
)

_NEGATED_INTERACTION_PATTERNS: tuple[str, ...] = (
    "no interaction",
    "no interactions",
    "no clinically significant interaction",
    "no clinically relevant interaction",
    "no pharmacokinetic interaction",
    "no pharmacodynamic interaction",
    "did not interact",
    "does not interact",
    "not interact",
    "without interaction",
    "no effect on",
    "did not alter",
    "did not affect",
    "no dosage adjustment is necessary",
    "no dose adjustment is required",
)

_NON_INTERACTION_BOILERPLATE: tuple[str, ...] = (
    "active ingredient",
    "inactive ingredient",
    "each tablet contains",
    "each capsule contains",
    "this product contains",
    "indicated for",
    "for the relief of",
    "temporarily relieves",
    "allergic",
    "allergy",
    "hypersensitivity",
    "anaphylact",
    "usual adult dose",
    "dosage and administration",
)

_STRONG_INTERACTION_OVERRIDE: tuple[str, ...] = (
    "concomitant",
    "concurrent",
    "coadministration",
    "co-administration",
    "contraindicated",
    "interact",
    "bleeding",
    "hemorrhage",
    "hypotension",
    "may increase",
    "may decrease",
    "toxicity",
)


def _split_sentences_preserving_abbreviations(text: str) -> list[str]:
    """Split FDA label prose into sentences without breaking common abbreviations."""
    protected = re.sub(r"\b(e\.g|i\.e|vs|dr|no|u\.s)\.", r"\1<DOT>", text, flags=re.IGNORECASE)
    raw_parts = re.split(r"(?<=[.!?;])\s+|\n+", protected)
    return [part.replace("<DOT>", ".").strip() for part in raw_parts if part.strip()]


def _iter_label_sections(label: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """Return ordered (section_name, texts) pairs from a label dict."""
    sections = label.get("sections")
    if isinstance(sections, dict) and sections:
        ordered: list[tuple[str, list[str]]] = []
        for sec in _SAFETY_SECTION_ORDER:
            vals = sections.get(sec)
            if isinstance(vals, list) and vals:
                ordered.append((sec, [v for v in vals if isinstance(v, str) and v.strip()]))
        for sec, vals in sections.items():
            if sec not in _SAFETY_SECTION_ORDER and isinstance(vals, list) and vals:
                ordered.append((sec, [v for v in vals if isinstance(v, str) and v.strip()]))
        return ordered

    texts = label.get("texts") or []
    if isinstance(texts, list) and texts:
        sec_name = str(label.get("section") or "drug_interactions")
        return [(sec_name, [t for t in texts if isinstance(t, str) and t.strip()])]
    return []


def _verified_class_terms_for_target(
    target_drug: str,
    target_labels: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Collect verified pharmacological class terms from DRUG_CLASSES and OpenFDA pharm_class metadata."""
    terms: list[str] = []
    for t in get_verified_class_terms(target_drug):
        if t not in terms:
            terms.append(t)
    if target_labels:
        for lbl in target_labels:
            for cls_name in lbl.get("pharm_classes") or []:
                norm = normalize_for_match(str(cls_name))
                if not norm:
                    continue
                if norm not in terms:
                    terms.append(norm)
                if not norm.endswith("s") and f"{norm}s" not in terms:
                    terms.append(f"{norm}s")
    return terms


def _is_real_interaction_sentence(norm_sentence: str, section: str) -> bool:
    """Return True if the sentence describes a real safety/interaction risk (not a negation or boilerplate)."""
    if any(neg in norm_sentence for neg in _NEGATED_INTERACTION_PATTERNS):
        return False
    signals = _CLINICAL_PHARM_SIGNALS if section == "clinical_pharmacology" else _INTERACTION_CONTEXT_SIGNALS
    if not any(sig in norm_sentence for sig in signals):
        return False
    if any(bp in norm_sentence for bp in _NON_INTERACTION_BOILERPLATE):
        if not any(strong in norm_sentence for strong in _STRONG_INTERACTION_OVERRIDE):
            return False
    return True


def _extract_fda_evidence(
    labels: list[dict[str, Any]],
    primary_drug: str,
    target_drug: str,
    *,
    target_labels: list[dict[str, Any]] | None = None,
    target_terms_override: list[str] | None = None,
    allow_class_match: bool = True,
    max_chars: int = 1800,
) -> tuple[list[str], list[dict[str, Any]], str | None]:
    """Extract validated, deduplicated FDA evidence across all safety sections.

    Returns ``(matched_sentences, evidence_items, evidence_type)`` where
    ``evidence_type`` is ``"explicit"``, ``"pharmacological_class"``, or ``None``.
    """
    norm_primary = normalize_for_match(primary_drug)
    norm_target = normalize_for_match(target_drug)
    if not norm_target:
        return [], [], None

    direct_terms = (
        [normalize_for_match(t) for t in target_terms_override if normalize_for_match(t)]
        if target_terms_override is not None
        else get_direct_synonyms(norm_target)
    )
    if not direct_terms:
        direct_terms = [norm_target]

    direct_patterns = [re.compile(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])") for t in direct_terms]
    primary_terms = get_direct_synonyms(norm_primary) + get_verified_class_terms(norm_primary)
    primary_patterns = [re.compile(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])") for t in primary_terms if t]

    class_terms = _verified_class_terms_for_target(norm_target, target_labels) if allow_class_match else []
    class_patterns = [re.compile(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])") for t in class_terms]

    def _scan(patterns: list[re.Pattern[str]], ev_type: str) -> tuple[list[str], list[dict[str, Any]]]:
        matched_sentences: list[str] = []
        evidence_items: list[dict[str, Any]] = []
        seen_norm: set[str] = set()
        total_len = 0

        for label in labels:
            is_single = label.get("is_single_ingredient", True)
            for section, texts in _iter_label_sections(label):
                section_matches: list[str] = []
                for block in texts:
                    if not isinstance(block, str):
                        continue
                    for sent in _split_sentences_preserving_abbreviations(block):
                        cleaned = " ".join(sent.split()).strip()
                        if not cleaned:
                            continue
                        norm_sent = normalize_for_match(cleaned)
                        if not any(p.search(norm_sent) for p in patterns):
                            continue
                        if not _is_real_interaction_sentence(norm_sent, section):
                            continue
                        if not is_single and primary_patterns:
                            if not any(p.search(norm_sent) for p in primary_patterns):
                                continue
                        if norm_sent in seen_norm:
                            continue
                        seen_norm.add(norm_sent)
                        section_matches.append(cleaned)
                        matched_sentences.append(cleaned)
                        total_len += len(cleaned)
                        if total_len >= max_chars:
                            break
                    if total_len >= max_chars:
                        break

                if section_matches:
                    excerpt = " ".join(section_matches)
                    label_id = str(label.get("label_id") or "")
                    set_id = str(label.get("set_id") or "")
                    url = str(label.get("url") or "https://api.fda.gov/drug/label.json")
                    evidence_items.append(
                        {
                            "source": label.get("provenance") or "OpenFDA",
                            "provenance": label.get("provenance") or "OpenFDA",
                            "section": section,
                            "drug_concerned": primary_drug,
                            "associated_drug": target_drug,
                            "normalized_ingredients": [norm_primary, norm_target],
                            "original_excerpt": excerpt,
                            "label_id": label_id,
                            "set_id": set_id,
                            "url": url,
                            "evidence_type": ev_type,
                            "reference": {
                                "name": "OpenFDA",
                                "id": label_id or set_id,
                                "url": url,
                            },
                        }
                    )
                if total_len >= max_chars:
                    break
            if total_len >= max_chars:
                break

        return matched_sentences, evidence_items

    explicit_sents, explicit_items = _scan(direct_patterns, "explicit")
    if explicit_items:
        return explicit_sents, explicit_items, "explicit"

    if class_patterns:
        class_sents, class_items = _scan(class_patterns, "pharmacological_class")
        if class_items:
            return class_sents, class_items, "pharmacological_class"

    return [], [], None


def _extract_explicit_fda_evidence(
    labels: list[dict[str, Any]],
    primary_drug: str,
    target_drug: str,
    *,
    max_chars: int = 1200,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Extract sentences that explicitly name ``target_drug`` (or its direct synonyms)."""
    sents, items, _ = _extract_fda_evidence(
        labels,
        primary_drug,
        target_drug,
        allow_class_match=False,
        max_chars=max_chars,
    )
    return sents, items


def _local_fallback_explanation(interaction: Interaction) -> tuple[str, list[str]]:
    """Deterministic French fallback templates when Gemini is unavailable."""
    a = interaction.item_a
    b = interaction.item_b
    if interaction.severity == "RED":
        explanation = (
            f"Une interaction majeure est documentée entre {a} et {b}. "
            "Demandez rapidement l'avis de votre médecin ou pharmacien avant toute prise."
        )
        questions = [
            f"L'association entre {a} et {b} est-elle adaptée à ma situation ?",
            "Quels signes d'alerte doivent m'amener à consulter rapidement ?",
            "Existe-t-il une alternative ou un suivi particulier à prévoir ?",
        ]
    elif interaction.severity == "YELLOW":
        explanation = (
            f"Une interaction modérée existe entre {a} et {b} et nécessite une vigilance. "
            "Un professionnel de santé peut vérifier si des précautions sont utiles."
        )
        questions = [
            f"Quelles précautions prendre si je prends {a} et {b} ?",
            "Faut-il espacer les prises ou surveiller certains symptômes ?",
            "Dois-je en informer mon médecin lors de ma prochaine consultation ?",
        ]
    else:
        explanation = f"Information disponible pour {a} et {b} ({interaction.source or 'base locale'})."
        questions = [
            f"Puis-je associer {a} et {b} dans ma situation personnelle ?",
            "Y a-t-il des précautions particulières à connaître ?",
            "Quels effets indésirables surveiller ?",
        ]
    return explanation, questions


class CloudEngine:
    """Cloud orchestration engine supporting both the new Drug/Interaction API and legacy ``analyze()``."""

    def __init__(
        self,
        resolver: IngredientResolver | None = None,
        store: InteractionStore | None = None,
        explainer: Any | None = None,
        openfda: Any | None = None,
        *,
        local_db_path: str | Path | None = None,
        config: CloudConfig | None = None,
        cache: CloudCache | None = None,
        network_checker: NetworkChecker | None = None,
        gemini_client: GeminiClient | None = None,
        rxnorm_client: RxNormClient | None = None,
        openfda_client: OpenFDAClient | None = None,
    ) -> None:
        self.config = config or get_config()
        self.cache = cache or CloudCache()
        self.network_checker = network_checker or NetworkChecker()
        if store is not None:
            self.local_db_path: str | None = str(store.db_path)
        elif local_db_path is not None:
            self.local_db_path = str(local_db_path)
        else:
            self.local_db_path = None

        # Legacy collaborators (optional: None in Cloud-only mode)
        self.resolver = resolver
        self.store = store
        self.explainer = explainer
        self.openfda = openfda

        # New Cloud layer clients
        self.gemini_client = gemini_client or GeminiClient(
            config=self.config,
            network_checker=self.network_checker,
        )
        self.rxnorm_client = rxnorm_client or RxNormClient(
            config=self.config,
            cache=self.cache,
            network_checker=self.network_checker,
        )
        self.openfda_client = openfda_client or OpenFDAClient(
            config=self.config,
            cache=self.cache,
            network_checker=self.network_checker,
        )

    # ------------------------------------------------------------------
    # New Public Cloud API
    # ------------------------------------------------------------------

    def extract_drugs_from_image(self, image_bytes: bytes, mime_type: str = "image/jpeg") -> list[Drug]:
        """Extract medications from an image using Gemini Vision, then pytesseract/local aliases fallback."""
        if not image_bytes:
            raise OcrUnavailableError("Image vide : saisie manuelle conseillée.")

        try:
            resized = _resize_image_for_ocr(image_bytes)
        except Exception as exc:
            logger.warning("Image preprocessing failed, using raw bytes: %s", exc)
            resized = image_bytes

        items = self.gemini_client.extract_drugs_from_image(resized, "image/jpeg")
        if isinstance(items, list):
            drugs = [
                Drug(
                    raw_name=item["name"],
                    ingredient=None,
                    rxcui=None,
                    dose=item.get("dose"),
                    confidence=0.85,
                    source="gemini_vision",
                )
                for item in items
                if isinstance(item, dict) and item.get("name")
            ]
            if drugs:
                return drugs

        # Fallback 1: pytesseract if installed & functional
        ocr_text = self._try_pytesseract(resized)
        if ocr_text:
            matched = self._match_local_aliases_in_text(ocr_text)
            if matched:
                return matched

        raise OcrUnavailableError("OCR indisponible : saisie manuelle conseillée.")

    def _try_pytesseract(self, image_bytes: bytes) -> str:
        try:
            import pytesseract  # type: ignore[import-untyped]
        except ImportError:
            return ""
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                return str(pytesseract.image_to_string(img) or "").strip()
        except Exception as exc:
            logger.info("pytesseract fallback unavailable: %s", exc)
            return ""

    def _match_local_aliases_in_text(self, text: str) -> list[Drug]:
        low = text.casefold()
        found: list[Drug] = []
        seen: set[str] = set()
        for alias, ingredient in self._load_all_aliases().items():
            if re.search(rf"\b{re.escape(alias)}\b", low) and ingredient not in seen:
                seen.add(ingredient)
                found.append(
                    Drug(
                        raw_name=alias,
                        ingredient=ingredient,
                        rxcui=None,
                        dose=None,
                        confidence=0.5,
                        source="pytesseract_local_alias",
                    )
                )
        return found

    def normalize_drug(self, name: str) -> Drug:
        """Normalize a drug name: cache -> local SQLite -> RxNorm -> Gemini fallback."""
        cleaned = " ".join((name or "").strip().split())
        if not cleaned:
            return Drug(raw_name=name or "", ingredient=None, rxcui=None, dose=None, confidence=0.0, source="none")

        cache_key = f"norm:{cleaned.casefold()}"
        cached = self.cache.get(cache_key)
        if isinstance(cached, dict) and cached.get("ingredient"):
            return Drug(
                raw_name=cleaned,
                ingredient=str(cached["ingredient"]),
                rxcui=cached.get("rxcui"),
                dose=None,
                confidence=float(cached.get("confidence", 0.9)),
                source=f"cache:{cached.get('source', 'unknown')}",
            )

        # 1. Local SQLite aliases / known ingredients
        local_ing = self._lookup_local_alias_or_ingredient(cleaned)
        if local_ing:
            self.cache.set(
                cache_key,
                {"ingredient": local_ing, "rxcui": None, "confidence": 0.95, "source": "local_db"},
                TTL_RXNORM_DAYS,
            )
            return Drug(
                raw_name=cleaned,
                ingredient=local_ing,
                rxcui=None,
                dose=None,
                confidence=0.95,
                source="local_db",
            )

        # 2. RxNorm
        rx = self.rxnorm_client.normalize(cleaned)
        if rx is not None:
            rxcui, ingredient = rx
            self.cache.set(
                cache_key,
                {"ingredient": ingredient, "rxcui": rxcui, "confidence": 0.9, "source": "rxnorm"},
                TTL_RXNORM_DAYS,
            )
            return Drug(
                raw_name=cleaned,
                ingredient=ingredient,
                rxcui=rxcui,
                dose=None,
                confidence=0.9,
                source="rxnorm",
            )

        # 3. Gemini (single short question in last resort)
        gem_ing = self.gemini_client.normalize_drug_name(cleaned)
        if gem_ing:
            self.cache.set(
                cache_key,
                {"ingredient": gem_ing, "rxcui": None, "confidence": 0.65, "source": "gemini"},
                TTL_RXNORM_DAYS,
            )
            return Drug(
                raw_name=cleaned,
                ingredient=gem_ing,
                rxcui=None,
                dose=None,
                confidence=0.65,
                source="gemini",
            )

        return Drug(raw_name=cleaned, ingredient=None, rxcui=None, dose=None, confidence=0.0, source="none")

    def check_interactions(self, drugs: list[Drug], foods: list[str] | None = None) -> list[Interaction]:
        """Evaluate drug-drug and drug-food interactions (SQLite local first, OpenFDA+Gemini supplement)."""
        # Deduplicate drugs by normalized ingredient (or raw_name if unresolved)
        unique_drugs: list[Drug] = []
        seen_keys: set[str] = set()
        for d in drugs:
            key = (d.ingredient or d.raw_name).strip().casefold()
            if key and key not in seen_keys:
                seen_keys.add(key)
                unique_drugs.append(d)

        results: list[Interaction] = []

        # Drug-drug pairs
        for idx, drug_a in enumerate(unique_drugs):
            for drug_b in unique_drugs[idx + 1 :]:
                results.append(self._check_drug_pair(drug_a, drug_b))

        # Drug-food pairs (silent UNKNOWN when absent)
        clean_foods = [f.strip() for f in (foods or []) if isinstance(f, str) and f.strip()]
        for drug in unique_drugs:
            if not drug.ingredient:
                continue
            for food_raw in clean_foods:
                food_interaction = self._check_food_pair(drug.ingredient, food_raw)
                if food_interaction is not None:
                    results.append(food_interaction)

        results.sort(key=lambda item: _SEVERITY_ORDER.get(item.severity, 99))
        return results

    def _check_drug_pair(self, drug_a: Drug, drug_b: Drug) -> Interaction:
        ing_a = (drug_a.ingredient or "").strip().lower()
        ing_b = (drug_b.ingredient or "").strip().lower()
        label_a = drug_a.ingredient or drug_a.raw_name
        label_b = drug_b.ingredient or drug_b.raw_name

        if not ing_a or not ing_b or ing_a == ing_b:
            return _make_unknown_interaction(label_a, label_b, source="none", degraded=False)

        # 1. Local SQLite (DDInter)
        local_row = self._query_local_pair(ing_a, ing_b)
        if local_row is not None:
            sev = _DDINTER_TO_SEVERITY.get(str(local_row["severity"]).strip().casefold(), "UNKNOWN")
            if sev == "UNKNOWN":
                return _make_unknown_interaction(
                    ing_a, ing_b, source=str(local_row["source"] or "DDInter"), degraded=False
                )
            return Interaction(
                item_a=ing_a,
                item_b=ing_b,
                kind="drug_drug",
                severity=sev,
                title=f"{ing_a} + {ing_b}",
                explanation_fr=str(local_row["description"] or "").strip(),
                pharmacist_questions=[],
                source=str(local_row["source"] or "DDInter"),
                degraded=False,
            )

        a_known = self._knows_local_ingredient(ing_a)
        b_known = self._knows_local_ingredient(ing_b)

        # 2. If both are known in local DB and no row exists -> GREEN
        if a_known and b_known:
            return Interaction(
                item_a=ing_a,
                item_b=ing_b,
                kind="drug_drug",
                severity="GREEN",
                title=f"{ing_a} + {ing_b}",
                explanation_fr="Aucune interaction documentée dans la base locale DDInter.",
                pharmacist_questions=[],
                source="DDInter",
                degraded=False,
            )

        # 3. At least one drug is absent from local DB -> OpenFDA + Gemini classification
        fda_interaction = self._check_openfda_pair(ing_a, ing_b)
        if fda_interaction is not None:
            return fda_interaction

        return _make_unknown_interaction(ing_a, ing_b, source="none", degraded=False)

    def _get_openfda_labels_with_status(self, ingredient: str) -> tuple[list[dict[str, Any]], bool]:
        """Fetch structured OpenFDA labels and whether a technical error occurred."""
        if hasattr(self.openfda_client, "search_labels") and callable(
            getattr(type(self.openfda_client), "search_labels", None)
        ):
            res = self.openfda_client.search_labels(ingredient)
            if isinstance(res, dict):
                labels = res.get("labels") or []
                valid_labels = [x for x in labels if isinstance(x, dict)]
                had_error = res.get("status") == "error" and not valid_labels
                return valid_labels, had_error
        labels = self._get_openfda_labels(ingredient)
        had_error = bool(getattr(self.openfda_client, "last_error", None)) and not labels
        return labels, had_error

    def _get_openfda_labels(self, ingredient: str) -> list[dict[str, Any]]:
        """Fetch structured OpenFDA labels or adapt legacy get_interaction_text mocks."""
        if hasattr(self.openfda_client, "get_interaction_labels"):
            labels = self.openfda_client.get_interaction_labels(ingredient)
            if isinstance(labels, list) and all(isinstance(x, dict) for x in labels):
                return labels
        texts = self.openfda_client.get_interaction_text(ingredient)
        if isinstance(texts, list) and texts:
            return [
                {
                    "label_id": "",
                    "set_id": "",
                    "section": "drug_interactions",
                    "texts": [t for t in texts if isinstance(t, str) and t.strip()],
                    "url": "https://api.fda.gov/drug/label.json",
                    "provenance": "OpenFDA",
                }
            ]
        return []

    def _check_openfda_pair(self, ing_a: str, ing_b: str) -> Interaction | None:
        pair_key = f"fda_ai_v4:{min(ing_a, ing_b)}:{max(ing_a, ing_b)}"
        cached = self.cache.get(pair_key)
        if isinstance(cached, dict) and cached.get("evidence"):
            sev = str(cached.get("severity") or "YELLOW")
            if sev not in {"RED", "YELLOW", "GREEN", "UNKNOWN"}:
                sev = "YELLOW"
            return Interaction(
                item_a=ing_a,
                item_b=ing_b,
                kind="drug_drug",
                severity=sev,  # type: ignore[arg-type]
                title=str(cached.get("title") or f"{ing_a} + {ing_b}"),
                explanation_fr=str(cached.get("explanation_fr") or ""),
                pharmacist_questions=list(cached.get("pharmacist_questions") or []),
                source=str(cached.get("source") or "OpenFDA"),
                degraded=bool(cached.get("degraded", False)),
                original_excerpt=cached.get("original_excerpt"),
                evidence=list(cached.get("evidence") or []),
            )

        labels_a, err_a = self._get_openfda_labels_with_status(ing_a)
        labels_b, err_b = self._get_openfda_labels_with_status(ing_b)

        matches_a, ev_a, type_a = (
            _extract_fda_evidence(labels_a, ing_a, ing_b, target_labels=labels_b)
            if labels_a
            else ([], [], None)
        )
        matches_b, ev_b, type_b = (
            _extract_fda_evidence(labels_b, ing_b, ing_a, target_labels=labels_a)
            if labels_b
            else ([], [], None)
        )

        # Prefer explicit evidence over class-only evidence if one side is explicit
        if type_a == "explicit" and type_b == "pharmacological_class":
            matches_b, ev_b, type_b = [], [], None
        elif type_b == "explicit" and type_a == "pharmacological_class":
            matches_a, ev_a, type_a = [], [], None

        combined_parts: list[str] = []
        if matches_a:
            combined_parts.append(f"[Notice {ing_a}] " + " ".join(matches_a))
        if matches_b:
            combined_parts.append(f"[Notice {ing_b}] " + " ".join(matches_b))

        evidence_list = ev_a + ev_b
        if not combined_parts or not evidence_list:
            if err_a or err_b:
                return Interaction(
                    item_a=ing_a,
                    item_b=ing_b,
                    kind="drug_drug",
                    severity="UNKNOWN",
                    title=f"{ing_a} + {ing_b} : erreur technique",
                    explanation_fr=(
                        "Une erreur technique a empêché la consultation complète des sources OpenFDA. "
                        "Impossible de conclure : demandez conseil à votre pharmacien."
                    ),
                    pharmacist_questions=list(UNKNOWN_QUESTIONS),
                    source="error:OpenFDA",
                    degraded=True,
                )
            return None

        snippet = "\n".join(combined_parts)[:2000]
        original_excerpt = evidence_list[0].get("original_excerpt") or snippet
        is_class_only = (type_a == "pharmacological_class" or type_b == "pharmacological_class") and (
            type_a != "explicit" and type_b != "explicit"
        )

        # Class-level safety information: keep provenance & excerpt, do NOT confirm pair severity
        if is_class_only:
            class_expl = (
                f"Information de sécurité pertinente (classe pharmacologique) dans la notice FDA : "
                f"« {original_excerpt[:280]} ». Interaction spécifique entre {ing_a} et {ing_b} à vérifier avec un pharmacien."
            )
            return Interaction(
                item_a=ing_a,
                item_b=ing_b,
                kind="drug_drug",
                severity="UNKNOWN",
                title=f"{ing_a} + {ing_b} : information de classe à vérifier",
                explanation_fr=class_expl,
                pharmacist_questions=list(UNKNOWN_QUESTIONS),
                source="OpenFDA (classe pharmacologique)",
                degraded=True,
                original_excerpt=original_excerpt,
                evidence=evidence_list,
            )

        # Gemini only explains the already-extracted explicit FDA proof
        classified = self.gemini_client.classify_fda_text(ing_a, ing_b, snippet)
        if (
            classified is None
            or _is_meta_gemini_text(classified.get("explanation_fr", ""))
            or classified.get("severity") in ("UNKNOWN", "GREEN")
        ):
            # Gemini unavailable or non-conclusive: NEVER suppress the explicit FDA proof
            fallback_expl = (
                f"Interaction documentée dans la notice officielle FDA entre {ing_a} et {ing_b}. "
                f"Extrait : « {original_excerpt[:280]} »"
            )
            return Interaction(
                item_a=ing_a,
                item_b=ing_b,
                kind="drug_drug",
                severity="YELLOW",
                title=f"{ing_a} + {ing_b}",
                explanation_fr=fallback_expl,
                pharmacist_questions=list(UNKNOWN_QUESTIONS),
                source="OpenFDA",
                degraded=True,
                original_excerpt=original_excerpt,
                evidence=evidence_list,
            )

        sev = classified["severity"]
        expl = classified["explanation_fr"]
        result_data = {
            "severity": sev,
            "title": classified["title"],
            "explanation_fr": expl,
            "source": "OpenFDA (expliqué par Gemini)",
            "degraded": False,
            "original_excerpt": original_excerpt,
            "evidence": evidence_list,
        }
        self.cache.set(pair_key, result_data, TTL_OPENFDA_DAYS)
        return Interaction(
            item_a=ing_a,
            item_b=ing_b,
            kind="drug_drug",
            severity=sev,  # type: ignore[arg-type]
            title=classified["title"],
            explanation_fr=expl,
            pharmacist_questions=[],
            source="OpenFDA (expliqué par Gemini)",
            degraded=False,
            original_excerpt=original_excerpt,
            evidence=evidence_list,
        )

    def _check_food_pair(self, ing: str, food_raw: str) -> Interaction | None:
        food_key = " ".join(food_raw.strip().casefold().split())
        db_food = FOOD_TERM_MAP.get(food_key, food_key)
        row = self._query_local_food(ing, db_food)
        if row is not None:
            sev = _DDINTER_TO_SEVERITY.get(str(row["severity"]).strip().casefold(), "UNKNOWN")
            fr_food = FOOD_FRENCH_LABELS.get(db_food, food_raw.strip())
            return Interaction(
                item_a=ing,
                item_b=fr_food,
                kind="drug_food",
                severity=sev,
                title=f"{ing} + {fr_food}",
                explanation_fr=str(row["description"] or "").strip(),
                pharmacist_questions=[],
                source=str(row["source"] or "DDInter"),
                degraded=False,
            )

        # Cloud-mode fallback: check OpenFDA labels for documented food interactions
        food_terms = FOOD_OPENFDA_TERMS.get(db_food)
        if not food_terms:
            return None
        labels, _ = self._get_openfda_labels_with_status(ing)
        if not labels:
            return None
        matches, evidence_list, _ = _extract_fda_evidence(
            labels,
            ing,
            db_food,
            target_terms_override=list(food_terms),
            allow_class_match=False,
        )
        if not matches or not evidence_list:
            return None
        fr_food = FOOD_FRENCH_LABELS.get(db_food, food_raw.strip())
        excerpt = evidence_list[0].get("original_excerpt") or " ".join(matches)
        return Interaction(
            item_a=ing,
            item_b=fr_food,
            kind="drug_food",
            severity="YELLOW",
            title=f"{ing} + {fr_food}",
            explanation_fr=(
                f"Interaction médicament-aliment documentée dans la notice FDA pour {ing} et {fr_food}. "
                f"Extrait : « {excerpt[:280]} »"
            ),
            pharmacist_questions=list(UNKNOWN_QUESTIONS),
            source="OpenFDA",
            degraded=True,
            original_excerpt=excerpt,
            evidence=evidence_list,
        )

    def explain(self, interactions: list[Interaction]) -> list[Interaction]:
        """Batch-explain all RED/YELLOW interactions in one Gemini call; enforce fixed UNKNOWN cards."""
        for inter in interactions:
            if inter.severity == "UNKNOWN" and not inter.evidence and not str(inter.source).startswith("error:"):
                inter.title = f"{inter.item_a} + {inter.item_b} : non vérifié"
                inter.explanation_fr = UNKNOWN_EXPLANATION_FR
                inter.pharmacist_questions = list(UNKNOWN_QUESTIONS)

        targets: list[Interaction] = [
            inter for inter in interactions if inter.severity in ("RED", "YELLOW")
        ]
        if not targets:
            return interactions

        uncached: list[Interaction] = []
        for inter in targets:
            key = f"explain:{inter.severity}:{inter.item_a.casefold()}:{inter.item_b.casefold()}"
            cached = self.cache.get(key)
            if isinstance(cached, dict) and cached.get("explanation_fr"):
                inter.title = str(cached.get("title") or inter.title)
                inter.explanation_fr = str(cached["explanation_fr"])
                qs = cached.get("pharmacist_questions")
                if isinstance(qs, list):
                    inter.pharmacist_questions = [str(q) for q in qs]
                inter.degraded = False
            else:
                uncached.append(inter)

        if not uncached:
            return interactions

        payload = [
            {
                "item_a": inter.item_a,
                "item_b": inter.item_b,
                "severity": inter.severity,
                "description_source": inter.explanation_fr,
            }
            for inter in uncached
        ]
        explained_batch = self.gemini_client.explain_batch(payload)
        if explained_batch is not None and len(explained_batch) == len(uncached):
            for inter, res in zip(uncached, explained_batch):
                inter.title = res["title"]
                inter.explanation_fr = res["explanation_fr"]
                inter.pharmacist_questions = list(res["pharmacist_questions"])
                inter.degraded = False
                key = f"explain:{inter.severity}:{inter.item_a.casefold()}:{inter.item_b.casefold()}"
                self.cache.set(key, res, TTL_EXPLANATION_DAYS)
        else:
            for inter in uncached:
                fallback_text, fallback_qs = _local_fallback_explanation(inter)
                inter.explanation_fr = fallback_text
                inter.pharmacist_questions = fallback_qs
                inter.degraded = True

        return interactions

    def health_check(self) -> dict[str, Any]:
        """Return status and latency for Gemini, RxNorm, and OpenFDA."""
        return {
            "gemini": self.gemini_client.health_check(),
            "rxnorm": self.rxnorm_client.health_check(),
            "openfda": self.openfda_client.health_check(),
        }

    # ------------------------------------------------------------------
    # Safe SQLite helpers against data/medclash_local.db
    # ------------------------------------------------------------------

    def _open_local_db(self) -> sqlite3.Connection | None:
        if not self.local_db_path:
            return None
        path = Path(self.local_db_path)
        if not path.is_file():
            return None
        try:
            conn = sqlite3.connect(str(path), timeout=3.0)
            conn.row_factory = sqlite3.Row
            return conn
        except sqlite3.Error as exc:
            logger.warning("Failed to open local DB %s: %s", self.local_db_path, exc)
            return None

    @staticmethod
    def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
        return row is not None

    def _load_all_aliases(self) -> dict[str, str]:
        conn = self._open_local_db()
        if conn is None:
            return {}
        try:
            if not self._table_exists(conn, "drug_aliases"):
                return {}
            rows = conn.execute("SELECT alias, ingredient FROM drug_aliases").fetchall()
            return {
                str(r["alias"]).strip().casefold(): str(r["ingredient"]).strip().lower()
                for r in rows
                if r["alias"] and r["ingredient"]
            }
        except sqlite3.Error:
            return {}
        finally:
            conn.close()

    def _lookup_local_alias_or_ingredient(self, name: str) -> str | None:
        norm = " ".join(name.strip().casefold().split())
        if not norm:
            return None
        conn = self._open_local_db()
        if conn is None:
            return None
        try:
            if self._table_exists(conn, "drug_aliases"):
                row = conn.execute(
                    "SELECT ingredient FROM drug_aliases WHERE LOWER(alias) = ? LIMIT 1",
                    (norm,),
                ).fetchone()
                if row and row["ingredient"]:
                    return str(row["ingredient"]).strip().lower()
            if self._knows_local_ingredient_conn(conn, norm):
                return norm
            return None
        except sqlite3.Error:
            return None
        finally:
            conn.close()

    def _query_local_pair(self, ing_a: str, ing_b: str) -> dict[str, Any] | None:
        conn = self._open_local_db()
        if conn is None:
            return None
        try:
            if not self._table_exists(conn, "drug_interactions"):
                return None
            row = conn.execute(
                """
                SELECT drug_a, drug_b, severity, description, source, source_id
                FROM drug_interactions
                WHERE (LOWER(drug_a) = ? AND LOWER(drug_b) = ?)
                   OR (LOWER(drug_a) = ? AND LOWER(drug_b) = ?)
                LIMIT 1
                """,
                (ing_a, ing_b, ing_b, ing_a),
            ).fetchone()
            return dict(row) if row is not None else None
        except sqlite3.Error:
            return None
        finally:
            conn.close()

    def _query_local_food(self, ing: str, food: str) -> dict[str, Any] | None:
        conn = self._open_local_db()
        if conn is None:
            return None
        try:
            if not self._table_exists(conn, "food_interactions"):
                return None
            row = conn.execute(
                """
                SELECT drug, food, severity, description, source
                FROM food_interactions
                WHERE LOWER(drug) = ? AND LOWER(food) = ?
                LIMIT 1
                """,
                (ing.lower(), food.lower()),
            ).fetchone()
            return dict(row) if row is not None else None
        except sqlite3.Error:
            return None
        finally:
            conn.close()

    def _knows_local_ingredient(self, ing: str) -> bool:
        conn = self._open_local_db()
        if conn is None:
            return False
        try:
            return self._knows_local_ingredient_conn(conn, ing.lower())
        except sqlite3.Error:
            return False
        finally:
            conn.close()

    def _knows_local_ingredient_conn(self, conn: sqlite3.Connection, norm: str) -> bool:
        if self._table_exists(conn, "drug_interactions"):
            row = conn.execute(
                "SELECT 1 FROM drug_interactions WHERE LOWER(drug_a) = ? OR LOWER(drug_b) = ? LIMIT 1",
                (norm, norm),
            ).fetchone()
            if row is not None:
                return True
        if self._table_exists(conn, "food_interactions"):
            row = conn.execute(
                "SELECT 1 FROM food_interactions WHERE LOWER(drug) = ? LIMIT 1",
                (norm,),
            ).fetchone()
            if row is not None:
                return True
        if self._table_exists(conn, "drug_aliases"):
            row = conn.execute(
                "SELECT 1 FROM drug_aliases WHERE LOWER(ingredient) = ? LIMIT 1",
                (norm,),
            ).fetchone()
            if row is not None:
                return True
        return False

    # ------------------------------------------------------------------
    # Legacy SyncManager / UI compatibility (analyze)
    # ------------------------------------------------------------------

    def analyze(
        self,
        medications: list[str],
        foods: list[str] | None = None,
        confirmed_products: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Analyze drug-drug and drug-food interactions for SyncManager/UI compatibility."""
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

        if self.resolver is None:
            drug = self.normalize_drug(med_name)
            if not drug.ingredient:
                return self._med_dict(med_name, "not_found", None, []), None, None
            product = ResolvedProduct(
                input_name=med_name,
                rxcui=drug.rxcui or "",
                rxnorm_name=drug.ingredient,
                display_name_fr=to_french_ingredient(drug.ingredient).capitalize(),
                ingredients=[drug.ingredient],
                is_combination=False,
                confidence=drug.confidence,
            )
            return self._med_dict(med_name, "matched", product, []), product, None

        try:
            candidates = self.resolver.resolve(med_name)
        except ResolverError as exc:
            return self._med_dict(med_name, "error", None, []), None, {
                "stage": "rxnorm",
                "code": "resolver_error",
                "message": str(exc),
            }

        if not candidates:
            return self._med_dict(med_name, "not_found", None, []), None, None

        if len(candidates) > 1:
            cands = [
                {
                    "name": c.display_name_fr,
                    "rxnorm_name": c.rxnorm_name,
                    "rxcui": c.rxcui,
                    "ingredients": c.ingredients,
                }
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
                            logger.debug("SKIP (%s, %s): same product only", ing_a, ing_b)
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

        record: InteractionRecord | None = None
        both_known = False
        if self.store is not None:
            try:
                record = self.store.get_pair(ing_a, ing_b)
            except StoreUnavailableError:
                record = None

            if record is not None:
                return self._record_to_card(record, fr_a, fr_b, ing_a, ing_b, sources, is_food=False)

            try:
                both_known = self.store.knows_ingredient(ing_a) and self.store.knows_ingredient(ing_b)
            except StoreUnavailableError:
                both_known = False

        if both_known:
            sources.add("DDInter 2.0")
            return _pair_card(
                ing_a,
                ing_b,
                fr_a,
                fr_b,
                status="no_interaction_found",
                color="GREEN",
                severity=None,
                description="Aucune interaction connue dans la base de référence.",
                questions=[
                    f"Puis-je associer {fr_a} et {fr_b} dans ma situation personnelle ?",
                    f"Y a-t-il des précautions particulières avec {fr_a} ou {fr_b} ?",
                ],
                sources=["DDInter 2.0"],
                evidence=[{"source": "DDInter 2.0", "reference": {"name": "DDInter 2.0"}}],
            )

        # Cloud pipeline: OpenFDA evidence + Gemini explanation
        fda_inter = self._check_openfda_pair(ing_a, ing_b)
        if fda_inter is not None and fda_inter.evidence:
            is_class_only = all(
                ev.get("evidence_type") == "pharmacological_class" for ev in fda_inter.evidence
            )
            sources.add("OpenFDA")
            if is_class_only:
                return _pair_card(
                    ing_a,
                    ing_b,
                    fr_a,
                    fr_b,
                    status="relevant_safety_info",
                    color="À VÉRIFIER",
                    severity=None,
                    description=fda_inter.explanation_fr,
                    questions=fda_inter.pharmacist_questions or list(UNKNOWN_QUESTIONS),
                    sources=[fda_inter.source],
                    evidence=fda_inter.evidence,
                )
            if not fda_inter.degraded:
                self.explain([fda_inter])
                sources.add("Gemini")
            # Do not invent a severity category if Gemini/source didn't supply one
            card_color = "À VÉRIFIER" if fda_inter.degraded else fda_inter.severity
            card_sev = None if fda_inter.degraded else ("Major" if fda_inter.severity == "RED" else "Moderate")
            return _pair_card(
                ing_a,
                ing_b,
                fr_a,
                fr_b,
                status="interaction_found",
                color=card_color,
                severity=card_sev,
                description=fda_inter.explanation_fr,
                questions=fda_inter.pharmacist_questions or list(UNKNOWN_QUESTIONS),
                sources=[fda_inter.source],
                evidence=fda_inter.evidence,
            )
        if fda_inter is not None and str(fda_inter.source).startswith("error:"):
            return _pair_card(
                ing_a,
                ing_b,
                fr_a,
                fr_b,
                status="technical_error",
                color="NOT_COVERED",
                severity=None,
                description=fda_inter.explanation_fr,
                questions=list(UNKNOWN_QUESTIONS),
                sources=[],
                evidence=[],
            )

        openfda_card = self._try_openfda_supplement(ing_a, ing_b, fr_a, fr_b, sources)
        if openfda_card is not None:
            return openfda_card
        return _pair_card(
            ing_a,
            ing_b,
            fr_a,
            fr_b,
            status="insufficient_data",
            color="NOT_COVERED",
            severity=None,
            description=UNKNOWN_EXPLANATION_FR,
            questions=list(UNKNOWN_QUESTIONS),
            sources=[],
            evidence=[],
        )

    def _evaluate_food_pair(self, ing: str, food_raw: str, sources: set[str]) -> dict[str, Any] | None:
        food_key = " ".join(food_raw.strip().casefold().split())
        db_food = FOOD_TERM_MAP.get(food_key, food_key)
        if self.store is not None:
            try:
                record = self.store.get_food(ing, db_food)
            except StoreUnavailableError:
                record = None
            if record is not None:
                fr_ing = to_french_ingredient(ing).capitalize()
                fr_food = FOOD_FRENCH_LABELS.get(db_food, food_raw.strip().capitalize())
                return self._record_to_card(record, fr_ing, fr_food, ing, db_food, sources, is_food=True)

        # Cloud-mode fallback via OpenFDA
        fda_food = self._check_food_pair(ing, food_raw)
        if fda_food is not None and fda_food.evidence:
            sources.add("OpenFDA")
            fr_ing = to_french_ingredient(ing).capitalize()
            fr_food = FOOD_FRENCH_LABELS.get(db_food, food_raw.strip().capitalize())
            return _pair_card(
                ing,
                db_food,
                fr_ing,
                fr_food,
                status="interaction_found",
                color="À VÉRIFIER",
                severity=None,
                description=fda_food.explanation_fr,
                questions=fda_food.pharmacist_questions or list(UNKNOWN_QUESTIONS),
                sources=["OpenFDA"],
                evidence=fda_food.evidence,
            )
        return None

    def _record_to_card(
        self,
        record: InteractionRecord,
        fr_a: str,
        fr_b: str,
        en_a: str,
        en_b: str,
        sources: set[str],
        *,
        is_food: bool,
    ) -> dict[str, Any]:
        color, sev_label = _map_severity(record.severity)
        if self.explainer is not None:
            explained = self.explainer.explain(
                drug_a_fr=fr_a,
                drug_b_fr=fr_b,
                drug_a_en=en_a,
                drug_b_en=en_b,
                severity=sev_label,
                source_description=record.description,
                source_name=record.source,
                is_food=is_food,
            )
            explanation_text = explained.explanation
            questions = explained.questions
            if explained.used_gemini:
                sources.add("Gemini")
        else:
            inter = Interaction(
                item_a=en_a,
                item_b=en_b,
                kind="drug_food" if is_food else "drug_drug",
                severity=_DDINTER_TO_SEVERITY.get(record.severity.casefold(), "YELLOW"),
                title=f"{fr_a} + {fr_b}",
                explanation_fr=str(record.description or ""),
                source=record.source,
            )
            self.explain([inter])
            explanation_text = inter.explanation_fr
            questions = inter.pharmacist_questions

        sources.add(record.source)
        ref = {"name": record.source, **({"id": record.source_id} if record.source_id else {})}
        return _pair_card(
            en_a,
            en_b,
            fr_a,
            fr_b,
            status="interaction_found",
            color=color,
            severity=sev_label,
            description=explanation_text,
            questions=questions,
            sources=[record.source],
            evidence=[{"source": record.source, "reference": ref}],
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
            ev
            for ev in evidence
            if isinstance(ev, dict)
            and ev.get("single_ingredient_label", True)
            and isinstance(ev.get("text"), str)
            and len(ev["text"]) <= 400
            and ing_a in ev["text"].casefold()
            and ing_b in ev["text"].casefold()
        ]
        if not valid:
            return None
        sources.add("OpenFDA")
        questions: list[str] = []
        if self.explainer is not None:
            explained = self.explainer.explain(
                drug_a_fr=fr_a,
                drug_b_fr=fr_b,
                drug_a_en=ing_a,
                drug_b_en=ing_b,
                severity=None,
                source_description=valid[0]["text"][:400],
                source_name="OpenFDA",
                is_food=False,
            )
            questions = explained.questions
        return _pair_card(
            ing_a,
            ing_b,
            fr_a,
            fr_b,
            status="interaction_found",
            color="À VÉRIFIER",
            severity=None,
            description="Mentionné dans la notice officielle (OpenFDA), gravité inconnue.",
            questions=questions,
            sources=["OpenFDA"],
            evidence=[{"source": "OpenFDA", "reference": {"name": "OpenFDA"}}],
        )

    @staticmethod
    def _coerce_product(med_name: str, confirmed: Any) -> ResolvedProduct:
        if isinstance(confirmed, ResolvedProduct):
            return confirmed
        if isinstance(confirmed, dict):
            ings = [normalize_ingredient(x) for x in confirmed.get("ingredients", []) if normalize_ingredient(x)]
            return ResolvedProduct(
                med_name,
                str(confirmed.get("rxcui") or ""),
                str(confirmed.get("rxnorm_name") or confirmed.get("name") or med_name),
                str(confirmed.get("display_name_fr") or confirmed.get("name") or med_name),
                ings,
                len(ings) > 1,
                1.0,
            )
        return ResolvedProduct(med_name, "", med_name, med_name, [normalize_ingredient(med_name)], False, 1.0)

    @staticmethod
    def _med_dict(
        original_name: str,
        identity_status: str,
        product: ResolvedProduct | None,
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "original_name": original_name,
            "identity_status": identity_status,
            "normalized_name": product.rxnorm_name if product else None,
            "display_name": product.display_name_fr if product else original_name,
            "rxcui": product.rxcui if product else None,
            "active_ingredients": list(product.ingredients) if product else [],
            "candidates": candidates,
        }

    @staticmethod
    def _build_result(
        status: str,
        medications: list[dict[str, Any]],
        foods: list[str],
        pairs: list[dict[str, Any]],
        errors: list[dict[str, str]],
        requires_confirmation: bool,
        sources: list[str],
    ) -> dict[str, Any]:
        has_found = any(p.get("status") == "interaction_found" for p in pairs)
        has_safety_info = any(p.get("status") == "relevant_safety_info" for p in pairs)
        has_tech_error = any(p.get("status") == "technical_error" for p in pairs)
        has_green = any(p.get("status") == "no_interaction_found" for p in pairs)
        if has_found:
            a_status = "interaction_found"
            conclusion = "Risque d'interaction identifié"
        elif has_safety_info:
            a_status = "relevant_safety_info"
            conclusion = "Information de sécurité pertinente (interaction spécifique à vérifier)"
        elif has_tech_error:
            a_status = "technical_error"
            conclusion = "Erreur technique lors de la consultation des sources"
        elif has_green:
            a_status = "no_interaction_found"
            conclusion = "Aucune interaction connue dans la base"
        else:
            a_status = "insufficient_data"
            conclusion = "Données insuffisantes"
        return {
            "status": status,
            "error_kind": "internal" if status == "error" else None,
            "mode": "cloud",
            "source": sources,
            "medications": medications,
            "foods": foods,
            "warnings": [],
            "interaction_analysis": {
                "status": a_status,
                "conclusion": conclusion,
                "pairs": pairs,
                "is_exhaustive": False,
            },
            "errors": errors,
            "requires_user_confirmation": requires_confirmation,
            "is_exhaustive": False,
        }


# Module-level public functions delegating to a default CloudEngine instance
_default_engine: CloudEngine | None = None


def _get_default_engine() -> CloudEngine:
    global _default_engine
    if _default_engine is None:
        _default_engine = CloudEngine()
    return _default_engine


def extract_drugs_from_image(image_bytes: bytes, mime_type: str = "image/jpeg") -> list[Drug]:
    return _get_default_engine().extract_drugs_from_image(image_bytes, mime_type)


def normalize_drug(name: str) -> Drug:
    return _get_default_engine().normalize_drug(name)


def check_interactions(drugs: list[Drug], foods: list[str] | None = None) -> list[Interaction]:
    return _get_default_engine().check_interactions(drugs, foods)


def explain(interactions: list[Interaction]) -> list[Interaction]:
    return _get_default_engine().explain(interactions)


def health_check() -> dict[str, Any]:
    return _get_default_engine().health_check()
