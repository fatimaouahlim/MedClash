"""Client for retrieving safety sections from OpenFDA drug labels."""

import os
import re
import time
from typing import Any, Literal

import requests


ResultStatus = Literal["success", "not_found", "partial", "error"]


class _OpenFDAFailure(Exception):
    """Internal, classified failure used to build public error responses."""

    def __init__(
        self,
        code: str,
        message: str,
        diagnostic: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.diagnostic = diagnostic or {}


class OpenFDAService:
    """Search OpenFDA labels and extract their original safety-section text.

    Public methods return dictionaries with a ``status`` field. Missing label
    sections are represented by empty lists and never imply absence of risk.
    """

    BASE_URL = "https://api.fda.gov/drug/label.json"
    SOURCE = {"name": "openFDA drug labeling", "url": BASE_URL}
    DEFAULT_TIMEOUT = 10.0
    DEFAULT_MAX_RESULTS = 10
    MAX_RESULTS_LIMIT = 1000
    CACHE_TTL_SECONDS = 86400
    MAX_EXCERPT_LENGTH = 400

    INGREDIENT_SYNONYMS: dict[str, tuple[str, ...]] = {
        "aspirin": ("acetylsalicylic acid", "asa"),
        "acetylsalicylic acid": ("aspirin", "asa"),
        "acetaminophen": ("paracetamol", "apap"),
        "paracetamol": ("acetaminophen", "apap"),
        "codeine": ("codeine phosphate", "codeine sulfate"),
        "codeine phosphate": ("codeine",),
        "warfarin": ("warfarin sodium",),
        "diphenhydramine": ("diphenhydramine hydrochloride", "diphenhydramine hcl"),
    }

    INGREDIENT_CLASS_TERMS: dict[str, tuple[str, ...]] = {
        "ibuprofen": (
            "nsaid",
            "nsaids",
            "nonsteroidal anti-inflammatory",
            "nonsteroidal anti-inflammatory drug",
            "nonsteroidal anti-inflammatory drugs",
        ),
        "naproxen": (
            "nsaid",
            "nsaids",
            "nonsteroidal anti-inflammatory",
            "nonsteroidal anti-inflammatory drug",
            "nonsteroidal anti-inflammatory drugs",
        ),
        "diclofenac": (
            "nsaid",
            "nsaids",
            "nonsteroidal anti-inflammatory",
            "nonsteroidal anti-inflammatory drug",
            "nonsteroidal anti-inflammatory drugs",
        ),
        "ketoprofen": (
            "nsaid",
            "nsaids",
            "nonsteroidal anti-inflammatory",
        ),
        "meloxicam": (
            "nsaid",
            "nsaids",
            "nonsteroidal anti-inflammatory",
        ),
        "celecoxib": (
            "nsaid",
            "nsaids",
            "nonsteroidal anti-inflammatory",
        ),
        "indomethacin": (
            "nsaid",
            "nsaids",
            "nonsteroidal anti-inflammatory",
        ),
        "ketorolac": (
            "nsaid",
            "nsaids",
            "nonsteroidal anti-inflammatory",
        ),
        "piroxicam": (
            "nsaid",
            "nsaids",
            "nonsteroidal anti-inflammatory",
        ),
        "aspirin": ("salicylate", "salicylates"),
        "codeine": (
            "opioid",
            "opioids",
            "opioid analgesic",
            "opioid analgesics",
            "narcotic",
            "narcotics",
            "cns depressant",
            "cns depressants",
            "central nervous system depressant",
            "central nervous system depressants",
        ),
        "codeine phosphate": (
            "opioid",
            "opioids",
            "opioid analgesic",
            "opioid analgesics",
            "narcotic",
            "narcotics",
            "cns depressant",
            "cns depressants",
            "central nervous system depressant",
            "central nervous system depressants",
        ),
        "diphenhydramine": (
            "antihistamine",
            "antihistamines",
            "sedating antihistamine",
            "cns depressant",
            "cns depressants",
            "central nervous system depressant",
            "central nervous system depressants",
            "sedative",
            "sedatives",
        ),
        "doxylamine": (
            "antihistamine",
            "antihistamines",
            "cns depressant",
            "cns depressants",
            "central nervous system depressant",
            "central nervous system depressants",
        ),
        "chlorpheniramine": (
            "antihistamine",
            "antihistamines",
            "cns depressant",
            "cns depressants",
            "central nervous system depressant",
            "central nervous system depressants",
        ),
        "promethazine": (
            "antihistamine",
            "antihistamines",
            "cns depressant",
            "cns depressants",
            "central nervous system depressant",
            "central nervous system depressants",
        ),
        "hydroxyzine": (
            "antihistamine",
            "antihistamines",
            "cns depressant",
            "cns depressants",
            "central nervous system depressant",
            "central nervous system depressants",
        ),
        "warfarin": ("anticoagulant", "anticoagulants", "vitamin k antagonist"),
        "famotidine": ("h2 blocker", "h2 receptor antagonist"),
    }

    SALT_SUFFIXES = (
        "phosphate",
        "hydrochloride",
        "hcl",
        "sodium",
        "potassium",
        "maleate",
        "tartrate",
        "sulfate",
        "besylate",
        "citrate",
        "succinate",
        "fumarate",
        "mesylate",
        "acetate",
        "bromide",
        "chloride",
    )

    WARNING_FIELDS = (
        "warnings",
        "warnings_and_cautions",
        "boxed_warning",
        "contraindications",
        "precautions",
    )
    INTERACTION_FIELDS = (
        "drug_interactions",
        "drug_and_or_laboratory_test_interactions",
        "food_interactions",
    )
    PAIR_EVIDENCE_FIELDS = (
        *INTERACTION_FIELDS,
        "warnings",
        "warnings_and_cautions",
        "boxed_warning",
        "contraindications",
        "precautions",
        "clinical_pharmacology",
    )
    INFORMATION_FIELDS = WARNING_FIELDS + INTERACTION_FIELDS
    INTERACTION_SIGNALS = (
        "avoid",
        "bleeding",
        "benefit",
        "coadministration",
        "co-administration",
        "combined",
        "combination",
        "concomitant",
        "concurrent",
        "contraindicated",
        "decrease",
        "do not use",
        "enhance",
        "gastrointestinal",
        "gi events",
        "hemorrhage",
        "hypotension",
        "increase",
        "inhibit",
        "interact",
        "may alter",
        "may decrease",
        "may increase",
        "monitor",
        "potentiate",
        "reduce",
        "respiratory depression",
        "risk",
        "sedation",
        "serotonin",
        "toxicity",
        "ulcer",
        "when administered with",
        "when used with",
    )

    NON_INTERACTION_PATTERNS = (
        "allergic",
        "allergy",
        "anaphylact",
        "asthma",
        "available in this product",
        "active ingredient",
        "brand name",
        "contains ",
        "dosage and administration",
        "each tablet contains",
        "for the relief of",
        "hypersensitivity",
        "inactive ingredient",
        "indicated for",
        "maximum daily dose",
        "temporarily relieves",
        "this product contains",
        "urticaria",
        "usual adult dose",
    )

    def __init__(
        self,
        timeout: float = DEFAULT_TIMEOUT,
        max_results: int = DEFAULT_MAX_RESULTS,
    ) -> None:
        """Create a client with configurable timeout and result limit."""
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero.")
        if (
            not isinstance(max_results, int)
            or isinstance(max_results, bool)
            or not 1 <= max_results <= self.MAX_RESULTS_LIMIT
        ):
            raise ValueError(
                f"max_results must be between 1 and {self.MAX_RESULTS_LIMIT}."
            )
        self.timeout = timeout
        self.max_results = max_results
        self._cache: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}

    def search_drug_label(
        self,
        drug_name: str,
        *,
        query_type: str = "name",
        target_terms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Return matching labels and a status without collapsing products.

        Searches both harmonized brand and generic names, or a targeted
        generic-ingredient + drug_interactions query when ``target_terms`` are
        supplied. The API's 1,000 result maximum is enforced; ``partial``
        indicates a truncated result.
        """
        display_name = self._display_name(drug_name)
        try:
            name = self._validate_drug_name(drug_name)
            payload = self._request_labels(
                name,
                query_type=query_type,
                target_terms=target_terms,
            )
        except _OpenFDAFailure as exc:
            return self._error_result(display_name, exc)

        records = payload["results"]
        if not records:
            return {
                "drug_name": name,
                "results": [],
                "source": self.SOURCE.copy(),
                "status": "not_found",
                "diagnostic": payload["diagnostic"],
            }

        total = payload["total"]
        status: ResultStatus = (
            "partial" if total is not None and total > len(records) else "success"
        )
        return {
            "drug_name": name,
            "results": records,
            "total": total,
            "source": self.SOURCE.copy(),
            "status": status,
            "diagnostic": payload["diagnostic"],
        }

    def get_drug_warnings(self, drug_name: str) -> dict[str, Any]:
        """Extract available warning sections, preserving their original text."""
        search = self.search_drug_label(drug_name)
        sections = self._empty_sections(self.WARNING_FIELDS)
        result: dict[str, Any] = {
            "drug_name": search["drug_name"],
            "warnings": sections,
            "available_sections": [],
            "source": self.SOURCE.copy(),
            "status": search["status"],
        }
        self._copy_error(search, result)
        if search["status"] in ("error", "not_found"):
            return result

        records = search["results"]
        for record in records:
            for field in self.WARNING_FIELDS:
                sections[field].extend(self._section_text(record, field))
        available = [
            field for field, texts in sections.items() if texts
        ]
        result["available_sections"] = available
        if search["status"] == "partial" or len(available) < len(self.WARNING_FIELDS):
            result["status"] = "partial"
        return result

    def get_drug_interactions(self, drug_name: str) -> dict[str, Any]:
        """Extract label interaction text with its section and label provenance."""
        search = self.search_drug_label(drug_name)
        interactions: dict[str, list[dict[str, Any]]] = {
            field: [] for field in self.INTERACTION_FIELDS
        }
        result: dict[str, Any] = {
            "drug_name": search["drug_name"],
            "interactions": interactions,
            "available_sections": [],
            "source": self.SOURCE.copy(),
            "status": search["status"],
            "search_status": search["status"],
        }
        self._copy_error(search, result)
        if search["status"] in ("error", "not_found"):
            return result

        records = search["results"]
        for record in records:
            for field in self.INTERACTION_FIELDS:
                for text in self._section_text(record, field):
                    interaction: dict[str, Any] = {
                        "text": text,
                        "source": {
                            **self.SOURCE,
                            "section": field,
                        },
                    }
                    for metadata_key in ("id", "set_id", "version", "effective_time"):
                        metadata_value = record.get(metadata_key)
                        if isinstance(metadata_value, str) and metadata_value:
                            interaction["source"][metadata_key] = metadata_value
                    interactions[field].append(interaction)

        available = [
            field for field, entries in interactions.items() if entries
        ]
        result["available_sections"] = available
        if search["status"] == "partial" or len(available) < len(self.INTERACTION_FIELDS):
            result["status"] = "partial"
        return result

    def find_pair_evidence(
        self,
        drug_name: str,
        active_ingredient: str,
        other_active_ingredient: str,
    ) -> dict[str, Any]:
        """Return only explicit, pair-specific interaction text from labels."""
        try:
            normalized_active = self._validate_ingredient(active_ingredient)
            normalized_other = self._validate_ingredient(other_active_ingredient)
        except _OpenFDAFailure as exc:
            return self._error_result(
                self._display_name(drug_name),
                exc,
            )

        target_terms = self._expand_ingredient_terms(normalized_other)
        search = self.search_drug_label(
            normalized_active,
            query_type="generic_ingredient",
            target_terms=target_terms,
        )
        result: dict[str, Any] = {
            "drug_name": search["drug_name"],
            "active_ingredient": normalized_active,
            "other_active_ingredient": normalized_other,
            "evidence": [],
            "discarded": [],
            "source": self.SOURCE.copy(),
            "status": search["status"],
            "search_status": search["status"],
            "product": search["drug_name"],
            "diagnostic": search.get("diagnostic", {}),
        }
        self._copy_error(search, result)
        if search["status"] in ("error", "not_found"):
            return result

        seen_evidence: set[tuple[str, str, str]] = set()
        other_direct_names = self._direct_ingredient_names(normalized_other)
        active_terms = self._expand_ingredient_terms(normalized_active)
        ordered_records = sorted(
            search["results"],
            key=lambda rec: 0 if self._is_single_ingredient_record(rec) else 1,
        )
        for record in ordered_records:
            rec_id = str(record.get("set_id") or record.get("id") or "inconnu")
            rec_product = self._record_product(record, search["drug_name"])
            if self._record_contains_ingredient(record, other_direct_names):
                result["discarded"].append(
                    {
                        "reason": "self_ingredient_excluded",
                        "set_id": rec_id,
                        "product": rec_product,
                        "section": "openfda",
                        "attributed_ingredients": [normalized_active, normalized_other],
                        "excerpt": f"Label lists {normalized_other} as an active ingredient.",
                    }
                )
                continue
            is_single = self._is_single_ingredient_record(record)
            record_ingredients = self._record_active_ingredients(record)
            for field in self.PAIR_EVIDENCE_FIELDS:
                for text in self._section_text(record, field):
                    if not isinstance(text, str) or not text.strip():
                        continue
                    excerpt, discard_reason = self._extract_pair_excerpt_with_reason(
                        text,
                        normalized_active,
                        normalized_other,
                        active_terms,
                        target_terms,
                        other_direct_names,
                        is_single_ingredient=is_single,
                        record_ingredients=record_ingredients,
                        record_product=rec_product,
                    )
                    if not excerpt:
                        if discard_reason:
                            result["discarded"].append(
                                {
                                    "reason": discard_reason,
                                    "set_id": rec_id,
                                    "product": rec_product,
                                    "section": field,
                                    "attributed_ingredients": [normalized_active, normalized_other],
                                    "excerpt": self._truncate_excerpt(" ".join(text.split()), self.MAX_EXCERPT_LENGTH),
                                }
                            )
                        continue
                    source = {
                        **self.SOURCE,
                        "section": field,
                    }
                    for metadata_key in (
                        "id",
                        "set_id",
                        "version",
                        "effective_time",
                    ):
                        metadata_value = record.get(metadata_key)
                        if isinstance(metadata_value, str) and metadata_value:
                            source[metadata_key] = metadata_value
                    dedup_key = (
                        str(source.get("set_id") or source.get("id") or ""),
                        field,
                        excerpt,
                    )
                    if dedup_key in seen_evidence:
                        continue
                    seen_evidence.add(dedup_key)
                    result["evidence"].append(
                        {
                            "text": excerpt,
                            "source": source,
                            "active_ingredient": normalized_active,
                            "other_active_ingredient": normalized_other,
                            "attributed_ingredients": [normalized_active, normalized_other],
                            "product": rec_product,
                        }
                    )
        result["diagnostic"] = {
            **result["diagnostic"],
            "active_ingredient": normalized_active,
            "other_active_ingredient": normalized_other,
            "query_type": "generic_ingredient",
            "drug_interactions_present": any(
                bool(record.get("drug_interactions"))
                for record in search["results"]
                if isinstance(record, dict)
            ),
            "evidence_count": len(result["evidence"]),
        }
        if result["evidence"] and result["search_status"] == "success":
            result["status"] = "success"
        return result

    def get_drug_information(self, drug_name: str) -> dict[str, Any]:
        """Gather useful label fields while preserving source and uncertainty."""
        search = self.search_drug_label(drug_name)
        warnings = self._empty_sections(self.WARNING_FIELDS[:3])
        contraindications: list[str] = []
        precautions: list[str] = []
        interactions: dict[str, list[dict[str, Any]]] = {
            "drug_interactions": [],
            "food_interactions": [],
        }
        result: dict[str, Any] = {
            "drug_name": search["drug_name"],
            "brand_name": [],
            "generic_name": [],
            "manufacturer": [],
            "warnings": warnings,
            "contraindications": contraindications,
            "precautions": precautions,
            "drug_interactions": interactions["drug_interactions"],
            "food_interactions": interactions["food_interactions"],
            "source": self.SOURCE.copy(),
            "status": search["status"],
        }
        self._copy_error(search, result)
        if search["status"] in ("error", "not_found"):
            return result

        records = search["results"]
        for record in records:
            openfda = record.get("openfda")
            if isinstance(openfda, dict):
                result["brand_name"].extend(
                    self._text_values(openfda.get("brand_name"))
                )
                result["generic_name"].extend(
                    self._text_values(openfda.get("generic_name"))
                )
                result["manufacturer"].extend(
                    self._text_values(openfda.get("manufacturer_name"))
                )

            for field in warnings:
                warnings[field].extend(self._section_text(record, field))
            contraindications.extend(self._section_text(record, "contraindications"))
            precautions.extend(self._section_text(record, "precautions"))
            for field in interactions:
                for text in self._section_text(record, field):
                    interaction: dict[str, Any] = {
                        "text": text,
                        "source": {**self.SOURCE, "section": field},
                    }
                    for metadata_key in ("id", "set_id", "version", "effective_time"):
                        metadata_value = record.get(metadata_key)
                        if isinstance(metadata_value, str) and metadata_value:
                            interaction["source"][metadata_key] = metadata_value
                    interactions[field].append(interaction)

        complete = all(
            self._section_text(record, field)
            for record in records
            for field in self.INFORMATION_FIELDS
        )
        if search["status"] == "partial" or not complete:
            result["status"] = "partial"
        return result

    def _request_labels(
        self,
        drug_name: str,
        *,
        query_type: str = "name",
        target_terms: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fetch, validate, and summarize the OpenFDA label response."""
        escaped_name = self._escape_search_term(drug_name)
        if query_type == "generic_ingredient" and target_terms:
            interaction_clauses = " ".join(
                f'drug_interactions:"{self._escape_search_term(term)}"'
                for term in target_terms
            )
            if len(target_terms) == 1:
                search_expression = (
                    f'openfda.generic_name:"{escaped_name}" '
                    f'AND {interaction_clauses}'
                )
            else:
                search_expression = (
                    f'openfda.generic_name:"{escaped_name}" '
                    f'AND ({interaction_clauses})'
                )
        else:
            search_expression = (
                f'openfda.brand_name:"{escaped_name}" '
                f'openfda.generic_name:"{escaped_name}"'
            )

        cache_key = (search_expression, self.max_results)
        cached = self._cache.get(cache_key)
        if cached is not None:
            cached_at, cached_payload = cached
            if time.monotonic() - cached_at < self.CACHE_TTL_SECONDS:
                return cached_payload
            self._cache.pop(cache_key, None)

        diagnostic: dict[str, Any] = {
            "active_ingredient": drug_name,
            "query_type": query_type,
            "http_status": None,
            "result_count": 0,
            "drug_interactions_present": False,
            "parsing_error": None,
        }
        api_key = os.getenv("OPENFDA_API_KEY", "").strip()
        page_size = min(self.max_results, 100)
        records: list[dict[str, Any]] = []
        total: int | None = None
        skip = 0
        response: requests.Response | None = None

        while len(records) < self.max_results:
            params: dict[str, Any] = {
                "search": search_expression,
                "limit": min(page_size, self.max_results - len(records)),
            }
            if skip > 0:
                params["skip"] = skip
            if api_key:
                params["api_key"] = api_key
            try:
                response = requests.get(
                    self.BASE_URL,
                    params=params,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                diagnostic["parsing_error"] = type(exc).__name__
                raise _OpenFDAFailure(
                    "network_error",
                    "Could not connect to the OpenFDA API.",
                    diagnostic,
                ) from exc
            diagnostic["http_status"] = response.status_code

            if response.status_code == 429:
                message = "OpenFDA rate limit exceeded; retry later."
                retry_after = response.headers.get("Retry-After")
                if isinstance(retry_after, str) and retry_after:
                    message = f"{message} Retry-After: {retry_after}."
                raise _OpenFDAFailure("rate_limited", message, diagnostic)

            if response.status_code == 404:
                try:
                    payload = self._decode_json(response)
                except _OpenFDAFailure as exc:
                    diagnostic["parsing_error"] = exc.code
                    raise _OpenFDAFailure(
                        exc.code,
                        str(exc),
                        diagnostic,
                    ) from exc
                error = payload.get("error") if isinstance(payload, dict) else None
                if isinstance(error, dict) and error.get("code") == "NOT_FOUND":
                    if not records:
                        not_found_result = {
                            "results": [],
                            "total": 0,
                            "diagnostic": diagnostic,
                        }
                        self._cache[cache_key] = (time.monotonic(), not_found_result)
                        return not_found_result
                    break
                raise _OpenFDAFailure(
                    "http_error",
                    "OpenFDA returned HTTP 404 for the label search.",
                    diagnostic,
                )

            if response.status_code >= 400:
                try:
                    response.raise_for_status()
                except requests.HTTPError as exc:
                    raise _OpenFDAFailure(
                        "http_error",
                        f"OpenFDA returned HTTP {response.status_code}.",
                        diagnostic,
                    ) from exc
                raise _OpenFDAFailure(
                    "http_error",
                    f"OpenFDA returned HTTP {response.status_code}.",
                    diagnostic,
                )

            try:
                payload = self._decode_json(response)
            except _OpenFDAFailure as exc:
                diagnostic["parsing_error"] = exc.code
                raise _OpenFDAFailure(
                    exc.code,
                    str(exc),
                    diagnostic,
                ) from exc
            if not isinstance(payload, dict):
                raise _OpenFDAFailure(
                    "invalid_response",
                    "OpenFDA returned an unexpected JSON response.",
                    diagnostic,
                )
            page_records = payload.get("results")
            if not isinstance(page_records, list) or any(
                not isinstance(record, dict) for record in page_records
            ):
                raise _OpenFDAFailure(
                    "invalid_response",
                    "OpenFDA returned invalid label results.",
                    diagnostic,
                )

            meta = payload.get("meta")
            if isinstance(meta, dict):
                result_meta = meta.get("results")
                if isinstance(result_meta, dict):
                    reported_total = result_meta.get("total")
                    if isinstance(reported_total, int) and not isinstance(
                        reported_total, bool
                    ):
                        total = reported_total

            records.extend(page_records)
            if not page_records or total is None or len(records) >= total:
                break
            skip += len(page_records)

        if total is None:
            total = len(records)
        diagnostic["result_count"] = len(records)
        diagnostic["drug_interactions_present"] = any(
            bool(record.get("drug_interactions"))
            for record in records
            if isinstance(record, dict)
        )
        result_payload = {
            "results": records,
            "total": total,
            "diagnostic": diagnostic,
        }
        self._cache[cache_key] = (time.monotonic(), result_payload)
        return result_payload

    @staticmethod
    def _decode_json(response: requests.Response) -> Any:
        """Decode JSON or convert decoding failures into a classified error."""
        try:
            return response.json()
        except ValueError as exc:
            raise _OpenFDAFailure(
                "invalid_response", "OpenFDA returned invalid JSON."
            ) from exc

    @staticmethod
    def _validate_drug_name(drug_name: str) -> str:
        """Strip and validate a non-empty search name."""
        if not isinstance(drug_name, str) or not drug_name.strip():
            raise _OpenFDAFailure(
                "invalid_input", "The medication name must not be empty."
            )
        return drug_name.strip()

    @staticmethod
    def _validate_ingredient(ingredient: str) -> str:
        """Validate and normalize an active ingredient for exact text matching."""
        if not isinstance(ingredient, str) or not ingredient.strip():
            raise _OpenFDAFailure(
                "invalid_input",
                "The active ingredient must not be empty.",
            )
        return " ".join(ingredient.strip().casefold().split())

    @classmethod
    def _direct_ingredient_names(cls, ingredient: str) -> list[str]:
        """Return direct names/synonyms (without broad classes) for self-ingredient exclusion."""
        names = [ingredient]
        base = cls._strip_salt(ingredient)
        if base != ingredient:
            names.append(base)
        for key in (ingredient, base):
            for syn in cls.INGREDIENT_SYNONYMS.get(key, ()):
                if syn not in names:
                    names.append(syn)
        return names

    @classmethod
    def _record_contains_ingredient(
        cls,
        record: dict[str, Any],
        direct_names: list[str],
    ) -> bool:
        """Return True if the label itself lists the partner ingredient as an active ingredient."""
        candidates: list[str] = []
        openfda = record.get("openfda")
        if isinstance(openfda, dict):
            candidates.extend(cls._text_values(openfda.get("generic_name")))
            candidates.extend(cls._text_values(openfda.get("substance_name")))
        candidates.extend(cls._text_values(record.get("active_ingredient")))
        for text in candidates:
            lowered = text.casefold()
            if any(cls._contains_term(lowered, name) for name in direct_names):
                return True
        return False

    @classmethod
    def _is_single_ingredient_record(cls, record: dict[str, Any]) -> bool:
        """Prefer single-ingredient labels over combination-product labels."""
        openfda = record.get("openfda")
        if not isinstance(openfda, dict):
            return False
        generics = cls._text_values(openfda.get("generic_name"))
        substances = cls._text_values(openfda.get("substance_name"))
        names = substances or generics
        if not names or len(names) > 1:
            return False
        name = names[0].casefold()
        return " and " not in name and "/" not in name and "," not in name

    @classmethod
    def _strip_salt(cls, ingredient: str) -> str:
        """Return base ingredient name without trailing salt words."""
        parts = ingredient.split()
        while len(parts) > 1 and parts[-1] in cls.SALT_SUFFIXES:
            parts.pop()
        return " ".join(parts)

    @classmethod
    def _expand_ingredient_terms(cls, ingredient: str) -> list[str]:
        """Return ingredient plus known synonyms and pharmacological class terms."""
        terms: list[str] = [ingredient]
        base = cls._strip_salt(ingredient)
        if base != ingredient:
            terms.append(base)
        for key in (ingredient, base):
            for synonym in cls.INGREDIENT_SYNONYMS.get(key, ()):
                if synonym not in terms:
                    terms.append(synonym)
            for class_term in cls.INGREDIENT_CLASS_TERMS.get(key, ()):
                if class_term not in terms:
                    terms.append(class_term)
        return terms

    @classmethod
    def _record_active_ingredients(cls, record: dict[str, Any]) -> list[str]:
        """Extract normalized active ingredient strings from a label record."""
        raw: list[str] = []
        openfda = record.get("openfda")
        if isinstance(openfda, dict):
            raw.extend(cls._text_values(openfda.get("substance_name")))
            raw.extend(cls._text_values(openfda.get("generic_name")))
        raw.extend(cls._text_values(record.get("active_ingredient")))
        parts: list[str] = []
        for item in raw:
            for piece in re.split(r"\band\b|/|,|;", item.casefold()):
                cleaned = " ".join(piece.split())
                if cleaned and cleaned not in parts:
                    parts.append(cleaned)
        return parts

    @classmethod
    def _extract_pair_excerpt_with_reason(
        cls,
        text: str,
        active_ingredient: str,
        other_active_ingredient: str,
        active_terms: list[str],
        other_terms: list[str],
        other_direct_names: list[str],
        *,
        is_single_ingredient: bool,
        record_ingredients: list[str],
        record_product: str,
    ) -> tuple[str, str | None]:
        """Extract interaction-relevant sentences with strict combination-label attribution."""
        cleaned_text = " ".join(text.split())
        if not cleaned_text:
            return "", None

        sentences = re.split(r"(?<=[.!?])\s+|\n+", cleaned_text)
        matching_sentences: list[str] = []
        last_reason: str | None = None
        sibling_ingredients = [
            ing
            for ing in record_ingredients
            if not cls._contains_term(ing, active_ingredient)
            and cls._strip_salt(ing) != cls._strip_salt(active_ingredient)
        ]

        for sentence in sentences:
            candidate = sentence.strip()
            if not candidate:
                continue
            lowered = candidate.casefold()
            has_other = any(cls._contains_term(lowered, term) for term in other_terms)
            if not has_other:
                continue
            if not any(signal in lowered for signal in cls.INTERACTION_SIGNALS):
                continue
            if cls._is_non_interaction_mention(lowered):
                last_reason = "non_interaction_boilerplate"
                continue

            if not is_single_ingredient:
                # Combination label: sentence MUST mention BOTH A (or A's class) AND B (or B's class)
                has_active = any(cls._contains_term(lowered, term) for term in active_terms)
                if not has_active:
                    last_reason = "combination_label_missing_active_ingredient"
                    continue
                # Reject sentences that only name A as part of the whole product (e.g. "ibuprofen and famotidine")
                if any(
                    f"{active_ingredient} and {sib}" in lowered
                    or f"{sib} and {active_ingredient}" in lowered
                    or f"{active_ingredient}/{sib}" in lowered
                    or f"{sib}/{active_ingredient}" in lowered
                    for sib in sibling_ingredients
                ):
                    # Unless active_ingredient's class or active_ingredient is separately discussed
                    active_base = cls._strip_salt(active_ingredient)
                    if not any(
                        cls._contains_term(lowered, cls_term)
                        for cls_term in cls.INGREDIENT_CLASS_TERMS.get(active_base, ())
                    ):
                        last_reason = "combination_product_whole_mention"
                        continue
                # Reject if B is only matched via a class term that also matches a sibling ingredient C on this label
                has_direct_other = any(
                    cls._contains_term(lowered, name) for name in other_direct_names
                )
                if not has_direct_other and sibling_ingredients:
                    other_class_terms = set(other_terms) - set(other_direct_names)
                    if any(
                        any(
                            cls._contains_term(sib, cls_term)
                            or cls_term in cls._expand_ingredient_terms(cls._strip_salt(sib))
                            for cls_term in other_class_terms
                        )
                        for sib in sibling_ingredients
                    ):
                        last_reason = "combination_class_sibling_conflict"
                        continue

            matching_sentences.append(candidate)

        if not matching_sentences:
            return "", last_reason

        combined = " ".join(matching_sentences)
        if len(combined) <= cls.MAX_EXCERPT_LENGTH:
            return combined, None
        selected: list[str] = []
        total_len = 0
        for sent in matching_sentences:
            extra = len(sent) + (1 if selected else 0)
            if total_len + extra <= cls.MAX_EXCERPT_LENGTH:
                selected.append(sent)
                total_len += extra
            else:
                break
        if selected:
            return " ".join(selected), None
        return cls._truncate_excerpt(matching_sentences[0], cls.MAX_EXCERPT_LENGTH), None

    @classmethod
    def _extract_pair_excerpt(
        cls,
        text: str,
        active_ingredient: str,
        other_active_ingredient: str,
        other_terms: list[str],
    ) -> str:
        """Backward-compatible wrapper for single-ingredient excerpt extraction."""
        active_terms = cls._expand_ingredient_terms(active_ingredient)
        other_direct = cls._direct_ingredient_names(other_active_ingredient)
        excerpt, _ = cls._extract_pair_excerpt_with_reason(
            text,
            active_ingredient,
            other_active_ingredient,
            active_terms,
            other_terms,
            other_direct,
            is_single_ingredient=True,
            record_ingredients=[],
            record_product=active_ingredient,
        )
        return excerpt

    @classmethod
    def _is_non_interaction_mention(cls, lowered_sentence: str) -> bool:
        """Reject hypersensitivity/allergy or brand-list boilerplate without interaction."""
        has_non_interaction = any(
            pattern in lowered_sentence for pattern in cls.NON_INTERACTION_PATTERNS
        )
        if not has_non_interaction:
            return False
        strong_interaction = (
            "concomitant",
            "concurrent",
            "coadministration",
            "co-administration",
            "interact",
            "gi events",
            "gastrointestinal",
            "bleeding",
            "decrease this benefit",
            "may decrease",
            "may increase",
        )
        return not any(token in lowered_sentence for token in strong_interaction)

    @staticmethod
    def _truncate_excerpt(text: str, max_length: int) -> str:
        """Truncate text cleanly to at most max_length characters."""
        if len(text) <= max_length:
            return text
        if max_length <= 3:
            return text[:max_length]
        cut = text[: max_length - 3].rsplit(" ", 1)[0].rstrip(" ,;:")
        if not cut:
            cut = text[: max_length - 3]
        return f"{cut}..."

    @staticmethod
    def _contains_term(text: str, term: str) -> bool:
        """Match a complete ingredient term without substring false positives."""
        return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None

    @staticmethod
    def _display_name(drug_name: str) -> str:
        """Return a safe display value for both valid and invalid input."""
        return drug_name.strip() if isinstance(drug_name, str) else ""

    @staticmethod
    def _escape_search_term(value: str) -> str:
        """Escape Lucene query syntax characters inside a quoted phrase."""
        special_characters = set('+-&|!(){}[]^"~*?:\\/')
        return "".join(
            f"\\{character}" if character in special_characters else character
            for character in value
        )

    @staticmethod
    def _text_values(value: Any) -> list[str]:
        """Return original non-empty strings from an OpenFDA text field."""
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, list):
            return [
                item
                for item in value
                if isinstance(item, str) and item.strip()
            ]
        return []

    @classmethod
    def _section_text(cls, record: dict[str, Any], field: str) -> list[str]:
        """Return original text for one optional label section."""
        return cls._text_values(record.get(field))

    @classmethod
    def _record_product(cls, record: dict[str, Any], fallback: str) -> str:
        """Return a label product name without inferring one from the query."""
        openfda = record.get("openfda")
        if isinstance(openfda, dict):
            generic_names = cls._text_values(openfda.get("generic_name"))
            if generic_names:
                return generic_names[0]
            brand_names = cls._text_values(openfda.get("brand_name"))
            if brand_names:
                return brand_names[0]
        return fallback

    @staticmethod
    def _empty_sections(fields: tuple[str, ...]) -> dict[str, list[str]]:
        """Create a documented empty value for each requested label section."""
        return {field: [] for field in fields}

    @staticmethod
    def _error_result(drug_name: str, error: _OpenFDAFailure) -> dict[str, Any]:
        """Build a common error response without leaking request exceptions."""
        return {
            "drug_name": drug_name,
            "results": [],
            "source": OpenFDAService.SOURCE.copy(),
            "status": "error",
            "error": {"code": error.code, "message": str(error)},
            "diagnostic": error.diagnostic,
        }

    @staticmethod
    def _copy_error(
        search_result: dict[str, Any], output: dict[str, Any]
    ) -> None:
        """Propagate a search error into a section-extraction response."""
        if "error" in search_result:
            output["error"] = search_result["error"]
