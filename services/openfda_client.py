"""OpenFDA drug label client for safety sections and verifiable label metadata."""

from __future__ import annotations

import logging
import re
import time
from typing import Any
from urllib.parse import quote_plus

import requests

from services.cache import CloudCache, TTL_OPENFDA_DAYS
from services.config import CloudConfig, get_config
from services.drug_classes import get_direct_synonyms, normalize_for_match
from services.network_checker import NetworkChecker

logger = logging.getLogger(__name__)

OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"

SAFETY_SECTIONS: tuple[str, ...] = (
    "drug_interactions",
    "contraindications",
    "warnings",
    "warnings_and_cautions",
    "boxed_warning",
    "precautions",
    "clinical_pharmacology",
    "food_interactions",
    "drug_and_or_laboratory_test_interactions",
)

_PHARM_CLASS_TAG_RE = re.compile(r"\s*\[(?:EPC|MOA|PE|CS)\]\s*$", re.IGNORECASE)


class OpenFDAClient:
    """Fetch safety sections and verifiable metadata from OpenFDA drug labels."""

    DEFAULT_LIMIT = 15
    DEFAULT_MAX_LABELS = 30
    DEFAULT_MAX_PAGES = 3

    def __init__(
        self,
        *,
        config: CloudConfig | None = None,
        cache: CloudCache | None = None,
        network_checker: NetworkChecker | None = None,
        session: requests.Session | None = None,
        limit: int = DEFAULT_LIMIT,
        max_labels: int = DEFAULT_MAX_LABELS,
        max_pages: int = DEFAULT_MAX_PAGES,
    ) -> None:
        self.config = config or get_config()
        self.cache = cache or CloudCache()
        self.network_checker = network_checker or NetworkChecker()
        self.session = session or requests.Session()
        self.limit = max(1, min(int(limit), 100))
        self.max_labels = max(1, int(max_labels))
        self.max_pages = max(1, int(max_pages))
        self.last_error: dict[str, Any] | None = None

    @staticmethod
    def _clean_text_list(raw: Any) -> list[str]:
        if isinstance(raw, str):
            s = raw.strip()
            return [s] if s else []
        if isinstance(raw, list):
            return [str(item).strip() for item in raw if isinstance(item, str) and item.strip()]
        return []

    @staticmethod
    def _extract_pharm_classes(openfda_meta: dict[str, Any]) -> list[str]:
        classes: list[str] = []
        seen: set[str] = set()
        for key in ("pharm_class_epc", "pharm_class_moa", "pharm_class_pe", "pharm_class_cs"):
            raw_vals = openfda_meta.get(key) or []
            if isinstance(raw_vals, str):
                raw_vals = [raw_vals]
            if not isinstance(raw_vals, list):
                continue
            for val in raw_vals:
                if not isinstance(val, str):
                    continue
                cleaned = _PHARM_CLASS_TAG_RE.sub("", val).strip()
                norm = normalize_for_match(cleaned)
                if norm and norm not in seen:
                    seen.add(norm)
                    classes.append(norm)
        return classes

    @staticmethod
    def _is_single_ingredient(openfda_meta: dict[str, Any]) -> bool:
        substances = OpenFDAClient._clean_text_list(openfda_meta.get("substance_name"))
        generics = OpenFDAClient._clean_text_list(openfda_meta.get("generic_name"))
        names = substances or generics
        if not names or len(names) > 1:
            return False
        lowered = names[0].casefold()
        return " and " not in lowered and "/" not in lowered and "," not in lowered

    @staticmethod
    def _escape_query_term(term: str) -> str:
        special = set('+-&|!(){}[]^"~*?:\\/')
        return "".join(f"\\{ch}" if ch in special else ch for ch in term)

    def _parse_entry(self, entry: dict[str, Any], cleaned: str, query: str) -> dict[str, Any] | None:
        sections: dict[str, list[str]] = {}
        all_texts: list[str] = []
        for sec in SAFETY_SECTIONS:
            sec_texts = self._clean_text_list(entry.get(sec))
            if sec_texts:
                sections[sec] = sec_texts
                all_texts.extend(sec_texts)

        if not sections:
            return None

        openfda_meta = entry.get("openfda") if isinstance(entry.get("openfda"), dict) else {}
        label_id = str(entry.get("id") or "").strip()
        set_id = str(entry.get("set_id") or "").strip()
        brand_names = self._clean_text_list(openfda_meta.get("brand_name"))
        generic_names = self._clean_text_list(openfda_meta.get("generic_name"))
        substance_names = self._clean_text_list(openfda_meta.get("substance_name"))
        pharm_classes = self._extract_pharm_classes(openfda_meta)
        primary_section = "drug_interactions" if "drug_interactions" in sections else next(iter(sections))
        url = (
            f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={set_id}"
            if set_id
            else f"{OPENFDA_LABEL_URL}?search={quote_plus(query)}"
        )
        return {
            "label_id": label_id,
            "set_id": set_id,
            "brand_name": brand_names[0] if brand_names else "",
            "generic_name": generic_names[0] if generic_names else cleaned,
            "substance_names": substance_names,
            "pharm_classes": pharm_classes,
            "is_single_ingredient": self._is_single_ingredient(openfda_meta),
            "section": primary_section,
            "sections": sections,
            "texts": all_texts,
            "url": url,
            "provenance": "OpenFDA",
        }

    def search_labels(
        self,
        ingredient: str,
        *,
        synonyms: list[str] | None = None,
        max_labels: int | None = None,
    ) -> dict[str, Any]:
        """Search OpenFDA labels with pagination, synonym variants, and explicit error status."""
        cleaned = " ".join((ingredient or "").strip().lower().split())
        if not cleaned:
            return {"status": "not_found", "labels": [], "total": 0, "error": None}

        target_max = max(1, int(max_labels)) if max_labels is not None else self.max_labels
        extra_syns = [
            " ".join(s.strip().lower().split())
            for s in (synonyms or [])
            if isinstance(s, str) and s.strip()
        ]
        cache_key = f"openfda_labels_v3:{cleaned}"
        if not extra_syns and max_labels is None:
            cached = self.cache.get(cache_key)
            if isinstance(cached, list):
                valid_cached = [item for item in cached if isinstance(item, dict)]
                self.last_error = None
                return {
                    "status": "success" if valid_cached else "not_found",
                    "labels": valid_cached,
                    "total": len(valid_cached),
                    "error": None,
                }

        if not self.network_checker.is_online():
            err = {"code": "offline", "message": "Network offline."}
            self.last_error = err
            return {"status": "error", "labels": [], "total": 0, "error": err}

        search_terms: list[str] = [cleaned]
        for term in get_direct_synonyms(cleaned) + extra_syns:
            if term and term not in search_terms:
                search_terms.append(term)

        labels: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        reported_total = 0
        had_error: dict[str, Any] | None = None

        for term_idx, term in enumerate(search_terms):
            if term_idx > 0 and labels:
                break
            escaped = self._escape_query_term(term)
            search_queries = [
                f'openfda.generic_name:"{escaped}"',
                f'openfda.substance_name:"{escaped}"',
                f'openfda.brand_name:"{escaped}"',
            ]
            for query in search_queries:
                skip = 0
                for _page in range(self.max_pages):
                    params: dict[str, Any] = {
                        "search": query,
                        "limit": min(self.limit, max(1, target_max - len(labels))),
                    }
                    if skip > 0:
                        params["skip"] = skip
                    if self.config.OPENFDA_API_KEY:
                        params["api_key"] = self.config.OPENFDA_API_KEY

                    try:
                        resp = self.session.get(
                            OPENFDA_LABEL_URL,
                            params=params,
                            timeout=self.config.HTTP_TIMEOUT,
                        )
                        if resp.status_code == 404:
                            break
                        if resp.status_code == 429:
                            had_error = {
                                "code": "rate_limited",
                                "message": "OpenFDA rate limit exceeded (HTTP 429).",
                                "http_status": 429,
                            }
                            break
                        resp.raise_for_status()
                        payload = resp.json()
                    except (requests.RequestException, ValueError) as exc:
                        logger.warning("OpenFDA request failed for %s (%s): %s", cleaned, query, exc)
                        had_error = {
                            "code": "network_or_http_error",
                            "message": str(exc),
                        }
                        break

                    if not isinstance(payload, dict):
                        had_error = {"code": "invalid_response", "message": "Unexpected OpenFDA JSON."}
                        break

                    results = payload.get("results")
                    if not isinstance(results, list) or not results:
                        break

                    meta = payload.get("meta")
                    page_total: int | None = None
                    if isinstance(meta, dict) and isinstance(meta.get("results"), dict):
                        raw_total = meta["results"].get("total")
                        if isinstance(raw_total, int) and not isinstance(raw_total, bool):
                            page_total = raw_total
                            reported_total = max(reported_total, raw_total)

                    for entry in results:
                        if not isinstance(entry, dict):
                            continue
                        parsed = self._parse_entry(entry, cleaned, query)
                        if parsed is None:
                            continue
                        dedup_id = parsed["set_id"] or parsed["label_id"] or f"{parsed['generic_name']}:{len(labels)}"
                        if dedup_id in seen_keys:
                            continue
                        seen_keys.add(dedup_id)
                        labels.append(parsed)
                        if len(labels) >= target_max:
                            break

                    skip += len(results)
                    if (
                        len(labels) >= target_max
                        or page_total is None
                        or skip >= page_total
                    ):
                        break

                if had_error is not None:
                    break
                if labels and (reported_total <= len(labels) or len(labels) >= target_max):
                    break

            if had_error is not None and not labels:
                self.last_error = had_error
                return {"status": "error", "labels": [], "total": 0, "error": had_error}

        self.last_error = had_error
        if not labels:
            if had_error is None and not extra_syns and max_labels is None:
                self.cache.set(cache_key, [], TTL_OPENFDA_DAYS)
            return {
                "status": "error" if had_error else "not_found",
                "labels": [],
                "total": 0,
                "error": had_error,
            }

        if not extra_syns and max_labels is None:
            self.cache.set(cache_key, labels, TTL_OPENFDA_DAYS)

        is_partial = reported_total > len(labels) or had_error is not None
        return {
            "status": "partial" if is_partial else "success",
            "labels": labels,
            "total": max(reported_total, len(labels)),
            "error": had_error,
        }

    def get_interaction_labels(self, ingredient: str) -> list[dict[str, Any]]:
        """Return structured label records with safety section texts and FDA metadata."""
        res = self.search_labels(ingredient)
        return list(res.get("labels") or [])

    def get_interaction_text(self, ingredient: str) -> list[str]:
        """Return flattened safety section strings for ``ingredient``; 404 yields ``[]``."""
        labels = self.get_interaction_labels(ingredient)
        all_texts: list[str] = []
        for label in labels:
            for txt in label.get("texts") or []:
                if isinstance(txt, str) and txt:
                    all_texts.append(txt)
        return all_texts

    def health_check(self) -> dict[str, Any]:
        """Measure OpenFDA API latency."""
        if not self.network_checker.is_online():
            return {"status": "offline", "latency_ms": None}
        start = time.perf_counter()
        params: dict[str, Any] = {"search": 'openfda.generic_name:"warfarin"', "limit": 1}
        if self.config.OPENFDA_API_KEY:
            params["api_key"] = self.config.OPENFDA_API_KEY
        try:
            resp = self.session.get(
                OPENFDA_LABEL_URL,
                params=params,
                timeout=self.config.HTTP_TIMEOUT,
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
            return {
                "status": "ok" if resp.status_code in (200, 404) else "error",
                "latency_ms": latency_ms,
                "http_status": resp.status_code,
            }
        except requests.RequestException as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
            return {"status": "error", "latency_ms": latency_ms, "error": str(exc)}
