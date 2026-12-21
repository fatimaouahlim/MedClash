"""RxNorm REST client for drug name normalization only (never /REST/interaction)."""

from __future__ import annotations

import logging
import time
from typing import Any
from urllib.parse import quote

import requests

from services.cache import CloudCache, TTL_RXNORM_DAYS
from services.config import CloudConfig, get_config
from services.network_checker import NetworkChecker

logger = logging.getLogger(__name__)

RXNAV_BASE_URL = "https://rxnav.nlm.nih.gov/REST"


class RxNormClient:
    """Normalize medication names to (rxcui, ingredient_lowercase) via RxNav REST."""

    def __init__(
        self,
        *,
        config: CloudConfig | None = None,
        cache: CloudCache | None = None,
        network_checker: NetworkChecker | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config or get_config()
        self.cache = cache or CloudCache()
        self.network_checker = network_checker or NetworkChecker()
        self.session = session or requests.Session()
        self.last_error: str | None = None

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if "/interaction" in path.lower():
            raise ValueError("RxNav interaction endpoint is deprecated and must never be called.")
        url = f"{RXNAV_BASE_URL}/{path.lstrip('/')}"
        try:
            resp = self.session.get(url, params=params, timeout=self.config.HTTP_TIMEOUT)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, dict) else None
        except (requests.RequestException, ValueError) as exc:
            logger.warning("RxNorm request failed (%s): %s", path, exc)
            self.last_error = str(exc)
            return None

    def _approximate_rxcuis(self, term: str) -> list[str]:
        data = self._get_json(
            "approximateTerm.json",
            params={"term": term, "maxEntries": 5},
        )
        if not data:
            return []
        candidates = (data.get("approximateGroup") or {}).get("candidate") or []
        if isinstance(candidates, dict):
            candidates = [candidates]
        rxcuis: list[str] = []
        for cand in candidates:
            if isinstance(cand, dict) and cand.get("rxcui"):
                val = str(cand["rxcui"]).strip()
                if val and val not in rxcuis:
                    rxcuis.append(val)
        return rxcuis

    def _related_ingredient(self, rxcui: str) -> str | None:
        safe_id = quote(rxcui, safe="")
        for tty in ("IN", "PIN"):
            data = self._get_json(f"rxcui/{safe_id}/related.json", params={"tty": tty})
            if not data:
                continue
            groups = (data.get("relatedGroup") or {}).get("conceptGroup") or []
            if isinstance(groups, dict):
                groups = [groups]
            for group in groups:
                if not isinstance(group, dict):
                    continue
                props = group.get("conceptProperties") or []
                if isinstance(props, dict):
                    props = [props]
                for prop in props:
                    if isinstance(prop, dict) and isinstance(prop.get("name"), str) and prop["name"].strip():
                        return " ".join(prop["name"].strip().lower().split())
        return None

    def _spelling_suggestion(self, term: str) -> str | None:
        data = self._get_json("spellingsuggestions.json", params={"name": term})
        if not data:
            return None
        suggestions = ((data.get("suggestionGroup") or {}).get("suggestionList") or {}).get("suggestion") or []
        if isinstance(suggestions, str):
            suggestions = [suggestions]
        for suggestion in suggestions:
            if isinstance(suggestion, str) and suggestion.strip():
                return suggestion.strip()
        return None

    def normalize(self, name: str) -> tuple[str, str] | None:
        """Normalize a medication name to ``(rxcui, ingredient_lowercase)`` or ``None``."""
        cleaned = " ".join((name or "").strip().split())
        if not cleaned:
            return None

        cache_key = f"rxnorm:{cleaned.casefold()}"
        cached = self.cache.get(cache_key)
        if isinstance(cached, dict) and cached.get("found") is True:
            rxcui = cached.get("rxcui")
            ingredient = cached.get("ingredient")
            if isinstance(rxcui, str) and isinstance(ingredient, str):
                return (rxcui, ingredient)
        elif isinstance(cached, dict) and cached.get("found") is False:
            return None

        self.last_error = None
        if not self.network_checker.is_online():
            return None

        result = self._resolve_once(cleaned)
        if result is None and self.last_error is None:
            suggestion = self._spelling_suggestion(cleaned)
            if suggestion and suggestion.casefold() != cleaned.casefold():
                result = self._resolve_once(suggestion)

        if result is not None:
            self.cache.set(
                cache_key,
                {"found": True, "rxcui": result[0], "ingredient": result[1]},
                TTL_RXNORM_DAYS,
            )
            return result

        return None

    def _resolve_once(self, term: str) -> tuple[str, str] | None:
        rxcuis = self._approximate_rxcuis(term)
        for rxcui in rxcuis:
            ingredient = self._related_ingredient(rxcui)
            if ingredient:
                return (rxcui, ingredient)
        return None

    def health_check(self) -> dict[str, Any]:
        """Measure RxNorm REST latency."""
        if not self.network_checker.is_online():
            return {"status": "offline", "latency_ms": None}
        start = time.perf_counter()
        try:
            resp = self.session.get(
                f"{RXNAV_BASE_URL}/approximateTerm.json",
                params={"term": "aspirin", "maxEntries": 1},
                timeout=self.config.HTTP_TIMEOUT,
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
            return {
                "status": "ok" if resp.status_code < 400 else "error",
                "latency_ms": latency_ms,
                "http_status": resp.status_code,
            }
        except requests.RequestException as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
            return {"status": "error", "latency_ms": latency_ms, "error": str(exc)}
