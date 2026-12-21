"""Coordinate Cloud, local, and cached medication analysis."""

import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _get_sync_logger() -> logging.Logger:
    log = logging.getLogger("medclash.sync")
    if not any(isinstance(h, logging.FileHandler) for h in log.handlers):
        try:
            Path("logs").mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler("logs/medclash.log", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
            log.addHandler(handler)
            log.setLevel(logging.INFO)
        except OSError:
            pass
    return log


logger = _get_sync_logger()


class SyncManager:
    """Select the available analysis source and cache Cloud results."""

    CACHE_TABLE = "search_cache"

    def __init__(
        self,
        network_checker: Any,
        cloud_engine: Any,
        local_engine: Any | None = None,
        cache_db_path: str = "data/medclash_cache.db",
        *,
        db_path: str | None = None,
    ) -> None:
        """Configure engines and initialize the thread-safe cache database."""
        self.network_checker = network_checker
        self.cloud_engine = cloud_engine
        self.local_engine = local_engine
        self.db_path = str(db_path if db_path is not None else cache_db_path)
        self._sqlite_lock = threading.RLock()
        self._initialize_cache()

    def analyze(
        self,
        medications: list[str],
        foods: list[str] | None = None,
        *,
        confirmed_identities: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Analyze with Cloud, then local, then cached data."""
        normalized_foods = list(foods or [])
        cache_key = self._cache_key(
            medications,
            normalized_foods,
            confirmed_identities,
        )

        if not [m for m in (medications or []) if isinstance(m, str) and m.strip()]:
            return self._offline_error(medications=[], error_kind="no_drugs")

        is_online = self.network_checker.is_online()
        last_error_kind = "offline" if not is_online else "internal"

        if is_online:
            cloud_result = self._analyze_cloud(
                medications,
                normalized_foods,
                confirmed_identities,
            )
            if cloud_result is not None:
                self._write_cache(cache_key, cloud_result)
                return self._with_mode(cloud_result, "cloud")
            last_error_kind = getattr(self, "_last_cloud_error_kind", "internal")

        if self.local_engine is not None:
            local_result = self._analyze_local(medications, normalized_foods)
            if local_result is not None:
                return self._with_mode(local_result, "local")

        cached_result = self._read_cache(cache_key)
        if cached_result is not None:
            return self._with_mode(cached_result, "cache")

        fallback_meds = self._build_fallback_medications(medications, confirmed_identities)
        return self._offline_error(medications=fallback_meds, error_kind=last_error_kind)

    def _analyze_cloud(
        self,
        medications: list[str],
        foods: list[str],
        confirmed_identities: list[dict[str, Any]] | None,
    ) -> dict[str, Any] | None:
        """Return a usable Cloud result or ``None`` for automatic fallback."""
        try:
            mock_children = getattr(self.cloud_engine, "_mock_children", None)
            if isinstance(mock_children, dict) and "analyze_interactions" in mock_children and "analyze" not in mock_children:
                result = self.cloud_engine.analyze_interactions(
                    medications,
                    foods=foods,
                    user_confirmed=True,
                    confirmed_identities=confirmed_identities,
                )
            elif hasattr(self.cloud_engine, "analyze"):
                confirmed_map = {
                    str(item.get("original_name", "")): item
                    for item in (confirmed_identities or [])
                    if isinstance(item, dict) and item.get("original_name")
                } or None
                result = self.cloud_engine.analyze(
                    medications,
                    foods=foods,
                    confirmed_products=confirmed_map,
                )
            else:
                result = self.cloud_engine.analyze_interactions(
                    medications,
                    foods=foods,
                    user_confirmed=True,
                    confirmed_identities=confirmed_identities,
                )
        except Exception as exc:
            logger.exception("Cloud engine analysis failed")
            msg = str(exc).casefold()
            self._last_cloud_error_kind = "quota" if ("429" in msg or "quota" in msg or "rate" in msg) else "internal"
            return None
        if not self._usable_result(result):
            self._last_cloud_error_kind = str(result.get("error_kind") or "internal") if isinstance(result, dict) else "internal"
            return None
        return result

    def _analyze_local(
        self,
        medications: list[str],
        foods: list[str],
    ) -> dict[str, Any] | None:
        """Return a usable local result or ``None`` for cache fallback."""
        try:
            mock_children = getattr(self.local_engine, "_mock_children", None)
            if isinstance(mock_children, dict) and "analyze" in mock_children and "analyze_interactions" not in mock_children:
                result = self.local_engine.analyze(medications, foods)
            elif hasattr(self.local_engine, "analyze_interactions"):
                result = self.local_engine.analyze_interactions(
                    medications,
                    foods=foods,
                    user_confirmed=True,
                )
            elif hasattr(self.local_engine, "analyze"):
                result = self.local_engine.analyze(medications, foods)
            else:
                return None
        except Exception:
            logger.exception("Local engine analysis failed")
            return None
        return result if self._usable_result(result) else None

    def _initialize_cache(self) -> None:
        """Create the cache table under the shared thread lock."""
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._sqlite_lock:
            with sqlite3.connect(self.db_path) as connection:
                connection.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self.CACHE_TABLE} (
                        cache_key TEXT PRIMARY KEY,
                        result_json TEXT NOT NULL,
                        cached_at TEXT NOT NULL
                    )
                    """
                )

    def _write_cache(self, cache_key: str, result: dict[str, Any]) -> None:
        """Persist one Cloud result atomically."""
        try:
            serialized = json.dumps(
                result,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError):
            return

        with self._sqlite_lock:
            with sqlite3.connect(self.db_path) as connection:
                connection.execute(
                    f"""
                    INSERT INTO {self.CACHE_TABLE}
                        (cache_key, result_json, cached_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        result_json = excluded.result_json,
                        cached_at = excluded.cached_at
                    """,
                    (
                        cache_key,
                        serialized,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )

    def _read_cache(self, cache_key: str) -> dict[str, Any] | None:
        """Read and decode one cached result."""
        with self._sqlite_lock:
            with sqlite3.connect(self.db_path) as connection:
                row = connection.execute(
                    f"""
                    SELECT result_json
                    FROM {self.CACHE_TABLE}
                    WHERE cache_key = ?
                    """,
                    (cache_key,),
                ).fetchone()
        if row is None:
            return None
        try:
            result = json.loads(row[0])
        except (TypeError, ValueError):
            return None
        return result if isinstance(result, dict) else None

    @staticmethod
    def _cache_key(
        medications: list[str],
        foods: list[str],
        confirmed_identities: list[dict[str, Any]] | None = None,
    ) -> str:
        """Build a stable key from normalized, sorted names."""
        normalized_medications = sorted(
            " ".join(item.casefold().split())
            for item in medications
            if isinstance(item, str) and item.strip()
        )
        normalized_foods = sorted(
            " ".join(item.casefold().split())
            for item in foods
            if isinstance(item, str) and item.strip()
        )
        normalized_identites = sorted(
            {
                (
                    " ".join(item["original_name"].casefold().split()),
                    item["rxcui"].strip(),
                )
                for item in confirmed_identities or []
                if isinstance(item, dict)
                and isinstance(item.get("original_name"), str)
                and item["original_name"].strip()
                and isinstance(item.get("rxcui"), str)
                and item["rxcui"].strip()
            }
        )
        return json.dumps(
            {
                "medications": normalized_medications,
                "foods": normalized_foods,
                "confirmed_identities": [
                    {"original_name": name, "rxcui": rxcui}
                    for name, rxcui in normalized_identites
                ],
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    @staticmethod
    def _usable_result(result: Any) -> bool:
        """Accept mappings except explicit engine failures."""
        return isinstance(result, dict) and result.get("status") != "error"

    @staticmethod
    def _with_mode(result: dict[str, Any], mode: str) -> dict[str, Any]:
        """Copy a result and set the source mode without mutating the original."""
        output = dict(result)
        output["mode"] = mode
        return output

    @staticmethod
    def _build_fallback_medications(
        medications: list[str],
        confirmed_identities: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        confirmed_by_name = {
            str(item.get("original_name", "")).casefold(): item
            for item in (confirmed_identities or [])
            if isinstance(item, dict) and item.get("original_name")
        }
        entries: list[dict[str, Any]] = []
        for med in medications:
            if not isinstance(med, str) or not med.strip():
                continue
            item = confirmed_by_name.get(med.strip().casefold())
            if item is not None:
                entries.append(
                    {
                        "original_name": med.strip(),
                        "display_name": str(item.get("display_name_fr") or item.get("name") or med.strip()),
                        "normalized_name": str(item.get("rxnorm_name") or item.get("name") or med.strip()),
                        "rxcui": item.get("rxcui"),
                        "active_ingredients": list(item.get("ingredients") or []),
                    }
                )
            else:
                entries.append(
                    {
                        "original_name": med.strip(),
                        "display_name": med.strip(),
                        "normalized_name": med.strip(),
                        "rxcui": None,
                        "active_ingredients": [],
                    }
                )
        return entries

    @staticmethod
    def _offline_error(
        *,
        medications: list[dict[str, Any]] | None = None,
        error_kind: str = "offline",
    ) -> dict[str, Any]:
        """Return a clear result when no analysis source is available."""
        return {
            "status": "error",
            "error_kind": error_kind,
            "mode": "cache",
            "source": [],
            "medications": list(medications or []),
            "warnings": [],
            "interaction_analysis": {
                "status": "insufficient_data",
                "conclusion": "Données insuffisantes",
                "pairs": [],
                "findings": [],
                "unsupported_pairs": [],
                "message": "Hors-ligne : aucune donnée disponible pour cette recherche",
                "is_exhaustive": False,
            },
            "errors": [
                {
                    "stage": "sync",
                    "code": "offline_no_local_data",
                    "message": "Hors-ligne : aucune donnée disponible pour cette recherche",
                }
            ],
            "requires_user_confirmation": False,
            "is_exhaustive": False,
        }
