"""SQLite TTL cache for Cloud API responses (RxNorm, OpenFDA, Gemini)."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TTL_RXNORM_DAYS = 30
TTL_OPENFDA_DAYS = 30
TTL_EXPLANATION_DAYS = 7


class CloudCache:
    """Thread-safe SQLite cache using the ``cloud_cache`` table only."""

    TABLE_NAME = "cloud_cache"

    def __init__(self, db_path: str | Path = "data/medclash_cache.db") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self._init_table()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_table(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self.TABLE_NAME} (
                        key TEXT PRIMARY KEY,
                        value_json TEXT NOT NULL,
                        created_at INTEGER NOT NULL,
                        ttl_days INTEGER NOT NULL
                    )
                    """
                )

    def get(self, key: str) -> Any | None:
        """Return cached JSON-decoded value if present and not expired, else None."""
        if not key:
            return None
        now = int(time.time())
        with self._lock:
            try:
                with self._connect() as conn:
                    row = conn.execute(
                        f"SELECT value_json, created_at, ttl_days FROM {self.TABLE_NAME} WHERE key = ?",
                        (key,),
                    ).fetchone()
            except sqlite3.Error as exc:
                logger.warning("Cache read error for key=%s: %s", key, exc)
                return None

        if row is None:
            return None

        created_at = int(row["created_at"])
        ttl_days = int(row["ttl_days"])
        if ttl_days <= 0 or (now - created_at) > ttl_days * 86400:
            self.delete(key)
            return None

        try:
            return json.loads(row["value_json"])
        except (TypeError, ValueError):
            return None

    def set(self, key: str, value: Any, ttl_days: int) -> None:
        """Store a JSON-serializable value in ``cloud_cache`` with a TTL in days."""
        if not key or ttl_days <= 0:
            return
        try:
            payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            logger.warning("Cache serialization failed for key=%s: %s", key, exc)
            return

        now = int(time.time())
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        f"""
                        INSERT INTO {self.TABLE_NAME} (key, value_json, created_at, ttl_days)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(key) DO UPDATE SET
                            value_json = excluded.value_json,
                            created_at = excluded.created_at,
                            ttl_days = excluded.ttl_days
                        """,
                        (key, payload, now, int(ttl_days)),
                    )
            except sqlite3.Error as exc:
                logger.warning("Cache write error for key=%s: %s", key, exc)

    def delete(self, key: str) -> None:
        """Delete a single entry from ``cloud_cache``."""
        with self._lock:
            try:
                with self._connect() as conn:
                    conn.execute(
                        f"DELETE FROM {self.TABLE_NAME} WHERE key = ?",
                        (key,),
                    )
            except sqlite3.Error:
                pass
