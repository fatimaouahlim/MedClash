"""Read-only SQLite interaction store (single source of truth for DB schema)."""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from urllib.request import pathname2url

from services.ingredient_resolver import normalize_ingredient


class StoreUnavailableError(Exception):
    """Raised when the interaction SQLite database is missing or unreadable."""


@dataclass(frozen=True, slots=True)
class InteractionRecord:
    """One structured drug-drug or drug-food interaction row."""

    drug_a: str
    drug_b: str
    severity: str
    description: str | None
    source: str
    source_id: str | None = None
    kind: str = "drug"


class InteractionStore:
    """Thread-safe, read-only access to the structured interaction SQLite DB.

    All schema assumptions live in this class so schema differences in
    ``data/medclash_local.db`` can be adapted in one place.
    """

    def __init__(self, db_path: str = "data/medclash_local.db") -> None:
        self.db_path = str(db_path)
        self._local = threading.local()

    def _get_connection(self) -> sqlite3.Connection:
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            return conn

        path = Path(self.db_path)
        if not path.is_file():
            raise StoreUnavailableError(
                f"Base d'interactions introuvable : {self.db_path}"
            )

        abs_path = str(path.resolve())
        uri = f"file:{pathname2url(abs_path)}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, check_same_thread=True)
            conn.row_factory = sqlite3.Row
            # Verify expected table exists
            has_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='drug_interactions'"
            ).fetchone()
            if has_table is None:
                conn.close()
                raise StoreUnavailableError(
                    "La base d'interactions ne contient pas la table drug_interactions."
                )
        except sqlite3.Error as exc:
            raise StoreUnavailableError(
                f"Impossible d'ouvrir la base d'interactions : {exc}"
            ) from exc

        self._local.conn = conn
        return conn

    def close(self) -> None:
        """Close the current thread's read-only connection if open."""
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def get_pair(self, a: str, b: str) -> InteractionRecord | None:
        """Return the interaction record for ingredients (a, b), order-insensitive."""
        norm_a = normalize_ingredient(a)
        norm_b = normalize_ingredient(b)
        if not norm_a or not norm_b or norm_a == norm_b:
            return None

        conn = self._get_connection()
        row = conn.execute(
            """
            SELECT drug_a, drug_b, severity, description, source, source_id
            FROM drug_interactions
            WHERE (LOWER(drug_a) = ? AND LOWER(drug_b) = ?)
               OR (LOWER(drug_a) = ? AND LOWER(drug_b) = ?)
            LIMIT 1
            """,
            (norm_a, norm_b, norm_b, norm_a),
        ).fetchone()
        if row is None:
            return None
        return InteractionRecord(
            drug_a=normalize_ingredient(row["drug_a"]),
            drug_b=normalize_ingredient(row["drug_b"]),
            severity=str(row["severity"]),
            description=row["description"],
            source=str(row["source"]),
            source_id=row["source_id"],
            kind="drug",
        )

    def get_food(self, drug: str, food: str) -> InteractionRecord | None:
        """Return the interaction record for (drug, food), or None."""
        norm_drug = normalize_ingredient(drug)
        norm_food = " ".join((food or "").strip().casefold().split())
        if not norm_drug or not norm_food:
            return None

        conn = self._get_connection()
        has_food = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='food_interactions'"
        ).fetchone()
        if has_food is None:
            return None

        row = conn.execute(
            """
            SELECT drug, food, severity, description, source
            FROM food_interactions
            WHERE LOWER(drug) = ? AND LOWER(food) = ?
            LIMIT 1
            """,
            (norm_drug, norm_food),
        ).fetchone()
        if row is None:
            return None
        return InteractionRecord(
            drug_a=normalize_ingredient(row["drug"]),
            drug_b=str(row["food"]).strip().casefold(),
            severity=str(row["severity"]),
            description=row["description"],
            source=str(row["source"]),
            source_id=None,
            kind="food",
        )

    def knows_ingredient(self, name: str) -> bool:
        """Return True if the normalized ingredient appears anywhere in the DB."""
        norm = normalize_ingredient(name)
        if not norm:
            return False

        conn = self._get_connection()
        row = conn.execute(
            """
            SELECT 1 FROM drug_interactions
            WHERE LOWER(drug_a) = ? OR LOWER(drug_b) = ?
            LIMIT 1
            """,
            (norm, norm),
        ).fetchone()
        if row is not None:
            return True

        has_food = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='food_interactions'"
        ).fetchone()
        if has_food is not None:
            row = conn.execute(
                "SELECT 1 FROM food_interactions WHERE LOWER(drug) = ? LIMIT 1",
                (norm,),
            ).fetchone()
            if row is not None:
                return True

        has_aliases = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='drug_aliases'"
        ).fetchone()
        if has_aliases is not None:
            row = conn.execute(
                "SELECT 1 FROM drug_aliases WHERE LOWER(ingredient) = ? LIMIT 1",
                (norm,),
            ).fetchone()
            if row is not None:
                return True

        return False
