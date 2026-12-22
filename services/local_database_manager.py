"""Persistent local SQLite database manager for desktop and Android (Flet)."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Any
from urllib.request import pathname2url

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
DEFAULT_EMBEDDED_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "medclash_local.db"
REQUIRED_TABLES: tuple[str, ...] = (
    "drug_synonyms",
    "drug_interactions",
    "food_interactions",
    "openfda_labels",
)


class LocalDatabaseError(Exception):
    """Base domain error for local SQLite storage and initialization failures."""


class EmbeddedDatabaseNotFoundError(LocalDatabaseError):
    """Raised when the bundled SQLite database resource is missing."""


class StorageUnavailableError(LocalDatabaseError):
    """Raised when the private application storage directory cannot be accessed."""


class DatabaseExtractionError(LocalDatabaseError):
    """Raised when copying the bundled database to private storage fails."""


class DatabaseCorruptedError(LocalDatabaseError):
    """Raised when SQLite PRAGMA integrity_check fails."""


class MissingRequiredTablesError(LocalDatabaseError):
    """Raised when one or more mandatory tables are missing from SQLite."""


class IncompatibleSchemaVersionError(LocalDatabaseError):
    """Raised when the on-disk database schema version is newer than supported."""


class MigrationFailedError(LocalDatabaseError):
    """Raised when a schema migration transaction fails."""


class LocalDatabaseManager:
    """Manage extraction, integrity checks, versioning, and connections for SQLite.

    On Android (Flet 1.1.4+), ``FLET_APP_STORAGE_DATA`` points to the private
    persistent app data directory. On first launch, the bundled database is
    extracted atomically into that directory and never overwritten on subsequent
    launches. On desktop development environments where ``FLET_APP_STORAGE_DATA``
    is unset, the manager uses the repository's ``data/`` directory unless a
    custom ``storage_dir`` is provided.
    """

    def __init__(
        self,
        *,
        embedded_db_path: str | Path | None = None,
        storage_dir: str | Path | None = None,
        target_db_name: str = "medclash_local.db",
    ) -> None:
        self.embedded_db_path = (
            Path(embedded_db_path)
            if embedded_db_path is not None
            else DEFAULT_EMBEDDED_DB_PATH
        )
        self._explicit_storage_dir = Path(storage_dir) if storage_dir is not None else None
        self.target_db_name = target_db_name
        self._lock = threading.RLock()
        self._validated_path: Path | None = None

    def resolve_storage_dir(self) -> Path:
        """Return the persistent directory where the active SQLite DB resides."""
        if self._explicit_storage_dir is not None:
            return self._explicit_storage_dir
        flet_storage = (os.getenv("FLET_APP_STORAGE_DATA") or "").strip()
        if flet_storage:
            return Path(flet_storage)
        return self.embedded_db_path.parent

    @property
    def target_db_path(self) -> Path:
        """Full path to the active SQLite database in persistent storage."""
        return self.resolve_storage_dir() / self.target_db_name

    def ensure_initialized(self, *, force_recheck: bool = False) -> Path:
        """Ensure the persistent SQLite DB exists, is valid, and is at current schema."""
        with self._lock:
            target = self.target_db_path
            if self._validated_path == target and target.is_file() and not force_recheck:
                return target

            if not target.is_file():
                self._extract_embedded_db(target)

            self._validate_and_migrate(target)
            self._validated_path = target
            return target

    def _extract_embedded_db(self, target: Path) -> None:
        """Extract the bundled SQLite database into ``target`` atomically."""
        if not self.embedded_db_path.is_file():
            raise EmbeddedDatabaseNotFoundError(
                f"Base SQLite embarquée introuvable : {self.embedded_db_path}"
            )

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.error("Unable to create storage directory %s: %s", target.parent, exc)
            raise StorageUnavailableError(
                "Stockage privé inaccessible pour la base locale."
            ) from exc

        temp_target = target.with_suffix(".db.tmp")
        try:
            shutil.copy2(self.embedded_db_path, temp_target)
            expected_size = self.embedded_db_path.stat().st_size
            copied_size = temp_target.stat().st_size
            if copied_size != expected_size or copied_size == 0:
                raise DatabaseExtractionError(
                    "Copie incomplète de la base SQLite embarquée."
                )
            os.replace(temp_target, target)
        except LocalDatabaseError:
            if temp_target.exists():
                temp_target.unlink(missing_ok=True)
            raise
        except OSError as exc:
            if temp_target.exists():
                temp_target.unlink(missing_ok=True)
            logger.error("Failed to extract SQLite DB to %s: %s", target, exc)
            raise DatabaseExtractionError(
                "Impossible d'extraire la base SQLite locale vers le stockage privé."
            ) from exc

    def _validate_and_migrate(self, target: Path) -> None:
        """Run integrity check, verify required tables, and apply schema migrations."""
        try:
            with closing(sqlite3.connect(target)) as conn:
                integrity_row = conn.execute("PRAGMA integrity_check").fetchone()
                integrity = str(integrity_row[0]).lower() if integrity_row else ""
                if integrity != "ok":
                    raise DatabaseCorruptedError(
                        f"Intégrité SQLite invalide : {integrity or 'vide'}"
                    )

                existing_tables = {
                    str(row[0])
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                missing = [tbl for tbl in REQUIRED_TABLES if tbl not in existing_tables]
                if missing:
                    raise MissingRequiredTablesError(
                        f"Tables obligatoires manquantes : {', '.join(missing)}"
                    )

                version_row = conn.execute("PRAGMA user_version").fetchone()
                current_version = int(version_row[0]) if version_row else 0

                if current_version > SCHEMA_VERSION:
                    raise IncompatibleSchemaVersionError(
                        f"Version de base ({current_version}) supérieure à la version "
                        f"supportée ({SCHEMA_VERSION})."
                    )

                if current_version < SCHEMA_VERSION:
                    self._apply_migrations(conn, current_version, SCHEMA_VERSION)
        except LocalDatabaseError:
            raise
        except sqlite3.DatabaseError as exc:
            logger.error("SQLite validation failed on %s: %s", target, exc)
            raise DatabaseCorruptedError(
                "La base SQLite locale est corrompue ou illisible."
            ) from exc
        except sqlite3.Error as exc:
            logger.error("SQLite error on %s: %s", target, exc)
            raise StorageUnavailableError(
                "Erreur d'accès à la base SQLite locale."
            ) from exc

    def _apply_migrations(
        self,
        conn: sqlite3.Connection,
        from_version: int,
        to_version: int,
    ) -> None:
        """Migrate SQLite schema inside a transaction without touching existing data."""
        try:
            with conn:
                version = from_version
                if version < 1 <= to_version:
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS local_metadata (
                            key TEXT PRIMARY KEY,
                            value TEXT NOT NULL
                        )
                        """
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO local_metadata (key, value)
                        VALUES ('initialized_at', ?)
                        """,
                        (datetime.now(timezone.utc).isoformat(),),
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO local_metadata (key, value)
                        VALUES ('schema_version', '1')
                        """
                    )
                    conn.execute("PRAGMA user_version = 1")
                    version = 1
                if version != to_version:
                    raise MigrationFailedError(
                        f"Chemin de migration incomplet de {from_version} vers {to_version}."
                    )
        except LocalDatabaseError:
            raise
        except sqlite3.Error as exc:
            logger.error(
                "Schema migration %s -> %s failed: %s", from_version, to_version, exc
            )
            raise MigrationFailedError(
                f"Échec de la migration SQLite ({from_version} -> {to_version})."
            ) from exc

    def get_connection(self, *, read_only: bool = False) -> sqlite3.Connection:
        """Open a SQLite connection to the initialized persistent database."""
        db_path = self.ensure_initialized()
        if read_only:
            abs_path = str(db_path.resolve())
            uri = f"file:{pathname2url(abs_path)}?mode=ro"
            return sqlite3.connect(uri, uri=True)
        return sqlite3.connect(db_path)

    def get_status(self) -> dict[str, Any]:
        """Return diagnostic information about the persistent local database."""
        target = self.target_db_path
        try:
            resolved = self.ensure_initialized()
            with closing(self.get_connection(read_only=True)) as conn:
                version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                counts = {
                    tbl: int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                    for tbl in REQUIRED_TABLES
                }
            return {
                "available": True,
                "path": str(resolved),
                "embedded_path": str(self.embedded_db_path),
                "size_bytes": resolved.stat().st_size,
                "schema_version": version,
                "integrity_ok": True,
                "tables": list(REQUIRED_TABLES),
                "row_counts": counts,
                "error": None,
            }
        except LocalDatabaseError as exc:
            return {
                "available": False,
                "path": str(target),
                "embedded_path": str(self.embedded_db_path),
                "size_bytes": target.stat().st_size if target.is_file() else 0,
                "schema_version": None,
                "integrity_ok": False,
                "tables": [],
                "row_counts": {},
                "error": str(exc),
            }
