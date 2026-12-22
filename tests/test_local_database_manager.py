"""Tests for LocalDatabaseManager, Android private storage extraction, versioning, and offline LOCAL mode."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3
import tomllib
from unittest.mock import MagicMock

import pytest

from services.hybrid_engine import HybridEngine
from services.local_database_manager import (
    DatabaseCorruptedError,
    EmbeddedDatabaseNotFoundError,
    IncompatibleSchemaVersionError,
    LocalDatabaseManager,
    MissingRequiredTablesError,
    SCHEMA_VERSION,
    StorageUnavailableError,
)
from services.local_engine import LocalInteractionEngine


def _create_sample_embedded_db(path: Path, *, user_version: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            """
            CREATE TABLE drug_synonyms (
                alias_name TEXT PRIMARY KEY,
                generic_name TEXT NOT NULL
            );
            CREATE TABLE drug_interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                drug_a TEXT NOT NULL,
                drug_b TEXT NOT NULL,
                severity TEXT NOT NULL,
                description TEXT NOT NULL,
                mechanism TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE food_interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                drug_name TEXT NOT NULL,
                food_item TEXT NOT NULL,
                severity TEXT NOT NULL,
                advice TEXT NOT NULL
            );
            CREATE TABLE openfda_labels (
                drug_name TEXT PRIMARY KEY,
                rxnorm_rxcui TEXT NOT NULL DEFAULT '',
                drug_interactions_text TEXT NOT NULL DEFAULT '',
                boxed_warning TEXT NOT NULL DEFAULT '',
                source_url TEXT NOT NULL DEFAULT ''
            );
            """
        )
        conn.executemany(
            "INSERT INTO drug_synonyms (alias_name, generic_name) VALUES (?, ?)",
            [("coumadine", "warfarin"), ("advil", "ibuprofen")],
        )
        conn.execute(
            "INSERT INTO drug_interactions (drug_a, drug_b, severity, description, mechanism) VALUES (?, ?, ?, ?, ?)",
            ("warfarin", "ibuprofen", "RED", "Risque hémorragique majeur.", "Inhibition plaquettaire."),
        )
        conn.execute(
            "INSERT INTO openfda_labels (drug_name, rxnorm_rxcui, drug_interactions_text) VALUES (?, ?, ?)",
            ("warfarin", "855288", "Avoid concurrent ibuprofen due to bleeding risk."),
        )
        conn.execute(f"PRAGMA user_version = {user_version}")
        conn.commit()
    return path


def test_first_launch_extracts_db_and_reuses_without_overwriting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """First launch copies bundled DB to FLET_APP_STORAGE_DATA; second launch reuses existing data."""
    embedded = _create_sample_embedded_db(tmp_path / "bundle" / "medclash_local.db", user_version=0)
    android_storage = tmp_path / "android_private" / "data"
    monkeypatch.setenv("FLET_APP_STORAGE_DATA", str(android_storage))

    manager = LocalDatabaseManager(embedded_db_path=embedded)
    resolved_first = manager.ensure_initialized()

    assert resolved_first == android_storage / "medclash_local.db"
    assert resolved_first.is_file()

    # Verify migration 0 -> 1 ran and preserved data
    with closing(manager.get_connection(read_only=True)) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        assert version == SCHEMA_VERSION
        row = conn.execute(
            "SELECT value FROM local_metadata WHERE key = 'schema_version'"
        ).fetchone()
        assert row is not None and row[0] == str(SCHEMA_VERSION)

    # Simulate user/app data added to private DB after first launch
    with closing(manager.get_connection(read_only=False)) as conn:
        with conn:
            conn.execute(
                "INSERT INTO local_metadata (key, value) VALUES ('user_marker', 'keep_me')"
            )

    # Second launch (new manager instance) must NOT overwrite existing private DB
    manager_restarted = LocalDatabaseManager(embedded_db_path=embedded)
    resolved_second = manager_restarted.ensure_initialized()
    assert resolved_second == resolved_first

    with closing(manager_restarted.get_connection(read_only=True)) as conn:
        marker = conn.execute(
            "SELECT value FROM local_metadata WHERE key = 'user_marker'"
        ).fetchone()
        assert marker is not None and marker[0] == "keep_me"


def test_detects_corrupted_missing_tables_and_incompatible_version(tmp_path: Path) -> None:
    """Manager raises explicit domain errors on corruption, missing tables, or newer versions."""
    storage = tmp_path / "storage"
    storage.mkdir()
    target = storage / "medclash_local.db"

    # 1. Corrupted SQLite file
    target.write_bytes(b"not a valid sqlite database")
    mgr = LocalDatabaseManager(embedded_db_path=tmp_path / "unused.db", storage_dir=storage)
    with pytest.raises(DatabaseCorruptedError):
        mgr.ensure_initialized()

    # 2. Missing required tables
    target.unlink()
    with closing(sqlite3.connect(target)) as conn:
        conn.execute("CREATE TABLE only_one (id INTEGER PRIMARY KEY)")
        conn.commit()
    with pytest.raises(MissingRequiredTablesError):
        mgr.ensure_initialized(force_recheck=True)

    # 3. Incompatible future schema version
    target.unlink()
    _create_sample_embedded_db(target, user_version=SCHEMA_VERSION + 5)
    with pytest.raises(IncompatibleSchemaVersionError):
        mgr.ensure_initialized(force_recheck=True)


def test_missing_embedded_db_and_inaccessible_storage_errors(tmp_path: Path) -> None:
    """Missing bundled DB and unwritable storage raise explicit domain errors."""
    missing_bundle = tmp_path / "missing.db"
    mgr_missing = LocalDatabaseManager(
        embedded_db_path=missing_bundle,
        storage_dir=tmp_path / "out",
    )
    with pytest.raises(EmbeddedDatabaseNotFoundError):
        mgr_missing.ensure_initialized()

    embedded = _create_sample_embedded_db(tmp_path / "bundle.db")
    file_as_dir = tmp_path / "not_a_dir"
    file_as_dir.write_text("blocking file", encoding="utf-8")
    mgr_bad_storage = LocalDatabaseManager(
        embedded_db_path=embedded,
        storage_dir=file_as_dir,
    )
    with pytest.raises(StorageUnavailableError):
        mgr_bad_storage.ensure_initialized()


def test_local_and_hybrid_engine_work_offline_via_storage_manager(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LocalInteractionEngine and HybridEngine run offline using FLET_APP_STORAGE_DATA."""
    embedded = _create_sample_embedded_db(tmp_path / "bundle" / "medclash_local.db")
    storage_dir = tmp_path / "app_data"
    monkeypatch.setenv("FLET_APP_STORAGE_DATA", str(storage_dir))

    db_manager = LocalDatabaseManager(embedded_db_path=embedded)
    local_engine = LocalInteractionEngine(db_manager=db_manager)

    network_mock = MagicMock()
    network_mock.is_online.side_effect = AssertionError("LOCAL mode must never check network")
    cloud_mock = MagicMock()

    hybrid = HybridEngine(
        local_engine=local_engine,
        cloud_engine=cloud_mock,
        network_checker=network_mock,
    )

    res = hybrid.analyze(["Coumadine", "Advil"], mode="LOCAL")
    assert res.success is True
    assert res.engine_used == "LOCAL"
    assert res.overall_severity == "RED"
    assert res.rxnorm_ids.get("warfarin") == "855288"
    assert res.standardized_interactions[0].original_excerpt is not None
    cloud_mock.normalize_drug.assert_not_called()
    cloud_mock.check_interactions.assert_not_called()
    cloud_mock.explain.assert_not_called()


def test_hybrid_engine_reports_corrupted_db_cleanly(tmp_path: Path) -> None:
    """Corrupted local DB produces SQLITE_UNAVAILABLE without crashing or exposing tracebacks."""
    storage = tmp_path / "storage"
    storage.mkdir()
    (storage / "medclash_local.db").write_bytes(b"corrupt")
    mgr = LocalDatabaseManager(embedded_db_path=tmp_path / "missing.db", storage_dir=storage)
    hybrid = HybridEngine(
        local_engine=LocalInteractionEngine(db_manager=mgr),
        cloud_engine=MagicMock(),
        network_checker=MagicMock(),
    )
    res = hybrid.analyze_local(["Coumadine", "Advil"])
    assert res.success is False
    assert res.error_code == "SQLITE_UNAVAILABLE"
    assert res.error_message is not None
    assert "Traceback" not in res.error_message


def test_flet_packaging_includes_embedded_db_and_excludes_secrets() -> None:
    """Verify pyproject.toml bundles data/medclash_local.db while excluding .env and dev caches."""
    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    config = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    flet_app = config["tool"]["flet"]["app"]
    excludes = set(flet_app.get("exclude", []))

    assert ".env" in excludes
    assert "tests" in excludes
    assert "logs" in excludes
    assert "data/medclash_cache.db" in excludes
    assert "data/medclash_local.db" not in excludes
    assert "data" not in excludes

    embedded_db = Path(__file__).resolve().parent.parent / "data" / "medclash_local.db"
    assert embedded_db.is_file() and embedded_db.stat().st_size > 1_000_000
