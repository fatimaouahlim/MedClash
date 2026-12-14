"""Create the tiny SQLite fixture database for offline tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path


DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parent / "mini_interactions.db"


def create_mini_interactions_db(db_path: Path | str = DEFAULT_FIXTURE_PATH) -> Path:
    """Create and populate the fixture SQLite interaction database."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()

    conn = sqlite3.connect(str(target))
    try:
        conn.executescript(
            """
            CREATE TABLE drug_interactions (
                drug_a TEXT NOT NULL,
                drug_b TEXT NOT NULL,
                severity TEXT NOT NULL CHECK (severity IN ('Major', 'Moderate', 'Minor')),
                description TEXT NULL,
                source TEXT NOT NULL,
                source_id TEXT NULL
            );

            CREATE TABLE food_interactions (
                drug TEXT NOT NULL,
                food TEXT NOT NULL,
                severity TEXT NOT NULL CHECK (severity IN ('Major', 'Moderate', 'Minor')),
                description TEXT NULL,
                source TEXT NOT NULL
            );

            CREATE TABLE drug_aliases (
                alias TEXT NOT NULL,
                ingredient TEXT NOT NULL
            );
            """
        )

        drug_rows = [
            (
                "aspirin",
                "ibuprofen",
                "Moderate",
                "Ibuprofen may reduce the cardioprotective antiplatelet effect of aspirin and increase GI bleeding risk.",
                "DDInter 2.0",
                "DDINTER-001",
            ),
            (
                "codeine",
                "diphenhydramine",
                "Major",
                "Additive central nervous system and respiratory depression when codeine is combined with diphenhydramine.",
                "DDInter 2.0",
                "DDINTER-002",
            ),
            (
                "aspirin",
                "warfarin",
                "Major",
                "Markedly increased risk of serious bleeding when aspirin is combined with warfarin.",
                "DDInter 2.0",
                "DDINTER-003",
            ),
            (
                "ibuprofen",
                "warfarin",
                "Major",
                "Increased risk of gastrointestinal and systemic bleeding when ibuprofen is combined with warfarin.",
                "DDInter 2.0",
                "DDINTER-004",
            ),
            # Known ingredients with no rows against codeine:
            (
                "acetaminophen",
                "warfarin",
                "Moderate",
                "High-dose or prolonged acetaminophen may enhance the anticoagulant effect of warfarin.",
                "DDInter 2.0",
                "DDINTER-005",
            ),
            (
                "caffeine",
                "warfarin",
                "Minor",
                "Caffeine may modestly alter warfarin metabolism in sensitive patients.",
                "DDInter 2.0",
                "DDINTER-006",
            ),
            (
                "famotidine",
                "warfarin",
                "Minor",
                "Minor potential alteration in gastric absorption or metabolism.",
                "DDInter 2.0",
                "DDINTER-007",
            ),
        ]
        conn.executemany(
            """
            INSERT INTO drug_interactions (drug_a, drug_b, severity, description, source, source_id)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            drug_rows,
        )

        food_rows = [
            (
                "warfarin",
                "grapefruit",
                "Moderate",
                "Grapefruit may inhibit CYP metabolism and increase warfarin exposure.",
                "DDInter 2.0",
            ),
            (
                "codeine",
                "grapefruit",
                "Minor",
                "Grapefruit may slightly alter codeine metabolism.",
                "DDInter 2.0",
            ),
            (
                "atorvastatin",
                "grapefruit",
                "Major",
                "Grapefruit juice inhibits CYP3A4 and increases atorvastatin levels and myopathy risk.",
                "DDInter 2.0",
            ),
        ]
        conn.executemany(
            """
            INSERT INTO food_interactions (drug, food, severity, description, source)
            VALUES (?, ?, ?, ?, ?)
            """,
            food_rows,
        )

        alias_rows = [
            ("doliprane", "acetaminophen"),
            ("advil", "ibuprofen"),
            ("coumadin", "warfarin"),
        ]
        conn.executemany(
            "INSERT INTO drug_aliases (alias, ingredient) VALUES (?, ?)",
            alias_rows,
        )

        conn.commit()
    finally:
        conn.close()
    return target


if __name__ == "__main__":
    path = create_mini_interactions_db()
    print(f"Created fixture DB at {path}")
