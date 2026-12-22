"""Unit tests for the MedClash HybridEngine orchestration layer."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from unittest.mock import MagicMock

import pytest

from models.analysis_models import HybridInteraction, InteractionItem
from services.hybrid_engine import (
    HybridAnalysisResult,
    HybridEngine,
    NO_DATA_DISCLAIMER_CLOUD,
    NO_DATA_DISCLAIMER_LOCAL,
)
from services.local_engine import LocalInteractionEngine
from services.models import Drug, Interaction


def _create_local_test_db(db_path: Path) -> Path:
    """Create a minimal SQLite database matching LocalInteractionEngine's schema."""
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE drug_synonyms (
                alias_name TEXT PRIMARY KEY,
                generic_name TEXT NOT NULL
            );
            CREATE TABLE drug_interactions (
                drug_a TEXT NOT NULL,
                drug_b TEXT NOT NULL,
                severity TEXT NOT NULL,
                description TEXT,
                mechanism TEXT
            );
            CREATE TABLE food_interactions (
                drug_name TEXT NOT NULL,
                food_item TEXT NOT NULL,
                severity TEXT NOT NULL,
                advice TEXT
            );
            CREATE TABLE openfda_labels (
                drug_name TEXT PRIMARY KEY,
                rxnorm_rxcui TEXT,
                drug_interactions_text TEXT,
                boxed_warning TEXT
            );
            """
        )
        conn.executemany(
            "INSERT INTO drug_synonyms (alias_name, generic_name) VALUES (?, ?)",
            [("coumadine", "warfarin"), ("advil", "ibuprofen")],
        )
        conn.execute(
            "INSERT INTO drug_interactions (drug_a, drug_b, severity, description, mechanism) VALUES (?, ?, ?, ?, ?)",
            ("warfarin", "ibuprofen", "RED", "Risque hémorragique majeur.", "Inhibition plaquettaire et irritation gastrique"),
        )
        conn.execute(
            "INSERT INTO food_interactions (drug_name, food_item, severity, advice) VALUES (?, ?, ?, ?)",
            ("warfarin", "pamplemousse", "YELLOW", "Éviter les excès de pamplemousse."),
        )
        conn.commit()
    return db_path


def _make_network_checker(online: bool = True) -> MagicMock:
    checker = MagicMock()
    checker.is_online.return_value = online
    return checker


def test_hybrid_engine_initialization_default_and_custom(tmp_path: Path) -> None:
    """HybridEngine initializes both LocalInteractionEngine and CloudEngine."""
    default_engine = HybridEngine()
    assert isinstance(default_engine.local_engine, LocalInteractionEngine)
    assert default_engine.cloud_engine is not None
    assert default_engine.network_checker is not None

    local_mock = MagicMock(spec=LocalInteractionEngine)
    cloud_mock = MagicMock()
    net_mock = _make_network_checker(True)
    custom_engine = HybridEngine(
        local_engine=local_mock,
        cloud_engine=cloud_mock,
        network_checker=net_mock,
        local_db_path=tmp_path / "custom.db",
    )
    assert custom_engine.local_engine is local_mock
    assert custom_engine.cloud_engine is cloud_mock
    assert custom_engine.network_checker is net_mock


def test_analyze_local_uses_sqlite_and_never_calls_cloud(tmp_path: Path) -> None:
    """analyze_local runs offline via LocalInteractionEngine without calling CloudEngine."""
    db_path = _create_local_test_db(tmp_path / "local.db")
    local_engine = LocalInteractionEngine(db_path=db_path)
    cloud_mock = MagicMock()
    net_mock = _make_network_checker(online=False)

    engine = HybridEngine(
        local_engine=local_engine,
        cloud_engine=cloud_mock,
        network_checker=net_mock,
        local_db_path=db_path,
    )

    result = engine.analyze(["Coumadine", "Advil"], foods=["pamplemousse"], mode="LOCAL")

    assert isinstance(result, HybridAnalysisResult)
    assert result.ok is True
    assert result.mode == "LOCAL"
    assert result.fallback_used is False
    assert "warfarin" in result.normalized_drugs
    assert "ibuprofen" in result.normalized_drugs
    assert len(result.interactions) >= 1
    assert all(isinstance(item, InteractionItem) for item in result.interactions)
    assert result.interactions[0].severity == "RED"
    cloud_mock.normalize_drug.assert_not_called()
    cloud_mock.check_interactions.assert_not_called()
    cloud_mock.explain.assert_not_called()


def test_analyze_cloud_orchestrates_cloud_engine_and_preserves_interaction_objects() -> None:
    """analyze_cloud calls normalize_drug, check_interactions, explain and preserves Interaction objects."""
    local_mock = MagicMock(spec=LocalInteractionEngine)
    cloud_mock = MagicMock()
    net_mock = _make_network_checker(online=True)

    drug_a = Drug(raw_name="Coumadine", ingredient="warfarin", rxcui="11289", confidence=0.9, source="rxnorm")
    drug_b = Drug(raw_name="Advil", ingredient="ibuprofen", rxcui="5640", confidence=0.9, source="rxnorm")
    cloud_mock.normalize_drug.side_effect = [drug_a, drug_b]

    interaction = Interaction(
        item_a="warfarin",
        item_b="ibuprofen",
        kind="drug_drug",
        severity="RED",
        title="Warfarine + Ibuprofène",
        explanation_fr="Risque hémorragique majeur documenté.",
        pharmacist_questions=["Dois-je éviter cette association ?"],
        source="openfda",
    )
    cloud_mock.check_interactions.return_value = [interaction]
    cloud_mock.explain.return_value = [interaction]

    engine = HybridEngine(
        local_engine=local_mock,
        cloud_engine=cloud_mock,
        network_checker=net_mock,
    )

    result = engine.analyze(["Coumadine", "Advil"], foods=["pamplemousse"], mode="CLOUD")

    assert result.ok is True
    assert result.mode == "CLOUD"
    assert result.fallback_used is False
    assert result.normalized_drugs == ["warfarin", "ibuprofen"]
    assert result.rxnorm_ids == {"warfarin": "11289", "ibuprofen": "5640"}
    assert result.interactions == [interaction]
    assert isinstance(result.interactions[0], Interaction)
    cloud_mock.normalize_drug.assert_any_call("Coumadine")
    cloud_mock.normalize_drug.assert_any_call("Advil")
    cloud_mock.check_interactions.assert_called_once_with([drug_a, drug_b], foods=["pamplemousse"])
    cloud_mock.explain.assert_called_once_with([interaction])
    local_mock.analyze.assert_not_called()


def test_health_check_online_degraded_and_offline(tmp_path: Path) -> None:
    """health_check reports online, cloud_available, degraded, and local_db_available accurately."""
    db_path = _create_local_test_db(tmp_path / "local.db")
    cloud_mock = MagicMock()
    cloud_mock.health_check.return_value = {
        "gemini": {"status": "ok", "latency_ms": 120.0},
        "rxnorm": {"status": "ok", "latency_ms": 80.0},
        "openfda": {"status": "ok", "latency_ms": 95.0},
    }
    net_mock = _make_network_checker(online=True)
    engine = HybridEngine(
        local_engine=LocalInteractionEngine(db_path=db_path),
        cloud_engine=cloud_mock,
        network_checker=net_mock,
        local_db_path=db_path,
    )

    healthy = engine.health_check()
    assert healthy["online"] is True
    assert healthy["cloud_available"] is True
    assert healthy["degraded"] is False
    assert healthy["local_db_available"] is True
    assert healthy["error"] is None

    # Degraded when one Cloud service fails
    cloud_mock.health_check.return_value = {
        "gemini": {"status": "error", "latency_ms": None},
        "rxnorm": {"status": "ok", "latency_ms": 80.0},
        "openfda": {"status": "ok", "latency_ms": 95.0},
    }
    degraded = engine.health_check()
    assert degraded["online"] is True
    assert degraded["cloud_available"] is False
    assert degraded["degraded"] is True
    assert degraded["error"] is not None

    # Offline skips CloudEngine.health_check
    cloud_mock.health_check.reset_mock()
    net_mock.is_online.return_value = False
    offline = engine.health_check()
    assert offline["online"] is False
    assert offline["cloud_available"] is False
    assert offline["local_db_available"] is True
    cloud_mock.health_check.assert_not_called()


def test_sqlite_unavailable_returns_structured_error(tmp_path: Path) -> None:
    """Missing or failing SQLite database returns SQLITE_UNAVAILABLE without crashing."""
    missing_db = tmp_path / "does_not_exist.db"
    engine = HybridEngine(
        local_engine=LocalInteractionEngine(db_path=missing_db),
        cloud_engine=MagicMock(),
        network_checker=_make_network_checker(False),
        local_db_path=missing_db,
    )

    result = engine.analyze_local(["Aspirine", "Warfarine"])
    assert result.ok is False
    assert result.mode == "LOCAL"
    assert result.error_code == "SQLITE_UNAVAILABLE"
    assert result.error_message is not None
    assert "SQLite" in result.error_message

    # Also test sqlite3.Error raised by local_engine
    failing_local = MagicMock(spec=LocalInteractionEngine)
    failing_local.analyze.side_effect = sqlite3.OperationalError("database is locked")
    engine_err = HybridEngine(
        local_engine=failing_local,
        cloud_engine=MagicMock(),
        network_checker=_make_network_checker(False),
    )
    err_result = engine_err.analyze_local(["Aspirine"])
    assert err_result.ok is False
    assert err_result.error_code == "SQLITE_UNAVAILABLE"


def test_cloud_error_returns_structured_error_and_no_silent_fallback() -> None:
    """Cloud failure (offline, exception, or error cards) never silently falls back to Local."""
    local_mock = MagicMock(spec=LocalInteractionEngine)
    cloud_mock = MagicMock()
    net_mock = _make_network_checker(online=False)

    engine = HybridEngine(
        local_engine=local_mock,
        cloud_engine=cloud_mock,
        network_checker=net_mock,
    )

    # 1. Offline -> OFFLINE error, no Cloud calls, no Local fallback
    offline_res = engine.analyze(["Aspirine", "Warfarine"], mode="CLOUD")
    assert offline_res.ok is False
    assert offline_res.mode == "CLOUD"
    assert offline_res.error_code == "OFFLINE"
    assert offline_res.fallback_used is False
    cloud_mock.normalize_drug.assert_not_called()
    local_mock.analyze.assert_not_called()

    # 2. Online but CloudEngine raises -> CLOUD_UNAVAILABLE, no Local fallback
    net_mock.is_online.return_value = True
    cloud_mock.normalize_drug.side_effect = RuntimeError("RxNorm timeout")
    exc_res = engine.analyze_cloud(["Aspirine", "Warfarine"])
    assert exc_res.ok is False
    assert exc_res.mode == "CLOUD"
    assert exc_res.error_code == "CLOUD_UNAVAILABLE"
    assert exc_res.fallback_used is False
    local_mock.analyze.assert_not_called()

    # 3. Cloud returns only error: source cards -> CLOUD_UNAVAILABLE, no Local fallback
    cloud_mock.normalize_drug.side_effect = [
        Drug(raw_name="Aspirine", ingredient="aspirin", source="rxnorm"),
        Drug(raw_name="Warfarine", ingredient="warfarin", source="rxnorm"),
    ]
    error_card = Interaction(
        item_a="aspirin",
        item_b="warfarin",
        kind="drug_drug",
        severity="UNKNOWN",
        title="Erreur",
        explanation_fr="Indisponible",
        source="error:openfda_unavailable",
    )
    cloud_mock.check_interactions.return_value = [error_card]
    cloud_mock.explain.return_value = [error_card]
    card_err_res = engine.analyze_cloud(["Aspirine", "Warfarine"])
    assert card_err_res.ok is False
    assert card_err_res.error_code == "CLOUD_UNAVAILABLE"
    assert card_err_res.fallback_used is False
    local_mock.analyze.assert_not_called()


def test_unrecognized_drugs_and_empty_results_never_claim_safe(tmp_path: Path) -> None:
    """Unrecognized drugs fail clearly; empty interaction lists include a non-safety-guarantee notice."""
    db_path = _create_local_test_db(tmp_path / "local.db")
    cloud_mock = MagicMock()
    net_mock = _make_network_checker(online=True)

    engine = HybridEngine(
        local_engine=LocalInteractionEngine(db_path=db_path),
        cloud_engine=cloud_mock,
        network_checker=net_mock,
        local_db_path=db_path,
    )

    # Local: unrecognized drug
    local_unknown = engine.analyze_local(["MedicamentInconnuXYZ"])
    assert local_unknown.ok is False
    assert local_unknown.error_code == "UNRECOGNIZED_DRUGS"
    assert "MedicamentInconnuXYZ" in local_unknown.unknown_drugs

    # Cloud: unrecognized drug
    cloud_mock.normalize_drug.return_value = Drug(
        raw_name="MedicamentInconnuXYZ",
        ingredient=None,
        source="none",
    )
    cloud_unknown = engine.analyze_cloud(["MedicamentInconnuXYZ"])
    assert cloud_unknown.ok is False
    assert cloud_unknown.error_code == "UNRECOGNIZED_DRUGS"
    assert "MedicamentInconnuXYZ" in cloud_unknown.unknown_drugs

    # Empty input
    empty_res = engine.analyze_local(["   ", ""])
    assert empty_res.ok is False
    assert empty_res.error_code == "NO_DRUGS"

    # Recognized drug with 0 interactions in Cloud -> disclaimer notice present
    cloud_mock.normalize_drug.return_value = Drug(
        raw_name="Ibuprofene",
        ingredient="ibuprofen",
        source="rxnorm",
    )
    cloud_mock.check_interactions.return_value = []
    cloud_mock.explain.return_value = []
    empty_cloud = engine.analyze_cloud(["Ibuprofene"])
    assert empty_cloud.ok is True
    assert empty_cloud.interactions == []
    assert empty_cloud.notice == NO_DATA_DISCLAIMER_CLOUD

    # Recognized single drug with 0 interactions in Local -> disclaimer notice present
    empty_local = engine.analyze_local(["Advil"])
    assert empty_local.ok is True
    assert empty_local.interactions == []
    assert empty_local.notice == NO_DATA_DISCLAIMER_LOCAL


def test_explicit_fallback_marks_local_mode_transparently(tmp_path: Path) -> None:
    """Only when allow_explicit_fallback=True does Cloud failure run Local, with explicit notice."""
    db_path = _create_local_test_db(tmp_path / "local.db")
    engine = HybridEngine(
        local_engine=LocalInteractionEngine(db_path=db_path),
        cloud_engine=MagicMock(),
        network_checker=_make_network_checker(online=False),
        local_db_path=db_path,
    )

    res = engine.analyze(
        ["Coumadine", "Advil"],
        mode="CLOUD",
        allow_explicit_fallback=True,
    )
    assert res.ok is True
    assert res.mode == "LOCAL"
    assert res.fallback_used is True
    assert res.fallback_notice is not None
    assert "Local" in res.fallback_notice
    assert len(res.interactions) >= 1


def test_common_contract_populated_for_local_and_cloud(tmp_path: Path) -> None:
    """Both LOCAL and CLOUD produce standardized HybridInteraction and common result fields."""
    db_path = _create_local_test_db(tmp_path / "local.db")
    cloud_mock = MagicMock()
    cloud_mock.normalize_drug.side_effect = [
        Drug(raw_name="Coumadine", ingredient="warfarin", rxcui="11289", source="rxnorm"),
        Drug(raw_name="Advil", ingredient="ibuprofen", rxcui="5640", source="rxnorm"),
    ]
    cloud_inter = Interaction(
        item_a="warfarin",
        item_b="ibuprofen",
        kind="drug_drug",
        severity="RED",
        title="Warfarine + Ibuprofène",
        explanation_fr="Risque hémorragique majeur.",
        pharmacist_questions=["Éviter cette association ?"],
        source="openfda",
        original_excerpt="Concurrent use increases bleeding risk.",
        evidence=[{"source": "openfda", "section": "drug_interactions", "excerpt": "Concurrent use increases bleeding risk."}],
    )
    cloud_mock.check_interactions.return_value = [cloud_inter]
    cloud_mock.explain.return_value = [cloud_inter]

    engine = HybridEngine(
        local_engine=LocalInteractionEngine(db_path=db_path),
        cloud_engine=cloud_mock,
        network_checker=_make_network_checker(online=True),
        local_db_path=db_path,
    )

    local_res = engine.analyze(["Coumadine", "Advil"], mode="LOCAL")
    assert local_res.success is True
    assert local_res.engine_used == "LOCAL"
    assert local_res.medications == ["warfarin", "ibuprofen"]
    assert local_res.overall_severity == "RED"
    assert local_res.error is None
    assert local_res.analysis_timestamp
    assert "Base locale DDInter 2.0 (Offline)" in local_res.sources
    assert len(local_res.standardized_interactions) == 1
    std_local = local_res.standardized_interactions[0]
    assert isinstance(std_local, HybridInteraction)
    assert std_local.engine == "LOCAL"
    assert std_local.drug_a == "Warfarin"
    assert std_local.drug_b == "Ibuprofen"
    assert std_local.severity == "RED"
    assert std_local.mechanism is not None
    assert std_local.confidence is None
    local_dict = local_res.to_dict()
    assert local_dict["engine_used"] == "LOCAL"
    assert local_dict["overall_severity"] == "RED"
    assert len(local_dict["interactions"]) == 1

    cloud_res = engine.analyze(["Coumadine", "Advil"], mode="CLOUD")
    assert cloud_res.success is True
    assert cloud_res.engine_used == "CLOUD"
    assert cloud_res.medications == ["warfarin", "ibuprofen"]
    assert cloud_res.overall_severity == "RED"
    assert cloud_res.error is None
    assert cloud_res.sources == ["openfda"]
    assert len(cloud_res.standardized_interactions) == 1
    std_cloud = cloud_res.standardized_interactions[0]
    assert isinstance(std_cloud, HybridInteraction)
    assert std_cloud.engine == "CLOUD"
    assert std_cloud.drug_a == "warfarin"
    assert std_cloud.drug_b == "ibuprofen"
    assert std_cloud.original_excerpt == "Concurrent use increases bleeding risk."
    assert len(std_cloud.evidence) == 1
    assert std_cloud.confidence is None
    assert cloud_res.to_json()


def test_empty_interactions_has_unknown_overall_severity(tmp_path: Path) -> None:
    """No documented interactions must yield overall_severity='UNKNOWN', never 'GREEN'."""
    db_path = _create_local_test_db(tmp_path / "local.db")
    engine = HybridEngine(
        local_engine=LocalInteractionEngine(db_path=db_path),
        cloud_engine=MagicMock(),
        network_checker=_make_network_checker(online=False),
        local_db_path=db_path,
    )
    res = engine.analyze(["Advil"], mode="LOCAL")
    assert res.success is True
    assert res.standardized_interactions == []
    assert res.overall_severity == "UNKNOWN"


def test_hybrid_interaction_roundtrip_and_cloud_error_does_not_call_local() -> None:
    """HybridInteraction serializes cleanly and Cloud errors never invoke Local."""
    item = HybridInteraction(
        drug_a="warfarin",
        drug_b="aspirin",
        severity="RED",
        description="Risque hémorragique.",
        mechanism="Effet antiagrégant + anticoagulant.",
        recommendation="Demander un avis médical.",
        source="openfda",
        evidence=[{"source": "openfda", "excerpt": "Bleeding risk"}],
        confidence=None,
        engine="CLOUD",
    )
    restored = HybridInteraction.from_dict(item.to_dict())
    assert restored == item

    local_mock = MagicMock(spec=LocalInteractionEngine)
    cloud_mock = MagicMock()
    cloud_mock.normalize_drug.side_effect = RuntimeError("API down")
    engine = HybridEngine(
        local_engine=local_mock,
        cloud_engine=cloud_mock,
        network_checker=_make_network_checker(online=True),
    )
    err_res = engine.analyze(["Warfarine", "Aspirine"], mode="CLOUD")
    assert err_res.success is False
    assert err_res.overall_severity == "UNKNOWN"
    assert err_res.error is not None
    local_mock.analyze.assert_not_called()
