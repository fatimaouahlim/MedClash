"""Comprehensive tests for the refactored Cloud MedClash architecture."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from services.cloud_engine import CloudEngine
from services.explainer import Explainer
from services.ingredient_resolver import (
    IngredientResolver,
    ResolvedProduct,
    ResolverOfflineError,
    format_french_display_name,
    normalize_ingredient,
)
from services.interaction_store import InteractionStore, StoreUnavailableError
from services.network_checker import NetworkChecker
from services.sync_manager import SyncManager
from tests.fixtures.create_mini_db import create_mini_interactions_db
from ui.results_view import format_results_as_text


@pytest.fixture()
def mini_db(tmp_path: Path) -> Path:
    return create_mini_interactions_db(tmp_path / "mini_interactions.db")


def _make_resolver(mapping: dict[str, list[ResolvedProduct]]) -> IngredientResolver:
    resolver = MagicMock(spec=IngredientResolver)
    resolver.resolve.side_effect = lambda name: mapping.get(name, [])
    return resolver


def test_excedrin_and_codeine_ibuprofen_pair_logic(mini_db: Path) -> None:
    store = InteractionStore(str(mini_db))
    explainer = Explainer(gemini_service=None)
    products = {
        "Excedrin": [
            ResolvedProduct(
                input_name="Excedrin",
                rxcui="1",
                rxnorm_name="acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet [Excedrin]",
                display_name_fr="Excedrin (paracétamol, aspirine, caféine)",
                ingredients=["acetaminophen", "aspirin", "caffeine"],
                is_combination=True,
                confidence=1.0,
            )
        ],
        "codeine ibuprofen": [
            ResolvedProduct(
                input_name="codeine ibuprofen",
                rxcui="2",
                rxnorm_name="codeine phosphate 20 MG / ibuprofen 300 MG Oral Tablet",
                display_name_fr="Codéine + Ibuprofène",
                ingredients=["codeine", "ibuprofen"],
                is_combination=True,
                confidence=1.0,
            )
        ],
    }
    engine = CloudEngine(_make_resolver(products), store, explainer)
    result = engine.analyze(["Excedrin", "codeine ibuprofen"])

    assert result["mode"] == "cloud"
    pairs = result["interaction_analysis"]["pairs"]
    pair_keys = {frozenset((p["drug_a"], p["drug_b"])): p for p in pairs}

    # Intra-Excedrin pair skipped
    assert frozenset(("acetaminophen", "aspirin")) not in pair_keys
    assert frozenset(("acetaminophen", "caffeine")) not in pair_keys
    assert frozenset(("codeine", "ibuprofen")) not in pair_keys

    # aspirin + ibuprofen -> YELLOW (Moderate)
    asp_ibu = pair_keys[frozenset(("aspirin", "ibuprofen"))]
    assert asp_ibu["color"] == "YELLOW"
    assert asp_ibu["severity"] == "Moderate"

    # Known ingredients with no row against codeine -> GREEN, never RED
    for other in ("aspirin", "acetaminophen", "caffeine"):
        pair = pair_keys[frozenset((other, "codeine"))]
        assert pair["color"] == "GREEN"
        assert pair["status"] == "no_interaction_found"


def test_excedrin_pm_triggers_red_for_codeine_diphenhydramine(mini_db: Path) -> None:
    store = InteractionStore(str(mini_db))
    explainer = Explainer(gemini_service=None)
    products = {
        "Excedrin PM": [
            ResolvedProduct(
                input_name="Excedrin PM",
                rxcui="10",
                rxnorm_name="{100 (acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet [Excedrin]) / 24 (acetaminophen 250 MG / aspirin 250 MG / diphenhydramine citrate 38 MG Oral Tablet [Excedrin PM Triple Action]) } Pack [Excedrin PM Triple Action Caplets and Excedrin Extra Strength Pain Reliever]",
                display_name_fr="Paracétamol + Aspirine + Caféine + Diphénhydramine",
                ingredients=["acetaminophen", "aspirin", "caffeine", "diphenhydramine"],
                is_combination=True,
                confidence=1.0,
            )
        ],
        "codeine": [
            ResolvedProduct(
                input_name="codeine",
                rxcui="11",
                rxnorm_name="codeine phosphate 30 MG Oral Tablet",
                display_name_fr="Codéine",
                ingredients=["codeine"],
                is_combination=False,
                confidence=1.0,
            )
        ],
    }
    engine = CloudEngine(_make_resolver(products), store, explainer)
    result = engine.analyze(["Excedrin PM", "codeine"])
    pairs = result["interaction_analysis"]["pairs"]
    cod_diph = next(
        p for p in pairs if {p["drug_a"], p["drug_b"]} == {"codeine", "diphenhydramine"}
    )
    assert cod_diph["color"] == "RED"
    assert cod_diph["severity"] == "Major"


def test_duexis_and_aspirin_codeine_evaluates_exact_4_pairs(mini_db: Path) -> None:
    store = InteractionStore(str(mini_db))
    explainer = Explainer(gemini_service=None)
    products = {
        "Duexis": [
            ResolvedProduct(
                input_name="Duexis",
                rxcui="20",
                rxnorm_name="famotidine 26.6 MG / ibuprofen 800 MG Oral Tablet [Duexis]",
                display_name_fr="Duexis (famotidine, ibuprofène)",
                ingredients=["famotidine", "ibuprofen"],
                is_combination=True,
                confidence=1.0,
            )
        ],
        "aspirin codeine": [
            ResolvedProduct(
                input_name="aspirin codeine",
                rxcui="21",
                rxnorm_name="aspirin 325 MG / codeine phosphate 60 MG Oral Tablet",
                display_name_fr="Aspirine + Codéine",
                ingredients=["aspirin", "codeine"],
                is_combination=True,
                confidence=1.0,
            )
        ],
    }
    engine = CloudEngine(_make_resolver(products), store, explainer)
    result = engine.analyze(["Duexis", "aspirin codeine"])
    pairs = result["interaction_analysis"]["pairs"]
    assert len(pairs) == 4
    evaluated = {frozenset((p["drug_a"], p["drug_b"])) for p in pairs}
    assert evaluated == {
        frozenset(("famotidine", "aspirin")),
        frozenset(("famotidine", "codeine")),
        frozenset(("ibuprofen", "aspirin")),
        frozenset(("ibuprofen", "codeine")),
    }


def test_unknown_ingredient_is_never_green(mini_db: Path) -> None:
    store = InteractionStore(str(mini_db))
    explainer = Explainer(gemini_service=None)
    products = {
        "warfarin": [ResolvedProduct("warfarin", "30", "warfarin", "Warfarine", ["warfarin"], False, 1.0)],
        "unknown_herb": [ResolvedProduct("unknown_herb", "31", "unknown_herb", "Unknown_herb", ["unknown_herb"], False, 1.0)],
    }
    engine = CloudEngine(_make_resolver(products), store, explainer)
    result = engine.analyze(["warfarin", "unknown_herb"])
    pair = result["interaction_analysis"]["pairs"][0]
    assert pair["color"] == "NOT_COVERED"
    assert pair["status"] == "insufficient_data"


def test_gemini_down_uses_french_templates_and_cannot_alter_severity(mini_db: Path) -> None:
    store = InteractionStore(str(mini_db))

    # Case 1: Gemini raises / errors -> French template used
    broken_gemini = MagicMock()
    broken_gemini.explain_interaction.side_effect = RuntimeError("timeout")
    explainer = Explainer(broken_gemini)
    out = explainer.explain(
        drug_a_fr="Codéine",
        drug_b_fr="Diphénhydramine",
        drug_a_en="codeine",
        drug_b_en="diphenhydramine",
        severity="Major",
        source_description="Additive CNS depression.",
        source_name="DDInter 2.0",
    )
    assert out.used_gemini is False
    assert out.severity == "Major"
    assert "somnolence" in out.explanation.casefold() or "sédatifs" in out.explanation.casefold()
    assert len(out.questions) == 2

    # Case 2: Gemini tries to downgrade severity -> Explainer preserves original severity
    tampering_gemini = MagicMock()
    tampering_gemini.explain_interaction.return_value = {
        "status": "success",
        "data": {
            "title": "Codéine + Diphénhydramine",
            "explanation": "Cette association peut augmenter la somnolence. Demandez conseil à votre pharmacien.",
            "severity": "Minor",
            "pharmacist_questions": [
                "Puis-je associer Codéine et Diphénhydramine ?",
                "Quels signes surveiller avec Codéine et Diphénhydramine ?",
            ],
        },
    }
    explainer2 = Explainer(tampering_gemini)
    out2 = explainer2.explain(
        drug_a_fr="Codéine",
        drug_b_fr="Diphénhydramine",
        drug_a_en="codeine",
        drug_b_en="diphenhydramine",
        severity="Major",
        source_description="Additive CNS depression.",
        source_name="DDInter 2.0",
    )
    assert out2.severity == "Major"
    assert out2.used_gemini is True


def test_sync_manager_fallback_modes_and_thread_safety(mini_db: Path, tmp_path: Path) -> None:
    cache_db = tmp_path / "cache.db"
    checker = MagicMock()
    checker.is_online.return_value = True

    cloud = MagicMock()
    cloud.analyze.return_value = {
        "status": "success",
        "medications": [{"original_name": "aspirin", "display_name": "Aspirine"}],
        "foods": [],
        "interaction_analysis": {"status": "no_interaction_found", "pairs": []},
        "errors": [],
    }
    local = MagicMock()
    local.analyze.return_value = {
        "status": "success",
        "medications": [{"original_name": "aspirin", "display_name": "Aspirine"}],
        "foods": [],
        "interaction_analysis": {"status": "no_interaction_found", "pairs": []},
        "errors": [],
    }

    sync = SyncManager(checker, cloud, local_engine=local, cache_db_path=str(cache_db))

    # 1. Online -> cloud mode, populates cache
    res_cloud = sync.analyze(["aspirin"])
    assert res_cloud["mode"] == "cloud"

    # 2. Cloud fails -> local mode
    cloud.analyze.side_effect = StoreUnavailableError("missing")
    res_local = sync.analyze(["aspirin"])
    assert res_local["mode"] == "local"

    # 3. Offline and no local -> cache mode
    checker.is_online.return_value = False
    sync_no_local = SyncManager(checker, cloud, local_engine=None, cache_db_path=str(cache_db))
    res_cache = sync_no_local.analyze(["aspirin"])
    assert res_cache["mode"] == "cache"

    # 4. Offline, no local, cache miss -> clear French error
    res_miss = sync_no_local.analyze(["warfarin"])
    assert res_miss["status"] == "error"
    assert "Hors-ligne" in res_miss["errors"][0]["message"]

    # 5. Thread-safe InteractionStore concurrent reads
    store = InteractionStore(str(mini_db))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: store.get_pair("warfarin", "aspirin"), range(12)))
    assert all(r is not None and r.severity == "Major" for r in results)


def test_network_checker_timeout_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    checker = NetworkChecker()
    monkeypatch.setattr(checker, "_probe_rxnav", lambda _d: False)
    monkeypatch.setattr(checker, "_probe_fallback", lambda _d: False)
    assert checker.is_online(timeout=0.1) is False


def test_display_name_strips_pack_noise_and_normalization() -> None:
    assert normalize_ingredient("Codeine Phosphate") == "codeine"
    assert normalize_ingredient("Paracetamol") == "acetaminophen"
    assert normalize_ingredient("Acetylsalicylic Acid") == "aspirin"

    pack_name = "{100 (acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet [Excedrin]) / 24 (acetaminophen 250 MG / aspirin 250 MG / diphenhydramine citrate 38 MG Oral Tablet [Excedrin PM Triple Action]) } Pack [Excedrin PM Triple Action Caplets and Excedrin Extra Strength Pain Reliever]"
    fr = format_french_display_name(pack_name, ["acetaminophen", "aspirin", "caffeine", "diphenhydramine"])
    assert "Pack" not in fr
    assert "{" not in fr
    assert "250 MG" not in fr
    assert "Paracétamol" in fr


def test_format_results_as_text_contract_and_no_debug_by_default(
    mini_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MEDCLASH_DEBUG", raising=False)
    store = InteractionStore(str(mini_db))
    explainer = Explainer(gemini_service=None)
    products = {
        "Excedrin": [
            ResolvedProduct("Excedrin", "1", "Excedrin", "Excedrin (paracétamol, aspirine, caféine)", ["acetaminophen", "aspirin", "caffeine"], True, 1.0)
        ],
        "codeine ibuprofen": [
            ResolvedProduct("codeine ibuprofen", "2", "codeine ibuprofen", "Codéine + Ibuprofène", ["codeine", "ibuprofen"], True, 1.0)
        ],
        "unknown": [
            ResolvedProduct("unknown", "3", "unknown", "Substance X", ["substance_x"], False, 1.0)
        ],
    }
    engine = CloudEngine(_make_resolver(products), store, explainer)
    result = engine.analyze(["Excedrin", "codeine ibuprofen", "unknown"], foods=["Grapefruit"])
    text = format_results_as_text(result)

    assert "[YELLOW] Aspirine + Ibuprofène" in text
    assert "DDInter 2.0" in text
    assert "Pairs with no information found" in text
    assert "Educational tool for understanding medication safety" in text
    assert "MEDCLASH_DEBUG=1" not in text
    assert "Diagnostic technique" not in text


@pytest.mark.live
def test_live_rxnorm_smoke() -> None:
    """Live RxNorm smoke test (skipped by default; run with pytest -m live)."""
    resolver = IngredientResolver(timeout=15.0)
    queries = [
        "Excedrin",
        "Excedrin PM Triple Action",
        "Duexis",
        "aspirin 325 mg codeine 60 mg",
        "codeine ibuprofen",
        "warfarin",
        "Advil",
        "Doliprane",
    ]
    for query in queries:
        try:
            product = resolver.resolve_best(query)
        except ResolverOfflineError as exc:
            pytest.skip(f"Offline or RxNorm unreachable: {exc}")
        print(f"LIVE RXNORM: {query!r} -> {product}")
        assert product is not None or query == "Doliprane"
