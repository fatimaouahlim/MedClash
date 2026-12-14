"""Offline tests for the Cloud-only interaction engine."""

from typing import Any
from unittest.mock import Mock

from tests.test_cloud_engine import engine_with_mocks, verified_evidence


def pair_evidence(
    active_ingredient: str,
    other_ingredient: str,
) -> dict[str, Any]:
    """Build a source-backed OpenFDA pair evidence fixture."""
    return {
        "status": "success",
        "evidence": [
            {
                "text": (
                    f"Concomitant use of {active_ingredient} and "
                    f"{other_ingredient} may increase a documented risk."
                ),
                "source": {
                    "name": "openFDA drug labeling",
                    "section": "drug_interactions",
                    "id": "label-1",
                },
                "active_ingredient": active_ingredient,
                "other_active_ingredient": other_ingredient,
            }
        ],
    }


def test_simple_medications_with_documented_cloud_evidence() -> None:
    """A pair is documented only from explicit Cloud evidence."""
    engine, rxnorm, openfda, _, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [["ibuprofen"], ["aspirin"]]
    openfda.find_pair_evidence.side_effect = lambda _, first, second: (
        pair_evidence(first, second)
    )

    result = engine.analyze_interactions(
        ["Ibuprofen", "Aspirin"], user_confirmed=True
    )
    pair = next(
        pair
        for pair in result["interaction_analysis"]["pairs"]
        if pair["status"] == "interaction_found"
    )

    assert pair["status"] == "interaction_found"
    assert pair["active_ingredients"] == ["ibuprofen", "aspirin"]
    assert pair["severity"] is None
    assert pair["evidence"][0]["source"] == "OpenFDA"
    assert pair["evidence"][0]["reference"]["id"] == "label-1"


def test_combined_product_checks_every_active_ingredient_pair() -> None:
    """Every ingredient pair is queried without flattening the product."""
    engine, rxnorm, openfda, _, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [
        ["famotidine", "ibuprofen"],
        ["aspirin"],
    ]
    openfda.find_pair_evidence.side_effect = lambda _, first, second: (
        pair_evidence(first, second)
        if first == "ibuprofen"
        else {"status": "success", "evidence": []}
    )

    result = engine.analyze_interactions(
        ["Duexis", "Aspirin"], user_confirmed=True
    )
    pair = next(
        pair
        for pair in result["interaction_analysis"]["pairs"]
        if pair["status"] == "interaction_found"
    )

    assert pair["status"] == "interaction_found"
    assert pair["active_ingredients"] == ["ibuprofen", "aspirin"]
    assert openfda.find_pair_evidence.call_count == 4


def test_observed_combined_products_generate_cross_product_pairs() -> None:
    """Only cross-product pairs are generated (2x3 = 6 pairs)."""
    engine, rxnorm, openfda, _, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [
        ["famotidine", "ibuprofen"],
        ["aspirin", "caffeine", "salicylamide"],
    ]
    openfda.find_pair_evidence.return_value = {
        "status": "success",
        "evidence": [],
    }

    result = engine.analyze_interactions(
        ["Duexis", "Combined analgesic"], user_confirmed=True
    )
    pairs = result["interaction_analysis"]["pairs"]

    assert len(pairs) == 6
    assert all(pair["status"] == "insufficient_data" for pair in pairs)
    assert openfda.find_pair_evidence.call_count == 12
    assert {
        tuple(pair["active_ingredients"])
        for pair in pairs
    } == {
        ("famotidine", "aspirin"),
        ("famotidine", "caffeine"),
        ("famotidine", "salicylamide"),
        ("ibuprofen", "aspirin"),
        ("ibuprofen", "caffeine"),
        ("ibuprofen", "salicylamide"),
    }


def test_four_ingredients_generate_exactly_four_cross_product_pairs() -> None:
    """The reported four-ingredient case produces exactly four cross-product pairs."""
    engine, rxnorm, openfda, _, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [
        ["famotidine", "ibuprofen"],
        ["aspirin", "codeine"],
    ]
    openfda.find_pair_evidence.return_value = {
        "status": "success",
        "evidence": [],
    }

    result = engine.analyze_interactions(
        ["Duexis", "Combination"],
        user_confirmed=True,
    )

    pairs = result["interaction_analysis"]["pairs"]
    assert len(pairs) == 4
    assert {
        tuple(pair["active_ingredients"])
        for pair in pairs
    } == {
        ("famotidine", "aspirin"),
        ("famotidine", "codeine"),
        ("ibuprofen", "aspirin"),
        ("ibuprofen", "codeine"),
    }


def test_three_medications_keep_each_pair_result_individual() -> None:
    """A documented pair does not hide insufficient results for other pairs."""
    engine, rxnorm, _, gemini, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [
        ["a"],
        ["b"],
        ["c"],
    ]

    result = engine.analyze_interactions(
        ["A", "B", "C"],
        user_confirmed=True,
        verified_interaction_evidence=verified_evidence(
            "A normalized", "B normalized"
        ),
    )
    pairs = result["interaction_analysis"]["pairs"]

    assert [pair["status"] for pair in pairs] == [
        "interaction_found",
        "insufficient_data",
        "insufficient_data",
    ]
    assert result["interaction_analysis"]["status"] == "interaction_found"
    assert gemini.explain_interaction.call_count == 1


def test_ambiguous_rxnorm_identity_blocks_pair_analysis() -> None:
    """An ambiguous identity never reaches OpenFDA pair evidence."""
    engine, _, openfda, _, _ = engine_with_mocks(
        identities={
            "Shared": {
                "status": "ambiguous",
                "matches": [
                    {"name": "Shared A", "rxcui": "10001"},
                    {"name": "Shared B", "rxcui": "10002"},
                ],
            }
        }
    )

    result = engine.analyze_interactions(
        ["Shared", "Aspirin"], user_confirmed=True
    )

    assert result["interaction_analysis"]["pairs"] == []
    assert result["requires_user_confirmation"] is True
    openfda.find_pair_evidence.assert_not_called()


def test_openfda_absence_is_insufficient_not_no_interaction() -> None:
    """An empty label search cannot produce a negative conclusion."""
    engine, rxnorm, openfda, gemini, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [["ibuprofen"], ["aspirin"]]
    openfda.find_pair_evidence.return_value = {
        "status": "not_found",
        "evidence": [],
    }

    result = engine.analyze_interactions(
        ["Ibuprofen", "Aspirin"], user_confirmed=True
    )
    pair = result["interaction_analysis"]["pairs"][0]

    assert pair["status"] == "insufficient_data"
    assert pair["conclusion"] == "Données insuffisantes"
    assert "absence d'interaction" not in pair["description"].casefold()
    gemini.explain_interaction.assert_not_called()


def test_openfda_unavailable_returns_partial_insufficient_result() -> None:
    """A Cloud source failure is explicit and remains inconclusive."""
    engine, rxnorm, openfda, _, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [["ibuprofen"], ["aspirin"]]
    openfda.find_pair_evidence.side_effect = TimeoutError("offline")

    result = engine.analyze_interactions(
        ["Ibuprofen", "Aspirin"], user_confirmed=True
    )

    assert result["interaction_analysis"]["pairs"][0]["status"] == "insufficient_data"
    assert result["errors"][0]["stage"] == "openfda"
    assert result["status"] == "partial"


def test_external_evidence_requires_reference() -> None:
    """Unreferenced caller evidence is rejected before Gemini."""
    engine, rxnorm, _, gemini, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [["ibuprofen"], ["aspirin"]]

    result = engine.analyze_interactions(
        ["Ibuprofen", "Aspirin"],
        user_confirmed=True,
        verified_interaction_evidence=[
            {
                "participants": ["Ibuprofen", "Aspirin"],
                "text": "Documented interaction.",
                "source": {"name": "External source"},
            }
        ],
    )

    assert result["interaction_analysis"]["pairs"][0]["status"] == "insufficient_data"
    assert result["errors"][0]["code"] == "invalid_evidence"
    gemini.explain_interaction.assert_not_called()


def test_external_source_fields_are_preserved_without_inference() -> None:
    """Only source-provided severity, mechanism, and recommendations survive."""
    engine, rxnorm, _, _, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [["ibuprofen"], ["aspirin"]]
    evidence = verified_evidence("Ibuprofen", "Aspirin")[0]
    evidence.update(
        {
            "severity": "source-defined-major",
            "mechanism": "Source-defined mechanism.",
            "recommendations": ["Consult the source-defined precaution."],
        }
    )

    result = engine.analyze_interactions(
        ["Ibuprofen", "Aspirin"],
        user_confirmed=True,
        verified_interaction_evidence=[evidence],
    )
    pair = result["interaction_analysis"]["pairs"][0]

    assert pair["severity"] == "source-defined-major"
    assert pair["mechanism"] == "Source-defined mechanism."
    assert pair["recommendations"] == [
        "Consult the source-defined precaution."
    ]


def test_gemini_error_does_not_change_documented_conclusion() -> None:
    """Gemini failure affects only the explanation."""
    engine, rxnorm, _, gemini, _ = engine_with_mocks(
        gemini_exception=TimeoutError("offline")
    )
    rxnorm.get_active_ingredients.side_effect = [["ibuprofen"], ["aspirin"]]

    result = engine.analyze_interactions(
        ["Ibuprofen", "Aspirin"],
        user_confirmed=True,
        verified_interaction_evidence=verified_evidence(
            "Ibuprofen", "Aspirin"
        ),
    )

    assert result["interaction_analysis"]["pairs"][0]["status"] == "interaction_found"
    assert result["interaction_analysis"]["findings"][0]["status"] == "error"
    assert result["errors"][0]["stage"] == "gemini"


def test_missing_composition_returns_insufficient_data() -> None:
    """An unavailable ingredient list blocks the concerned pair."""
    engine, rxnorm, openfda, _, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [[], ["aspirin"]]

    result = engine.analyze_interactions(
        ["Ibuprofen", "Aspirin"], user_confirmed=True
    )

    assert result["interaction_analysis"]["pairs"][0]["status"] == "insufficient_data"
    openfda.find_pair_evidence.assert_not_called()
