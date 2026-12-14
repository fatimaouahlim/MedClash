"""Tests for explicit RxNorm candidate selection."""

from typing import Any

from ui.mobile_view import _confirmed_identity_records

from tests.test_cloud_engine import engine_with_mocks, safety_information


def candidate(
    rxcui: str,
    name: str,
    *,
    dosage: str | None = "200 mg",
    form: str | None = "tablet",
    brand: str | None = None,
) -> dict[str, Any]:
    """Build a complete RxNorm candidate fixture."""
    return {
        "name": name,
        "normalized_name": name,
        "rxcui": rxcui,
        "synonym": None,
        "dosage": dosage,
        "form": form,
        "brand": brand,
    }


def test_one_rxnorm_candidate_is_presented_without_analysis() -> None:
    """A unique candidate is shown for explicit confirmation, not selected."""
    engine, rxnorm, openfda, gemini, _ = engine_with_mocks(
        identities={
            "Ibuprofen": {
                "status": "matched",
                "name": "Ibuprofen 200 MG Oral Tablet",
                "rxcui": "10001",
            }
        }
    )
    rxnorm.get_candidate_details.return_value = candidate(
        "10001", "Ibuprofen 200 MG Oral Tablet"
    )

    result = engine.resolve_medications(["Ibuprofen"])

    assert result["medications"][0]["candidates"] == [
        candidate("10001", "Ibuprofen 200 MG Oral Tablet")
    ]
    assert result["requires_user_confirmation"] is True
    openfda.get_drug_information.assert_not_called()
    gemini.explain_interaction.assert_not_called()


def test_multiple_rxnorm_candidates_are_all_preserved() -> None:
    """Every returned candidate remains available for the user."""
    candidates = [
        {"name": "Aspirin 81 MG Oral Tablet", "rxcui": "20001"},
        {"name": "Aspirin 325 MG Oral Tablet", "rxcui": "20002"},
    ]
    engine, rxnorm, openfda, _, _ = engine_with_mocks(
        identities={"Aspirin": {"status": "ambiguous", "matches": candidates}}
    )
    rxnorm.get_candidate_details.side_effect = [
        candidate("20001", "Aspirin 81 MG Oral Tablet", dosage="81 mg"),
        candidate("20002", "Aspirin 325 MG Oral Tablet", dosage="325 mg"),
    ]

    result = engine.resolve_medications(["Aspirin"])

    assert [item["rxcui"] for item in result["medications"][0]["candidates"]] == [
        "20001",
        "20002",
    ]
    openfda.get_drug_information.assert_not_called()


def test_user_can_select_one_candidate() -> None:
    """A selected RxCUI produces one exact identity record."""
    medications = [
        {
            "original_name": "Aspirin",
            "candidates": [
                candidate("20001", "Aspirin 81 MG Oral Tablet", dosage="81 mg"),
                candidate("20002", "Aspirin 325 MG Oral Tablet", dosage="325 mg"),
            ],
        }
    ]

    records, missing = _confirmed_identity_records(medications, {0: "20002"})

    assert missing is False
    assert records == [
        {
            "original_name": "Aspirin",
            "name": "Aspirin 325 MG Oral Tablet",
            "rxcui": "20002",
        }
    ]


def test_user_can_modify_selected_candidate() -> None:
    """Changing the radio choice replaces the previous identity record."""
    medications = [
        {
            "original_name": "Aspirin",
            "candidates": [
                candidate("20001", "Aspirin 81 MG Oral Tablet", dosage="81 mg"),
                candidate("20002", "Aspirin 325 MG Oral Tablet", dosage="325 mg"),
            ],
        }
    ]

    first_records, _ = _confirmed_identity_records(medications, {0: "20001"})
    changed_records, _ = _confirmed_identity_records(medications, {0: "20002"})

    assert first_records[0]["rxcui"] == "20001"
    assert changed_records[0]["rxcui"] == "20002"


def test_refusing_all_candidates_blocks_analysis() -> None:
    """Choosing the explicit refusal option cannot create an identity."""
    engine, rxnorm, openfda, gemini, _ = engine_with_mocks()
    medications = [
        {
            "original_name": "Aspirin",
            "candidates": [
                candidate("20001", "Aspirin 81 MG Oral Tablet", dosage="81 mg")
            ],
        }
    ]

    records, missing = _confirmed_identity_records(
        medications, {0: "__none__"}
    )

    assert records == []
    assert missing is True
    rxnorm.normalize_drug_name.assert_not_called()
    openfda.get_drug_information.assert_not_called()
    gemini.explain_interaction.assert_not_called()


def test_analysis_is_blocked_until_every_identity_is_confirmed() -> None:
    """An empty selection list cannot pass the engine confirmation gate."""
    engine, rxnorm, openfda, gemini, _ = engine_with_mocks()

    result = engine.analyze_interactions(
        ["Ibuprofen", "Aspirin"],
        user_confirmed=True,
        confirmed_identities=[],
    )

    assert result["status"] == "partial"
    assert result["requires_user_confirmation"] is True
    assert result["errors"][0]["code"] == "incomplete_identity_confirmation"
    rxnorm.normalize_drug_name.assert_not_called()
    openfda.get_drug_information.assert_not_called()
    gemini.explain_interaction.assert_not_called()


def test_selected_rxcui_is_verified_and_transmitted_to_analysis() -> None:
    """Only the selected RxNorm candidate reaches OpenFDA and the result."""
    selected_name = "Aspirin 325 MG Oral Tablet"
    engine, rxnorm, openfda, _, _ = engine_with_mocks(
        identities={
            "Aspirin": {
                "status": "ambiguous",
                "matches": [
                    {"name": "Aspirin 81 MG Oral Tablet", "rxcui": "20001"},
                    {"name": selected_name, "rxcui": "20002"},
                ],
            }
        },
        safety={selected_name: safety_information()},
    )

    result = engine.analyze_interactions(
        ["Aspirin"],
        user_confirmed=True,
        confirmed_identities=[
            {
                "original_name": "Aspirin",
                "name": selected_name,
                "rxcui": "20002",
            }
        ],
    )

    assert result["medications"][0]["rxcui"] == "20002"
    assert result["medications"][0]["normalized_name"] == selected_name
    rxnorm.normalize_drug_name.assert_called_once_with("Aspirin")
    openfda.get_drug_information.assert_called_once_with(selected_name)
