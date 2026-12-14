"""Offline tests for CloudEngine orchestration and safety gates."""

from typing import Any
from unittest.mock import Mock, patch

import pytest

from services.cloud_engine import CloudEngine
from services.rxnorm_service import RxNormAPIError, RxNormNetworkError


def safety_information(
    status: str = "success",
    *,
    drug_interactions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a minimal OpenFDA-shaped response without medical assertions."""
    return {
        "drug_name": "Example concept",
        "brand_name": [],
        "generic_name": [],
        "manufacturer": [],
        "warnings": {
            "warnings": [],
            "warnings_and_cautions": [],
            "boxed_warning": [],
        },
        "contraindications": [],
        "precautions": [],
        "drug_interactions": drug_interactions or [],
        "food_interactions": [],
        "source": {"name": "openFDA drug labeling"},
        "status": status,
    }


def engine_with_mocks(
    *,
    identities: dict[str, dict[str, Any]] | None = None,
    safety: dict[str, dict[str, Any]] | None = None,
    gemini_result: dict[str, Any] | None = None,
    rxnorm_exception: Exception | None = None,
    openfda_exception: Exception | None = None,
    gemini_exception: Exception | None = None,
) -> tuple[CloudEngine, Mock, Mock, Mock, Mock]:
    """Create an engine with injectable mocked service instances."""
    rxnorm = Mock()
    openfda = Mock()
    gemini = Mock()
    ocr = Mock()
    identities = identities or {}
    safety = safety or {}

    def normalize(name: str) -> dict[str, Any]:
        if rxnorm_exception is not None:
            raise rxnorm_exception
        return identities.get(
            name,
            {"status": "matched", "name": f"{name} normalized", "rxcui": "10001"},
        )

    def get_information(name: str) -> dict[str, Any]:
        if openfda_exception is not None:
            raise openfda_exception
        return safety.get(name, safety_information())

    rxnorm.normalize_drug_name.side_effect = normalize
    rxnorm.get_active_ingredients.side_effect = (
        lambda rxcui: [f"ingredient-{rxcui}"]
    )
    openfda.get_drug_information.side_effect = get_information
    openfda.find_pair_evidence.return_value = {
        "status": "success",
        "evidence": [],
    }
    if gemini_exception is not None:
        gemini.explain_interaction.side_effect = gemini_exception
    else:
        gemini.explain_interaction.return_value = gemini_result or {
            "status": "success",
            "data": {
                "title": "Source explanation",
                "explanation": "A source documents the supplied information.",
                "recommendation": "Ask a pharmacist about this information.",
                "pharmacist_questions": ["What does this source say?"],
                "source_summary": "Based only on supplied evidence.",
            },
            "error": None,
            "source": {"model": "configured-gemini-model"},
        }

    engine = CloudEngine(
        rxnorm_service=rxnorm,
        openfda_service=openfda,
        gemini_service=gemini,
        ocr_service=ocr,
    )
    return engine, rxnorm, openfda, gemini, ocr


def verified_evidence(
    first: str = "Example A",
    second: str = "Example B",
) -> list[dict[str, Any]]:
    """Build externally sourced pair evidence for testing the Gemini path."""
    return [
        {
            "participants": [first, second],
            "text": "Source-provided pair-specific text.",
            "source": {"name": "Verified source"},
            "reference": {"id": "record-1"},
        }
    ]


def confirmed_ocr_result() -> dict[str, Any]:
    """Create a CloudOCRService-shaped result that remains unconfirmed."""
    return {
        "status": "success",
        "medications": [
            {
                "name": "Example A",
                "dosage": "10 mg",
                "form": None,
                "frequency": None,
                "duration": None,
                "instructions": None,
                "raw_text": "Example A 10 mg",
                "needs_confirmation": True,
            }
        ],
        "raw_text": "Example A 10 mg",
        "warnings": [],
        "source": {"provider": "Gemini Vision OCR"},
        "requires_user_confirmation": True,
        "error": None,
    }


def test_initialization_injects_services_without_network_calls() -> None:
    """Injected dependencies are retained and no service method is called."""
    engine, rxnorm, openfda, gemini, ocr = engine_with_mocks()

    assert engine.rxnorm_service is rxnorm
    assert engine.openfda_service is openfda
    assert engine.gemini_service is gemini
    assert engine.ocr_service is ocr
    rxnorm.normalize_drug_name.assert_not_called()
    openfda.get_drug_information.assert_not_called()
    gemini.explain_interaction.assert_not_called()


def test_default_initialization_constructs_services_without_network_calls() -> None:
    """Default dependencies are constructed only; no endpoint is queried."""
    with (
        patch("services.cloud_engine.RxNormService") as rxnorm_factory,
        patch("services.cloud_engine.OpenFDAService") as openfda_factory,
        patch("services.cloud_engine.GeminiService") as gemini_factory,
        patch("services.cloud_engine.CloudOCRService") as ocr_factory,
    ):
        engine = CloudEngine()

    assert engine.rxnorm_service is rxnorm_factory.return_value
    assert engine.openfda_service is openfda_factory.return_value
    assert engine.gemini_service is gemini_factory.return_value
    assert engine.ocr_service is ocr_factory.return_value
    rxnorm_factory.assert_called_once_with()
    openfda_factory.assert_called_once_with()
    gemini_factory.assert_called_once_with()
    ocr_factory.assert_called_once_with()


def test_analyze_one_confirmed_medication_returns_identity_and_safety() -> None:
    """A confirmed medicine is normalized and enriched from OpenFDA."""
    engine, rxnorm, openfda, gemini, _ = engine_with_mocks(
        identities={
            "User spelling": {
                "status": "matched",
                "name": "Canonical example",
                "rxcui": "12345",
            }
        },
        safety={"Canonical example": safety_information()},
    )

    result = engine.analyze_interactions(["User spelling"], user_confirmed=True)

    assert result["status"] == "partial"
    assert result["medications"][0]["original_name"] == "User spelling"
    assert result["medications"][0]["normalized_name"] == "Canonical example"
    assert result["medications"][0]["rxcui"] == "12345"
    assert result["medications"][0]["safety_information"]["status"] == "success"
    assert result["requires_user_confirmation"] is False
    assert result["is_exhaustive"] is False
    assert result["source"] == ["RxNorm", "OpenFDA"]
    rxnorm.normalize_drug_name.assert_called_once_with("User spelling")
    openfda.get_drug_information.assert_called_once_with("Canonical example")
    gemini.explain_interaction.assert_not_called()


def test_multiple_medications_are_processed_without_pairwise_claims() -> None:
    """Per-drug label text is not presented as evidence for a specific pair."""
    engine, rxnorm, _, gemini, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [
        ["ingredient-a"],
        ["ingredient-b"],
    ]

    result = engine.analyze_interactions(
        ["Example A", "Example B"],
        user_confirmed=True,
    )

    assert len(result["medications"]) == 2
    assert result["status"] == "partial"
    assert result["interaction_analysis"]["pairs"][0]["status"] == "insufficient_data"
    assert len(result["interaction_analysis"]["unsupported_pairs"]) == 1
    assert result["is_exhaustive"] is False
    assert "ne prouve pas l'absence" in result["interaction_analysis"]["message"]
    gemini.explain_interaction.assert_not_called()


def test_not_found_medication_does_not_call_openfda() -> None:
    """A medication absent from RxNorm is retained and reported."""
    engine, _, openfda, _, _ = engine_with_mocks(
        identities={"Unknown": {"status": "not_found", "matches": []}}
    )

    result = engine.analyze_interactions(["Unknown"], user_confirmed=True)

    assert result["status"] == "partial"
    assert result["medications"][0]["identity_status"] == "not_found"
    assert result["errors"][0]["code"] == "drug_not_found"
    openfda.get_drug_information.assert_not_called()


def test_ambiguous_rxnorm_results_are_not_arbitrarily_selected() -> None:
    """All candidates are preserved and OpenFDA is skipped for ambiguous names."""
    candidates = [
        {"name": "Candidate A", "rxcui": "10001"},
        {"name": "Candidate B", "rxcui": "10002"},
    ]
    engine, _, openfda, _, _ = engine_with_mocks(
        identities={
            "Shared": {"status": "ambiguous", "matches": candidates}
        }
    )

    result = engine.analyze_interactions(["Shared"], user_confirmed=True)

    assert result["medications"][0]["identity_status"] == "ambiguous"
    assert result["medications"][0]["candidates"] == candidates
    assert result["errors"][0]["code"] == "ambiguous_result"
    assert result["requires_user_confirmation"] is True
    openfda.get_drug_information.assert_not_called()


@pytest.mark.parametrize(
    ("exception", "expected_code"),
    [
        (TimeoutError("timeout"), "timeout"),
        (RxNormNetworkError("private transport detail"), "network_error"),
        (RxNormAPIError("private API detail"), "api_error"),
        (RuntimeError("unexpected failure"), "unexpected_error"),
    ],
)
def test_rxnorm_errors_are_classified(
    exception: Exception, expected_code: str
) -> None:
    """RxNorm failures are returned explicitly and do not crash the request."""
    engine, _, _, _, _ = engine_with_mocks(rxnorm_exception=exception)

    result = engine.analyze_interactions(["Example"], user_confirmed=True)

    assert result["status"] == "error"
    assert result["errors"][0]["stage"] == "rxnorm"
    assert result["errors"][0]["code"] == expected_code


def test_one_failed_medication_does_not_block_other_medications() -> None:
    """Mixed success and RxNorm failure return partial results, not a crash."""
    engine, rxnorm, openfda, _, _ = engine_with_mocks()

    def normalize(name: str) -> dict[str, Any]:
        if name == "Unavailable":
            raise TimeoutError("temporary timeout")
        return {"status": "matched", "name": name, "rxcui": "10001"}

    rxnorm.normalize_drug_name.side_effect = normalize

    result = engine.analyze_interactions(
        ["Available", "Unavailable"],
        user_confirmed=True,
    )

    assert result["status"] == "partial"
    assert [item["identity_status"] for item in result["medications"]] == [
        "matched",
        "error",
    ]
    assert len(result["errors"]) == 1
    openfda.get_drug_information.assert_called_once_with("Available")


def test_openfda_exception_does_not_discard_successful_rxnorm_identity() -> None:
    """A per-service error is attached to the drug and keeps its RxCUI."""
    engine, _, _, _, _ = engine_with_mocks(
        openfda_exception=ConnectionError("private connection details")
    )

    result = engine.analyze_interactions(["Example"], user_confirmed=True)

    assert result["status"] == "partial"
    assert result["medications"][0]["rxcui"] == "10001"
    assert result["medications"][0]["safety_information"] is None
    assert result["errors"][0]["stage"] == "openfda"
    assert result["errors"][0]["code"] == "network_error"
    assert "private connection details" not in str(result)


def test_partial_openfda_information_is_preserved_and_flagged() -> None:
    """Incomplete source sections lower the result status and remain visible."""
    partial = safety_information(
        "partial",
        drug_interactions=[
            {
                "text": "Original label section.",
                "source": {"name": "openFDA"},
            }
        ],
    )
    engine, _, _, _, _ = engine_with_mocks(
        safety={"Example normalized": partial}
    )

    result = engine.analyze_interactions(["Example"], user_confirmed=True)

    assert result["status"] == "partial"
    assert result["medications"][0]["safety_information"] == partial
    assert result["warnings"][0]["code"] == "incomplete_label_data"


def test_missing_interaction_data_never_implies_no_interaction() -> None:
    """An empty result clearly retains uncertainty and non-exhaustive status."""
    engine, rxnorm, _, gemini, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [
        ["ingredient-a"],
        ["ingredient-b"],
    ]

    result = engine.analyze_interactions(["Example A", "Example B"], user_confirmed=True)

    assert result["interaction_analysis"]["status"] == "insufficient_data"
    assert result["interaction_analysis"]["is_exhaustive"] is False
    assert "absence" in result["interaction_analysis"]["message"]
    assert result["interaction_analysis"]["pairs"][0]["status"] == "insufficient_data"
    gemini.explain_interaction.assert_not_called()


def test_gemini_is_called_only_for_sourced_pair_evidence() -> None:
    """Verified pair evidence is passed with traceable sources to Gemini."""
    evidence = verified_evidence()
    engine, rxnorm, _, gemini, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [
        ["ingredient-a"],
        ["ingredient-b"],
    ]

    result = engine.analyze_interactions(
        ["Example A", "Example B"],
        user_confirmed=True,
        verified_interaction_evidence=evidence,
    )

    assert result["interaction_analysis"]["pairs"][0]["status"] == "interaction_found"
    assert result["interaction_analysis"]["findings"][0]["status"] == "success"
    assert result["interaction_analysis"]["findings"][0]["evidence"] == evidence
    gemini.explain_interaction.assert_called_once()
    request_data = gemini.explain_interaction.call_args.args[0]
    assert request_data["documented_interaction"][0]["text"] == evidence[0]["text"]
    assert request_data["sources"] == [evidence[0]["source"]]
    assert "severity" not in request_data


def test_gemini_error_is_reported_without_claiming_an_interaction() -> None:
    """A failed Gemini explanation remains an error and retains source evidence."""
    engine, rxnorm, _, _, _ = engine_with_mocks(
        gemini_exception=TimeoutError("secret details"),
    )
    rxnorm.get_active_ingredients.side_effect = [
        ["ingredient-a"],
        ["ingredient-b"],
    ]

    result = engine.analyze_interactions(
        ["Example A", "Example B"],
        user_confirmed=True,
        verified_interaction_evidence=verified_evidence(),
    )

    assert result["status"] == "partial"
    assert result["errors"][0]["stage"] == "gemini"
    assert result["errors"][0]["code"] == "timeout"
    assert result["interaction_analysis"]["findings"][0]["explanation"] is None
    assert "secret details" not in str(result)


def test_ocr_results_wait_for_confirmation_before_any_api_calls() -> None:
    """OCR medicine records remain pending without touching RxNorm or OpenFDA."""
    engine, rxnorm, openfda, gemini, _ = engine_with_mocks()

    result = engine.analyze_prescription(confirmed_ocr_result())

    assert result["status"] == "partial"
    assert result["requires_user_confirmation"] is True
    assert result["medications"][0]["identity_status"] == "awaiting_user_confirmation"
    rxnorm.normalize_drug_name.assert_not_called()
    openfda.get_drug_information.assert_not_called()
    gemini.explain_interaction.assert_not_called()


def test_ocr_unconfirmed_medication_list_is_rejected() -> None:
    """Confirmation must explicitly cover identity and dosage."""
    engine, rxnorm, _, _, _ = engine_with_mocks()

    result = engine.analyze_prescription(
        confirmed_ocr_result(),
        confirmed_medications=[
            {
                "ocr_name": "Example A",
                "name": "Example A",
                "identity_confirmed": True,
                "dosage_confirmed": False,
                "dosage": "10 mg",
            }
        ],
    )

    assert result["status"] == "partial"
    assert result["requires_user_confirmation"] is True
    assert result["errors"][0]["code"] == "incomplete_confirmation"
    rxnorm.normalize_drug_name.assert_not_called()


def test_duplicate_ocr_names_are_not_mapped_arbitrarily() -> None:
    """Repeated OCR names stay pending instead of collapsing into one item."""
    ocr_result = confirmed_ocr_result()
    ocr_result["medications"].append(ocr_result["medications"][0].copy())
    engine, rxnorm, _, _, _ = engine_with_mocks()

    result = engine.analyze_prescription(
        ocr_result,
        confirmed_medications=[
            {
                "ocr_name": "Example A",
                "name": "Example A",
                "identity_confirmed": True,
                "dosage_confirmed": True,
                "dosage": "10 mg",
            }
        ],
    )

    assert result["status"] == "partial"
    assert result["requires_user_confirmation"] is True
    assert result["errors"][0]["code"] == "ambiguous_ocr_records"
    assert len(result["medications"]) == 2
    rxnorm.normalize_drug_name.assert_not_called()


def test_confirmed_ocr_medicine_is_forwarded_with_confirmed_dosage() -> None:
    """Only explicitly confirmed identity and dosage reach medication analysis."""
    engine, rxnorm, _, _, _ = engine_with_mocks()

    result = engine.analyze_prescription(
        confirmed_ocr_result(),
        confirmed_medications=[
            {
                "ocr_name": "Example A",
                "name": "Example A",
                "identity_confirmed": True,
                "dosage_confirmed": True,
                "dosage": "10 mg",
            }
        ],
    )

    assert rxnorm.normalize_drug_name.call_args.args == ("Example A",)
    assert result["medications"][0]["confirmed_dosage"] == "10 mg"
    assert result["medications"][0]["ocr_data"]["needs_confirmation"] is True
    assert result["requires_user_confirmation"] is False
    assert result["source"] == ["Gemini Vision OCR", "RxNorm", "OpenFDA"]


def test_unconfirmed_ocr_items_remain_pending_when_only_some_are_confirmed() -> None:
    """Confirming one OCR item does not implicitly confirm the others."""
    ocr_result = confirmed_ocr_result()
    ocr_result["medications"].append(
        {
            "name": "Example B",
            "dosage": None,
            "raw_text": "Example B",
            "needs_confirmation": True,
        }
    )
    engine, rxnorm, _, _, _ = engine_with_mocks()

    result = engine.analyze_prescription(
        ocr_result,
        confirmed_medications=[
            {
                "ocr_name": "Example A",
                "name": "Example A",
                "identity_confirmed": True,
                "dosage_confirmed": True,
                "dosage": "10 mg",
            }
        ],
    )

    assert result["status"] == "partial"
    assert result["requires_user_confirmation"] is True
    assert [item["identity_status"] for item in result["medications"]] == [
        "matched",
        "awaiting_user_confirmation",
    ]
    assert rxnorm.normalize_drug_name.call_count == 1


def test_empty_medication_list_returns_error_without_service_calls() -> None:
    """An empty request is rejected before any external service use."""
    engine, rxnorm, openfda, gemini, _ = engine_with_mocks()

    result = engine.analyze_interactions([], user_confirmed=True)

    assert result["status"] == "error"
    assert result["errors"][0]["code"] == "invalid_medications"
    rxnorm.normalize_drug_name.assert_not_called()
    openfda.get_drug_information.assert_not_called()
    gemini.explain_interaction.assert_not_called()


def test_invalid_or_unmatched_interaction_evidence_is_not_sent_to_gemini() -> None:
    """Evidence without a source or for other participants is rejected."""
    engine, rxnorm, _, gemini, _ = engine_with_mocks()
    rxnorm.get_active_ingredients.side_effect = [
        ["ingredient-a"],
        ["ingredient-b"],
    ]

    result = engine.analyze_interactions(
        ["Example A", "Example B"],
        user_confirmed=True,
        verified_interaction_evidence=[
            {
                "participants": ["Other A", "Other B"],
                "text": "Unmatched text.",
                "source": {"name": "Verified source"},
                "reference": {"id": "record-1"},
            }
        ],
    )

    assert result["status"] == "partial"
    assert result["errors"][0]["code"] == "unmatched_evidence"
    gemini.explain_interaction.assert_not_called()


def test_ocr_no_dosage_confirmation_does_not_launch_analysis() -> None:
    """A dosage that was not explicitly confirmed cannot pass the OCR gate."""
    engine, rxnorm, _, _, _ = engine_with_mocks()

    result = engine.analyze_prescription(
        confirmed_ocr_result(),
        confirmed_medications=[
            {
                "ocr_name": "Example A",
                "name": "Example A",
                "identity_confirmed": True,
                "dosage_confirmed": True,
            }
        ],
    )

    assert result["status"] == "partial"
    assert result["requires_user_confirmation"] is True
    assert result["errors"][0]["code"] == "incomplete_confirmation"
    rxnorm.normalize_drug_name.assert_not_called()
