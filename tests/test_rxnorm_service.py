"""Offline tests for the RxNorm API client."""

from unittest.mock import Mock, patch

import pytest
import requests

from services.rxnorm_service import (
    InvalidDrugNameError,
    RxNormAPIError,
    RxNormNetworkError,
    RxNormService,
)


def make_response(payload: object, status_code: int = 200) -> Mock:
    """Build a minimal HTTP response mock."""
    response = Mock()
    response.status_code = status_code
    response.json.return_value = payload
    return response


def search_payload(*concepts: dict[str, str]) -> dict[str, object]:
    """Build the RxNorm drug-search response shape for controlled test data."""
    return {
        "drugGroup": {
            "conceptGroup": [
                {"conceptProperties": list(concepts)},
            ]
        }
    }


def test_search_drug_returns_name_rxcui_and_available_synonym() -> None:
    """Search parses returned concepts and optional synonyms."""
    response = make_response(
        search_payload(
            {
                "rxcui": "10001",
                "name": "Example Concept",
                "synonym": "Example",
            }
        )
    )

    with patch("services.rxnorm_service.requests.get", return_value=response) as get:
        results = RxNormService().search_drug(" Example Concept ")

    assert results == [
        {
            "name": "Example Concept",
            "rxcui": "10001",
            "synonym": "Example",
        }
    ]
    get.assert_called_once_with(
        "https://rxnav.nlm.nih.gov/REST/drugs.json",
        params={"name": "Example Concept"},
        timeout=10.0,
    )


def test_search_drug_returns_empty_list_when_no_concepts_are_found() -> None:
    """A valid empty RxNorm response is not treated as an API failure."""
    response = make_response({"drugGroup": {"conceptGroup": []}})

    with patch("services.rxnorm_service.requests.get", return_value=response):
        assert RxNormService().search_drug("Unknown Example") == []


def test_search_drug_rejects_an_empty_name_without_requesting_api() -> None:
    """Whitespace-only names fail validation before making an HTTP request."""
    with patch("services.rxnorm_service.requests.get") as get:
        with pytest.raises(InvalidDrugNameError):
            RxNormService().search_drug("   ")

    get.assert_not_called()


def test_search_drug_reports_network_failures() -> None:
    """Request timeouts are exposed as controlled network errors."""
    with patch(
        "services.rxnorm_service.requests.get",
        side_effect=requests.Timeout("request timed out"),
    ):
        with pytest.raises(RxNormNetworkError):
            RxNormService().search_drug("Example Concept")


def test_search_drug_reports_invalid_json() -> None:
    """An undecodable response is distinct from a no-result response."""
    response = Mock()
    response.status_code = 200
    response.json.side_effect = ValueError("invalid JSON")

    with patch("services.rxnorm_service.requests.get", return_value=response):
        with pytest.raises(RxNormAPIError, match="invalid JSON"):
            RxNormService().search_drug("Example Concept")


def test_get_drug_details_returns_available_properties() -> None:
    """Details are returned as an RxCUI and a property-name mapping."""
    response = make_response(
        {
            "propConceptGroup": {
                "propConcept": [
                    {"propName": "Example property one", "propValue": "Example value one"},
                    {"propName": "Example property two", "propValue": "Example value two"},
                ]
            }
        }
    )

    with patch("services.rxnorm_service.requests.get", return_value=response) as get:
        details = RxNormService().get_drug_details("10001")

    assert details == {
        "rxcui": "10001",
        "properties": {
            "Example property one": "Example value one",
            "Example property two": "Example value two",
        },
    }
    get.assert_called_once_with(
        "https://rxnav.nlm.nih.gov/REST/rxcui/10001/allProperties.json",
        params={"prop": "all"},
        timeout=10.0,
    )


def test_get_drug_details_returns_none_for_an_unknown_rxcui() -> None:
    """A not-found response does not raise an API error."""
    response = make_response({}, status_code=404)

    with patch("services.rxnorm_service.requests.get", return_value=response):
        assert RxNormService().get_drug_details("999999999") is None


def test_get_candidate_details_preserves_available_pharmaceutical_properties() -> None:
    """Candidate details expose only properties returned by RxNorm."""
    response = make_response(
        {
            "propConceptGroup": {
                "propConcept": [
                    {"propName": "Strength", "propValue": "200 mg"},
                    {"propName": "Dose Form", "propValue": "Tablet"},
                    {"propName": "Brand Name", "propValue": "Example Brand"},
                ]
            }
        }
    )

    ingredients_response = make_response(
        {
            "relatedGroup": {
                "conceptGroup": [
                    {
                        "tty": "IN",
                        "conceptProperties": [
                            {"rxcui": "20001", "name": "Example ingredient"}
                        ],
                    }
                ]
            }
        }
    )

    with patch(
        "services.rxnorm_service.requests.get",
        side_effect=[response, ingredients_response],
    ):
        candidate = RxNormService().get_candidate_details(
            {
                "name": "Example Concept",
                "rxcui": "10001",
                "synonym": "Example",
            }
        )

    assert candidate == {
        "name": "Example Concept",
        "normalized_name": "Example Concept",
        "rxcui": "10001",
        "synonym": "Example",
        "dosage": "200 mg",
        "form": "Tablet",
        "brand": "Example Brand",
        "active_ingredients": ["example ingredient"],
    }


def test_get_active_ingredients_returns_unique_ingredient_names() -> None:
    """RxNorm ingredient relationships are deduplicated and normalized."""
    response = make_response(
        {
            "relatedGroup": {
                "conceptGroup": [
                    {
                        "tty": "IN",
                        "conceptProperties": [
                            {"rxcui": "4278", "name": "Famotidine"},
                            {"rxcui": "5640", "name": "Ibuprofen"},
                            {"rxcui": "5640", "name": "Ibuprofen"},
                        ],
                    }
                ]
            }
        }
    )

    with patch("services.rxnorm_service.requests.get", return_value=response) as get:
        ingredients = RxNormService().get_active_ingredients("1100070")

    assert ingredients == ["famotidine", "ibuprofen"]
    get.assert_called_once_with(
        "https://rxnav.nlm.nih.gov/REST/rxcui/1100070/related.json",
        params={"tty": "IN"},
        timeout=10.0,
    )


def test_normalize_drug_name_returns_a_unique_exact_match() -> None:
    """A unique exact name match returns its normalized name and RxCUI."""
    response = make_response(
        search_payload({"rxcui": "10001", "name": "Example Concept"})
    )

    with patch("services.rxnorm_service.requests.get", return_value=response):
        result = RxNormService().normalize_drug_name(" example   concept ")

    assert result == {
        "status": "matched",
        "name": "Example Concept",
        "rxcui": "10001",
    }


def test_normalize_drug_name_reports_ambiguous_exact_matches() -> None:
    """Multiple concepts matching the same synonym are not arbitrarily selected."""
    response = make_response(
        search_payload(
            {
                "rxcui": "10001",
                "name": "Example Concept One",
                "synonym": "Shared Example",
            },
            {
                "rxcui": "10002",
                "name": "Example Concept Two",
                "synonym": "Shared Example",
            },
        )
    )

    with patch("services.rxnorm_service.requests.get", return_value=response):
        result = RxNormService().normalize_drug_name("Shared Example")

    assert result["status"] == "ambiguous"
    assert [match["rxcui"] for match in result["matches"]] == ["10001", "10002"]


def test_normalize_drug_name_does_not_accept_a_single_approximate_match() -> None:
    """A single non-exact search result remains unresolved."""
    response = make_response(
        search_payload(
            {
                "rxcui": "10001",
                "name": "Aspirin 81 MG Oral Tablet",
            }
        )
    )

    with patch("services.rxnorm_service.requests.get", return_value=response):
        result = RxNormService().normalize_drug_name("Aspirin")

    assert result == {"status": "not_found", "matches": []}


def test_normalize_drug_name_returns_exact_brand_product() -> None:
    """An exact brand name identifies the product without choosing a variant."""
    response = make_response(
        search_payload(
            {
                "rxcui": "1100070",
                "name": "famotidine 26.6 MG / ibuprofen 800 MG Oral Tablet [Duexis]",
                "synonym": "Duexis (famotidine 26.6 MG / ibuprofen 800 MG) Oral Tablet",
            }
        )
    )

    with patch("services.rxnorm_service.requests.get", return_value=response):
        result = RxNormService().normalize_drug_name("Duexis")

    assert result == {
        "status": "matched",
        "name": "famotidine 26.6 MG / ibuprofen 800 MG Oral Tablet [Duexis]",
        "rxcui": "1100070",
    }


def test_get_active_ingredients_returns_complete_combined_product_composition() -> None:
    """All RxNorm IN relationships are retained for a combined product."""
    response = make_response(
        {
            "relatedGroup": {
                "conceptGroup": [
                    {
                        "tty": "IN",
                        "conceptProperties": [
                            {"rxcui": "4278", "name": "famotidine"},
                            {"rxcui": "5640", "name": "ibuprofen"},
                        ],
                    }
                ]
            }
        }
    )

    with patch("services.rxnorm_service.requests.get", return_value=response):
        ingredients = RxNormService().get_active_ingredients("1100070")

    assert ingredients == ["famotidine", "ibuprofen"]
