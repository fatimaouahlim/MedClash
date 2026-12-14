"""Offline tests for OpenFDA label search and section extraction."""

from unittest.mock import Mock, patch

import requests

from services.openfda_service import OpenFDAService


def make_response(
    payload: object,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> Mock:
    """Build a minimal HTTP response mock."""
    response = Mock()
    response.status_code = status_code
    response.headers = headers or {}
    response.json.return_value = payload
    return response


def label_payload(
    *records: dict[str, object],
    total: int | None = None,
) -> dict[str, object]:
    """Build the standard OpenFDA result envelope."""
    return {
        "meta": {"results": {"total": len(records) if total is None else total}},
        "results": list(records),
    }


def test_search_drug_label_returns_matching_labels_and_source() -> None:
    """Search queries both name fields and preserves each returned label."""
    label = {
        "id": "example-label-id",
        "openfda": {
            "brand_name": ["Example Brand"],
            "generic_name": ["Example Ingredient"],
        },
    }
    response = make_response(label_payload(label))

    with patch("services.openfda_service.requests.get", return_value=response) as get:
        result = OpenFDAService(timeout=2.5, max_results=4).search_drug_label(
            " Example Brand "
        )

    assert result["status"] == "success"
    assert result["drug_name"] == "Example Brand"
    assert result["results"] == [label]
    assert result["source"]["url"] == OpenFDAService.BASE_URL
    get.assert_called_once_with(
        OpenFDAService.BASE_URL,
        params={
            "search": (
                'openfda.brand_name:"Example Brand" '
                'openfda.generic_name:"Example Brand"'
            ),
            "limit": 4,
        },
        timeout=2.5,
    )
    assert result["diagnostic"] == {
        "active_ingredient": "Example Brand",
        "query_type": "name",
        "http_status": 200,
        "result_count": 1,
        "drug_interactions_present": False,
        "parsing_error": None,
    }


def test_search_drug_label_handles_not_found_response() -> None:
    """OpenFDA's documented NOT_FOUND response has a distinct status."""
    response = make_response(
        {"error": {"code": "NOT_FOUND", "message": "No matches found!"}},
        status_code=404,
    )

    with patch("services.openfda_service.requests.get", return_value=response):
        result = OpenFDAService().search_drug_label("Unknown Example")

    assert result["status"] == "not_found"
    assert result["results"] == []


def test_search_drug_label_rejects_an_empty_name_without_requesting_api() -> None:
    """Blank input returns a validation error and makes no HTTP request."""
    with patch("services.openfda_service.requests.get") as get:
        result = OpenFDAService().search_drug_label(" \t ")

    assert result["status"] == "error"
    assert result["error"]["code"] == "invalid_input"
    get.assert_not_called()


def test_get_drug_warnings_extracts_available_original_sections() -> None:
    """Warning sections are extracted without rewriting their text."""
    label = {
        "warnings": ["Original warning text."],
        "warnings_and_cautions": ["Original caution text."],
        "boxed_warning": ["Original boxed text."],
        "contraindications": ["Original contraindication text."],
        "precautions": ["Original precaution text."],
    }

    with patch(
        "services.openfda_service.requests.get",
        return_value=make_response(label_payload(label)),
    ):
        result = OpenFDAService().get_drug_warnings("Example")

    assert result["status"] == "success"
    assert result["warnings"] == label
    assert set(result["available_sections"]) == set(OpenFDAService.WARNING_FIELDS)


def test_get_drug_information_extracts_contraindications() -> None:
    """Contraindications are returned as original label text."""
    label = {"contraindications": ["Original contraindication wording."]}

    with patch(
        "services.openfda_service.requests.get",
        return_value=make_response(label_payload(label)),
    ):
        result = OpenFDAService().get_drug_information("Example")

    assert result["contraindications"] == ["Original contraindication wording."]


def test_get_drug_interactions_preserves_text_and_label_source() -> None:
    """Interaction text retains its source section and label identifier."""
    label = {
        "id": "example-label-id",
        "set_id": "example-set-id",
        "drug_interactions": ["Original interaction section text."],
        "drug_and_or_laboratory_test_interactions": [
            "Original laboratory interaction text."
        ],
        "food_interactions": ["Original food interaction text."],
    }

    with patch(
        "services.openfda_service.requests.get",
        return_value=make_response(label_payload(label)),
    ):
        result = OpenFDAService().get_drug_interactions("Example")

    assert result["status"] == "success"
    entry = result["interactions"]["drug_interactions"][0]
    assert entry["text"] == "Original interaction section text."
    assert entry["source"]["section"] == "drug_interactions"
    assert entry["source"]["id"] == "example-label-id"
    assert entry["source"]["set_id"] == "example-set-id"
    assert result["interactions"]["food_interactions"][0]["text"] == (
        "Original food interaction text."
    )


def test_missing_interaction_sections_are_empty_and_marked_partial() -> None:
    """A missing section is not represented as a negative safety finding."""
    label = {"drug_interactions": ["Original interaction text."]}

    with patch(
        "services.openfda_service.requests.get",
        return_value=make_response(label_payload(label)),
    ):
        result = OpenFDAService().get_drug_interactions("Example")

    assert result["status"] == "partial"
    assert result["interactions"]["food_interactions"] == []
    assert "food_interactions" not in result["available_sections"]


def test_find_pair_evidence_requires_both_ingredients_and_interaction_context() -> None:
    """A label mention is positive only when it explicitly links both ingredients."""
    response = make_response(
        {
            "results": [
                {
                    "drug_interactions": [
                        "Concomitant administration of aspirin and ibuprofen may increase bleeding risk."
                    ],
                    "openfda": {"brand_name": ["Example"]},
                    "id": "label-1",
                }
            ],
            "meta": {"results": {"total": 1}},
        }
    )

    with patch("services.openfda_service.requests.get", return_value=response):
        result = OpenFDAService().find_pair_evidence(
            "Example",
            "ibuprofen",
            "aspirin",
        )

    assert result["status"] == "success"
    assert result["evidence"][0]["active_ingredient"] == "ibuprofen"
    assert result["evidence"][0]["other_active_ingredient"] == "aspirin"
    assert result["evidence"][0]["source"]["id"] == "label-1"
    assert result["diagnostic"]["active_ingredient"] == "ibuprofen"
    assert result["diagnostic"]["http_status"] == 200
    assert result["diagnostic"]["result_count"] == 1
    assert result["diagnostic"]["query_type"] == "generic_ingredient"
    assert result["diagnostic"]["drug_interactions_present"] is True
    assert result["diagnostic"]["parsing_error"] is None


def test_find_pair_evidence_rejects_general_or_single_ingredient_mentions() -> None:
    """General label text cannot become pair-specific evidence."""
    response = make_response(
        {
            "results": [
                {
                    "drug_interactions": [
                        "Bleeding risk may increase with NSAIDs.",
                        "Aspirin is available in this product.",
                    ],
                    "openfda": {"brand_name": ["Example"]},
                }
            ],
            "meta": {"results": {"total": 1}},
        }
    )

    with patch("services.openfda_service.requests.get", return_value=response):
        result = OpenFDAService().find_pair_evidence(
            "Example",
            "ibuprofen",
            "aspirin",
        )

    assert result["evidence"] == []


def test_find_pair_evidence_reads_explicit_warning_section() -> None:
    """A pair-specific warning is usable evidence with label provenance."""
    response = make_response(
        {
            "results": [
                {
                    "warnings": [
                        "Avoid concomitant use of aspirin and ibuprofen because "
                        "the risk of bleeding may increase."
                    ],
                    "openfda": {"brand_name": ["Example"]},
                    "set_id": "warning-label-1",
                }
            ],
            "meta": {"results": {"total": 1}},
        }
    )

    with patch("services.openfda_service.requests.get", return_value=response):
        result = OpenFDAService().find_pair_evidence(
            "Example",
            "aspirin",
            "ibuprofen",
        )

    assert result["evidence"][0]["source"]["section"] == "warnings"
    assert result["evidence"][0]["source"]["set_id"] == "warning-label-1"


def test_search_drug_label_handles_network_errors() -> None:
    """Network exceptions become an explicit error response."""
    with patch(
        "services.openfda_service.requests.get",
        side_effect=requests.Timeout("request timed out"),
    ):
        result = OpenFDAService().search_drug_label("Example")

    assert result["status"] == "error"
    assert result["error"]["code"] == "network_error"


def test_search_drug_label_handles_http_429_without_retrying() -> None:
    """Rate limiting is distinct and does not trigger an automatic retry."""
    response = make_response({}, status_code=429, headers={"Retry-After": "30"})

    with patch("services.openfda_service.requests.get", return_value=response) as get:
        result = OpenFDAService().search_drug_label("Example")

    assert result["status"] == "error"
    assert result["error"]["code"] == "rate_limited"
    assert "Retry-After: 30" in result["error"]["message"]
    get.assert_called_once()


def test_search_drug_label_handles_invalid_json() -> None:
    """Malformed response JSON becomes an explicit API error."""
    response = Mock()
    response.status_code = 200
    response.headers = {}
    response.json.side_effect = ValueError("invalid JSON")

    with patch("services.openfda_service.requests.get", return_value=response):
        result = OpenFDAService().search_drug_label("Example")

    assert result["status"] == "error"
    assert result["error"]["code"] == "invalid_response"
    assert result["diagnostic"]["http_status"] == 200
    assert result["diagnostic"]["parsing_error"] == "invalid_response"


def test_find_pair_evidence_with_no_results_is_not_a_negative_finding() -> None:
    """An empty OpenFDA result remains non-evidence."""
    response = make_response(label_payload())

    with patch("services.openfda_service.requests.get", return_value=response):
        result = OpenFDAService().find_pair_evidence(
            "Example",
            "ibuprofen",
            "aspirin",
        )

    assert result["status"] == "not_found"
    assert result["evidence"] == []
    assert result["diagnostic"]["result_count"] == 0
    assert result["diagnostic"]["drug_interactions_present"] is False


def test_find_pair_evidence_uses_generic_ingredient_query() -> None:
    """Pair evidence searches the active ingredient, not the full RxNorm product."""
    response = make_response(label_payload())

    with patch(
        "services.openfda_service.requests.get",
        return_value=response,
    ) as get:
        OpenFDAService().find_pair_evidence(
            "famotidine 26.6 MG / ibuprofen 800 MG Oral Tablet [Duexis]",
            "famotidine",
            "aspirin",
        )

    search_query = get.call_args.kwargs["params"]["search"]
    assert 'openfda.generic_name:"famotidine"' in search_query
    assert 'drug_interactions:"aspirin"' in search_query
    assert 'drug_interactions:"acetylsalicylic acid"' in search_query


def test_find_pair_evidence_with_notice_without_interactions_is_inconclusive() -> None:
    """A label without drug_interactions is not converted into a negative result."""
    response = make_response(
        label_payload(
            {
                "openfda": {"generic_name": ["ibuprofen"]},
                "warnings": ["A warning without a pair mention."],
            }
        )
    )

    with patch("services.openfda_service.requests.get", return_value=response):
        result = OpenFDAService().find_pair_evidence(
            "Example",
            "ibuprofen",
            "aspirin",
        )

    assert result["status"] == "success"
    assert result["evidence"] == []
    assert result["diagnostic"]["drug_interactions_present"] is False


def test_get_drug_information_has_the_documented_result_shape() -> None:
    """The aggregate result includes requested fields and a clear status."""
    label = {
        "openfda": {
            "brand_name": ["Example Brand"],
            "generic_name": ["Example Ingredient"],
            "manufacturer_name": ["Example Manufacturer"],
        },
        "warnings": ["Original warning text."],
        "warnings_and_cautions": ["Original caution text."],
        "boxed_warning": ["Original boxed text."],
        "contraindications": ["Original contraindication text."],
        "precautions": ["Original precaution text."],
        "drug_interactions": ["Original interaction text."],
        "drug_and_or_laboratory_test_interactions": [
            "Original laboratory interaction text."
        ],
        "food_interactions": ["Original food interaction text."],
    }

    with patch(
        "services.openfda_service.requests.get",
        return_value=make_response(label_payload(label)),
    ):
        result = OpenFDAService().get_drug_information("Example")

    assert set(result) == {
        "drug_name",
        "brand_name",
        "generic_name",
        "manufacturer",
        "warnings",
        "contraindications",
        "precautions",
        "drug_interactions",
        "food_interactions",
        "source",
        "status",
    }
    assert result["status"] == "success"
    assert result["brand_name"] == ["Example Brand"]
    assert result["generic_name"] == ["Example Ingredient"]
    assert result["manufacturer"] == ["Example Manufacturer"]
    assert result["warnings"]["boxed_warning"] == ["Original boxed text."]
    assert result["drug_interactions"][0]["text"] == "Original interaction text."
