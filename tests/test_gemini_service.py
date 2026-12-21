"""Offline tests for the structured, source-grounded Gemini service."""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

from google.genai import errors

from services.gemini_service import GeminiService


def interaction_response(
    *,
    title: str = "Information issue",
    explanation: str = (
        "Documented source interaction text describes the documented issue."
    ),
    recommendation: str = "Ask a pharmacist how this information applies to you.",
    source_excerpt: str = "Documented source interaction text",
    pharmacist_questions: list[str] | None = None,
    source_summary: str = "Based on the supplied label text.",
) -> dict[str, object]:
    """Build a valid simulated interaction explanation."""
    return {
        "title": title,
        "explanation": explanation,
        "recommendation": recommendation,
        "source_excerpt": source_excerpt,
        "pharmacist_questions": pharmacist_questions or ["What should I ask?"],
        "source_summary": source_summary,
    }


def make_service(
    output: object = None,
    *,
    exception: Exception | None = None,
) -> tuple[GeminiService, Mock]:
    """Create a service with a mocked Interactions API client."""
    create = Mock()
    if exception is not None:
        create.side_effect = exception
    else:
        text = output if isinstance(output, str) else json.dumps(output)
        create.return_value = SimpleNamespace(output_text=text)
    client = SimpleNamespace(
        interactions=SimpleNamespace(create=create),
    )
    return GeminiService(api_key="test-key", client=client), create


def test_configuration_uses_environment_key_and_configured_model() -> None:
    """An environment key initializes the SDK with the selected model timeout."""
    with (
        patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}),
        patch("services.gemini_service.genai.Client") as client_factory,
    ):
        service = GeminiService(model="gemini-4-neon", timeout=12)

    client_factory.assert_called_once()
    kwargs = client_factory.call_args.kwargs
    assert kwargs["api_key"] == "test-key"
    assert kwargs["http_options"].timeout == 12000
    assert service.model == "gemini-4-neon"


def test_default_model_uses_environment_or_supported_fallback(
    tmp_path: Path,
) -> None:
    """The configured model is read from GEMINI_MODEL with a safe fallback."""
    repo_root = str(Path(__file__).resolve().parent.parent)
    environment = os.environ.copy()
    environment["PYTHONPATH"] = repo_root
    environment["GEMINI_MODEL"] = "gemini-test-model"
    configured = subprocess.run(
        [
            sys.executable,
            "-c",
            "from services.gemini_service import GeminiService; "
            "print(GeminiService.DEFAULT_MODEL)",
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert configured.stdout.strip() == "gemini-test-model"

    environment.pop("GEMINI_MODEL", None)
    fallback = subprocess.run(
        [
            sys.executable,
            "-c",
            "from services.gemini_service import GeminiService; "
            "print(GeminiService.DEFAULT_MODEL)",
        ],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert fallback.stdout.strip() == "gemini-3.8-flash"


def test_absent_api_key_returns_error_without_calling_the_sdk(
    monkeypatch,
) -> None:
    """Missing configuration is explicit and does not initialize the SDK."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("services.gemini_service.load_dotenv", lambda **_: None)
    with patch("services.gemini_service.genai.Client") as client_factory:
        service = GeminiService()
        result = service.health_information_summary({"drug_name": "Example"})

    assert result["status"] == "error"
    assert result["error"]["code"] == "missing_api_key"
    assert "test-key" not in str(result)
    client_factory.assert_not_called()


def test_explain_interaction_returns_structured_data_and_preserves_severity() -> None:
    """A supplied severity is carried through unchanged, never generated."""
    response = interaction_response()
    service, create = make_service(response)
    input_data = {
        "first_drug": "Example medicine A",
        "second_drug": "Example medicine B",
        "documented_interaction": [
            {
                "text": "Documented source interaction text.",
                "source": "OpenFDA",
                "reference": {"id": "label-1"},
            }
        ],
        "severity": "YELLOW",
        "recommendations": ["Follow the source precaution."],
        "sources": [{"name": "OpenFDA label", "url": "https://example.test/label"}],
    }

    result = service.explain_interaction(input_data)

    assert result["status"] == "success"
    assert result["data"]["title"] == "Information issue"
    assert result["data"]["severity"] == "YELLOW"
    assert result["data"]["recommendation"] == "Follow the source precaution."
    assert result["source"]["model"] == GeminiService.DEFAULT_MODEL
    assert result["source"]["references"] == input_data["sources"]
    call = create.call_args.kwargs
    assert call["store"] is False
    assert call["model"] == GeminiService.DEFAULT_MODEL
    assert "Documented source interaction text." in call["input"]


def test_generate_pharmacist_questions_returns_question_list() -> None:
    """The question-generation method exposes a validated list of questions."""
    service, _ = make_service(
        {"questions": ["Can these be used together?", "What precautions apply?"]}
    )

    result = service.generate_pharmacist_questions(
        {"drug_name": "Example", "precautions": ["Source precaution text."]}
    )

    assert result["status"] == "success"
    assert result["data"]["questions"] == [
        "Can these be used together?",
        "What precautions apply?",
    ]


def test_explain_drug_warnings_rephrases_only_supplied_sections() -> None:
    """Warning paraphrases are restricted to sections present in input."""
    service, _ = make_service(
        {
            "summary": "A warning is present.",
            "warnings": [
                {"section": "boxed_warning", "explanation": "Plain-language warning."},
                {"section": "precautions", "explanation": "Unsupported section."},
            ],
            "missing_information": [],
        }
    )

    result = service.explain_drug_warnings(
        {"warnings": {"boxed_warning": ["Original boxed warning text."]}}
    )

    assert result["status"] == "partial"
    assert result["data"]["warnings"] == [
        {"section": "boxed_warning", "explanation": "Plain-language warning."}
    ]


def test_missing_medical_information_is_reported_as_partial() -> None:
    """Empty source data gets a deterministic limitation, not model-made facts."""
    service, _ = make_service(
        {
            "title": "Potential interaction",
            "explanation": "The medicines interact.",
            "recommendation": "Change the treatment.",
            "pharmacist_questions": [],
            "source_summary": "No sources.",
        }
    )

    result = service.explain_interaction(
        {
            "first_drug": "Example medicine A",
            "second_drug": "Example medicine B",
            "drug_interactions": [],
        }
    )

    assert result["status"] == "partial"
    assert "ne permettent pas de conclure" in result["data"]["explanation"]
    assert "The medicines interact." not in result["data"]["explanation"]
    assert "Change the treatment." not in result["data"]["recommendation"]


def test_no_interaction_evidence_cannot_become_a_positive_finding() -> None:
    """A model claim is discarded when input has no documented interaction."""
    service, create = make_service(
        interaction_response(
            explanation="A dangerous interaction is confirmed.",
            recommendation="Stop taking one medicine.",
        )
    )

    result = service.explain_interaction(
        {
            "drug_interactions": [],
            "source": {"name": "OpenFDA", "url": "https://example.test"},
        }
    )

    assert result["status"] == "partial"
    assert "dangerous" not in result["data"]["explanation"]
    assert "Stop taking" not in result["data"]["recommendation"]
    assert "aucun risque" in result["data"]["explanation"]
    create.assert_not_called()


def test_model_cannot_replace_source_recommendations() -> None:
    """Gemini output recommendations are replaced by source recommendations."""
    service, _ = make_service(
        interaction_response(
            explanation="Source interaction text describes the documented issue.",
            recommendation="Stop taking one medicine.",
            source_excerpt="Source interaction text",
        )
    )
    result = service.explain_interaction(
        {
            "documented_interaction": [
                {
                    "text": "Source interaction text.",
                    "source": "OpenFDA",
                    "reference": {"id": "label-1"},
                }
            ],
            "recommendations": ["Consult a pharmacist."],
        }
    )

    assert result["data"]["recommendation"] == "Consult a pharmacist."


def test_gemini_cannot_cite_an_excerpt_not_present_in_the_source() -> None:
    """An invented source excerpt is rejected before display."""
    service, _ = make_service(
        interaction_response(
            explanation="An invented interaction is confirmed.",
            source_excerpt="An invented source excerpt.",
        )
    )

    result = service.explain_interaction(
        {
            "documented_interaction": [
                {
                    "text": "Source interaction text.",
                    "source": "OpenFDA",
                    "reference": {"id": "label-1"},
                }
            ]
        }
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "invalid_response"


def test_unreferenced_evidence_is_rejected_before_gemini() -> None:
    """Evidence without a verifiable reference cannot reach Gemini."""
    service, create = make_service(interaction_response())

    result = service.explain_interaction(
        {
            "documented_interaction": [
                {
                    "text": "Unreferenced interaction text.",
                    "source": "OpenFDA",
                }
            ]
        }
    )

    assert result["status"] == "partial"
    create.assert_not_called()


def test_invalid_json_is_not_returned_as_medical_data() -> None:
    """Non-JSON model output is reported as an error with no data."""
    service, _ = make_service("This is not JSON")

    result = service.explain_interaction(
        {
            "documented_interaction": [
                {
                    "text": "Source interaction text.",
                    "source": "OpenFDA",
                    "reference": {"id": "label-1"},
                }
            ]
        }
    )

    assert result["status"] == "error"
    assert result["data"] is None
    assert result["error"]["code"] == "invalid_response"


def test_empty_gemini_response_is_reported() -> None:
    """An empty response cannot be mistaken for a valid explanation."""
    service, _ = make_service("")

    result = service.generate_pharmacist_questions({"precautions": ["Text."]})

    assert result["status"] == "error"
    assert result["error"]["code"] == "empty_response"


def test_network_timeout_is_classified_without_exposing_exception_text() -> None:
    """Timeout messages and arbitrary exception details are never returned."""
    service, _ = make_service(exception=TimeoutError("secret test-key"))

    result = service.health_information_summary({"warnings": ["Source text."]})

    assert result["status"] == "error"
    assert result["error"]["code"] == "timeout"
    assert "test-key" not in str(result)


def test_api_rate_limit_has_a_specific_error_code() -> None:
    """Gemini API 429 responses are distinguished from other SDK failures."""
    service, _ = make_service(exception=errors.APIError(429, {"message": "limited"}))

    result = service.health_information_summary({"warnings": ["Source text."]})

    assert result["status"] == "error"
    assert result["error"]["code"] == "rate_limited"
    assert result["error"]["message"] == (
        "Gemini request limit reached; try again later."
    )


def test_invalid_structured_response_is_rejected() -> None:
    """Valid JSON that misses required response fields remains an error."""
    service, _ = make_service({"title": "Missing required fields"})

    result = service.explain_interaction(
        {
            "documented_interaction": [
                {
                    "text": "Source interaction text.",
                    "source": "OpenFDA",
                    "reference": {"id": "label-1"},
                }
            ]
        }
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "invalid_response"
    assert result["data"] is None


def test_health_summary_separates_confirmed_missing_and_limited_data() -> None:
    """The summary keeps the three requested categories separate."""
    expected = {
        "summary": "A source warning was provided.",
        "confirmed_information": ["Source warning text."],
        "missing_information": ["No patient-specific information was provided."],
        "limitations": ["The label may not cover every situation."],
    }
    service, _ = make_service(expected)

    result = service.health_information_summary(
        {"warnings": ["Source warning text."]}
    )

    assert result["status"] == "success"
    assert result["data"] == expected


def test_invalid_input_returns_error_envelope() -> None:
    """Non-dictionary input returns the documented envelope without SDK calls."""
    service, create = make_service(interaction_response())

    result = service.explain_interaction([])  # type: ignore[arg-type]

    assert result == {
        "status": "error",
        "data": None,
        "error": {
            "code": "invalid_input",
            "message": "Input data must be a dictionary.",
        },
        "source": {"model": GeminiService.DEFAULT_MODEL, "references": []},
    }
    create.assert_not_called()
