"""Offline tests for CloudOCRService image validation and Gemini responses."""

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image

from services.cloud_ocr import CloudOCRService
from services.gemini_service import GeminiService


def create_image(path: Path, image_format: str = "JPEG") -> Path:
    """Create a small valid image for filesystem-only tests."""
    Image.new("RGB", (40, 30), color="white").save(path, format=image_format)
    return path


def medication(
    name: str,
    *,
    dosage: str | None = None,
    form: str | None = None,
    raw_text: str | None = None,
) -> dict[str, object]:
    """Build one simulated structured medication extraction."""
    return {
        "name": name,
        "dosage": dosage,
        "form": form,
        "frequency": None,
        "duration": None,
        "instructions": None,
        "raw_text": raw_text or name,
    }


def make_service(
    response_text: str | None,
    *,
    exception: Exception | None = None,
) -> tuple[CloudOCRService, Mock]:
    """Create the OCR service with a mocked Gemini Interactions client."""
    create = Mock()
    if exception is not None:
        create.side_effect = exception
    else:
        create.return_value = SimpleNamespace(output_text=response_text)
    client = SimpleNamespace(interactions=SimpleNamespace(create=create))
    return CloudOCRService(api_key="test-key", client=client), create


def analysis_json(
    medications: list[dict[str, object]],
    *,
    raw_text: str = "Example visible package text.",
    warnings: list[str] | None = None,
) -> str:
    """Serialize a mock response matching the service JSON schema."""
    return json.dumps(
        {
            "raw_text": raw_text,
            "medications": medications,
            "warnings": warnings or [],
        }
    )


def test_validate_image_accepts_jpeg(tmp_path: Path) -> None:
    """JPEG image with matching extension is accepted."""
    image_path = create_image(tmp_path / "package.jpg", "JPEG")

    result = CloudOCRService(api_key="test-key", client=object()).validate_image(
        str(image_path)
    )

    assert result["valid"] is True
    assert result["format"] == "JPEG"
    assert result["mime_type"] == "image/jpeg"


def test_validate_image_accepts_png(tmp_path: Path) -> None:
    """PNG image with matching extension is accepted."""
    image_path = create_image(tmp_path / "prescription.png", "PNG")

    result = CloudOCRService(api_key="test-key", client=object()).validate_image(
        str(image_path)
    )

    assert result["valid"] is True
    assert result["format"] == "PNG"
    assert result["mime_type"] == "image/png"


def test_validate_image_reports_missing_file(tmp_path: Path) -> None:
    """A missing supported path returns a file-not-found validation error."""
    result = CloudOCRService(api_key="test-key", client=object()).validate_image(
        str(tmp_path / "missing.jpg")
    )

    assert result["valid"] is False
    assert result["error"]["code"] == "file_not_found"


def test_validate_image_rejects_unsupported_file_format(tmp_path: Path) -> None:
    """Unsupported file extensions are rejected before Pillow opens them."""
    executable_like = tmp_path / "not-an-image.exe"
    executable_like.write_bytes(b"not an image")

    result = CloudOCRService(api_key="test-key", client=object()).validate_image(
        str(executable_like)
    )

    assert result["valid"] is False
    assert result["error"]["code"] == "unsupported_format"


def test_validate_image_rejects_corrupted_image(tmp_path: Path) -> None:
    """A supported extension does not make corrupted contents acceptable."""
    corrupted = tmp_path / "corrupted.jpg"
    corrupted.write_bytes(b"invalid image bytes")

    result = CloudOCRService(api_key="test-key", client=object()).validate_image(
        str(corrupted)
    )

    assert result["valid"] is False
    assert result["error"]["code"] == "invalid_image"


def test_validate_image_enforces_configured_file_size(tmp_path: Path) -> None:
    """An otherwise-valid image above the configured limit is rejected."""
    image_path = create_image(tmp_path / "large.jpg", "JPEG")
    image_path.write_bytes(image_path.read_bytes() + b"x" * 2048)
    service = CloudOCRService(
        api_key="test-key",
        client=object(),
        max_image_size_mb=0.001,
    )

    result = service.validate_image(str(image_path))

    assert result["valid"] is False
    assert result["error"]["code"] == "file_too_large"


def test_extract_text_uses_inline_image_input_and_returns_text(
    tmp_path: Path,
) -> None:
    """Visible text is returned from a simulated Interactions API response."""
    image_path = create_image(tmp_path / "label.png", "PNG")
    service, create = make_service("Visible package wording")

    result = service.extract_text_from_image(str(image_path))

    assert result["status"] == "success"
    assert result["raw_text"] == "Visible package wording"
    assert result["source"]["provider"] == "Gemini Vision OCR"
    request = create.call_args.kwargs
    image_part = request["input"][1]
    assert image_part["type"] == "image"
    assert image_part["mime_type"] == "image/png"
    assert base64.b64decode(image_part["data"])
    assert request["store"] is False
    assert request["model"] == CloudOCRService.DEFAULT_MODEL
    assert CloudOCRService.DEFAULT_MODEL == GeminiService.DEFAULT_MODEL


def test_extract_medications_returns_multiple_items_with_confirmation(
    tmp_path: Path,
) -> None:
    """Multiple visible items are kept separate and require user confirmation."""
    image_path = create_image(tmp_path / "multiple.webp", "WEBP")
    service, create = make_service(
        analysis_json(
            [
                medication(
                    "Example medicine A",
                    dosage="10 mg",
                    form="tablet",
                    raw_text="Example medicine A 10 mg tablet",
                ),
                medication(
                    "Example medicine B",
                    dosage="5 mg",
                    form="capsule",
                    raw_text="Example medicine B 5 mg capsule",
                ),
            ]
        )
    )

    result = service.extract_medications(str(image_path))

    assert result["status"] == "success"
    assert len(result["medications"]) == 2
    assert all(item["needs_confirmation"] is True for item in result["medications"])
    assert result["requires_user_confirmation"] is True
    assert create.call_args.kwargs["input"][1]["mime_type"] == "image/webp"


def test_unreadable_dosage_remains_null(tmp_path: Path) -> None:
    """A missing or illegible dosage is never filled in by the service."""
    image_path = create_image(tmp_path / "unclear.jpg", "JPEG")
    service, _ = make_service(
        analysis_json(
            [
                medication(
                    "Example medicine",
                    dosage=None,
                    raw_text="Example medicine; dosage is not legible",
                )
            ]
        )
    )

    result = service.analyze_prescription(str(image_path))

    assert result["medications"][0]["dosage"] is None
    assert result["medications"][0]["needs_confirmation"] is True


def test_empty_gemini_response_is_reported(tmp_path: Path) -> None:
    """An empty model response is not reported as a successful OCR result."""
    image_path = create_image(tmp_path / "blank.png", "PNG")
    service, _ = make_service("")

    result = service.analyze_prescription(str(image_path))

    assert result["status"] == "error"
    assert result["error"]["code"] == "empty_response"
    assert result["medications"] == []


def test_invalid_json_response_is_rejected(tmp_path: Path) -> None:
    """Unparseable model output is not exposed as extracted medical data."""
    image_path = create_image(tmp_path / "package.jpg", "JPEG")
    service, _ = make_service("not JSON")

    result = service.analyze_prescription(str(image_path))

    assert result["status"] == "error"
    assert result["error"]["code"] == "invalid_response"
    assert result["medications"] == []


@pytest.mark.parametrize(
    ("exception", "expected_code"),
    [
        (httpx.ConnectError("network unavailable"), "network_error"),
        (TimeoutError("request timed out"), "timeout"),
    ],
)
def test_network_and_timeout_errors_are_reported(
    tmp_path: Path,
    exception: Exception,
    expected_code: str,
) -> None:
    """Network and timeout failures have explicit, safe error codes."""
    image_path = create_image(tmp_path / "label.png", "PNG")
    service, _ = make_service(None, exception=exception)

    result = service.analyze_prescription(str(image_path))

    assert result["status"] == "error"
    assert result["error"]["code"] == expected_code
    assert "test-key" not in str(result)


def test_api_authentication_error_does_not_expose_response_details(
    tmp_path: Path,
) -> None:
    """SDK authentication failures do not leak exception response details."""
    from google.genai import errors

    image_path = create_image(tmp_path / "label.png", "PNG")
    service, _ = make_service(
        None,
        exception=errors.APIError(403, {"message": "secret test-key"}),
    )

    result = service.analyze_prescription(str(image_path))

    assert result["status"] == "error"
    assert result["error"]["code"] == "authentication_error"
    assert "test-key" not in str(result)


def test_no_identifiable_medication_returns_partial_without_inventing(
    tmp_path: Path,
) -> None:
    """An empty identification result stays empty and explains why."""
    image_path = create_image(tmp_path / "unclear.jpg", "JPEG")
    service, _ = make_service(
        analysis_json(
            [],
            raw_text="Partially visible text",
            warnings=["No medication name is legible."],
        )
    )

    result = service.analyze_prescription(str(image_path))

    assert result["status"] == "partial"
    assert result["medications"] == []
    assert any("Aucun médicament" in warning for warning in result["warnings"])


def test_all_results_require_user_confirmation(tmp_path: Path) -> None:
    """Even a complete-looking extraction remains explicitly unconfirmed."""
    image_path = create_image(tmp_path / "label.jpg", "JPEG")
    service, _ = make_service(
        analysis_json(
            [
                medication(
                    "Example medicine",
                    dosage="10 mg",
                    raw_text="Example medicine 10 mg",
                )
            ]
        )
    )

    result = service.analyze_prescription(str(image_path))

    assert result["requires_user_confirmation"] is True
    assert result["medications"][0]["needs_confirmation"] is True


def test_medication_without_visible_dosage_is_not_given_one(
    tmp_path: Path,
) -> None:
    """No dosage in the model response remains null in the public result."""
    image_path = create_image(tmp_path / "label.png", "PNG")
    service, _ = make_service(
        analysis_json(
            [
                medication(
                    "Example medicine",
                    raw_text="Example medicine",
                )
            ]
        )
    )

    result = service.extract_medications(str(image_path))

    assert result["medications"][0]["dosage"] is None


def test_missing_api_key_returns_error_without_sdk_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing credentials are reported without making an API call."""
    image_path = create_image(tmp_path / "label.jpg", "JPEG")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("services.cloud_ocr.load_dotenv", lambda **_: None)
    service = CloudOCRService()

    result = service.analyze_prescription(str(image_path))

    assert result["status"] == "error"
    assert result["error"]["code"] == "missing_api_key"
