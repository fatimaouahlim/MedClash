"""Backend FastAPI unit, contract, and security tests (mocked external APIs)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
import pytest

from backend.app.core.config import ServerSettings
from backend.app.core.security import SlidingWindowRateLimiter, redact_secrets
from backend.app.dependencies import get_analysis_service, get_rate_limiter
from backend.app.main import create_app
from backend.app.services.analysis_service import AnalysisService
from services.ingredient_resolver import ResolvedProduct, ResolverError
from services.models import Drug, Interaction


def _make_test_client(
    tmp_path: Path,
    *,
    cloud_mock: MagicMock | None = None,
    resolver_mock: MagicMock | None = None,
    rate_limit_rpm: int = 60,
) -> TestClient:
    app = create_app()
    settings = ServerSettings(
        gemini_api_key="server-secret-test-key",
        cache_db_path=str(tmp_path / "server_cache.db"),
        rate_limit_rpm=rate_limit_rpm,
    )
    if cloud_mock is None:
        cloud_mock = MagicMock()
    if resolver_mock is None:
        resolver_mock = MagicMock()

    service = AnalysisService(
        settings,
        cloud_engine=cloud_mock,
        resolver=resolver_mock,
    )
    limiter = SlidingWindowRateLimiter(max_requests=rate_limit_rpm, window_seconds=60.0)
    app.dependency_overrides[get_analysis_service] = lambda: service
    app.dependency_overrides[get_rate_limiter] = lambda: limiter
    return TestClient(app)


def test_health_endpoint_returns_ok_without_secrets(tmp_path: Path) -> None:
    """GET /health returns status ok and never leaks GEMINI_API_KEY."""
    client = _make_test_client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["service"] == "MedClash API"
    assert "server-secret-test-key" not in resp.text


def test_analyze_two_and_three_medications_preserves_evidence_and_contract(tmp_path: Path) -> None:
    """POST /api/v1/analyze handles 2 and 3 drugs and returns standardized contract."""
    cloud_mock = MagicMock()
    cloud_mock.network_checker.is_online.return_value = True
    cloud_mock.normalize_drug.side_effect = [
        Drug(raw_name="Aspirin", ingredient="aspirin", rxcui="1191", confidence=0.95, source="rxnorm"),
        Drug(raw_name="Warfarin", ingredient="warfarin", rxcui="11289", confidence=0.95, source="rxnorm"),
        Drug(raw_name="Aspirin", ingredient="aspirin", rxcui="1191", confidence=0.95, source="rxnorm"),
        Drug(raw_name="Warfarin", ingredient="warfarin", rxcui="11289", confidence=0.95, source="rxnorm"),
        Drug(raw_name="Omeprazole", ingredient="omeprazole", rxcui="7646", confidence=0.95, source="rxnorm"),
    ]
    inter_red = Interaction(
        item_a="aspirin",
        item_b="warfarin",
        kind="drug_drug",
        severity="RED",
        title="Aspirine + Warfarine",
        explanation_fr="Risque accru de saignement.",
        pharmacist_questions=["Dois-je éviter cette association ?"],
        source="openfda",
        original_excerpt="Concurrent use of aspirin and warfarin increases bleeding risk.",
        evidence=[{"source": "openfda", "section": "drug_interactions", "excerpt": "Concurrent use increases bleeding risk."}],
    )
    inter_yellow = Interaction(
        item_a="warfarin",
        item_b="omeprazole",
        kind="drug_drug",
        severity="YELLOW",
        title="Warfarine + Oméprazole",
        explanation_fr="Surveillance de l'INR recommandée.",
        source="openfda",
    )
    cloud_mock.check_interactions.side_effect = [[inter_red], [inter_red, inter_yellow]]
    cloud_mock.explain.side_effect = [[inter_red], [inter_red, inter_yellow]]

    client = _make_test_client(tmp_path, cloud_mock=cloud_mock)

    # 2 drugs
    resp2 = client.post(
        "/api/v1/analyze",
        json={"medications": [{"name": "Aspirin"}, {"name": "Warfarin"}], "language": "fr"},
    )
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["success"] is True
    assert body2["engine_used"] == "CLOUD"
    assert body2["overall_severity"] == "RED"
    assert body2["medications"] == ["aspirin", "warfarin"]
    assert body2["rxnorm_ids"] == {"aspirin": "1191", "warfarin": "11289"}
    assert len(body2["interactions"]) == 1
    assert body2["interactions"][0]["evidence"][0]["source"] == "openfda"
    assert body2["interactions"][0]["confidence"] is None
    assert "server-secret-test-key" not in resp2.text

    # 3 drugs
    resp3 = client.post(
        "/api/v1/analyze",
        json={
            "medications": [{"name": "Aspirin"}, {"name": "Warfarin"}, {"name": "Omeprazole"}],
            "language": "fr",
        },
    )
    assert resp3.status_code == 200
    body3 = resp3.json()
    assert body3["success"] is True
    assert len(body3["medications"]) == 3
    assert len(body3["interactions"]) == 2
    assert body3["overall_severity"] == "RED"


def test_resolve_medication_recognized_ambiguous_and_unknown(tmp_path: Path) -> None:
    """POST /api/v1/medications/resolve distinguishes recognized, ambiguous, and unknown."""
    cloud_mock = MagicMock()
    cloud_mock.normalize_drug.return_value = Drug(raw_name="UnknownXYZ", ingredient=None, source="none")
    resolver_mock = MagicMock()
    resolver_mock.resolve.side_effect = [
        [ResolvedProduct(input_name="Advil", rxcui="153010", rxnorm_name="Ibuprofen", display_name_fr="Ibuprofène", ingredients=["ibuprofen"])],
        [
            ResolvedProduct(input_name="AmbiguousDrug", rxcui="111", rxnorm_name="Product A", display_name_fr="Produit A", ingredients=["drug_a"]),
            ResolvedProduct(input_name="AmbiguousDrug", rxcui="222", rxnorm_name="Product B", display_name_fr="Produit B", ingredients=["drug_b"]),
        ],
        ResolverError("RxNorm timeout"),
    ]

    client = _make_test_client(tmp_path, cloud_mock=cloud_mock, resolver_mock=resolver_mock)

    r1 = client.post("/api/v1/medications/resolve", json={"name": "Advil", "language": "fr"})
    assert r1.status_code == 200
    assert r1.json()["status"] == "recognized"
    assert r1.json()["rxcui"] == "153010"

    r2 = client.post("/api/v1/medications/resolve", json={"name": "AmbiguousDrug", "language": "fr"})
    assert r2.status_code == 200
    assert r2.json()["status"] == "ambiguous"
    assert len(r2.json()["candidates"]) == 2

    r3 = client.post("/api/v1/medications/resolve", json={"name": "UnknownXYZ", "language": "fr"})
    assert r3.status_code == 200
    assert r3.json()["status"] == "unknown"


def test_validation_errors_and_gemini_or_openfda_failures(tmp_path: Path) -> None:
    """Empty lists return 422; Gemini/OpenFDA failures return clean structured errors."""
    cloud_mock = MagicMock()
    cloud_mock.network_checker.is_online.return_value = True
    cloud_mock.normalize_drug.side_effect = RuntimeError("OpenFDA / RxNorm unavailable")
    client = _make_test_client(tmp_path, cloud_mock=cloud_mock)

    # Empty list -> 422
    empty_resp = client.post("/api/v1/analyze", json={"medications": []})
    assert empty_resp.status_code == 422

    # Blank name -> 422
    blank_resp = client.post("/api/v1/analyze", json={"medications": [{"name": "   "}]})
    assert blank_resp.status_code == 422

    # Cloud service exception -> structured error without traceback or secret
    err_resp = client.post(
        "/api/v1/analyze",
        json={"medications": [{"name": "Aspirin"}, {"name": "Warfarin"}]},
    )
    assert err_resp.status_code == 200
    err_data = err_resp.json()
    assert err_data["success"] is False
    assert err_data["error_code"] == "CLOUD_UNAVAILABLE"
    assert err_data["overall_severity"] == "UNKNOWN"
    assert "Traceback" not in err_resp.text


def test_rate_limiting_returns_429(tmp_path: Path) -> None:
    """Exceeding rate_limit_rpm returns HTTP 429."""
    cloud_mock = MagicMock()
    cloud_mock.normalize_drug.return_value = Drug(raw_name="Advil", ingredient="ibuprofen", rxcui="153010", confidence=0.95, source="rxnorm")
    resolver_mock = MagicMock()
    resolver_mock.resolve.return_value = []
    client = _make_test_client(tmp_path, cloud_mock=cloud_mock, resolver_mock=resolver_mock, rate_limit_rpm=2)
    assert client.post("/api/v1/medications/resolve", json={"name": "Advil"}).status_code == 200
    assert client.post("/api/v1/medications/resolve", json={"name": "Advil"}).status_code == 200
    third = client.post("/api/v1/medications/resolve", json={"name": "Advil"})
    assert third.status_code == 429


def test_security_redacts_secrets_and_no_gemini_key_in_mobile_client() -> None:
    """Logs redact API keys and mobile client modules do not embed hardcoded Gemini keys."""
    assert "[REDACTED]" in redact_secrets("key=AIzaSyDummySecretValue1234567890")

    root = Path(__file__).resolve().parent.parent.parent
    remote_client_src = (root / "services" / "remote_cloud_client.py").read_text(encoding="utf-8")
    assert "GEMINI_API_KEY" not in remote_client_src
    assert "google.genai" not in remote_client_src
