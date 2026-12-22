"""Tests for RemoteCloudClient and HybridEngine HTTPS backend integration."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import httpx

from services.hybrid_engine import HybridEngine
from services.local_engine import LocalInteractionEngine
from services.remote_cloud_client import RemoteCloudClient


def _mock_httpx_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), base_url="https://api.medclash.test")


def test_remote_cloud_client_analyze_and_hybrid_engine_integration() -> None:
    """HybridEngine delegates CLOUD mode to RemoteCloudClient and parses HybridAnalysisResult."""
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "service": "MedClash API", "version": "1.0.0"})
        if request.url.path == "/api/v1/analyze":
            payload = json.loads(request.content.decode("utf-8"))
            assert payload["medications"] == [{"name": "Aspirin"}, {"name": "Warfarin"}]
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "engine_used": "CLOUD",
                    "medications": ["aspirin", "warfarin"],
                    "unknown_drugs": [],
                    "rxnorm_ids": {"aspirin": "1191", "warfarin": "11289"},
                    "overall_severity": "RED",
                    "interactions": [
                        {
                            "drug_a": "aspirin",
                            "drug_b": "warfarin",
                            "severity": "RED",
                            "description": "Risque accru de saignement.",
                            "mechanism": "Effets antiagrégant et anticoagulant combinés.",
                            "recommendation": "Consulter un médecin.",
                            "source": "openfda",
                            "evidence": [{"source": "openfda", "excerpt": "Bleeding risk"}],
                            "confidence": None,
                            "engine": "CLOUD",
                        }
                    ],
                    "sources": ["openfda"],
                    "error_code": None,
                    "error": None,
                    "notice": None,
                    "analysis_timestamp": "2026-12-22T12:00:00+00:00",
                },
            )
        return httpx.Response(404)

    remote_client = RemoteCloudClient(
        base_url="https://api.medclash.test",
        client=_mock_httpx_client(handler),
    )
    local_mock = MagicMock(spec=LocalInteractionEngine)
    net_mock = MagicMock()
    net_mock.is_online.return_value = True

    engine = HybridEngine(
        local_engine=local_mock,
        remote_cloud_client=remote_client,
        network_checker=net_mock,
    )

    health = engine.health_check()
    assert health["cloud_available"] is True

    res = engine.analyze(["Aspirin", "Warfarin"], mode="CLOUD")
    assert res.success is True
    assert res.engine_used == "CLOUD"
    assert res.overall_severity == "RED"
    assert res.medications == ["aspirin", "warfarin"]
    assert len(res.standardized_interactions) == 1
    assert res.standardized_interactions[0].source == "openfda"
    local_mock.analyze.assert_not_called()


def test_remote_cloud_client_handles_http_errors_timeout_and_invalid_json(tmp_path: Path) -> None:
    """Backend HTTP errors, timeouts, and invalid JSON never trigger silent LOCAL fallback."""
    local_mock = MagicMock(spec=LocalInteractionEngine)
    net_mock = MagicMock()
    net_mock.is_online.return_value = True

    # 1. HTTP 503
    client_503 = RemoteCloudClient(
        base_url="https://api.medclash.test",
        client=_mock_httpx_client(lambda _: httpx.Response(503)),
    )
    res_503 = HybridEngine(
        local_engine=local_mock,
        remote_cloud_client=client_503,
        network_checker=net_mock,
    ).analyze(["Aspirin", "Warfarin"], mode="CLOUD")
    assert res_503.success is False
    assert res_503.error_code == "CLOUD_UNAVAILABLE"
    local_mock.analyze.assert_not_called()

    # 2. Timeout
    def timeout_handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out")

    client_timeout = RemoteCloudClient(
        base_url="https://api.medclash.test",
        client=_mock_httpx_client(timeout_handler),
    )
    res_timeout = HybridEngine(
        local_engine=local_mock,
        remote_cloud_client=client_timeout,
        network_checker=net_mock,
    ).analyze(["Aspirin", "Warfarin"], mode="CLOUD")
    assert res_timeout.success is False
    assert res_timeout.error_code == "CLOUD_UNAVAILABLE"
    local_mock.analyze.assert_not_called()

    # 3. Invalid JSON
    client_bad_json = RemoteCloudClient(
        base_url="https://api.medclash.test",
        client=_mock_httpx_client(lambda _: httpx.Response(200, text="not-json")),
    )
    res_bad = HybridEngine(
        local_engine=local_mock,
        remote_cloud_client=client_bad_json,
        network_checker=net_mock,
    ).analyze(["Aspirin", "Warfarin"], mode="CLOUD")
    assert res_bad.success is False
    assert res_bad.error_code == "EMPTY_RESULT"
    local_mock.analyze.assert_not_called()
