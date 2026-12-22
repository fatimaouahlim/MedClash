"""HTTPS client communicating with the hosted MedClash Cloud FastAPI backend."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

from models.analysis_models import HybridInteraction

logger = logging.getLogger(__name__)


class RemoteCloudError(Exception):
    """Domain error raised when the remote MedClash Cloud backend fails."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class RemoteCloudClient:
    """HTTP/HTTPS client for the MedClash Cloud REST API (no Gemini key on client)."""

    DEFAULT_TIMEOUT = 15.0

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        client: httpx.Client | None = None,
    ) -> None:
        raw_url = base_url if base_url is not None else os.getenv("MEDCLASH_API_BASE_URL", "")
        self.base_url = raw_url.strip().rstrip("/")
        self.timeout = float(timeout)
        self._client = client

    @property
    def is_configured(self) -> bool:
        """Return True when a public backend URL is configured."""
        return bool(self.base_url)

    def _get_client(self) -> httpx.Client:
        if self._client is not None:
            return self._client
        return httpx.Client(timeout=self.timeout)

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.base_url:
            raise RemoteCloudError(
                "CLOUD_UNAVAILABLE",
                "URL du backend Cloud non configurée (MEDCLASH_API_BASE_URL).",
            )

        url = f"{self.base_url}{path}"
        close_after = self._client is None
        client = self._get_client()
        try:
            response = client.request(method, url, json=json_payload)
        except httpx.TimeoutException as exc:
            logger.warning("Remote Cloud timeout on %s: %s", path, exc)
            raise RemoteCloudError(
                "CLOUD_UNAVAILABLE",
                "Le serveur Cloud met trop de temps à répondre (délai dépassé).",
            ) from exc
        except httpx.RequestError as exc:
            logger.warning("Remote Cloud network error on %s: %s", path, exc)
            raise RemoteCloudError(
                "CLOUD_UNAVAILABLE",
                "Impossible de joindre le serveur Cloud MedClash.",
            ) from exc
        finally:
            if close_after:
                client.close()

        if response.status_code == 429:
            raise RemoteCloudError(
                "CLOUD_UNAVAILABLE",
                "Trop de requêtes vers le serveur Cloud. Veuillez patienter un instant.",
            )
        if response.status_code == 422:
            raise RemoteCloudError(
                "INVALID_INPUT",
                "Requête invalide envoyée au serveur Cloud.",
            )
        if response.status_code >= 500:
            raise RemoteCloudError(
                "CLOUD_UNAVAILABLE",
                f"Le serveur Cloud est temporairement indisponible (HTTP {response.status_code}).",
            )
        if response.status_code >= 400:
            raise RemoteCloudError(
                "CLOUD_UNAVAILABLE",
                f"Erreur lors de l'appel au serveur Cloud (HTTP {response.status_code}).",
            )

        try:
            data = response.json()
        except ValueError as exc:
            logger.warning("Remote Cloud invalid JSON on %s: %s", path, exc)
            raise RemoteCloudError(
                "EMPTY_RESULT",
                "Réponse JSON invalide reçue du serveur Cloud.",
            ) from exc

        if not isinstance(data, dict):
            raise RemoteCloudError(
                "EMPTY_RESULT",
                "Format de réponse inattendu reçu du serveur Cloud.",
            )
        return data

    def health_check(self) -> dict[str, Any]:
        """Call ``GET /health`` on the remote backend."""
        try:
            data = self._request_json("GET", "/health")
            status_val = str(data.get("status", "error")).lower()
            return {
                "status": "ok" if status_val == "ok" else "error",
                "service": data.get("service", "MedClash API"),
                "version": data.get("version"),
            }
        except RemoteCloudError as exc:
            return {"status": "error", "error": exc.message}

    def resolve_medication(self, name: str, *, language: str = "fr") -> dict[str, Any]:
        """Call ``POST /api/v1/medications/resolve`` on the remote backend."""
        return self._request_json(
            "POST",
            "/api/v1/medications/resolve",
            json_payload={"name": name, "language": language},
        )

    def analyze(
        self,
        medications: list[str] | list[dict[str, Any]],
        *,
        foods: list[str] | None = None,
        language: str = "fr",
    ) -> dict[str, Any]:
        """Call ``POST /api/v1/analyze`` and validate the standardized payload."""
        med_payload: list[dict[str, Any]] = []
        for item in medications:
            if isinstance(item, dict):
                med_payload.append(item)
            elif isinstance(item, str) and item.strip():
                med_payload.append({"name": item.strip()})

        data = self._request_json(
            "POST",
            "/api/v1/analyze",
            json_payload={
                "medications": med_payload,
                "foods": list(foods or []),
                "language": language,
            },
        )
        if "success" not in data or "interactions" not in data:
            raise RemoteCloudError(
                "EMPTY_RESULT",
                "La réponse du serveur Cloud ne respecte pas le contrat attendu.",
            )
        return data

    @staticmethod
    def parse_interactions(raw_interactions: list[dict[str, Any]]) -> list[HybridInteraction]:
        """Convert JSON interaction items from the backend into ``HybridInteraction``."""
        parsed: list[HybridInteraction] = []
        for item in raw_interactions:
            if isinstance(item, dict):
                parsed.append(HybridInteraction.from_dict(item))
        return parsed
