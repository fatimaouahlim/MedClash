"""HTTPS client communicating with the hosted MedClash Cloud FastAPI backend."""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlparse

import httpx

from models.analysis_models import HybridInteraction
from services.config import get_api_base_url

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
        raw_url = base_url if base_url is not None else get_api_base_url()
        self.base_url = raw_url.strip().rstrip("/")
        self.timeout = float(timeout)
        self._client = client

    def diagnose_url(self) -> tuple[str, str | None]:
        """Validate ``base_url`` without exposing secrets.

        Returns ``(code, message)`` where ``code`` is ``"ok"``, ``"missing"``,
        ``"invalid_scheme"``, or ``"localhost_on_mobile"``.
        """
        if not self.base_url:
            return (
                "missing",
                "URL du backend Cloud non configurée (MEDCLASH_API_BASE_URL).",
            )
        parsed = urlparse(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return (
                "invalid_scheme",
                "URL du backend Cloud invalide (schéma http:// ou https:// requis).",
            )
        host = (parsed.hostname or "").lower()
        if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
            return (
                "localhost_on_mobile",
                "URL locale inaccessible depuis un téléphone (localhost / 127.0.0.1).",
            )
        return ("ok", None)

    @property
    def is_configured(self) -> bool:
        """Return True when a valid backend URL is configured."""
        code, _ = self.diagnose_url()
        return code in ("ok", "localhost_on_mobile")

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
        diag_code, diag_msg = self.diagnose_url()
        if diag_code in ("missing", "invalid_scheme"):
            logger.warning("Remote Cloud request blocked (%s) on %s", diag_code, path)
            raise RemoteCloudError(
                "CLOUD_UNAVAILABLE",
                diag_msg or "URL du backend Cloud non configurée.",
            )

        url = f"{self.base_url}{path}"
        close_after = self._client is None
        client = self._get_client()
        try:
            response = client.request(method, url, json=json_payload)
        except httpx.TimeoutException as exc:
            logger.warning("Remote Cloud timeout on %s: %s", path, type(exc).__name__)
            raise RemoteCloudError(
                "CLOUD_UNAVAILABLE",
                "Le serveur Cloud met trop de temps à répondre (délai dépassé).",
            ) from exc
        except httpx.ConnectError as exc:
            logger.warning("Remote Cloud connect error on %s: %s", path, type(exc).__name__)
            raise RemoteCloudError(
                "CLOUD_UNAVAILABLE",
                "Connexion refusée ou DNS inaccessible pour le serveur Cloud MedClash.",
            ) from exc
        except httpx.RequestError as exc:
            logger.warning("Remote Cloud network/TLS error on %s: %s", path, type(exc).__name__)
            raise RemoteCloudError(
                "CLOUD_UNAVAILABLE",
                "Impossible de joindre le serveur Cloud MedClash (réseau ou TLS).",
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
