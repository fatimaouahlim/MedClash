"""Gemini SDK wrapper with dynamic model selection, rate limiting, retries, and circuit breaker."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any

from google import genai
from google.genai import types

from services.config import CloudConfig, get_config
from services.network_checker import NetworkChecker

logger = logging.getLogger(__name__)

_RETRY_DELAY_RE = re.compile(r"retry\s*(?:in|after)?\s*[:=]?\s*(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


class _TokenBucket:
    """Thread-safe token bucket limiter for RPM control."""

    def __init__(self, max_rpm: int) -> None:
        self.capacity = max(1, int(max_rpm))
        self.refill_rate = self.capacity / 60.0
        self.tokens = float(self.capacity)
        self.last_refill = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                elapsed = max(0.0, now - self.last_refill)
                self.tokens = min(float(self.capacity), self.tokens + elapsed * self.refill_rate)
                self.last_refill = now
                if self.tokens >= 1.0:
                    self.tokens -= 1.0
                    return
                wait_seconds = (1.0 - self.tokens) / self.refill_rate
            time.sleep(min(wait_seconds, 15.0))


class GeminiClient:
    """Resilient wrapper around ``google-genai`` with strict JSON outputs."""

    CIRCUIT_BREAKER_SECONDS = 60.0
    MAX_RETRIES = 3
    CONSECUTIVE_FAILURE_THRESHOLD = 3

    def __init__(
        self,
        config: CloudConfig | None = None,
        network_checker: NetworkChecker | None = None,
        client: Any | None = None,
    ) -> None:
        self.config = config or get_config()
        self.network_checker = network_checker or NetworkChecker()
        self._client = client
        self._bucket = _TokenBucket(self.config.GEMINI_MAX_RPM)
        self._state_lock = threading.Lock()
        self._available_models: list[str] | None = None
        self._selected_model: str | None = None
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        if not self.config.GEMINI_API_KEY:
            return None
        self._client = genai.Client(api_key=self.config.GEMINI_API_KEY)
        return self._client

    @staticmethod
    def _strip_model_prefix(name: str) -> str:
        return name.removeprefix("models/").strip()

    def list_available_models(self) -> list[str]:
        """Query ``client.models.list()`` once and return available model IDs."""
        with self._state_lock:
            if self._available_models is not None:
                return list(self._available_models)

        client = self._get_client()
        if client is None or not self.network_checker.is_online():
            return []

        found: list[str] = []
        try:
            for model in client.models.list():
                raw_name = getattr(model, "name", "") or ""
                short = self._strip_model_prefix(str(raw_name))
                if short:
                    found.append(short)
        except Exception as exc:
            logger.warning("Failed to list Gemini models: %s", exc)
            return []

        with self._state_lock:
            self._available_models = found
        return list(found)

    def _get_candidate_models(self) -> list[str]:
        """Return ordered preference list filtered by ``models.list()`` when available."""
        prefs = list(self.config.GEMINI_FALLBACK_MODELS)
        if self.config.GEMINI_MODEL not in prefs:
            prefs.insert(0, self.config.GEMINI_MODEL)

        available = self.list_available_models()
        if available:
            matched = [m for m in prefs if m in available]
            if matched:
                with self._state_lock:
                    if self._selected_model is None:
                        self._selected_model = matched[0]
                        logger.info("Selected Gemini model: %s", self._selected_model)
                return matched
        with self._state_lock:
            if self._selected_model is None and prefs:
                self._selected_model = prefs[0]
                logger.info("Selected Gemini model (unverified list): %s", self._selected_model)
        return prefs

    @property
    def selected_model(self) -> str | None:
        return self._selected_model

    def _is_circuit_open(self) -> bool:
        with self._state_lock:
            return time.monotonic() < self._circuit_open_until

    def _record_success(self) -> None:
        with self._state_lock:
            self._consecutive_failures = 0
            self._circuit_open_until = 0.0

    def _record_failure(self) -> None:
        with self._state_lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= self.CONSECUTIVE_FAILURE_THRESHOLD:
                self._circuit_open_until = time.monotonic() + self.CIRCUIT_BREAKER_SECONDS
                logger.warning(
                    "Gemini circuit breaker opened for %.0fs after %d consecutive failures",
                    self.CIRCUIT_BREAKER_SECONDS,
                    self._consecutive_failures,
                )

    @staticmethod
    def _status_code_from_error(exc: Exception) -> int | None:
        for attr in ("status_code", "code"):
            val = getattr(exc, attr, None)
            if isinstance(val, int):
                return val
        text = str(exc)
        for code in (429, 503, 404, 401, 403):
            if str(code) in text:
                return code
        return None

    @staticmethod
    def _extract_retry_delay(exc: Exception) -> float | None:
        for attr in ("retry_delay", "retry_after"):
            val = getattr(exc, attr, None)
            if isinstance(val, (int, float)) and val > 0:
                return float(val)
        match = _RETRY_DELAY_RE.search(str(exc))
        if match:
            try:
                delay = float(match.group(1))
                if delay > 0:
                    return min(delay, 30.0)
            except ValueError:
                pass
        return None

    def _generate_json(
        self,
        *,
        contents: Any,
        response_schema: dict[str, Any],
        system_instruction: str | None = None,
    ) -> Any | None:
        """Execute a Gemini JSON request with rate limiting, retries, model fallback, and circuit breaker."""
        if self._is_circuit_open():
            logger.info("Gemini call skipped: circuit breaker is open")
            return None

        client = self._get_client()
        if client is None:
            logger.info("Gemini client unavailable (missing API key)")
            return None

        if not self.network_checker.is_online():
            logger.info("Gemini call skipped: offline")
            return None

        candidates = self._get_candidate_models()
        if not candidates:
            return None

        config = types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=response_schema,
            system_instruction=system_instruction,
        )

        for model_name in candidates:
            for attempt in range(self.MAX_RETRIES):
                if self._is_circuit_open():
                    return None
                self._bucket.acquire()
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                    raw_text = getattr(response, "text", None)
                    if not isinstance(raw_text, str) or not raw_text.strip():
                        raise ValueError("Empty Gemini JSON response")
                    parsed = json.loads(raw_text)
                    self._record_success()
                    with self._state_lock:
                        self._selected_model = model_name
                    return parsed
                except Exception as exc:
                    status = self._status_code_from_error(exc)
                    if status == 404:
                        logger.warning("Gemini model %s returned 404; trying next fallback", model_name)
                        break
                    if status in (429, 503) and attempt < self.MAX_RETRIES - 1:
                        delay = self._extract_retry_delay(exc)
                        if delay is None:
                            delay = float(2**attempt)
                        logger.warning(
                            "Gemini %s (attempt %d/%d) on %s; retrying in %.1fs",
                            status,
                            attempt + 1,
                            self.MAX_RETRIES,
                            model_name,
                            delay,
                        )
                        time.sleep(min(delay, 30.0))
                        continue

                    logger.warning("Gemini error on %s: %s", model_name, exc)
                    self._record_failure()
                    if status in (429, 503):
                        return None
                    break

        return None

    def extract_drugs_from_image(self, image_bytes: bytes, mime_type: str) -> list[dict[str, Any]] | None:
        """Extract medications [{name, dose, form}] from a prescription or box image."""
        prompt = (
            "Extrais tous les médicaments de cette ordonnance ou boîte. "
            "Retourne uniquement du JSON : [{name, dose, form}]. "
            "N'invente rien. Si illisible, ne l'inclus pas."
        )
        schema: dict[str, Any] = {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "name": {"type": "STRING"},
                    "dose": {"type": "STRING", "nullable": True},
                    "form": {"type": "STRING", "nullable": True},
                },
                "required": ["name"],
            },
        }
        parts = [
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ]
        result = self._generate_json(contents=parts, response_schema=schema)
        if not isinstance(result, list):
            return None

        cleaned: list[dict[str, Any]] = []
        for item in result:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            dose = item.get("dose")
            form = item.get("form")
            cleaned.append(
                {
                    "name": name.strip(),
                    "dose": dose.strip() if isinstance(dose, str) and dose.strip() else None,
                    "form": form.strip() if isinstance(form, str) and form.strip() else None,
                }
            )
        return cleaned

    def classify_fda_text(self, drug_a: str, drug_b: str, fda_snippet: str) -> dict[str, Any] | None:
        """Explain and classify an already-extracted OpenFDA safety excerpt for (drug_a, drug_b)."""
        prompt = (
            "Tu es un assistant d'information médicale. Utilise UNIQUEMENT les faits présents dans l'extrait FDA fourni. "
            "Explique brièvement le mécanisme et les conséquences cliniques documentées dans cet extrait en français clair. "
            "N'invente aucune interaction, aucune gravité non justifiée par le texte, ni aucune recommandation médicale. "
            "Ne dis jamais qu'une association est sans danger. Si l'interaction n'est pas confirmée dans le texte, réponds UNKNOWN.\n\n"
            f"Médicament A : {drug_a}\n"
            f"Médicament B : {drug_b}\n"
            f"Extrait FDA :\n{fda_snippet}"
        )
        schema: dict[str, Any] = {
            "type": "OBJECT",
            "properties": {
                "severity": {"type": "STRING", "enum": ["RED", "YELLOW", "GREEN", "UNKNOWN"]},
                "title": {"type": "STRING"},
                "explanation_fr": {"type": "STRING"},
            },
            "required": ["severity", "title", "explanation_fr"],
        }
        result = self._generate_json(contents=prompt, response_schema=schema)
        if not isinstance(result, dict):
            return None
        sev = str(result.get("severity", "")).upper()
        if sev not in {"RED", "YELLOW", "GREEN", "UNKNOWN"}:
            return None
        title = result.get("title")
        explanation = result.get("explanation_fr")
        if not isinstance(title, str) or not isinstance(explanation, str):
            return None
        return {
            "severity": sev,
            "title": title.strip() or f"{drug_a} + {drug_b}",
            "explanation_fr": explanation.strip(),
        }

    def explain_batch(self, interactions: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
        """Generate patient-friendly French explanations for a batch of interactions."""
        if not interactions:
            return []

        system_instruction = (
            "Tu es un assistant d'information médicale en français. "
            "Règles strictes : ne jamais conseiller d'arrêter ou de modifier un traitement ; "
            "ne jamais dire qu'une association est \"sans danger\" ; "
            "rester fidèle à la description source ; répondre en français ; "
            "explanation_fr doit contenir 2 phrases maximum, en langage courant sans jargon ; "
            "pharmacist_questions doit contenir exactement 3 questions pertinentes pour le pharmacien."
        )
        prompt = json.dumps(interactions, ensure_ascii=False)
        schema: dict[str, Any] = {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "title": {"type": "STRING"},
                    "explanation_fr": {"type": "STRING"},
                    "pharmacist_questions": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                    },
                },
                "required": ["title", "explanation_fr", "pharmacist_questions"],
            },
        }
        result = self._generate_json(
            contents=prompt,
            response_schema=schema,
            system_instruction=system_instruction,
        )
        if not isinstance(result, list) or len(result) != len(interactions):
            return None

        validated: list[dict[str, Any]] = []
        for item in result:
            if not isinstance(item, dict):
                return None
            title = item.get("title")
            explanation = item.get("explanation_fr")
            questions = item.get("pharmacist_questions")
            if (
                not isinstance(title, str)
                or not title.strip()
                or not isinstance(explanation, str)
                or not explanation.strip()
                or not isinstance(questions, list)
                or len(questions) != 3
                or not all(isinstance(q, str) and q.strip() for q in questions)
            ):
                return None
            validated.append(
                {
                    "title": title.strip(),
                    "explanation_fr": explanation.strip(),
                    "pharmacist_questions": [q.strip() for q in questions],
                }
            )
        return validated

    def normalize_drug_name(self, name: str) -> str | None:
        """Last-resort single short question to map a brand/French drug name to INN (English lowercase)."""
        prompt = (
            f"Quel est le principe actif (DCI en anglais, minuscules) de « {name} » ? "
            "Réponds uniquement en JSON {ingredient}. Si inconnu, mets null."
        )
        schema: dict[str, Any] = {
            "type": "OBJECT",
            "properties": {
                "ingredient": {"type": "STRING", "nullable": True},
            },
            "required": ["ingredient"],
        }
        result = self._generate_json(contents=prompt, response_schema=schema)
        if not isinstance(result, dict):
            return None
        ing = result.get("ingredient")
        if isinstance(ing, str) and ing.strip():
            return " ".join(ing.strip().lower().split())
        return None

    def health_check(self) -> dict[str, Any]:
        """Check Gemini API availability and measure latency."""
        if not self.config.GEMINI_API_KEY:
            return {"status": "unconfigured", "latency_ms": None, "model": self._selected_model}
        if self._is_circuit_open():
            return {"status": "circuit_open", "latency_ms": None, "model": self._selected_model}
        if not self.network_checker.is_online():
            return {"status": "offline", "latency_ms": None, "model": self._selected_model}

        start = time.perf_counter()
        try:
            client = self._get_client()
            if client is None:
                return {"status": "unconfigured", "latency_ms": None, "model": None}
            models = [
                self._strip_model_prefix(getattr(m, "name", "") or "")
                for m in client.models.list()
            ]
            with self._state_lock:
                self._available_models = [m for m in models if m]
            candidates = self._get_candidate_models()
            latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
            return {
                "status": "ok",
                "latency_ms": latency_ms,
                "model": candidates[0] if candidates else None,
            }
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 1)
            return {
                "status": "error",
                "latency_ms": latency_ms,
                "error": str(exc),
                "model": self._selected_model,
            }
