"""Unified OCR provider abstraction separating Android ML Kit (bundled) from desktop OCR."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import closing
from dataclasses import dataclass, field
import difflib
import logging
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Callable

from services.local_database_manager import LocalDatabaseError, LocalDatabaseManager

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[a-zàâäéèêëîïôöùûüç0-9-]+", re.IGNORECASE)
DOSAGE_PATTERN = re.compile(r"^\d+(?:[.,]\d+)?(?:mg|g|ml|mcg|µg|ui|%)?$", re.IGNORECASE)
INLINE_DOSAGE_RE = re.compile(r"\b(\d+(?:[.,]\d+)?\s*(?:mg|g|ml|mcg|µg|ui|%))\b", re.IGNORECASE)


@dataclass(slots=True)
class OCRMedicationCandidate:
    """Single medication name candidate extracted from OCR text."""

    name: str
    dosage: str | None = None
    raw_text: str = ""
    confidence: float | None = None
    source: str = ""


@dataclass(slots=True)
class OCRResult:
    """Structured result returned by any ``OCRProvider`` implementation.

    OCR text is never treated as proof of medication identity:
    ``requires_confirmation`` is always ``True`` so the user must verify
    every extracted medication before analysis.
    """

    ok: bool
    provider: str
    raw_text: str = ""
    medications: list[OCRMedicationCandidate] = field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    requires_confirmation: bool = True


def _cleanup_temp_file(path: str | Path | None) -> None:
    """Safely remove a temporary captured image file if it exists."""
    if not path:
        return
    try:
        candidate = Path(path)
        if candidate.is_file():
            candidate.unlink(missing_ok=True)
    except OSError as exc:
        logger.debug("Could not remove temporary OCR image %s: %s", path, exc)


def _load_local_vocabulary(
    db_path: str | Path | None = None,
    db_manager: LocalDatabaseManager | None = None,
) -> dict[str, str]:
    """Load alias -> generic_name mappings from SQLite using stdlib only."""
    resolved_path: Path
    if db_path is not None:
        resolved_path = Path(db_path)
    else:
        manager = db_manager or LocalDatabaseManager()
        resolved_path = manager.ensure_initialized()

    if not resolved_path.is_file():
        return {}

    known: dict[str, str] = {}
    with closing(sqlite3.connect(resolved_path)) as conn:
        for alias_name, generic_name in conn.execute(
            "SELECT alias_name, generic_name FROM drug_synonyms"
        ):
            clean_alias = str(alias_name).strip().lower()
            clean_generic = str(generic_name).strip().lower()
            if clean_alias and clean_generic:
                known[clean_alias] = clean_generic

        for drug_a, drug_b in conn.execute(
            "SELECT DISTINCT drug_a, drug_b FROM drug_interactions"
        ):
            for name in (drug_a, drug_b):
                clean_name = str(name).strip().lower()
                if clean_name and clean_name not in known:
                    known[clean_name] = clean_name
    return known


def _generate_candidate_phrases(lines: list[str]) -> list[str]:
    """Extract normalized 1-, 2-, and 3-word candidate phrases from OCR lines."""
    candidates: list[str] = []
    for line in lines:
        raw_tokens = TOKEN_PATTERN.findall(line.lower())
        tokens = [
            tok
            for tok in raw_tokens
            if len(tok) >= 3 and not DOSAGE_PATTERN.match(tok) and not tok.isdigit()
        ]
        for idx, tok in enumerate(tokens):
            candidates.append(tok)
            if idx + 1 < len(tokens):
                candidates.append(f"{tok} {tokens[idx + 1]}")
            if idx + 2 < len(tokens):
                candidates.append(f"{tok} {tokens[idx + 1]} {tokens[idx + 2]}")
    return candidates


def match_ocr_text_to_local_medications(
    lines: list[str],
    *,
    known_medications: dict[str, str] | None = None,
    db_path: str | Path | None = None,
    db_manager: LocalDatabaseManager | None = None,
    source: str = "local_sqlite",
    cutoff: float = 0.82,
) -> list[OCRMedicationCandidate]:
    """Extract at most one primary medication candidate from one image."""
    if not lines:
        return []

    vocab = known_medications
    if vocab is None:
        try:
            vocab = _load_local_vocabulary(db_path=db_path, db_manager=db_manager)
        except (LocalDatabaseError, FileNotFoundError, sqlite3.Error, OSError) as exc:
            logger.warning("Unable to load local OCR vocabulary: %s", exc)
            vocab = {}

    vocab = vocab or {}
    raw_text = "\n".join(str(line).strip() for line in lines if str(line).strip())
    normalized = raw_text.lower()
    dosage_match = INLINE_DOSAGE_RE.search(raw_text)
    dosage = dosage_match.group(1).strip() if dosage_match else None
    if dosage:
        dosage = re.sub(
            r"^(\d+(?:[.,]\d+)?)\s*(mg|g|ml|mcg|µg|ui|%)$",
            r"\1 \2",
            dosage,
            flags=re.IGNORECASE,
        )

    stop_words = {
        "tablet", "tablets", "tab", "tabs", "capsule", "capsules", "oral",
        "administration", "expiry", "expiration", "date", "batch", "number", "manufacturer",
        "for", "use", "with", "without", "boite", "boîte", "notice", "patient",
        "prescription", "solution", "comprimé", "comprime", "comprimés",
    }

    known_matches: list[tuple[int, int, str, str]] = []
    for alias, generic in vocab.items():
        alias = alias.strip().casefold()
        if alias:
            position = normalized.find(alias)
            if position >= 0:
                known_matches.append((position, -len(alias), generic, alias))
    if known_matches:
        position, _, generic, alias = min(known_matches, key=lambda item: (item[0], item[1]))
        display_name = generic
        if generic.casefold() == alias:
            display_name = raw_text[position:position + len(alias)].strip() or generic
        return [OCRMedicationCandidate(display_name, dosage, raw_text, 1.0, source)]

    # Fuzzy fallback: scan text phrases but keep only the earliest primary match.
    vocab_keys = list(vocab.keys())
    fuzzy_matches: list[tuple[int, str, float]] = []
    position = 0
    for line in lines:
        tokens = TOKEN_PATTERN.findall(line)
        for idx, token in enumerate(tokens):
            if token.casefold() in stop_words or DOSAGE_PATTERN.match(token):
                continue
            for size in (3, 2, 1):
                candidate = " ".join(tokens[idx:idx + size]).lower()
                if len(candidate) < 4:
                    continue
                close = difflib.get_close_matches(candidate, vocab_keys, n=1, cutoff=cutoff)
                if close:
                    confidence = round(difflib.SequenceMatcher(None, candidate, close[0]).ratio(), 2)
                    fuzzy_matches.append((position + idx, vocab[close[0]], confidence))
                    break
        position += len(tokens)
    if fuzzy_matches:
        _, generic, confidence = min(fuzzy_matches, key=lambda item: item[0])
        return [OCRMedicationCandidate(generic, dosage, raw_text, confidence, source)]

    for line in lines:
        for token in TOKEN_PATTERN.findall(line):
            clean = token.strip()
            lower = clean.casefold()
            if (
                len(clean) < 3
                or lower in stop_words
                or clean.isdigit()
                or DOSAGE_PATTERN.match(clean)
            ):
                continue
            return [OCRMedicationCandidate(clean, dosage, raw_text, None, f"{source}_unresolved")]

    return [OCRMedicationCandidate("", dosage, raw_text, None, f"{source}_unresolved")]


class OCRProvider(ABC):
    """Abstract OCR provider interface used by the MedClash UI."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human/machine-readable identifier for this OCR provider."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this OCR provider is operational on the current platform."""

    @abstractmethod
    def recognize_medications(
        self,
        image_path: str | Path,
        *,
        cleanup_temp: bool = False,
    ) -> OCRResult:
        """Extract text from ``image_path`` and return candidate medications."""


class AndroidMLKitOCRProvider(OCRProvider):
    """Offline Android OCR backed by Google ML Kit Text Recognition (bundled model).

    Communicates with the native Flutter/Kotlin extension service
    ``flet_mlkit_ocr`` via an injected ``recognize_fn`` / ``capture_fn`` callback
    bound to the Flet service. Never falls back to downloading a model or calling
    desktop OCR libraries.
    """

    def __init__(
        self,
        *,
        recognize_fn: Callable[[str], dict[str, Any]] | None = None,
        capture_fn: Callable[[], dict[str, Any]] | None = None,
        db_manager: LocalDatabaseManager | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        self._recognize_fn = recognize_fn
        self._capture_fn = capture_fn
        self._db_manager = db_manager
        self._db_path = db_path

    @property
    def name(self) -> str:
        return "android_mlkit_bundled"

    def is_available(self) -> bool:
        return self._recognize_fn is not None

    def capture_image(self) -> dict[str, Any]:
        """Request camera photo capture via the native Android extension."""
        if self._capture_fn is None:
            return {
                "ok": False,
                "path": None,
                "error_code": "CAMERA_UNAVAILABLE",
                "error_message": (
                    "La capture caméra native n'est pas disponible sur cet environnement. "
                    "Utilisez « Importer une image » depuis la galerie."
                ),
            }
        try:
            res = self._capture_fn()
            return dict(res) if isinstance(res, dict) else {"ok": False, "path": None, "error_code": "CAMERA_ERROR"}
        except Exception as exc:
            logger.warning("Android camera capture failed: %s", exc)
            return {
                "ok": False,
                "path": None,
                "error_code": "CAMERA_ERROR",
                "error_message": "Impossible d'ouvrir la caméra. Vérifiez la permission caméra.",
            }

    def recognize_medications(
        self,
        image_path: str | Path,
        *,
        cleanup_temp: bool = False,
    ) -> OCRResult:
        """Run bundled ML Kit text recognition on ``image_path`` and match locally."""
        try:
            if not self.is_available() or self._recognize_fn is None:
                return OCRResult(
                    ok=False,
                    provider=self.name,
                    error_code="OCR_NATIVE_UNAVAILABLE",
                    error_message=(
                        "Le module OCR Android ML Kit embarqué n'est pas disponible dans "
                        "cet environnement. Saisissez vos médicaments manuellement."
                    ),
                )

            path_str = str(image_path)
            is_android_uri = path_str.startswith(("content://", "file://"))
            if not path_str or (not is_android_uri and not Path(path_str).is_file()):
                return OCRResult(
                    ok=False,
                    provider=self.name,
                    error_code="IMAGE_NOT_FOUND",
                    error_message="Image introuvable ou illisible.",
                )

            try:
                response = self._recognize_fn(path_str)
            except Exception as exc:
                logger.warning("Android ML Kit OCR failed: %s", exc)
                return OCRResult(
                    ok=False,
                    provider=self.name,
                    error_code="OCR_ERROR",
                    error_message="La reconnaissance de texte hors ligne a échoué.",
                )

            if not isinstance(response, dict) or not response.get("ok"):
                err_code = str((response or {}).get("error_code") or "OCR_ERROR")
                err_msg = str(
                    (response or {}).get("error_message")
                    or "Impossible de lire le texte sur cette image."
                )
                return OCRResult(
                    ok=False,
                    provider=self.name,
                    error_code=err_code,
                    error_message=err_msg,
                )

            raw_text = str(response.get("text") or "").strip()
            lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
            if not lines:
                return OCRResult(
                    ok=True,
                    provider=self.name,
                    raw_text="",
                    medications=[],
                    error_code="NO_TEXT",
                    error_message="Aucun texte lisible détecté sur cette image.",
                )

            candidates = match_ocr_text_to_local_medications(
                lines,
                db_path=self._db_path,
                db_manager=self._db_manager,
                source=self.name,
            )
            return OCRResult(
                ok=True,
                provider=self.name,
                raw_text=raw_text,
                medications=candidates,
                requires_confirmation=True,
            )
        finally:
            if cleanup_temp:
                _cleanup_temp_file(image_path)

    def build_result_from_text(
        self,
        raw_text: str,
        *,
        image_path: str | Path | None = None,
        cleanup_temp: bool = False,
    ) -> OCRResult:
        """Build an ``OCRResult`` from text returned by the async native ML Kit service."""
        try:
            cleaned = str(raw_text or "").strip()
            lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
            if not lines:
                return OCRResult(
                    ok=True,
                    provider=self.name,
                    raw_text="",
                    medications=[],
                    error_code="NO_TEXT",
                    error_message="Aucun texte lisible détecté sur cette image.",
                )
            candidates = match_ocr_text_to_local_medications(
                lines,
                db_path=self._db_path,
                db_manager=self._db_manager,
                source=self.name,
            )
            return OCRResult(
                ok=True,
                provider=self.name,
                raw_text=cleaned,
                medications=candidates,
                requires_confirmation=True,
            )
        finally:
            if cleanup_temp:
                _cleanup_temp_file(image_path)


class DesktopOCRProvider(OCRProvider):
    """Desktop offline OCR provider wrapping ``services/local_ocr.py`` lazily.

    Lazy import guarantees Android bundles never pull in ``numpy`` or ``easyocr``.
    """

    def __init__(
        self,
        *,
        db_manager: LocalDatabaseManager | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        self._db_manager = db_manager
        self._db_path = db_path

    @property
    def name(self) -> str:
        return "desktop_local_ocr"

    def is_available(self) -> bool:
        return os.getenv("FLET_PLATFORM", "").lower() != "android"

    def recognize_medications(
        self,
        image_path: str | Path,
        *,
        cleanup_temp: bool = False,
    ) -> OCRResult:
        try:
            path = Path(image_path)
            if not path.is_file():
                return OCRResult(
                    ok=False,
                    provider=self.name,
                    error_code="IMAGE_NOT_FOUND",
                    error_message="Image introuvable ou illisible.",
                )

            try:
                from services.local_ocr import extract_drugs_offline
            except ImportError as exc:
                logger.warning("Desktop OCR module unavailable: %s", exc)
                return OCRResult(
                    ok=False,
                    provider=self.name,
                    error_code="OCR_BACKEND_MISSING",
                    error_message="Le moteur OCR desktop n'est pas installé sur cette plateforme.",
                )

            resolved_db = (
                str(self._db_path)
                if self._db_path is not None
                else str((self._db_manager or LocalDatabaseManager()).ensure_initialized())
            )
            try:
                detected = extract_drugs_offline(str(path), db_path=resolved_db)
            except Exception as exc:
                logger.warning("Desktop OCR failed: %s", exc)
                return OCRResult(
                    ok=False,
                    provider=self.name,
                    error_code="OCR_ERROR",
                    error_message="Erreur lors de la lecture locale de l'image.",
                )

            candidates = [
                OCRMedicationCandidate(
                    name=name,
                    dosage=None,
                    raw_text=name,
                    confidence=None,
                    source=self.name,
                )
                for name in detected
                if isinstance(name, str) and name.strip()
            ]
            return OCRResult(
                ok=True,
                provider=self.name,
                raw_text="\n".join(c.name for c in candidates),
                medications=candidates,
                requires_confirmation=True,
            )
        finally:
            if cleanup_temp:
                _cleanup_temp_file(image_path)

    def build_result_from_text(
        self,
        raw_text: str,
        *,
        image_path: str | Path | None = None,
        cleanup_temp: bool = False,
    ) -> OCRResult:
        """Build an ``OCRResult`` from text returned by the async native ML Kit service."""
        try:
            cleaned = str(raw_text or "").strip()
            lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
            if not lines:
                return OCRResult(
                    ok=True,
                    provider=self.name,
                    raw_text="",
                    medications=[],
                    error_code="NO_TEXT",
                    error_message="Aucun texte lisible détecté sur cette image.",
                )
            candidates = match_ocr_text_to_local_medications(
                lines,
                db_path=self._db_path,
                db_manager=self._db_manager,
                source=self.name,
            )
            return OCRResult(
                ok=True,
                provider=self.name,
                raw_text=cleaned,
                medications=candidates,
                requires_confirmation=True,
            )
        finally:
            if cleanup_temp:
                _cleanup_temp_file(image_path)


def is_android_platform(page: Any | None = None) -> bool:
    """Return True when running on Android via Flet."""
    if os.getenv("FLET_PLATFORM", "").strip().lower() == "android":
        return True
    if page is not None:
        platform = getattr(page, "platform", None)
        if platform is not None and str(platform).lower().endswith("android"):
            return True
    return False


def create_android_mlkit_service() -> Any | None:
    """Instantiate the native ``MLKitOCRService`` Flet control when installed."""
    try:
        from flet_mlkit_ocr import MLKitOCRService
    except ImportError:
        logger.info("flet_mlkit_ocr native extension is not installed in this runtime.")
        return None
    try:
        return MLKitOCRService()
    except Exception as exc:
        logger.warning("Failed to instantiate MLKitOCRService: %s", exc)
        return None


def get_ocr_provider(
    *,
    page: Any | None = None,
    android_provider: AndroidMLKitOCRProvider | None = None,
    desktop_provider: DesktopOCRProvider | None = None,
    db_manager: LocalDatabaseManager | None = None,
    db_path: str | Path | None = None,
) -> OCRProvider:
    """Select the appropriate ``OCRProvider`` for the current platform."""
    if is_android_platform(page):
        return android_provider or AndroidMLKitOCRProvider(
            db_manager=db_manager,
            db_path=db_path,
        )
    return desktop_provider or DesktopOCRProvider(
        db_manager=db_manager,
        db_path=db_path,
    )
