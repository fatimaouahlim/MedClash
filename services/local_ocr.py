"""Cross-platform offline OCR service for extracting medication names."""

from __future__ import annotations

from contextlib import closing
import difflib
import io
import logging
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "medclash_local.db"
MAX_OCR_IMAGE_DIMENSION = 1280
MIN_OCR_IMAGE_WIDTH = 640
TOKEN_PATTERN = re.compile(r"[a-zàâäéèêëîïôöùûüç0-9-]+", re.IGNORECASE)
DOSAGE_PATTERN = re.compile(r"^\d+(?:[.,]\d+)?(?:mg|g|ml|mcg|µg|ui|%)?$")

_EASYOCR_READER: Any = None


def _get_easyocr_reader() -> Any:
    """Lazily initialize and cache the EasyOCR reader for Windows/Linux."""
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        import easyocr

        _EASYOCR_READER = easyocr.Reader(["fr", "en"], gpu=False, verbose=False)
    return _EASYOCR_READER


def preprocess_image_for_ocr(image_path: str | Path) -> Image.Image:
    """Load and preprocess an image for fast mobile/desktop offline OCR.

    Applies EXIF orientation fix, grayscale conversion, autocontrast +
    contrast boost, and optimal resizing while preserving aspect ratio.
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    with Image.open(path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        gray = img.convert("L")

    contrasted = ImageOps.autocontrast(gray, cutoff=1)
    enhanced = ImageEnhance.Contrast(contrasted).enhance(1.5)

    width, height = enhanced.size
    longest = max(width, height)
    if longest > MAX_OCR_IMAGE_DIMENSION:
        scale = MAX_OCR_IMAGE_DIMENSION / longest
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        enhanced = enhanced.resize(new_size, Image.Resampling.LANCZOS)
    elif width < MIN_OCR_IMAGE_WIDTH and longest > 0:
        scale = min(2.0, MIN_OCR_IMAGE_WIDTH / width)
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        enhanced = enhanced.resize(new_size, Image.Resampling.LANCZOS)

    return enhanced


def _extract_lines_apple_vision(preprocessed_image: Image.Image) -> list[str]:
    """Run native macOS Apple Vision OCR via Quartz + Vision frameworks."""
    import Quartz
    import Vision

    buffer = io.BytesIO()
    preprocessed_image.convert("RGB").save(buffer, format="PNG")
    png_bytes = buffer.getvalue()

    image_source = Quartz.CGImageSourceCreateWithData(png_bytes, None)
    if image_source is None:
        raise ValueError("Quartz failed to create CGImageSource from image bytes.")

    cg_image = Quartz.CGImageSourceCreateImageAtIndex(image_source, 0, None)
    if cg_image is None:
        raise ValueError("Quartz failed to decode CGImage at index 0.")

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLanguages_(["fr-FR", "en-US"])
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setUsesLanguageCorrection_(True)

    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(
        cg_image, None
    )
    success, error = handler.performRequests_error_([request], None)
    if not success:
        raise RuntimeError(f"Apple Vision OCR error: {error}")

    lines: list[str] = []
    for observation in request.results() or []:
        candidates = observation.topCandidates_(1)
        if candidates:
            text = str(candidates[0].string()).strip()
            if text:
                lines.append(text)
    return lines


def _extract_lines_easyocr(preprocessed_image: Image.Image) -> list[str]:
    """Run EasyOCR fallback for Windows and Linux environments."""
    reader = _get_easyocr_reader()
    image_array = np.asarray(preprocessed_image)
    raw_texts = reader.readtext(image_array, detail=0, paragraph=False)
    return [str(item).strip() for item in raw_texts if str(item).strip()]


def _extract_text_lines(preprocessed_image: Image.Image) -> list[str]:
    """Dispatch OCR extraction to Apple Vision on macOS or EasyOCR elsewhere."""
    if sys.platform == "darwin":
        return _extract_lines_apple_vision(preprocessed_image)
    return _extract_lines_easyocr(preprocessed_image)


def _load_known_medications(db_path: Path) -> dict[str, str]:
    """Load alias -> generic_name mappings from drug_synonyms and drug_interactions."""
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    known: dict[str, str] = {}
    with closing(sqlite3.connect(db_path)) as conn:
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
    """Extract normalized single tokens and 2-word/3-word phrases from OCR lines."""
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


def match_ocr_texts_to_drugs(
    lines: list[str],
    known_medications: dict[str, str],
    *,
    cutoff: float = 0.82,
) -> list[str]:
    """Match OCR text lines against known medication aliases with fuzzy fallback."""
    if not lines or not known_medications:
        return []

    vocabulary = list(known_medications.keys())
    candidates = _generate_candidate_phrases(lines)

    detected: list[str] = []
    seen: set[str] = set()

    for candidate in candidates:
        matched_generic: str | None = None
        if candidate in known_medications:
            matched_generic = known_medications[candidate]
        elif len(candidate) >= 4:
            close = difflib.get_close_matches(
                candidate,
                vocabulary,
                n=1,
                cutoff=cutoff,
            )
            if close:
                matched_generic = known_medications[close[0]]

        if matched_generic and matched_generic not in seen:
            seen.add(matched_generic)
            detected.append(matched_generic)

    return detected


def extract_drugs_offline(
    image_path: str,
    db_path: str = "data/medclash_local.db",
) -> list[str]:
    """Extract known medication names from a local image completely offline.

    Preprocesses the image with Pillow, runs Apple Vision (macOS) or EasyOCR
    (Windows/Linux), and matches extracted tokens against SQLite
    ``drug_synonyms`` and ``drug_interactions`` using exact and ``difflib``
    fuzzy matching. Returns an empty list if the image is unreadable or OCR fails.
    """
    try:
        preprocessed = preprocess_image_for_ocr(image_path)
    except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError) as exc:
        logger.warning("Unable to read image %r for offline OCR: %s", image_path, exc)
        return []

    try:
        lines = _extract_text_lines(preprocessed)
    except ImportError as exc:
        logger.warning("OCR backend dependency missing: %s", exc)
        return []
    except Exception as exc:  # pragma: no cover - defensive guard for OCR runtime errors
        logger.warning("Offline OCR failed on %r: %s", image_path, exc)
        return []

    resolved_db = Path(db_path)
    if not resolved_db.is_absolute() and not resolved_db.exists():
        resolved_db = DEFAULT_DB_PATH

    try:
        known_medications = _load_known_medications(resolved_db)
    except (FileNotFoundError, sqlite3.Error) as exc:
        logger.warning("Unable to load medication vocabulary from %s: %s", resolved_db, exc)
        return []

    return match_ocr_texts_to_drugs(lines, known_medications)
