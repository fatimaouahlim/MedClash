"""Tests for OCRProvider abstraction, Android ML Kit bundled contract, and packaging."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import tomllib
from unittest.mock import MagicMock

import pytest

from services.ocr_provider import (
    AndroidMLKitOCRProvider,
    DesktopOCRProvider,
    OCRResult,
    get_ocr_provider,
    match_ocr_text_to_local_medications,
)


def _create_vocab_db(path: Path) -> Path:
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE drug_synonyms (
                alias_name TEXT PRIMARY KEY,
                generic_name TEXT NOT NULL
            );
            CREATE TABLE drug_interactions (
                drug_a TEXT NOT NULL,
                drug_b TEXT NOT NULL
            );
            """
        )
        conn.executemany(
            "INSERT INTO drug_synonyms (alias_name, generic_name) VALUES (?, ?)",
            [
                ("coumadine", "warfarin"),
                ("advil", "ibuprofen"),
                ("doliprane", "acetaminophen"),
            ],
        )
        conn.execute(
            "INSERT INTO drug_interactions (drug_a, drug_b) VALUES (?, ?)",
            ("warfarin", "aspirin"),
        )
        conn.commit()
    return path


def test_pure_stdlib_medication_matcher_exact_and_fuzzy(tmp_path: Path) -> None:
    """Matcher resolves exact aliases and minor OCR typos using SQLite without numpy/easyocr."""
    db_path = _create_vocab_db(tmp_path / "vocab.db")
    matches = match_ocr_text_to_local_medications(
        ["Coumadlne 5 mg", "Advil 200mg", "Aspirin 100"],
        db_path=db_path,
        source="android_mlkit_bundled",
    )
    names = [m.name for m in matches]
    assert "warfarin" in names
    assert "ibuprofen" in names
    assert "aspirin" in names
    assert all(m.source == "android_mlkit_bundled" for m in matches)
    assert all(m.confidence is not None for m in matches)


def test_android_mlkit_provider_success_and_temp_cleanup(tmp_path: Path) -> None:
    """AndroidMLKitOCRProvider runs bundled recognizer, matches locally, and cleans temp photo."""
    db_path = _create_vocab_db(tmp_path / "vocab.db")
    img = tmp_path / "scan_temp.jpg"
    img.write_bytes(b"fake-jpeg")

    recognize_fn = MagicMock(return_value={"ok": True, "text": "Advil 200 mg\nCoumadine 5 mg"})
    capture_fn = MagicMock(return_value={"ok": True, "path": str(img)})

    provider = AndroidMLKitOCRProvider(
        recognize_fn=recognize_fn,
        capture_fn=capture_fn,
        db_path=db_path,
    )
    assert provider.is_available() is True
    assert provider.capture_image()["ok"] is True

    result = provider.recognize_medications(img, cleanup_temp=True)
    assert isinstance(result, OCRResult)
    assert result.ok is True
    assert result.provider == "android_mlkit_bundled"
    assert result.requires_confirmation is True
    names = [m.name for m in result.medications]
    assert "ibuprofen" in names
    assert "warfarin" in names
    assert not img.exists()


def test_android_mlkit_provider_handles_unavailable_and_errors(tmp_path: Path) -> None:
    """Unavailable native bridge, permission denial, and empty text return clear errors."""
    img = tmp_path / "photo.jpg"
    img.write_bytes(b"data")

    unavail = AndroidMLKitOCRProvider()
    assert unavail.is_available() is False
    res_unavail = unavail.recognize_medications(img)
    assert res_unavail.ok is False
    assert res_unavail.error_code == "OCR_NATIVE_UNAVAILABLE"

    cap_unavail = unavail.capture_image()
    assert cap_unavail["ok"] is False
    assert cap_unavail["error_code"] == "CAMERA_UNAVAILABLE"

    failing = AndroidMLKitOCRProvider(
        recognize_fn=MagicMock(return_value={"ok": False, "error_code": "MLKIT_FAILURE", "error_message": "Erreur ML Kit"}),
        capture_fn=MagicMock(return_value={"ok": False, "path": None, "error_code": "CAMERA_PERMISSION_DENIED"}),
    )
    assert failing.capture_image()["error_code"] == "CAMERA_PERMISSION_DENIED"
    res_fail = failing.recognize_medications(img)
    assert res_fail.ok is False
    assert res_fail.error_code == "MLKIT_FAILURE"

    empty = AndroidMLKitOCRProvider(
        recognize_fn=MagicMock(return_value={"ok": True, "text": "   \n  "}),
    )
    res_empty = empty.recognize_medications(img)
    assert res_empty.ok is True
    assert res_empty.medications == []
    assert res_empty.error_code == "NO_TEXT"


def test_desktop_ocr_provider_missing_image_and_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Factory selects DesktopOCRProvider on desktop and AndroidMLKitOCRProvider on Android."""
    desktop = get_ocr_provider()
    assert isinstance(desktop, DesktopOCRProvider)
    missing = desktop.recognize_medications(tmp_path / "missing.jpg")
    assert missing.ok is False
    assert missing.error_code == "IMAGE_NOT_FOUND"

    monkeypatch.setenv("FLET_PLATFORM", "android")
    android = get_ocr_provider()
    assert isinstance(android, AndroidMLKitOCRProvider)


def test_android_bundled_mlkit_packaging_configuration() -> None:
    """Verify bundled ML Kit dependency (never play-services) and clean Android pyproject.toml."""
    root = Path(__file__).resolve().parent.parent

    gradle_path = (
        root
        / "extensions"
        / "flet_mlkit_ocr"
        / "src"
        / "flutter"
        / "flet_mlkit_ocr"
        / "android"
        / "build.gradle"
    )
    gradle_text = gradle_path.read_text(encoding="utf-8")
    assert "com.google.mlkit:text-recognition:" in gradle_text
    assert "play-services-mlkit-text-recognition" not in gradle_text

    plugin_kt = (
        root
        / "extensions"
        / "flet_mlkit_ocr"
        / "src"
        / "flutter"
        / "flet_mlkit_ocr"
        / "android"
        / "src"
        / "main"
        / "kotlin"
        / "com"
        / "genhacks"
        / "medclash"
        / "mlkit"
        / "FletMlkitOcrPlugin.kt"
    )
    kt_text = plugin_kt.read_text(encoding="utf-8")
    assert "TextRecognizerOptions.DEFAULT_OPTIONS" in kt_text
    assert "Manifest.permission.CAMERA" in kt_text

    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    deps = " ".join(pyproject["project"]["dependencies"]).lower()
    assert "easyocr" not in deps
    assert "torch" not in deps
    android_perms = pyproject["tool"]["flet"]["android"]["permissions"]
    assert android_perms["android.permission.CAMERA"] is True
    assert "data/medclash_local.db" not in pyproject["tool"]["flet"]["app"]["exclude"]
    assert "backend" in pyproject["tool"]["flet"]["app"]["exclude"]

    # Verify Flet 1.1.4 extension package metadata, allowed settings, and FileProvider manifest
    ext_pyproject = tomllib.loads(
        (root / "extensions" / "flet_mlkit_ocr" / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert ext_pyproject["project"]["name"] == "flet-mlkit-ocr"
    ext_toml = tomllib.loads(
        (root / "extensions" / "flet_mlkit_ocr" / "src" / "flet_mlkit_ocr" / "flet-extension.toml").read_text(
            encoding="utf-8"
        )
    )
    assert "com.google.mlkit:text-recognition:16.0.1" in ext_toml["android"]["gradle_dependencies"]

    manifest_text = (
        root
        / "extensions"
        / "flet_mlkit_ocr"
        / "src"
        / "flutter"
        / "flet_mlkit_ocr"
        / "android"
        / "src"
        / "main"
        / "AndroidManifest.xml"
    ).read_text(encoding="utf-8")
    assert "androidx.core.content.FileProvider" in manifest_text
    assert "${applicationId}.medclash.fileprovider" in manifest_text
    assert "android.permission.CAMERA" in manifest_text
    assert ".medclash.fileprovider" in kt_text

    file_paths_xml = (
        root
        / "extensions"
        / "flet_mlkit_ocr"
        / "src"
        / "flutter"
        / "flet_mlkit_ocr"
        / "android"
        / "src"
        / "main"
        / "res"
        / "xml"
        / "medclash_file_paths.xml"
    ).read_text(encoding="utf-8")
    assert "medclash_ocr" in file_paths_xml
