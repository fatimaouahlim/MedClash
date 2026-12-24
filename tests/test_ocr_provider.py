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
    cases = [
        (["Coumadine 5 mg"], "warfarin"),
        (["Advil 200mg"], "ibuprofen"),
        (["Aspirin 100"], "Aspirin"),
    ]
    for lines, expected in cases:
        matches = match_ocr_text_to_local_medications(
            lines,
            db_path=db_path,
            source="android_mlkit_bundled",
        )
        assert len(matches) == 1
        assert matches[0].name.casefold() == expected.casefold()
        assert matches[0].source == "android_mlkit_bundled"
        assert matches[0].confidence is not None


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
    assert len(result.medications) == 1
    assert result.medications[0].name == "ibuprofen"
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

    # Verify build_result_from_text parses OCR output cleanly and removes temp image
    db_path = _create_vocab_db(tmp_path / "vocab_async.db")
    temp_img = tmp_path / "cam_capture.jpg"
    temp_img.write_bytes(b"jpg-bytes")
    android_with_db = AndroidMLKitOCRProvider(db_path=db_path)
    async_res = android_with_db.build_result_from_text(
        "Advil 200 mg\nDoliprane 1000 mg",
        image_path=temp_img,
        cleanup_temp=True,
    )
    assert async_res.ok is True
    assert async_res.requires_confirmation is True
    assert len(async_res.medications) == 1
    assert async_res.medications[0].name == "ibuprofen"
    assert not temp_img.exists()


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
    assert '"flet_mlkit_ocr"' in kt_text
    assert '"capture_image"' in kt_text
    assert '"recognize_text"' in kt_text

    dart_extension = (
        root
        / "extensions"
        / "flet_mlkit_ocr"
        / "src"
        / "flutter"
        / "flet_mlkit_ocr"
        / "lib"
        / "src"
        / "extension.dart"
    ).read_text(encoding="utf-8")
    assert "MethodChannel('flet_mlkit_ocr')" in dart_extension
    assert "case 'capture_image'" in dart_extension
    assert "case 'recognize_text'" in dart_extension
    assert "args['image_path']" in dart_extension

    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    deps = " ".join(pyproject["project"]["dependencies"]).lower()
    assert "flet-mlkit-ocr" in deps
    assert "easyocr" not in deps
    assert "torch" not in deps
    android_perms = pyproject["tool"]["flet"]["android"]["permission"]
    assert android_perms["android.permission.CAMERA"] is True
    assert "camera" in pyproject["tool"]["flet"]["permissions"]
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
    gradle_dependencies = ext_toml["android"]["gradle_dependencies"]
    assert isinstance(gradle_dependencies, str)
    assert gradle_dependencies.strip()
    assert 'implementation("com.google.mlkit:text-recognition:16.0.1")' in gradle_dependencies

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
    assert "androidx.core.content.FileProvider" not in manifest_text
    assert "android.permission.CAMERA" in manifest_text
    assert '${act.packageName}.provider' in kt_text

    generated_extension_pubspec = (
        root
        / "build"
        / "flutter-packages"
        / "flet_mlkit_ocr"
        / "pubspec.yaml"
    )
    if generated_extension_pubspec.is_file():
        assert "name: flet_mlkit_ocr" in generated_extension_pubspec.read_text(encoding="utf-8")


def test_create_android_mlkit_service_handles_available_and_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_android_mlkit_service returns MLKitOCRService when present and None on ImportError."""
    import builtins
    from services.ocr_provider import create_android_mlkit_service

    svc = create_android_mlkit_service()
    assert svc is not None
    assert svc.__class__.__name__ == "MLKitOCRService"

    real_import = builtins.__import__

    def fake_import(name: str, *args, **kwargs):
        if name == "flet_mlkit_ocr":
            raise ImportError("missing native extension")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert create_android_mlkit_service() is None


def test_dosage_extraction_and_raw_text_preserved_when_unmatched(tmp_path: Path) -> None:
    """Matcher extracts inline dosages (500 mg, 1 g) and preserves raw_text even with no match."""
    db_path = _create_vocab_db(tmp_path / "vocab_dosage.db")
    doliprane = match_ocr_text_to_local_medications(
        ["DOLIPRANE 1000 mg"], db_path=db_path, source="android_mlkit_bundled"
    )
    advil = match_ocr_text_to_local_medications(
        ["Advil 200mg"], db_path=db_path, source="android_mlkit_bundled"
    )
    unknown = match_ocr_text_to_local_medications(
        ["ProduitInconnuXYZ 50 mg"], db_path=db_path, source="android_mlkit_bundled"
    )
    assert doliprane[0].name == "acetaminophen"
    assert doliprane[0].dosage == "1000 mg"
    assert advil[0].name == "ibuprofen"
    assert advil[0].dosage == "200 mg"
    assert unknown[0].name == "ProduitInconnuXYZ"

    # Unmatched medication text is still preserved in OCRResult.raw_text for diagnosis/manual entry
    img = tmp_path / "box.jpg"
    img.write_bytes(b"fake-jpg")
    provider = AndroidMLKitOCRProvider(
        recognize_fn=MagicMock(return_value={"ok": True, "text": "ProduitInconnuXYZ 50 mg"}),
        db_path=db_path,
    )
    res = provider.recognize_medications(img)
    assert res.ok is True
    assert res.raw_text == "ProduitInconnuXYZ 50 mg"
    assert [candidate.name for candidate in res.medications] == ["ProduitInconnuXYZ"]

    # Engine exception surfaces OCR_ERROR without masking
    err_provider = AndroidMLKitOCRProvider(
        recognize_fn=MagicMock(side_effect=RuntimeError("MissingPluginException")),
        db_path=db_path,
    )
    err_res = err_provider.recognize_medications(img)
    assert err_res.ok is False
    assert err_res.error_code == "OCR_ERROR"


def test_one_packaging_image_yields_one_primary_candidate(tmp_path: Path) -> None:
    db_path = _create_vocab_db(tmp_path / "vocab_packaging.db")
    matches = match_ocr_text_to_local_medications(
        ["Ibuprofen 400mg Tablets For oral administration 48 Tablets"],
        known_medications={"ibuprofen": "ibuprofen"},
        db_path=db_path,
        source="android_mlkit_bundled",
    )
    assert len(matches) == 1
    assert matches[0].name == "Ibuprofen"
    assert matches[0].dosage == "400 mg"


def test_packaging_without_dosage_or_unidentifiable_name(tmp_path: Path) -> None:
    no_dosage = match_ocr_text_to_local_medications(
        ["Ibuprofen Tablets For oral administration"],
        known_medications={"ibuprofen": "ibuprofen"},
        db_path=tmp_path / "unused.db",
    )
    assert len(no_dosage) == 1
    assert no_dosage[0].name == "Ibuprofen"
    assert no_dosage[0].dosage is None

    ambiguous = match_ocr_text_to_local_medications(
        ["Expiry date Batch number Manufacturer"],
        known_medications={},
        db_path=tmp_path / "unused.db",
    )
    assert len(ambiguous) == 1
    assert ambiguous[0].name == ""
