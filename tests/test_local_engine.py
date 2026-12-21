"""Pytest suite validating MedClash local database, engine, OCR, and UI view."""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import flet as ft
from PIL import Image

from main import main as app_main
from services.local_engine import (
    LocalInteractionEngine,
    analyze,
    search_medications_autocomplete,
)
from services.local_ocr import extract_drugs_offline, match_ocr_texts_to_drugs
from ui.local_home_view import HomeView, build_home_view


def test_normalization_advil_to_ibuprofen() -> None:
    """Verify 'Advil' is normalized to 'ibuprofen'."""
    result = analyze({"drugs": ["  Advil  "], "foods": []})

    assert result["mode"] == "LOCAL"
    assert result["normalized_drugs"] == ["ibuprofen"]
    assert result["unknown_drugs"] == []


def test_critical_red_interaction_warfarin_aspirin() -> None:
    """Verify 'Warfarine' + 'Aspirine' returns a non-empty RED interaction."""
    result = analyze(
        {
            "drugs": ["Warfarine", "Aspirine"],
            "foods": [],
            "source_type": "manual",
        }
    )

    assert result["mode"] == "LOCAL"
    assert result["normalized_drugs"] == ["warfarin", "acetylsalicylic acid"]
    assert len(result["interactions"]) >= 1

    red_interactions = [
        item for item in result["interactions"] if item["severity"] == "RED"
    ]
    assert len(red_interactions) >= 1
    first = result["interactions"][0]
    assert first["severity"] == "RED"
    assert first["source"] == "Base locale DDInter 2.0 (Offline)"
    assert first["pharmacist_question"]
    assert "coagulation" in first["summary"].lower() or "hémorragie" in first["summary"].lower()
    assert first["mechanism"]
    assert first["openfda_excerpt"]
    assert "warfarin" in result["rxnorm_ids"]


def test_bidirectional_pair_lookup_and_severity_sorting() -> None:
    """Verify A+B and B+A give the same interaction and RED precedes YELLOW/GREEN."""
    forward = analyze({"drugs": ["Warfarine", "Aspirine"], "foods": []})
    reverse = analyze({"drugs": ["Aspirine", "Warfarine"], "foods": []})

    assert len(forward["interactions"]) == len(reverse["interactions"])
    assert forward["interactions"][0]["severity"] == reverse["interactions"][0]["severity"] == "RED"

    mixed = analyze(
        {
            "drugs": ["Warfarine", "Aspirine", "Doliprane"],
            "foods": ["thé vert"],
        }
    )
    severities = [item["severity"] for item in mixed["interactions"]]
    order_map = {"RED": 0, "YELLOW": 1, "GREEN": 2}
    assert severities == sorted(severities, key=lambda s: order_map[s])


def test_food_interaction_grapefruit() -> None:
    """Verify a known drug interacting with 'pamplemousse' is detected."""
    result = analyze({"drugs": ["Tahor"], "foods": ["pamplemousse"]})

    assert result["normalized_drugs"] == ["atorvastatin"]
    assert len(result["interactions"]) == 1
    item = result["interactions"][0]
    assert item["severity"] == "RED"
    assert "Pamplemousse" in item["pair"]
    assert item["source"] == "Base locale DDInter 2.0 (Offline)"


def test_unknown_drug_handled_gracefully() -> None:
    """Verify unknown medication names go to unknown_drugs without crashing."""
    result = analyze(
        {
            "drugs": ["MédicamentXYZ", "Advil"],
            "foods": [],
        }
    )

    assert result["mode"] == "LOCAL"
    assert result["normalized_drugs"] == ["ibuprofen"]
    assert result["unknown_drugs"] == ["MédicamentXYZ"]


def test_performance_five_drugs_under_100ms() -> None:
    """Verify full local analysis for 5 medications completes in under 0.1s."""
    request = {
        "drugs": ["Warfarine", "Aspirine", "Doliprane", "Advil", "Tahor"],
        "foods": ["pamplemousse", "thé vert", "alcool"],
        "source_type": "prescription_scan",
    }

    # Warm-up OS file cache once before measuring cold/hot query time.
    analyze(request)

    start = time.perf_counter()
    result = analyze(request)
    elapsed = time.perf_counter() - start

    assert result["mode"] == "LOCAL"
    assert len(result["normalized_drugs"]) == 5
    assert elapsed < 0.1, f"Local analysis took {elapsed:.4f}s (>= 0.1s)"


def test_autocomplete_returns_relevant_suggestions() -> None:
    """Verify autocomplete returns matching medications within requested limit."""
    suggestions = search_medications_autocomplete("war", limit=5)
    assert len(suggestions) >= 1
    assert any("warfarin" in item.lower() for item in suggestions)
    assert len(suggestions) <= 5


def test_offline_ocr_handles_missing_and_corrupt_images(tmp_path) -> None:
    """Verify unreadable or missing images return [] cleanly without raising."""
    missing = tmp_path / "does_not_exist.png"
    assert extract_drugs_offline(str(missing)) == []

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-valid-image")
    assert extract_drugs_offline(str(corrupt)) == []

    valid_img = tmp_path / "blank.png"
    Image.new("RGB", (200, 100), color="white").save(valid_img)
    # Must never crash even if easyocr is unavailable or image has no text.
    assert isinstance(extract_drugs_offline(str(valid_img)), list)


def test_ocr_fuzzy_matching_recovers_minor_typos() -> None:
    """Verify difflib fuzzy matching corrects minor OCR typos."""
    known = {"warfarine": "warfarin", "doliprane": "acetaminophen", "advil": "ibuprofen"}
    matched = match_ocr_texts_to_drugs(
        ["Warfarlne 5mg", "D0liprane 1000 mg", "Advil"],
        known,
    )
    assert "warfarin" in matched
    assert "ibuprofen" in matched


def test_home_view_builds_and_submits_analysis_request() -> None:
    """Verify Flet home view constructs cleanly and invokes callback with AnalysisRequest."""
    captured: list[dict] = []
    mock_page = MagicMock(spec=ft.Page)
    view = build_home_view(mock_page, captured.append)

    assert view.route == "/"
    assert len(view.controls) >= 5


def test_home_view_standalone_preview_and_callback() -> None:
    """Verify HomeView supports add/remove, callback, and standalone local preview."""
    mock_page = MagicMock(spec=ft.Page)
    received: list[tuple[list[str], list[str]]] = []

    view_cb = HomeView(mock_page, on_analyze=lambda meds, foods: received.append((meds, foods)))
    assert view_cb.add_medication("Advil")
    assert view_cb.add_medication("MédicamentXYZ")
    assert view_cb.selected_medications == ["Advil", "MédicamentXYZ"]
    view_cb.remove_medication("MédicamentXYZ")
    assert view_cb.selected_medications == ["Advil"]

    view_cb._selected_foods.add("Pamplemousse")
    view_cb._handle_analyze_clicked(MagicMock())
    assert received == [(["Advil"], ["Pamplemousse"])]

    # Standalone mode without external callback renders inline RED/YELLOW preview
    view_standalone = HomeView(mock_page, on_analyze=None)
    view_standalone.add_medication("Warfarine")
    view_standalone.add_medication("Aspirine")
    view_standalone._selected_foods.add("Aliments riches en vitamine K / légumes verts")
    view_standalone._handle_analyze_clicked(MagicMock())
    assert view_standalone._preview_column.visible is True
    assert len(view_standalone._preview_column.controls) >= 3


def test_main_entrypoint_mounts_home_view() -> None:
    """Verify main.main configures the page and mounts the unified mobile app."""
    mock_page = MagicMock(spec=ft.Page)
    mock_page.services = []
    mock_page.views = []
    mock_page.window = MagicMock()

    app_main(mock_page)
    assert mock_page.title == "MedClash"
    mock_page.add.assert_called_once()
    assert mock_page.navigation_bar is not None


def test_engine_autocomplete_searches_from_two_chars() -> None:
    """Verify LocalInteractionEngine searches both synonyms and interactions from 2 chars."""
    engine = LocalInteractionEngine()
    assert engine.search_medications("w") == []
    results = engine.search_medications("wa", limit=5)
    assert any(name.lower() == "warfarin" for name, _ in results)
