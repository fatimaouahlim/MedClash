"""Tests for the shared mobile UI status and legal controls."""

from typing import Any

from unittest.mock import MagicMock

import flet as ft

from models.analysis_models import InteractionItem
from services.hybrid_engine import HybridAnalysisResult
from services.models import Interaction
from ui.home_view import FOOD_OPTIONS, build_home_view
from ui.mobile_view import (
    _LEGAL_NOTICE,
    build_hybrid_results_view,
    build_legal_notice,
    build_mode_badge,
    build_mode_selector,
    build_status_indicators,
)


def test_mode_badge_shows_cloud_and_cache_state() -> None:
    """The permanent badge exposes connectivity and cache status."""
    cloud_badge = build_mode_badge(True)
    cached_badge = build_mode_badge(False, cached=True)

    assert isinstance(cloud_badge.content, ft.Text)
    assert cloud_badge.content.value == "Mode Cloud"
    assert cached_badge.content.value == "Mode Hors-ligne (cache)"


def test_legal_notice_is_mandatory_and_visible() -> None:
    """Every screen shares the required educational-use disclaimer."""
    notice = build_legal_notice()

    assert isinstance(notice.content, ft.Text)
    assert notice.content.value == _LEGAL_NOTICE
    assert "ne remplace pas l'avis" in notice.content.value


def _collect_texts(control: ft.Control) -> list[str]:
    """Recursively collect visible text strings from a Flet control tree."""
    texts: list[str] = []
    if isinstance(control, ft.Text) and isinstance(control.value, str):
        texts.append(control.value)
    content = getattr(control, "content", None)
    if isinstance(content, str):
        texts.append(content)
    elif isinstance(content, ft.Control):
        texts.extend(_collect_texts(content))
    for child in getattr(control, "controls", None) or []:
        if isinstance(child, ft.Control):
            texts.extend(_collect_texts(child))
    return texts


def test_home_view_hides_food_section_while_preserving_food_options() -> None:
    """The home view no longer renders food checkboxes, while FOOD_OPTIONS stays available."""
    assert list(FOOD_OPTIONS) == [
        "Pamplemousse",
        "Thé vert",
        "Caféine",
        "Alcool",
        "Produits laitiers",
    ]
    state: dict[str, Any] = {
        "busy": False,
        "ocr_confirmations": [],
        "identity_resolution": None,
    }
    med_input = ft.TextField(hint_text="Nom du médicament", expand=True)

    view = build_home_view(
        state=state,
        medication_input=med_input,
        medications=["Aspirine", "Warfarine"],
        on_add_medication=lambda: None,
        on_remove_medication=lambda _: None,
        on_check_interactions=lambda _: None,
        on_upload_prescription=lambda _: None,
        on_analyze_confirmed_prescription=lambda _: None,
        on_confirm_identity_selection=lambda _: None,
        on_identity_selection_change=lambda *_: None,
        message_control=lambda: ft.Container(),
        candidate_label=lambda _: "Candidate",
    )

    assert isinstance(view, ft.Column)
    all_texts = _collect_texts(view)
    assert "Aliments ou boissons à considérer" not in all_texts
    assert "Sélection facultative." not in all_texts
    assert "Pamplemousse" not in all_texts
    assert "Vérifiez les interactions entre vos médicaments" in all_texts
    assert "Vos médicaments" in all_texts
    assert "+ Ajouter" in all_texts
    assert "Vérifier les interactions" in all_texts
    assert "Importer une ordonnance" in all_texts
    assert "Aspirine" in all_texts
    assert "Warfarine" in all_texts


def test_mobile_view_uses_ocr_provider_without_direct_desktop_or_cloud_ocr_imports() -> None:
    """mobile_view must depend on OCRProvider abstraction and expose Camera + Gallery actions."""
    from pathlib import Path
    from ui.mobile_view import build_mobile_app

    root = Path(__file__).resolve().parent.parent
    mobile_src = (root / "ui" / "mobile_view.py").read_text(encoding="utf-8")
    assert "from services.ocr_provider import" in mobile_src
    assert "services.local_ocr" not in mobile_src
    assert "services.cloud_ocr" not in mobile_src

    mock_page = MagicMock(spec=ft.Page)
    mock_page.services = []
    build_mobile_app(mock_page)
    texts = _collect_texts(mock_page.add.call_args.args[0])
    assert "Prendre une photo" in texts
    assert "Importer une ordonnance" in texts


def test_home_view_disables_primary_button_when_empty() -> None:
    """Primary analyze button is disabled when no medications are entered."""
    state: dict[str, Any] = {
        "busy": False,
        "ocr_confirmations": [],
        "identity_resolution": None,
    }
    med_input = ft.TextField(hint_text="Nom du médicament", value="", expand=True)
    view = build_home_view(
        state=state,
        medication_input=med_input,
        medications=[],
        on_add_medication=lambda: None,
        on_remove_medication=lambda _: None,
        on_check_interactions=lambda _: None,
        on_upload_prescription=lambda _: None,
        on_analyze_confirmed_prescription=lambda _: None,
        on_confirm_identity_selection=lambda _: None,
        on_identity_selection_change=lambda *_: None,
        message_control=lambda: ft.Container(),
        candidate_label=lambda _: "Candidate",
    )
    primary_btn = next(
        c for c in view.controls if isinstance(c, ft.Button)
    )
    assert primary_btn.disabled is True


def test_mode_selector_and_status_indicators() -> None:
    """Mode selector switches between LOCAL and CLOUD and status pills reflect health."""
    selected: list[str] = []
    selector = build_mode_selector("LOCAL", selected.append)
    assert isinstance(selector, ft.Container)

    indicators = build_status_indicators(
        {
            "online": True,
            "local_db_available": True,
            "cloud_available": False,
            "degraded": True,
        }
    )
    assert isinstance(indicators, ft.Row)
    assert len(indicators.controls) == 3


def test_hybrid_results_view_renders_local_cloud_and_error_switch() -> None:
    """build_hybrid_results_view handles LOCAL InteractionItem, CLOUD Interaction, and CLOUD error."""
    local_res = HybridAnalysisResult(
        mode="LOCAL",
        ok=True,
        normalized_drugs=["warfarin", "ibuprofen"],
        interactions=[
            InteractionItem(
                pair="Warfarin + Ibuprofen",
                severity="RED",
                summary="Risque hémorragique majeur.",
                pharmacist_question="Existe-t-il une alternative ?",
                source="Base locale DDInter 2.0 (Offline)",
                openfda_excerpt="NSAIDs increase bleeding risk.",
            )
        ],
    )
    local_view = build_hybrid_results_view(local_res)
    assert isinstance(local_view, ft.Column)

    cloud_res = HybridAnalysisResult(
        mode="CLOUD",
        ok=True,
        normalized_drugs=["warfarin", "ibuprofen"],
        rxnorm_ids={"warfarin": "11289"},
        interactions=[
            Interaction(
                item_a="warfarin",
                item_b="ibuprofen",
                kind="drug_drug",
                severity="RED",
                title="Warfarine + Ibuprofène",
                explanation_fr="Risque hémorragique.",
                pharmacist_questions=["Dois-je éviter ?"],
                source="openfda",
                original_excerpt="Concurrent use increases bleeding risk.",
            )
        ],
    )
    cloud_view = build_hybrid_results_view(cloud_res)
    assert isinstance(cloud_view, ft.Column)

    switched: list[bool] = []
    err_res = HybridAnalysisResult(
        mode="CLOUD",
        ok=False,
        error_code="OFFLINE",
        error_message="Connexion Internet indisponible.",
    )
    err_view = build_hybrid_results_view(
        err_res,
        on_switch_to_local=lambda: switched.append(True),
    )
    assert isinstance(err_view, ft.Column)


def test_build_mobile_app_initializes_offline_without_network() -> None:
    """build_mobile_app initializes HybridEngine and UI controls cleanly without an event loop."""
    from ui.mobile_view import build_mobile_app

    mock_page = MagicMock(spec=ft.Page)
    mock_page.services = []
    build_mobile_app(mock_page)

    assert mock_page.title == "MedClash"
    assert mock_page.navigation_bar is not None
    mock_page.add.assert_called_once()
    mock_page.update.assert_called_once()


def _find_controls(root: ft.Control, predicate: Any) -> list[ft.Control]:
    """Recursively find controls matching predicate."""
    found: list[ft.Control] = []
    if predicate(root):
        found.append(root)
    content = getattr(root, "content", None)
    if isinstance(content, ft.Control):
        found.extend(_find_controls(content, predicate))
    for child in getattr(root, "controls", None) or []:
        if isinstance(child, ft.Control):
            found.extend(_find_controls(child, predicate))
    return found


def test_typing_medication_does_not_rebuild_page_or_replace_textfield() -> None:
    """Typing character-by-character must keep TextField identity and never call page.update()."""
    from ui.mobile_view import build_mobile_app

    mock_page = MagicMock(spec=ft.Page)
    mock_page.services = []
    build_mobile_app(mock_page)

    root_container = mock_page.add.call_args.args[0]
    text_fields = _find_controls(
        root_container,
        lambda c: isinstance(c, ft.TextField) and c.hint_text == "Nom du médicament",
    )
    assert len(text_fields) == 1
    med_input = text_fields[0]
    initial_id = id(med_input)

    add_buttons = _find_controls(
        root_container,
        lambda c: isinstance(c, ft.Button) and c.content == "+ Ajouter",
    )
    assert len(add_buttons) == 1
    add_btn = add_buttons[0]

    analyze_buttons = _find_controls(
        root_container,
        lambda c: isinstance(c, ft.Button)
        and isinstance(c.content, ft.Text)
        and c.content.value == "Vérifier les interactions",
    )
    assert len(analyze_buttons) == 1
    analyze_btn = analyze_buttons[0]
    assert analyze_btn.disabled is True

    # Reset page.update counter after initial mount
    mock_page.update.reset_mock()

    # Simulate typing "Warfarin" character by character
    typed = ""
    for ch in "Warfarin":
        typed += ch
        med_input.value = typed
        assert med_input.on_change is not None
        med_input.on_change(MagicMock())

    # Screen must NOT have been rebuilt during typing
    mock_page.update.assert_not_called()
    assert id(med_input) == initial_id
    assert med_input.value == "Warfarin"
    assert analyze_btn.disabled is False

    # Clear text and type "Aspirin"
    med_input.value = ""
    med_input.on_change(MagicMock())
    assert analyze_btn.disabled is True
    mock_page.update.assert_not_called()

    typed = ""
    for ch in "Aspirin":
        typed += ch
        med_input.value = typed
        med_input.on_change(MagicMock())
    mock_page.update.assert_not_called()
    assert med_input.value == "Aspirin"
    assert analyze_btn.disabled is False

    # Click "+ Ajouter" to add Aspirin, then add Ibuprofen
    assert add_btn.on_click is not None
    add_btn.on_click(MagicMock())
    assert med_input.value == ""
    assert "Aspirin" in _collect_texts(mock_page.add.call_args.args[0])

    med_input.value = "Ibuprofen"
    med_input.on_change(MagicMock())
    add_btn.on_click(MagicMock())
    texts_after = _collect_texts(mock_page.add.call_args.args[0])
    assert "Aspirin" in texts_after
    assert "Ibuprofen" in texts_after


def test_mobile_settings_has_no_gemini_key_input_or_client_secret() -> None:
    """Mobile settings screen must never ask for a Gemini API key or store one on client."""
    from pathlib import Path
    from ui.mobile_view import build_mobile_app

    mock_page = MagicMock(spec=ft.Page)
    mock_page.services = []
    build_mobile_app(mock_page)

    # Switch to Settings tab (index 2)
    nav_event = MagicMock()
    nav_event.control.selected_index = 2
    mock_page.navigation_bar.on_change(nav_event)

    root_container = mock_page.add.call_args.args[0]
    texts = _collect_texts(root_container)
    joined = "\n".join(texts).lower()
    assert "clé api google gemini" not in joined
    assert "collez votre clé" not in joined
    assert "enregistrer" not in joined
    assert "aucune clé api n'est requise" in joined

    password_fields = _find_controls(
        root_container,
        lambda c: isinstance(c, ft.TextField) and getattr(c, "password", False) is True,
    )
    assert password_fields == []

    root = Path(__file__).resolve().parent.parent
    for rel in ("ui/mobile_view.py", "ui/home_view.py", "services/remote_cloud_client.py"):
        src = (root / rel).read_text(encoding="utf-8")
        assert "GEMINI_API_KEY" not in src
        assert "gemini_api_key" not in src
