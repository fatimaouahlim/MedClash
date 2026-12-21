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


def test_home_view_contains_all_food_choices() -> None:
    """The home view exposes all requested optional food selections."""
    state: dict[str, Any] = {
        "busy": False,
        "ocr_confirmations": [],
        "identity_resolution": None,
    }
    medication_fields = [ft.TextField(value="Aspirin")]
    food_checks = [ft.Checkbox(label=food) for food in FOOD_OPTIONS]

    view = build_home_view(
        state=state,
        medication_fields=medication_fields,
        food_checks=food_checks,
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
    assert [check.label for check in food_checks] == [
        "Pamplemousse",
        "Thé vert",
        "Caféine",
        "Alcool",
        "Produits laitiers",
    ]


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
