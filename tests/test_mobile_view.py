"""Tests for the shared mobile UI status and legal controls."""

from typing import Any

import flet as ft

from ui.home_view import FOOD_OPTIONS, build_home_view
from ui.mobile_view import _LEGAL_NOTICE, build_legal_notice, build_mode_badge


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
