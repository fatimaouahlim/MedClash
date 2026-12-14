"""Home-screen controls for medication and food selection."""

from collections.abc import Callable, Mapping
from typing import Any

import flet as ft


_BLUE = "#176B87"
_BLUE_DARK = "#12546B"
_GREEN = "#E8F4EE"
_TEXT = "#172B4D"
_MUTED = "#64748B"
FOOD_OPTIONS = (
    "Pamplemousse",
    "Thé vert",
    "Caféine",
    "Alcool",
    "Produits laitiers",
)


def build_home_view(
    *,
    state: dict[str, Any],
    medication_fields: list[ft.TextField],
    food_checks: list[ft.Checkbox],
    on_add_medication: Callable[[], None],
    on_remove_medication: Callable[[int], None],
    on_check_interactions: Callable[..., Any],
    on_upload_prescription: Callable[..., Any],
    on_analyze_confirmed_prescription: Callable[..., Any],
    on_confirm_identity_selection: Callable[..., Any],
    on_identity_selection_change: Callable[[int, str], None],
    message_control: Callable[[], ft.Control],
    candidate_label: Callable[[Mapping[str, Any]], str],
) -> ft.Control:
    """Build the complete home-screen content."""
    confirmation_items = state["ocr_confirmations"]
    controls: list[ft.Control] = [
        _header(),
        ft.Text(
            "Check your medications safely.",
            size=16,
            color=_MUTED,
        ),
        ft.Container(height=12),
        ft.Text(
            "Your medications",
            size=18,
            weight=ft.FontWeight.W_600,
            color=_TEXT,
        ),
        _medication_input_list(medication_fields, on_remove_medication),
        ft.Button(
            content="Add medication",
            icon=ft.Icons.ADD,
            color=_BLUE,
            bgcolor=_GREEN,
            height=48,
            on_click=on_add_medication,
            disabled=state["busy"],
        ),
        ft.Button(
            content=(
                ft.Row(
                    controls=[
                        ft.ProgressRing(width=18, height=18, stroke_width=2),
                        ft.Text("Checking medications...", color="#FFFFFF"),
                    ],
                    alignment=ft.MainAxisAlignment.CENTER,
                )
                if state["busy"]
                else "Check Interactions"
            ),
            icon=None if state["busy"] else ft.Icons.SHIELD_OUTLINED,
            bgcolor=_BLUE,
            color="#FFFFFF",
            height=56,
            expand=True,
            on_click=on_check_interactions,
            disabled=state["busy"],
        ),
        ft.Divider(height=24, color="#E4EBEF"),
        _food_selection(food_checks),
        ft.Button(
            content="Upload Prescription",
            icon=ft.Icons.UPLOAD_FILE,
            color=_BLUE_DARK,
            bgcolor="#FFFFFF",
            height=52,
            expand=True,
            on_click=on_upload_prescription,
            disabled=state["busy"],
        ),
        ft.Text(
            "Always confirm medication names and dosages.",
            size=13,
            color=_MUTED,
            text_align=ft.TextAlign.CENTER,
        ),
        message_control(),
    ]

    if confirmation_items:
        controls.extend(
            [
                ft.Divider(height=24, color="#E4EBEF"),
                ft.Text(
                    "Review prescription details",
                    size=18,
                    weight=ft.FontWeight.W_600,
                    color=_TEXT,
                ),
                ft.Text(
                    "Confirm each name and dosage separately. Unconfirmed "
                    "medications will not be analyzed.",
                    size=14,
                    color=_MUTED,
                ),
            ]
        )
        for item in confirmation_items:
            controls.append(
                ft.Container(
                    content=ft.Column(
                        controls=[
                            item["name"],
                            item["dosage"],
                            item["identity_confirmed"],
                            item["dosage_confirmed"],
                        ],
                        spacing=8,
                    ),
                    bgcolor="#FFFFFF",
                    border_radius=14,
                    padding=14,
                )
            )
        controls.append(
            ft.Button(
                content=(
                    "Confirm selection"
                    if state["identity_resolution"]
                    else "Check RxNorm correspondences"
                ),
                icon=ft.Icons.VERIFIED_USER_OUTLINED,
                bgcolor=_BLUE,
                color="#FFFFFF",
                height=54,
                expand=True,
                on_click=on_analyze_confirmed_prescription,
                disabled=state["busy"],
            )
        )

    if state["identity_resolution"] is not None:
        controls.extend(
            [
                ft.Divider(height=24, color="#E4EBEF"),
                _identity_selection_list(
                    state,
                    on_confirm_identity_selection,
                    on_identity_selection_change,
                    candidate_label,
                ),
            ]
        )

    return ft.Column(
        controls=controls,
        spacing=12,
        scroll=ft.ScrollMode.AUTO,
        expand=True,
    )


def _header() -> ft.Control:
    """Build the MedClash identity header."""
    return ft.Container(
        content=ft.Row(
            controls=[
                ft.Container(
                    content=ft.Icon(
                        ft.Icons.MEDICAL_SERVICES_OUTLINED,
                        color=_BLUE,
                        size=28,
                    ),
                    bgcolor=_GREEN,
                    border_radius=14,
                    padding=12,
                ),
                ft.Column(
                    controls=[
                        ft.Text(
                            "MedClash",
                            size=20,
                            weight=ft.FontWeight.W_700,
                            color=_TEXT,
                        ),
                        ft.Text(
                            "Medication Safety Checker",
                            size=14,
                            color=_MUTED,
                        ),
                    ],
                    spacing=2,
                    tight=True,
                ),
            ],
            spacing=12,
        ),
        padding=ft.Padding(left=0, top=8, right=0, bottom=20),
    )


def _medication_input_list(
    medication_fields: list[ft.TextField],
    on_remove_medication: Callable[[int], None],
) -> ft.Control:
    """Build editable medication inputs."""
    rows: list[ft.Control] = []
    for index, field in enumerate(medication_fields):
        controls: list[ft.Control] = [field]
        if len(medication_fields) > 1:
            controls.append(
                ft.IconButton(
                    icon=ft.Icons.CLOSE,
                    icon_color=_MUTED,
                    tooltip="Remove medication",
                    on_click=lambda _, item_index=index: on_remove_medication(
                        item_index
                    ),
                )
            )
        rows.append(
            ft.Row(
                controls=controls,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
        )
    return ft.Column(controls=rows, spacing=8, tight=True)


def _food_selection(food_checks: list[ft.Checkbox]) -> ft.Control:
    """Build optional food and beverage selections."""
    return ft.Container(
        content=ft.Column(
            controls=[
                ft.Text(
                    "Aliments ou boissons à considérer",
                    size=18,
                    weight=ft.FontWeight.W_600,
                    color=_TEXT,
                ),
                ft.Text(
                    "Sélection facultative.",
                    size=13,
                    color=_MUTED,
                ),
                ft.Row(
                    controls=food_checks,
                    wrap=True,
                    spacing=8,
                ),
            ],
            spacing=8,
            tight=True,
        ),
        bgcolor="#FFFFFF",
        border_radius=14,
        padding=14,
    )


def _identity_selection_list(
    state: dict[str, Any],
    on_confirm_identity_selection: Callable[..., Any],
    on_identity_selection_change: Callable[[int, str], None],
    candidate_label: Callable[[Mapping[str, Any]], str],
) -> ft.Control:
    """Build one exclusive RxNorm selector per medication."""
    resolution = state["identity_resolution"]
    if not isinstance(resolution, dict):
        return ft.Container()

    cards: list[ft.Control] = []
    medications = resolution.get("medications", [])
    for index, medication in enumerate(medications):
        if not isinstance(medication, Mapping):
            continue
        candidate_controls: list[ft.Control] = []
        candidates = medication.get("candidates")
        if isinstance(candidates, list):
            for candidate in candidates:
                if not isinstance(candidate, Mapping):
                    continue
                candidate_controls.append(
                    ft.Radio(
                        label=candidate_label(candidate),
                        value=str(candidate.get("rxcui", "")),
                    )
                )
        candidate_controls.append(
            ft.Radio(
                label="Aucune de ces correspondances ne convient",
                value="__none__",
            )
        )
        group = ft.RadioGroup(
            content=ft.Column(
                controls=candidate_controls,
                spacing=8,
                tight=True,
            ),
            value=state["identity_selections"].get(index),
            on_change=lambda event, item_index=index: on_identity_selection_change(
                item_index,
                event.control.value,
            ),
        )
        cards.append(
            ft.Container(
                content=ft.Column(
                    controls=[
                        ft.Text(
                            str(medication.get("original_name", "")),
                            size=16,
                            weight=ft.FontWeight.W_600,
                            color=_TEXT,
                        ),
                        ft.Text(
                            "Choose exactly one correspondence.",
                            size=13,
                            color=_MUTED,
                        ),
                        group,
                    ],
                    spacing=8,
                ),
                bgcolor="#FFFFFF",
                border_radius=14,
                padding=14,
            )
        )

    return ft.Column(
        controls=[
            ft.Text(
                "Confirm RxNorm correspondences",
                size=18,
                weight=ft.FontWeight.W_600,
                color=_TEXT,
            ),
            ft.Text(
                "The analysis will remain blocked until every identity is "
                "confirmed explicitly.",
                size=14,
                color=_MUTED,
            ),
            *cards,
            ft.Button(
                content="Confirm selection",
                icon=ft.Icons.VERIFIED_USER_OUTLINED,
                bgcolor=_BLUE,
                color="#FFFFFF",
                height=54,
                expand=True,
                on_click=on_confirm_identity_selection,
                disabled=state["busy"],
            ),
        ],
        spacing=12,
        tight=True,
    )
