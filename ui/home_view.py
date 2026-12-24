"""Home-screen controls for medication entry and prescription import."""

from collections.abc import Callable, Mapping
from typing import Any

import flet as ft


_BLUE = "#176B87"
_BLUE_DARK = "#12546B"
_GREEN = "#E8F4EE"
_TEXT = "#172B4D"
_MUTED = "#64748B"
_BORDER = "#DCE6EC"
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
    medication_fields: list[ft.TextField] | None = None,
    food_checks: list[ft.Checkbox] | None = None,
    medication_input: ft.TextField | None = None,
    medications: list[str] | None = None,
    on_add_medication: Callable[..., Any],
    on_remove_medication: Callable[[int], None],
    on_check_interactions: Callable[..., Any],
    on_upload_prescription: Callable[..., Any],
    on_capture_prescription: Callable[..., Any] | None = None,
    on_analyze_confirmed_prescription: Callable[..., Any],
    on_confirm_identity_selection: Callable[..., Any],
    on_identity_selection_change: Callable[[int, str], None],
    message_control: Callable[[], ft.Control],
    candidate_label: Callable[[Mapping[str, Any]], str],
    on_remove_ocr_confirmation: Callable[[int], None] | None = None,
    on_add_ocr_medication: Callable[..., Any] | None = None,
    header_extra: ft.Control | None = None,
    mode_control: ft.Control | None = None,
    on_toggle_add_options: Callable[..., Any] | None = None,
) -> ft.Control:
    """Build the compact, mobile-first French home screen."""
    del food_checks  # Food selection is intentionally hidden from the mobile home UI.

    med_list: list[str] = list(medications) if medications is not None else []
    if not med_list and medication_fields:
        med_list = [
            f.value.strip()
            for f in medication_fields
            if isinstance(f.value, str) and f.value.strip()
        ]

    has_pending_input = bool(
        medication_input is not None
        and isinstance(medication_input.value, str)
        and medication_input.value.strip()
    )
    can_analyze = (len(med_list) > 0 or has_pending_input) and not state["busy"]

    analyze_button = ft.Button(
        content=(
            ft.Row(
                controls=[
                    ft.ProgressRing(width=18, height=18, stroke_width=2, color="#FFFFFF"),
                    ft.Text("Analyse en cours...", color="#FFFFFF", weight=ft.FontWeight.W_600),
                ],
                alignment=ft.MainAxisAlignment.CENTER,
                spacing=10,
            )
            if state["busy"]
            else ft.Text(
                "Vérifier les interactions",
                size=16,
                weight=ft.FontWeight.W_600,
                color="#FFFFFF",
            )
        ),
        icon=None if state["busy"] else ft.Icons.SHIELD_OUTLINED,
        bgcolor=_BLUE if can_analyze else "#94A3B8",
        color="#FFFFFF",
        height=54,
        style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=12)),
        expand=True,
        on_click=on_check_interactions,
        disabled=not can_analyze,
    )
    state["_analyze_button"] = analyze_button

    controls: list[ft.Control] = [_header()]
    if header_extra is not None:
        controls.append(header_extra)
    if mode_control is not None:
        controls.append(mode_control)
    controls.append(
        _medications_card(
            medication_input=medication_input,
            medication_fields=medication_fields,
            medications=med_list,
            busy=bool(state["busy"]),
            on_add_medication=on_add_medication,
            on_remove_medication=on_remove_medication,
            on_toggle_add_options=on_toggle_add_options,
            show_add_options=bool(state.get("show_add_options")),
            on_upload_prescription=on_upload_prescription,
            on_capture_prescription=on_capture_prescription,
        )
    )
    controls.extend([analyze_button, message_control()])

    confirmation_items = state.get("ocr_confirmations") or []
    if confirmation_items:
        controls.extend(
            [
                ft.Divider(height=16, color=_BORDER),
                ft.Text(
                    "Vérifier les médicaments détectés",
                    size=16,
                    weight=ft.FontWeight.W_600,
                    color=_TEXT,
                ),
                ft.Text(
                    "Confirmez chaque nom et dosage avant de lancer l'analyse.",
                    size=13,
                    color=_MUTED,
                ),
            ]
        )
        for index, item in enumerate(confirmation_items):
            controls.append(
                ft.Container(
                    content=ft.Column(
                        controls=[
                            item["name"],
                            item["dosage"],
                            item["identity_confirmed"],
                            item["dosage_confirmed"],
                            ft.TextButton(
                                content="Supprimer cette entrée",
                                icon=ft.Icons.DELETE_OUTLINE,
                                on_click=(
                                    (lambda _, i=index: on_remove_ocr_confirmation(i))
                                    if on_remove_ocr_confirmation is not None
                                    else None
                                ),
                            ),
                        ],
                        spacing=6,
                    ),
                    bgcolor="#FFFFFF",
                    border=ft.Border.all(1, _BORDER),
                    border_radius=12,
                    padding=12,
                )
            )
        if on_add_ocr_medication is not None:
            controls.append(
                ft.OutlinedButton(
                    content="Ajouter un médicament",
                    icon=ft.Icons.ADD_A_PHOTO_OUTLINED,
                    on_click=on_add_ocr_medication,
                    disabled=bool(state["busy"]),
                    expand=True,
                )
            )
        controls.append(
            ft.Button(
                content=(
                    "Confirmer la sélection"
                    if state.get("identity_resolution")
                    else "Analyser les médicaments confirmés"
                ),
                icon=ft.Icons.VERIFIED_USER_OUTLINED,
                bgcolor=_BLUE,
                color="#FFFFFF",
                height=50,
                style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=12)),
                expand=True,
                on_click=on_analyze_confirmed_prescription,
                disabled=bool(state["busy"]),
            )
        )

    if state.get("identity_resolution") is not None:
        controls.extend(
            [
                ft.Divider(height=16, color=_BORDER),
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
        spacing=10,
        scroll=ft.ScrollMode.AUTO,
        expand=True,
    )


def _header() -> ft.Control:
    """Build the compact MedClash identity header."""
    return ft.Container(
        content=ft.Row(
            controls=[
                ft.Container(
                    content=ft.Icon(
                        ft.Icons.MEDICAL_SERVICES_OUTLINED,
                        color=_BLUE,
                        size=24,
                    ),
                    bgcolor=_GREEN,
                    border_radius=12,
                    padding=10,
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
                            "Vérifiez les interactions entre vos médicaments",
                            size=13,
                            color=_MUTED,
                        ),
                    ],
                    spacing=1,
                    tight=True,
                    expand=True,
                ),
            ],
            spacing=10,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        padding=ft.Padding(left=0, top=2, right=0, bottom=2),
    )


def _medications_card(
    *,
    medication_input: ft.TextField | None,
    medication_fields: list[ft.TextField] | None,
    medications: list[str],
    busy: bool,
    on_add_medication: Callable[..., Any],
    on_remove_medication: Callable[[int], None],
    on_toggle_add_options: Callable[..., Any] | None = None,
    show_add_options: bool = False,
    on_upload_prescription: Callable[..., Any] | None = None,
    on_capture_prescription: Callable[..., Any] | None = None,
) -> ft.Control:
    """Build the clean medication entry card with tag chips."""
    card_controls: list[ft.Control] = [
        ft.Text(
            "Vos médicaments",
            size=16,
            weight=ft.FontWeight.W_700,
            color=_TEXT,
        ),
        ft.Text(f"{len(medications)} médicament(s)", size=12, color=_MUTED),
    ]

    if medications:
        chips: list[ft.Control] = []
        for idx, med_name in enumerate(medications):
            chips.append(
                ft.Container(
                    content=ft.Row(
                        controls=[
                            ft.Text(med_name, size=13, weight=ft.FontWeight.W_600, color=_BLUE_DARK, expand=True),
                            ft.IconButton(
                                icon=ft.Icons.CLOSE,
                                icon_size=16,
                                icon_color=_MUTED,
                                tooltip=f"Supprimer {med_name}",
                                on_click=lambda _, item_index=idx: on_remove_medication(item_index),
                                disabled=busy,
                            ),
                        ],
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    bgcolor="#F8FAFC",
                    border_radius=10,
                    padding=ft.Padding(left=10, top=4, right=4, bottom=4),
                )
            )
        card_controls.append(ft.Column(controls=chips, spacing=6))
    else:
        card_controls.append(ft.Text("Aucun médicament ajouté.", size=13, color=_MUTED))

    card_controls.append(
        ft.Button(
            content="Ajouter un médicament",
            icon=ft.Icons.ADD,
            bgcolor=_BLUE,
            color="#FFFFFF",
            height=48,
            on_click=on_toggle_add_options,
            disabled=busy,
            expand=True,
        )
    )

    option_buttons: list[ft.Control] = []
    if on_capture_prescription is not None:
        option_buttons.append(
            ft.OutlinedButton(
                content="Prendre une photo",
                icon=ft.Icons.CAMERA_ALT_OUTLINED,
                on_click=on_capture_prescription,
                expand=True,
            )
        )
    if on_upload_prescription is not None:
        option_buttons.append(
            ft.OutlinedButton(
                content="Importer une ordonnance",
                icon=ft.Icons.DOCUMENT_SCANNER_OUTLINED,
                on_click=on_upload_prescription,
                expand=True,
            )
        )
    card_controls.append(ft.Column(controls=option_buttons, spacing=6))

    if medication_input is not None:
        card_controls.append(
            ft.Row(
                controls=[
                    medication_input,
                    ft.Button(
                        content="+ Ajouter",
                        bgcolor=_GREEN,
                        color=_BLUE_DARK,
                        height=48,
                        style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=10)),
                        disabled=busy,
                        on_click=on_add_medication,
                    ),
                ],
                spacing=8,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
        )
    elif medication_fields:
        for index, field in enumerate(medication_fields):
            row_controls: list[ft.Control] = [field]
            if len(medication_fields) > 1:
                row_controls.append(
                    ft.IconButton(
                        icon=ft.Icons.CLOSE,
                        icon_color=_MUTED,
                        tooltip="Supprimer ce médicament",
                        on_click=lambda _, item_index=index: on_remove_medication(item_index),
                    )
                )
            card_controls.append(
                ft.Row(controls=row_controls, vertical_alignment=ft.CrossAxisAlignment.CENTER)
            )

    return ft.Container(
        content=ft.Column(controls=card_controls, spacing=10, tight=True),
        bgcolor="#FFFFFF",
        border_radius=14,
        padding=14,
    )


def _prescription_import_section(
    *,
    busy: bool,
    on_upload_prescription: Callable[..., Any],
    on_capture_prescription: Callable[..., Any] | None = None,
) -> ft.Control:
    """Build the secondary prescription OCR area with Camera and Gallery actions."""
    buttons: list[ft.Control] = []
    if on_capture_prescription is not None:
        buttons.append(
            ft.OutlinedButton(
                content="Prendre une photo",
                icon=ft.Icons.CAMERA_ALT_OUTLINED,
                height=46,
                style=ft.ButtonStyle(
                    color=_BLUE_DARK,
                    shape=ft.RoundedRectangleBorder(radius=12),
                    side=ft.BorderSide(1, "#B7D0DC"),
                ),
                expand=True,
                on_click=on_capture_prescription,
                disabled=busy,
            )
        )
    buttons.append(
        ft.OutlinedButton(
            content="Importer une ordonnance",
            icon=ft.Icons.DOCUMENT_SCANNER_OUTLINED,
            height=46,
            style=ft.ButtonStyle(
                color=_BLUE_DARK,
                shape=ft.RoundedRectangleBorder(radius=12),
                side=ft.BorderSide(1, "#B7D0DC"),
            ),
            expand=True,
            on_click=on_upload_prescription,
            disabled=busy,
        )
    )
    return ft.Container(
        content=ft.Column(
            controls=[
                ft.Row(controls=buttons, spacing=8) if len(buttons) > 1 else buttons[0],
                ft.Text(
                    "OCR hors ligne (photo JPG, PNG ou WebP) — confirmation manuelle requise.",
                    size=12,
                    color=_MUTED,
                    text_align=ft.TextAlign.CENTER,
                ),
            ],
            spacing=6,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            tight=True,
        ),
        padding=ft.Padding(left=0, top=2, right=0, bottom=0),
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
                            size=15,
                            weight=ft.FontWeight.W_600,
                            color=_TEXT,
                        ),
                        ft.Text(
                            "Choisissez une seule correspondance.",
                            size=12,
                            color=_MUTED,
                        ),
                        group,
                    ],
                    spacing=6,
                ),
                bgcolor="#FFFFFF",
                border=ft.Border.all(1, _BORDER),
                border_radius=12,
                padding=12,
            )
        )

    return ft.Column(
        controls=[
            ft.Text(
                "Confirmer les correspondances RxNorm",
                size=16,
                weight=ft.FontWeight.W_600,
                color=_TEXT,
            ),
            ft.Text(
                "L'analyse reste bloquée tant que chaque identité n'est pas confirmée.",
                size=13,
                color=_MUTED,
            ),
            *cards,
            ft.Button(
                content="Confirmer la sélection",
                icon=ft.Icons.VERIFIED_USER_OUTLINED,
                bgcolor=_BLUE,
                color="#FFFFFF",
                height=50,
                style=ft.ButtonStyle(shape=ft.RoundedRectangleBorder(radius=12)),
                expand=True,
                on_click=on_confirm_identity_selection,
                disabled=bool(state["busy"]),
            ),
        ],
        spacing=10,
        tight=True,
    )
