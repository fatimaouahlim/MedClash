"""Mobile-first Flet home view for MedClash."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import inspect
from typing import Any

import flet as ft

from models.analysis_models import AnalysisRequest, SourceType
from services.local_engine import LocalInteractionEngine
from services.local_ocr import extract_drugs_offline

FOOD_OPTIONS: tuple[str, ...] = (
    "Pamplemousse",
    "Alcool",
    "Produits laitiers",
    "Caféine",
    "Aliments riches en vitamine K / légumes verts",
)

# Medical palette: white, medical blue (#1E6FD9), and RED / YELLOW / GREEN badges
MEDICAL_BLUE = "#1E6FD9"
MEDICAL_BLUE_DARK = "#1557B0"
MEDICAL_BLUE_SOFT = "#EFF6FF"
MEDICAL_BLUE_BORDER = "#BFDBFE"
SURFACE_BG = "#F8FAFC"
CARD_BG = "#FFFFFF"
BORDER_COLOR = "#E2E8F0"
TEXT_PRIMARY = "#0F172A"
TEXT_SECONDARY = "#475569"

BADGE_STYLES: dict[str, tuple[str, str, str, str]] = {
    "RED": ("#DC2626", "#FEF2F2", "#FECACA", "CRITIQUE"),
    "YELLOW": ("#D97706", "#FFFBEB", "#FDE68A", "PRÉCAUTION"),
    "GREEN": ("#16A34A", "#F0FDF4", "#BBF7D0", "FAIBLE"),
}


def _safe_update(control: ft.Control | ft.Page) -> None:
    """Safely update a Flet control only when attached to an active page."""
    try:
        control.update()
    except RuntimeError:
        pass


def _show_feedback(page: ft.Page, message: str, *, is_error: bool = False) -> None:
    """Show a concise snackbar message if the page supports dialogs."""
    snack = ft.SnackBar(
        content=ft.Text(message, color="#FFFFFF"),
        bgcolor="#DC2626" if is_error else MEDICAL_BLUE,
        show_close_icon=True,
    )
    if hasattr(page, "show_dialog"):
        page.show_dialog(snack)


class HomeView(ft.View):
    """MedClash mobile/desktop home view with OCR, autocomplete, and local preview."""

    def __init__(
        self,
        page: ft.Page,
        on_analyze: Callable[[list[str], list[str]], Any] | None = None,
        *,
        engine: LocalInteractionEngine | None = None,
        is_online: bool = False,
    ) -> None:
        self._host_page = page
        self._on_analyze = on_analyze
        self._engine = engine or LocalInteractionEngine()
        self._is_online = is_online

        # List of {"display": str, "molecule": str | None}
        self._selected_meds: list[dict[str, str | None]] = []
        self._selected_foods: set[str] = set()
        self._current_source_type: SourceType = "manual"

        self._file_picker = ft.FilePicker()

        self._ocr_progress = ft.ProgressRing(
            width=18,
            height=18,
            stroke_width=2.5,
            color=MEDICAL_BLUE,
        )
        self._ocr_status_text = ft.Text(
            "Analyse OCR hors-ligne en cours...",
            size=12,
            color=MEDICAL_BLUE,
            weight=ft.FontWeight.W_500,
        )
        self._ocr_loader_row = ft.Row(
            controls=[self._ocr_progress, self._ocr_status_text],
            spacing=8,
            visible=False,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )

        self._suggestions_column = ft.Column(spacing=6, visible=False)
        self._meds_list_column = ft.Column(spacing=8)
        self._empty_meds_hint = ft.Container(
            content=ft.Text(
                "Aucun médicament sélectionné. Scannez une ordonnance, une boîte ou recherchez ci-dessus.",
                size=12,
                color=TEXT_SECONDARY,
                italic=True,
            ),
            padding=ft.Padding.symmetric(vertical=6),
        )

        self._search_field = ft.TextField(
            hint_text="Rechercher un médicament (ex : Doliprane, Advil, Warfarine)...",
            prefix_icon=ft.Icons.SEARCH,
            border_radius=12,
            bgcolor=SURFACE_BG,
            border_color=BORDER_COLOR,
            focused_border_color=MEDICAL_BLUE,
            text_size=14,
            expand=True,
            on_change=self._handle_search_change,
            on_submit=self._handle_add_clicked,
        )

        self._analyze_button = ft.FilledButton(
            content="Analyser les interactions",
            icon=ft.Icons.HEALTH_AND_SAFETY,
            bgcolor=MEDICAL_BLUE,
            color="#FFFFFF",
            height=52,
            disabled=True,
            expand=True,
            style=ft.ButtonStyle(
                shape=ft.RoundedRectangleBorder(radius=14),
            ),
            on_click=self._handle_analyze_clicked,
        )

        self._preview_column = ft.Column(spacing=10, visible=False)

        super().__init__(
            route="/",
            bgcolor=SURFACE_BG,
            padding=16,
            spacing=14,
            scroll=ft.ScrollMode.AUTO,
            services=[self._file_picker],
            controls=self._build_layout(),
        )

    @property
    def selected_medications(self) -> list[str]:
        """Return currently selected medication display names."""
        return [str(item["display"]) for item in self._selected_meds]

    @property
    def selected_food_habits(self) -> list[str]:
        """Return currently selected food habits in display order."""
        return [food for food in FOOD_OPTIONS if food in self._selected_foods]

    def _build_layout(self) -> list[ft.Control]:
        status_label = "Mode Cloud & Offline" if self._is_online else "Mode Hors-ligne prêt"
        status_badge = ft.Container(
            content=ft.Row(
                controls=[
                    ft.Icon(
                        ft.Icons.OFFLINE_BOLT,
                        size=15,
                        color="#16A34A",
                    ),
                    ft.Text(
                        status_label,
                        size=11,
                        weight=ft.FontWeight.W_600,
                        color="#166534",
                    ),
                ],
                spacing=5,
                tight=True,
            ),
            padding=ft.Padding.symmetric(horizontal=10, vertical=6),
            bgcolor="#DCFCE7",
            border=ft.Border.all(1, "#BBF7D0"),
            border_radius=20,
        )

        header = ft.Container(
            content=ft.Row(
                controls=[
                    ft.Row(
                        controls=[
                            ft.Container(
                                content=ft.Icon(
                                    ft.Icons.HEALTH_AND_SAFETY,
                                    color="#FFFFFF",
                                    size=24,
                                ),
                                width=42,
                                height=42,
                                border_radius=12,
                                bgcolor=MEDICAL_BLUE,
                                alignment=ft.Alignment.CENTER,
                            ),
                            ft.Column(
                                controls=[
                                    ft.Text(
                                        "MedClash",
                                        size=22,
                                        weight=ft.FontWeight.BOLD,
                                        color=TEXT_PRIMARY,
                                    ),
                                    ft.Text(
                                        "Vérificateur d'interactions médicamenteuses",
                                        size=12,
                                        color=TEXT_SECONDARY,
                                    ),
                                ],
                                spacing=1,
                            ),
                        ],
                        spacing=10,
                        expand=True,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    status_badge,
                ],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            ),
            padding=ft.Padding.only(bottom=2),
        )

        scan_section = self._card(
            title="Importation & Scan hors-ligne",
            subtitle="Extrayez automatiquement vos traitements depuis une photo.",
            body=ft.Column(
                controls=[
                    ft.Row(
                        controls=[
                            ft.FilledTonalButton(
                                content="Scanner une ordonnance",
                                icon=ft.Icons.CAMERA_ALT_OUTLINED,
                                expand=True,
                                height=46,
                                style=ft.ButtonStyle(
                                    bgcolor=MEDICAL_BLUE_SOFT,
                                    color=MEDICAL_BLUE_DARK,
                                    shape=ft.RoundedRectangleBorder(radius=12),
                                ),
                                on_click=lambda _e: self._launch_image_picker(
                                    "prescription_scan"
                                ),
                            ),
                            ft.FilledTonalButton(
                                content="Scanner une boîte",
                                icon=ft.Icons.QR_CODE_SCANNER,
                                expand=True,
                                height=46,
                                style=ft.ButtonStyle(
                                    bgcolor=MEDICAL_BLUE_SOFT,
                                    color=MEDICAL_BLUE_DARK,
                                    shape=ft.RoundedRectangleBorder(radius=12),
                                ),
                                on_click=lambda _e: self._launch_image_picker(
                                    "box_scan"
                                ),
                            ),
                        ],
                        spacing=10,
                    ),
                    ft.OutlinedButton(
                        content="Importer depuis la galerie",
                        icon=ft.Icons.PHOTO_LIBRARY_OUTLINED,
                        height=44,
                        width=float("inf"),
                        style=ft.ButtonStyle(
                            color=MEDICAL_BLUE,
                            side=ft.BorderSide(1, MEDICAL_BLUE_BORDER),
                            shape=ft.RoundedRectangleBorder(radius=12),
                        ),
                        on_click=lambda _e: self._launch_image_picker(
                            "prescription_scan"
                        ),
                    ),
                    self._ocr_loader_row,
                ],
                spacing=10,
            ),
        )

        search_section = self._card(
            title="Recherche & Autocomplétion",
            subtitle="Tapez au moins 2 caractères ou ajoutez un nom manuellement.",
            body=ft.Column(
                controls=[
                    ft.Row(
                        controls=[
                            self._search_field,
                            ft.FilledButton(
                                content="Ajouter",
                                icon=ft.Icons.ADD,
                                bgcolor=MEDICAL_BLUE,
                                color="#FFFFFF",
                                height=48,
                                style=ft.ButtonStyle(
                                    shape=ft.RoundedRectangleBorder(radius=12),
                                ),
                                on_click=self._handle_add_clicked,
                            ),
                        ],
                        spacing=8,
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    self._suggestions_column,
                ],
                spacing=10,
            ),
        )

        selected_section = self._card(
            title="Médicaments sélectionnés",
            header_trailing=ft.TextButton(
                content="Démo : Warfarine + Aspirine",
                style=ft.ButtonStyle(color=MEDICAL_BLUE),
                on_click=self._handle_demo_clicked,
            ),
            body=ft.Column(
                controls=[
                    self._empty_meds_hint,
                    self._meds_list_column,
                ],
                spacing=6,
            ),
        )

        food_chips = [
            ft.Chip(
                label=ft.Text(food, size=13),
                selected=False,
                show_checkmark=True,
                selected_color=MEDICAL_BLUE_SOFT,
                check_color=MEDICAL_BLUE,
                border_side=ft.BorderSide(1, BORDER_COLOR),
                on_select=lambda e, food_name=food: self._handle_food_select(
                    e, food_name
                ),
            )
            for food in FOOD_OPTIONS
        ]

        food_section = self._card(
            title="Habitudes alimentaires",
            subtitle="Sélectionnez vos consommations fréquentes pour vérifier les interactions.",
            body=ft.Row(
                controls=food_chips,
                wrap=True,
                spacing=8,
                run_spacing=8,
            ),
        )

        return [
            header,
            scan_section,
            search_section,
            selected_section,
            food_section,
            ft.Row(controls=[self._analyze_button]),
            self._preview_column,
        ]

    @staticmethod
    def _card(
        *,
        title: str,
        body: ft.Control,
        subtitle: str | None = None,
        header_trailing: ft.Control | None = None,
    ) -> ft.Container:
        header_controls: list[ft.Control] = [
            ft.Text(
                title,
                size=15,
                weight=ft.FontWeight.W_600,
                color=TEXT_PRIMARY,
                expand=True,
            )
        ]
        if header_trailing is not None:
            header_controls.append(header_trailing)

        card_controls: list[ft.Control] = [
            ft.Row(
                controls=header_controls,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
        ]
        if subtitle:
            card_controls.append(
                ft.Text(subtitle, size=12, color=TEXT_SECONDARY)
            )
        card_controls.append(body)

        return ft.Container(
            content=ft.Column(controls=card_controls, spacing=8),
            padding=16,
            bgcolor=CARD_BG,
            border=ft.Border.all(1, BORDER_COLOR),
            border_radius=16,
        )

    def _launch_image_picker(self, source_type: SourceType) -> None:
        self._host_page.run_task(self._pick_and_extract_image, source_type)

    async def _pick_and_extract_image(self, source_type: SourceType) -> None:
        files = await self._file_picker.pick_files(
            dialog_title="Sélectionner une image (ordonnance ou boîte)",
            file_type=ft.FilePickerFileType.IMAGE,
            allow_multiple=False,
        )
        if not files:
            return

        picked = files[0]
        if not picked.path:
            _show_feedback(
                self._host_page,
                "Chemin local introuvable pour l'image sélectionnée.",
                is_error=True,
            )
            return

        self._ocr_loader_row.visible = True
        _safe_update(self._ocr_loader_row)

        try:
            detected = await asyncio.to_thread(extract_drugs_offline, picked.path)
            added = 0
            for med in detected:
                if self.add_medication(med, source_type=source_type):
                    added += 1

            if added > 0:
                _show_feedback(
                    self._host_page,
                    f"{added} médicament(s) reconnu(s) et ajouté(s) hors-ligne.",
                )
            else:
                _show_feedback(
                    self._host_page,
                    "Aucun nouveau médicament détecté sur cette image.",
                )
        except Exception as exc:
            _show_feedback(
                self._host_page,
                f"Erreur OCR : {exc}",
                is_error=True,
            )
        finally:
            self._ocr_loader_row.visible = False
            _safe_update(self._ocr_loader_row)

    def add_medication(
        self,
        raw_name: str,
        *,
        molecule: str | None = None,
        source_type: SourceType | None = None,
    ) -> bool:
        """Add a medication card with normalized active molecule info."""
        display, resolved_molecule = self._engine.resolve_medication(raw_name)
        if not display:
            return False
        final_molecule = molecule if molecule is not None else resolved_molecule

        if any(item["display"].lower() == display.lower() for item in self._selected_meds):
            return False

        self._selected_meds.append(
            {"display": display, "molecule": final_molecule}
        )
        if source_type is not None:
            self._current_source_type = source_type
        self._refresh_selected_meds_ui()
        return True

    def remove_medication(self, display_name: str) -> None:
        """Remove a medication from the selected list."""
        self._selected_meds = [
            item for item in self._selected_meds if item["display"] != display_name
        ]
        if not self._selected_meds:
            self._current_source_type = "manual"
            self._preview_column.visible = False
            self._preview_column.controls.clear()
            _safe_update(self._preview_column)
        self._refresh_selected_meds_ui()

    def _refresh_selected_meds_ui(self) -> None:
        self._meds_list_column.controls.clear()
        for item in self._selected_meds:
            display = str(item["display"])
            molecule = item["molecule"]
            subtitle = (
                f"Molécule active : {molecule}"
                if molecule
                else "Non reconnu dans la base locale (sera marqué inconnu)"
            )
            subtitle_color = MEDICAL_BLUE_DARK if molecule else "#B45309"

            self._meds_list_column.controls.append(
                ft.Container(
                    content=ft.Row(
                        controls=[
                            ft.Icon(
                                ft.Icons.MEDICATION_OUTLINED,
                                size=20,
                                color=MEDICAL_BLUE if molecule else "#D97706",
                            ),
                            ft.Column(
                                controls=[
                                    ft.Text(
                                        display,
                                        size=14,
                                        weight=ft.FontWeight.W_600,
                                        color=TEXT_PRIMARY,
                                    ),
                                    ft.Text(
                                        subtitle,
                                        size=12,
                                        color=subtitle_color,
                                    ),
                                ],
                                spacing=1,
                                expand=True,
                            ),
                            ft.IconButton(
                                icon=ft.Icons.DELETE_OUTLINE,
                                icon_color="#DC2626",
                                tooltip="Supprimer",
                                on_click=lambda _e, name=display: self.remove_medication(
                                    name
                                ),
                            ),
                        ],
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    padding=ft.Padding.symmetric(horizontal=12, vertical=8),
                    bgcolor=MEDICAL_BLUE_SOFT if molecule else "#FFFBEB",
                    border=ft.Border.all(
                        1, MEDICAL_BLUE_BORDER if molecule else "#FDE68A"
                    ),
                    border_radius=12,
                )
            )

        has_meds = len(self._selected_meds) > 0
        self._empty_meds_hint.visible = not has_meds
        self._analyze_button.disabled = not has_meds
        _safe_update(self._meds_list_column)
        _safe_update(self._empty_meds_hint)
        _safe_update(self._analyze_button)

    def _hide_suggestions(self) -> None:
        self._suggestions_column.controls.clear()
        self._suggestions_column.visible = False
        _safe_update(self._suggestions_column)

    def _handle_search_change(self, e: ft.ControlEvent) -> None:
        query = (e.control.value or "").strip()
        if len(query) < 2:
            self._hide_suggestions()
            return

        matches = self._engine.search_medications(query, limit=6)
        self._suggestions_column.controls.clear()

        for display_name, molecule in matches:
            self._suggestions_column.controls.append(
                ft.Container(
                    content=ft.Row(
                        controls=[
                            ft.Icon(
                                ft.Icons.MEDICATION_OUTLINED,
                                size=18,
                                color=MEDICAL_BLUE,
                            ),
                            ft.Column(
                                controls=[
                                    ft.Text(
                                        display_name,
                                        size=14,
                                        weight=ft.FontWeight.W_500,
                                        color=TEXT_PRIMARY,
                                    ),
                                    ft.Text(
                                        f"Molécule : {molecule}",
                                        size=11,
                                        color=TEXT_SECONDARY,
                                    ),
                                ],
                                spacing=0,
                                expand=True,
                            ),
                            ft.Icon(
                                ft.Icons.ADD,
                                size=18,
                                color=MEDICAL_BLUE,
                            ),
                        ],
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    padding=ft.Padding.symmetric(horizontal=12, vertical=8),
                    bgcolor=SURFACE_BG,
                    border=ft.Border.all(1, BORDER_COLOR),
                    border_radius=10,
                    on_click=lambda _ev, d=display_name, m=molecule: self._select_suggestion(
                        d, m
                    ),
                )
            )

        if not matches:
            self._suggestions_column.controls.append(
                ft.Container(
                    content=ft.Row(
                        controls=[
                            ft.Icon(ft.Icons.INFO_OUTLINE, size=18, color="#D97706"),
                            ft.Text(
                                f"Ajouter « {query} » comme médicament non répertorié",
                                size=13,
                                color=TEXT_PRIMARY,
                                expand=True,
                            ),
                            ft.Icon(ft.Icons.ADD, size=18, color=MEDICAL_BLUE),
                        ],
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    padding=ft.Padding.symmetric(horizontal=12, vertical=8),
                    bgcolor="#FFFBEB",
                    border=ft.Border.all(1, "#FDE68A"),
                    border_radius=10,
                    on_click=lambda _ev, raw=query: self._select_suggestion(raw, None),
                )
            )

        self._suggestions_column.visible = True
        _safe_update(self._suggestions_column)

    def _select_suggestion(self, display_name: str, molecule: str | None) -> None:
        self.add_medication(display_name, molecule=molecule, source_type="manual")
        self._search_field.value = ""
        _safe_update(self._search_field)
        self._hide_suggestions()

    def _handle_add_clicked(self, _e: ft.ControlEvent) -> None:
        raw_value = (self._search_field.value or "").strip()
        if not raw_value:
            return
        added = self.add_medication(raw_value, source_type="manual")
        self._search_field.value = ""
        _safe_update(self._search_field)
        self._hide_suggestions()
        if not added:
            _show_feedback(self._host_page, f"{raw_value} est déjà dans la liste.")

    def _handle_demo_clicked(self, _e: ft.ControlEvent) -> None:
        self.add_medication("Warfarine", source_type="manual")
        self.add_medication("Aspirine", source_type="manual")

    def _handle_food_select(self, e: ft.ControlEvent, food_name: str) -> None:
        if e.control.selected:
            self._selected_foods.add(food_name)
        else:
            self._selected_foods.discard(food_name)

    def _handle_analyze_clicked(self, _e: ft.ControlEvent) -> None:
        if not self._selected_meds:
            return

        medications = self.selected_medications
        food_habits = self.selected_food_habits

        if self._on_analyze is not None:
            self._on_analyze(medications, food_habits)
            return

        result = self._engine.analyze(
            medications,
            [food.lower() for food in food_habits],
            source_type=self._current_source_type,
        )
        self.render_analysis_preview(result)

    def render_analysis_preview(self, result: dict[str, Any]) -> None:
        """Render an inline RED / YELLOW / GREEN preview of local analysis output."""
        self._preview_column.controls.clear()

        interactions = result.get("interactions") or []
        unknown = result.get("unknown_drugs") or []

        self._preview_column.controls.append(
            ft.Text(
                f"Résultat de l'analyse ({result.get('mode', 'LOCAL')})",
                size=16,
                weight=ft.FontWeight.BOLD,
                color=TEXT_PRIMARY,
            )
        )

        if not interactions:
            fg, bg, border, label = BADGE_STYLES["GREEN"]
            self._preview_column.controls.append(
                ft.Container(
                    content=ft.Row(
                        controls=[
                            ft.Icon(ft.Icons.CHECK_CIRCLE_OUTLINE, color=fg, size=22),
                            ft.Column(
                                controls=[
                                    ft.Text(
                                        f"{label} — Aucune interaction critique détectée",
                                        size=14,
                                        weight=ft.FontWeight.W_600,
                                        color=fg,
                                    ),
                                    ft.Text(
                                        "Aucune interaction connue entre les substances reconnues.",
                                        size=12,
                                        color=TEXT_SECONDARY,
                                    ),
                                ],
                                spacing=2,
                                expand=True,
                            ),
                        ],
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    padding=14,
                    bgcolor=bg,
                    border=ft.Border.all(1, border),
                    border_radius=14,
                )
            )
        else:
            for item in interactions:
                severity = str(item.get("severity", "YELLOW")).upper()
                fg, bg, border, label = BADGE_STYLES.get(
                    severity, BADGE_STYLES["YELLOW"]
                )
                badge = ft.Container(
                    content=ft.Text(
                        f"{severity} · {label}",
                        size=11,
                        weight=ft.FontWeight.BOLD,
                        color="#FFFFFF",
                    ),
                    padding=ft.Padding.symmetric(horizontal=10, vertical=4),
                    bgcolor=fg,
                    border_radius=20,
                )
                card_body: list[ft.Control] = [
                    ft.Row(
                        controls=[
                            ft.Text(
                                str(item.get("pair", "")),
                                size=15,
                                weight=ft.FontWeight.BOLD,
                                color=TEXT_PRIMARY,
                                expand=True,
                            ),
                            badge,
                        ],
                        vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    ),
                    ft.Text(
                        str(item.get("summary", "")),
                        size=13,
                        color=TEXT_PRIMARY,
                    ),
                ]

                mechanism_text = str(item.get("mechanism", "")).strip()
                if mechanism_text:
                    card_body.append(
                        ft.Container(
                            content=ft.Text(
                                f"Pourquoi cette interaction : {mechanism_text}",
                                size=12,
                                weight=ft.FontWeight.W_500,
                                color=MEDICAL_BLUE_DARK,
                            ),
                            padding=ft.Padding.all(8),
                            bgcolor=MEDICAL_BLUE_SOFT,
                            border_radius=8,
                        )
                    )

                openfda_text = str(item.get("openfda_excerpt", "")).strip()
                if openfda_text:
                    card_body.append(
                        ft.Container(
                            content=ft.Text(
                                f"Notice OpenFDA : {openfda_text}",
                                size=11,
                                color=TEXT_SECONDARY,
                            ),
                            padding=ft.Padding.all(8),
                            bgcolor="#FFFFFF",
                            border=ft.Border.all(1, BORDER_COLOR),
                            border_radius=8,
                        )
                    )

                card_body.extend(
                    [
                        ft.Container(
                            content=ft.Text(
                                f"Question pharmacien : {item.get('pharmacist_question', '')}",
                                size=12,
                                italic=True,
                                color=TEXT_SECONDARY,
                            ),
                            padding=ft.Padding.all(10),
                            bgcolor="#FFFFFF",
                            border_radius=10,
                        ),
                        ft.Text(
                            f"Source : {item.get('source', '')}",
                            size=11,
                            color=TEXT_SECONDARY,
                        ),
                    ]
                )

                self._preview_column.controls.append(
                    ft.Container(
                        content=ft.Column(
                            controls=card_body,
                            spacing=8,
                        ),
                        padding=14,
                        bgcolor=bg,
                        border=ft.Border.all(1.5, border),
                        border_radius=14,
                    )
                )

        if unknown:
            self._preview_column.controls.append(
                ft.Container(
                    content=ft.Text(
                        "Médicaments non trouvés localement : " + ", ".join(unknown),
                        size=12,
                        color="#92400E",
                    ),
                    padding=12,
                    bgcolor="#FFFBEB",
                    border=ft.Border.all(1, "#FDE68A"),
                    border_radius=12,
                )
            )

        self._preview_column.visible = True
        _safe_update(self._preview_column)


def build_home_view(
    page: ft.Page,
    on_analyze_callback: Callable[..., Any] | None = None,
    *,
    is_online: bool = False,
) -> HomeView:
    """Factory returning a configured ``HomeView`` instance."""
    wrapped_callback: Callable[[list[str], list[str]], Any] | None = None
    if on_analyze_callback is not None:
        try:
            sig = inspect.signature(on_analyze_callback)
            positional = [
                p
                for p in sig.parameters.values()
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            accepts_varargs = any(
                p.kind == inspect.Parameter.VAR_POSITIONAL
                for p in sig.parameters.values()
            )
            if accepts_varargs or len(positional) >= 2:
                wrapped_callback = on_analyze_callback
            else:
                def _adapter(meds: list[str], foods: list[str]) -> Any:
                    payload = AnalysisRequest(
                        drugs=meds,
                        foods=[f.lower() for f in foods],
                        source_type="manual",
                    ).to_dict()
                    return on_analyze_callback(payload)

                wrapped_callback = _adapter
        except (TypeError, ValueError):
            wrapped_callback = on_analyze_callback

    return HomeView(page, on_analyze=wrapped_callback, is_online=is_online)
