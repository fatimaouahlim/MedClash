"""Mobile-first Flet interface for MedClash."""

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import flet as ft

from services.cloud_engine import CloudEngine
from services.cloud_ocr import CloudOCRService
from services.explainer import Explainer
from services.gemini_service import GeminiService
from services.ingredient_resolver import IngredientResolver, ResolverError
from services.interaction_store import InteractionStore
from services.network_checker import NetworkChecker
from services.openfda_service import OpenFDAService
from services.sync_manager import SyncManager
from ui.home_view import FOOD_OPTIONS, build_home_view
from ui.results_view import build_results_view


_BLUE = "#176B87"
_BLUE_DARK = "#12546B"
_GREEN = "#E8F4EE"
_BACKGROUND = "#F5F8FA"
_TEXT = "#172B4D"
_MUTED = "#64748B"
_SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
_LEGAL_NOTICE = (
    "Outil éducatif d'aide à la compréhension — ne remplace pas l'avis "
    "d'un médecin ou d'un pharmacien."
)


def _confirmed_identity_records(
    medications: list[dict[str, Any]],
    selections: dict[int, str],
) -> tuple[list[dict[str, str]], bool]:
    """Build exact identity records only when every medication has one choice."""
    records: list[dict[str, str]] = []
    missing_selection = False
    for index, medication in enumerate(medications):
        selected_rxcui = selections.get(index)
        candidates = medication.get("candidates")
        if not isinstance(candidates, list):
            candidates = []
        candidate = next(
            (
                item
                for item in candidates
                if isinstance(item, Mapping)
                and item.get("rxcui") == selected_rxcui
            ),
            None,
        )
        if (
            selected_rxcui in (None, "", "__none__")
            or not isinstance(candidate, Mapping)
            or not isinstance(candidate.get("name"), str)
            or not candidate["name"].strip()
            or not isinstance(candidate.get("rxcui"), str)
            or not candidate["rxcui"].strip()
        ):
            missing_selection = True
            continue
        records.append(
            {
                "original_name": str(medication.get("original_name", "")),
                "name": candidate["name"].strip(),
                "rxnorm_name": str(candidate.get("normalized_name") or candidate["name"]).strip(),
                "display_name_fr": str(candidate.get("display_name_fr") or candidate["name"]).strip(),
                "rxcui": candidate["rxcui"].strip(),
                "ingredients": list(candidate.get("ingredients") or []),
            }
        )
    return records, missing_selection


def _resolve_medications_for_ui(
    resolver: IngredientResolver, names: list[str]
) -> dict[str, Any]:
    """Resolve medication names into UI-compatible candidate lists."""
    medications: list[dict[str, Any]] = []
    for name in names:
        try:
            products = resolver.resolve(name)
        except ResolverError as exc:
            return {
                "status": "error",
                "medications": [],
                "errors": [{"stage": "rxnorm", "code": "resolver_error", "message": str(exc)}],
            }
        candidates = [
            {
                "name": p.display_name_fr,
                "normalized_name": p.rxnorm_name,
                "display_name_fr": p.display_name_fr,
                "rxcui": p.rxcui,
                "ingredients": list(p.ingredients),
            }
            for p in products
        ]
        medications.append(
            {
                "original_name": name,
                "identity_status": "matched" if len(candidates) == 1 else ("ambiguous" if candidates else "not_found"),
                "candidates": candidates,
            }
        )
    return {"status": "partial", "medications": medications, "errors": []}


def _candidate_label(candidate: Mapping[str, Any]) -> str:
    """Format only RxNorm fields that are actually available."""
    fields = [
        f"Nom normalisé : {candidate.get('normalized_name') or candidate.get('name') or 'Non renseigné'}",
        f"Dosage : {candidate.get('dosage') or 'Non renseigné'}",
        f"Forme pharmaceutique : {candidate.get('form') or 'Non renseignée'}",
        f"Marque : {candidate.get('brand') or 'Non renseignée'}",
        f"RxCUI : {candidate.get('rxcui') or 'Non renseigné'}",
    ]
    return "\n".join(fields)


def build_mode_badge(online: bool, cached: bool = False) -> ft.Control:
    """Build the permanent connectivity badge."""
    label = "Mode Cloud" if online else "Mode Hors-ligne"
    if cached:
        label += " (cache)"
    return ft.Container(
        content=ft.Text(
            label,
            size=13,
            weight=ft.FontWeight.W_600,
            color="#FFFFFF" if online else "#FFFFFF",
        ),
        bgcolor="#2E7D32" if online else "#64748B",
        border_radius=20,
        padding=ft.Padding(left=12, top=7, right=12, bottom=7),
    )


def build_legal_notice() -> ft.Control:
    """Build the mandatory educational-use notice."""
    return ft.Container(
        content=ft.Text(
            _LEGAL_NOTICE,
            size=12,
            color=_MUTED,
            text_align=ft.TextAlign.CENTER,
        ),
        padding=ft.Padding(left=16, top=12, right=16, bottom=14),
    )


def build_mobile_app(page: ft.Page) -> None:
    """Build the responsive app shell and connect it to the existing services."""
    page.title = "MedClash"
    page.bgcolor = _BACKGROUND
    page.padding = 0
    page.theme = ft.Theme(color_scheme_seed=_BLUE)

    gemini_service = GeminiService()
    cloud_ocr_service = CloudOCRService()
    resolver = IngredientResolver(cache_db_path="data/medclash_cache.db")
    store = InteractionStore("data/medclash_local.db")
    explainer = Explainer(gemini_service)
    openfda = OpenFDAService()
    engine = CloudEngine(resolver, store, explainer, openfda=openfda)
    network_checker = NetworkChecker()
    sync_manager = SyncManager(network_checker, engine)
    medication_fields = [
        ft.TextField(label="Medication name", hint_text="e.g. ibuprofen")
    ]
    food_checks = [ft.Checkbox(label=food) for food in FOOD_OPTIONS]
    state: dict[str, Any] = {
        "active_tab": 0,
        "busy": False,
        "message": "",
        "ocr_result": None,
        "ocr_confirmations": [],
        "identity_resolution": None,
        "identity_selections": {},
        "online": True,
        "last_mode": None,
        "result": None,
        "stored_gemini_key": "",
    }

    content = ft.Container(expand=True)
    navigation = ft.NavigationBar(
        selected_index=0,
        bgcolor="#FFFFFF",
        indicator_color=_GREEN,
        destinations=[
            ft.NavigationBarDestination(
                icon=ft.Icons.HOME_OUTLINED,
                selected_icon=ft.Icons.HOME,
                label="Accueil",
            ),
            ft.NavigationBarDestination(
                icon=ft.Icons.FACT_CHECK_OUTLINED,
                selected_icon=ft.Icons.FACT_CHECK,
                label="Résultats",
            ),
            ft.NavigationBarDestination(
                icon=ft.Icons.SETTINGS_OUTLINED,
                selected_icon=ft.Icons.SETTINGS,
                label="Paramètres",
            ),
            ft.NavigationBarDestination(
                icon=ft.Icons.INFO_OUTLINE,
                selected_icon=ft.Icons.INFO,
                label="À propos",
            ),
        ],
    )
    file_picker = ft.FilePicker()
    page.services.append(file_picker)
    clipboard = ft.Clipboard()
    page.services.append(clipboard)
    shared_prefs = ft.SharedPreferences()
    page.services.append(shared_prefs)
    gemini_key_field = ft.TextField(
        label="Clé API Gemini",
        hint_text="Collez votre clé Gemini ici (optionnel)",
        password=True,
        can_reveal_password=True,
    )

    def has_gemini_key() -> bool:
        config_err = getattr(gemini_service, "_configuration_error", None)
        if isinstance(config_err, dict) and config_err.get("code") == "missing_api_key":
            return False
        return True

    async def load_stored_api_key() -> None:
        try:
            stored = await shared_prefs.get("gemini_api_key")
        except Exception:
            stored = None
        if isinstance(stored, str) and stored.strip():
            state["stored_gemini_key"] = stored.strip()
            gemini_key_field.value = stored.strip()
            gemini_service.configure_api_key(stored.strip())
            cloud_ocr_service.configure_api_key(stored.strip())
            render()

    async def save_gemini_key(_: ft.ControlEvent) -> None:
        key_value = (gemini_key_field.value or "").strip()
        try:
            if key_value:
                await shared_prefs.set("gemini_api_key", key_value)
            else:
                await shared_prefs.remove("gemini_api_key")
        except Exception:
            page.show_dialog(ft.SnackBar("Impossible d'enregistrer la clé"))
            return
        state["stored_gemini_key"] = key_value
        gemini_service.configure_api_key(key_value or None)
        cloud_ocr_service.configure_api_key(key_value or None)
        page.show_dialog(
            ft.SnackBar(
                "Clé Gemini enregistrée"
                if key_value
                else "Clé Gemini supprimée"
            )
        )
        render()

    async def clear_gemini_key(_: ft.ControlEvent) -> None:
        gemini_key_field.value = ""
        await save_gemini_key(_)

    def selected_foods() -> list[str]:
        return [
            check.label
            for check in food_checks
            if check.value is True and isinstance(check.label, str)
        ]

    async def copy_text(text: str) -> None:
        try:
            await clipboard.set(text)
        except Exception:
            page.show_dialog(ft.SnackBar("Copie impossible"))
            return
        page.show_dialog(ft.SnackBar("Résultat copié"))

    async def refresh_network_status() -> None:
        state["online"] = await asyncio.to_thread(network_checker.is_online)
        render()

    async def network_monitor() -> None:
        while True:
            await asyncio.sleep(10)
            await refresh_network_status()

    def show_message(message: str) -> None:
        state["message"] = message
        render()

    def update_tab(event: ft.ControlEvent) -> None:
        state["active_tab"] = event.control.selected_index
        state["message"] = ""
        render()

    navigation.on_change = update_tab

    def add_medication(_: ft.ControlEvent | None = None) -> None:
        medication_fields.append(
            ft.TextField(label="Medication name", hint_text="e.g. ibuprofen")
        )
        state["message"] = ""
        render()

    def remove_medication(index: int) -> None:
        if len(medication_fields) > 1:
            medication_fields.pop(index)
        state["message"] = ""
        render()

    def update_identity_selection(index: int, value: str) -> None:
        state["identity_selections"][index] = value
        render()

    def error_result(message: str) -> dict[str, Any]:
        return {
            "status": "error",
            "source": [],
            "medications": [],
            "warnings": [],
            "interaction_analysis": {
                "status": "error",
                "findings": [],
                "unsupported_pairs": [],
                "participants": [],
                "message": message,
                "is_exhaustive": False,
            },
            "errors": [
                {
                    "stage": "input",
                    "code": "unexpected_error",
                    "message": message,
                }
            ],
            "requires_user_confirmation": True,
            "is_exhaustive": False,
        }

    async def check_interactions(_: ft.ControlEvent) -> None:
        medication_names = [
            field.value.strip()
            for field in medication_fields
            if isinstance(field.value, str) and field.value.strip()
        ]
        if len(medication_names) != len(medication_fields):
            show_message("Enter a name for every medication before continuing.")
            return

        state["busy"] = True
        state["message"] = ""
        state["result"] = None
        render()
        await refresh_network_status()
        try:
            result = await asyncio.to_thread(
                _resolve_medications_for_ui,
                resolver,
                medication_names,
            )
        except (OSError, RuntimeError, TypeError, ValueError):
            result = error_result(
                "The RxNorm candidates could not be loaded. Please try again."
            )
        if result.get("status") == "error":
            state["result"] = result
            state["active_tab"] = 1
            state["identity_resolution"] = None
        else:
            state["identity_resolution"] = {
                "kind": "direct",
                "medications": result.get("medications", []),
            }
            state["identity_selections"] = {}
            state["message"] = (
                "Select one RxNorm correspondence for every medication. "
                "No analysis has started."
            )
        state["busy"] = False
        render()

    async def upload_prescription(_: ft.ControlEvent) -> None:
        try:
            selected_files = await file_picker.pick_files(
                dialog_title="Select a prescription image",
                file_type=ft.FilePickerFileType.IMAGE,
                allow_multiple=False,
            )
        except (OSError, RuntimeError, ValueError):
            show_message("The prescription image could not be selected.")
            return
        if not selected_files:
            return

        selected_file = selected_files[0]
        if (
            not selected_file.path
            or Path(selected_file.name).suffix.casefold()
            not in _SUPPORTED_IMAGE_EXTENSIONS
        ):
            show_message(
                "Choose a local JPG, PNG, or WebP image to use prescription reading."
            )
            return

        state["ocr_result"] = None
        state["ocr_confirmations"] = []
        state["busy"] = True
        state["message"] = ""
        render()
        try:
            ocr_result = await asyncio.to_thread(
                cloud_ocr_service.analyze_prescription,
                selected_file.path,
            )
            preflight = ocr_result
        except (OSError, RuntimeError, TypeError, ValueError):
            state["result"] = error_result(
                "Prescription reading could not be completed. Please try again."
            )
            state["active_tab"] = 1
        else:
            extracted = ocr_result.get("medications") if isinstance(ocr_result, Mapping) else None
            has_duplicate_error = False
            if (
                ocr_result.get("status") == "error"
                or not isinstance(extracted, list)
                or not extracted
                or has_duplicate_error
            ):
                state["result"] = preflight
                state["active_tab"] = 1
            else:
                state["ocr_result"] = ocr_result
                state["ocr_confirmations"] = [
                    {
                        "ocr_name": item.get("name", ""),
                        "name": ft.TextField(
                            label="Confirm medication name",
                            value=item.get("name", ""),
                        ),
                        "dosage": ft.TextField(
                            label="Dosage",
                            value=item.get("dosage") or "",
                            hint_text="Leave blank if none is visible",
                        ),
                        "identity_confirmed": ft.Checkbox(
                            label="I verified this medication name"
                        ),
                        "dosage_confirmed": ft.Checkbox(
                            label="I verified the dosage (or none is visible)"
                        ),
                    }
                    for item in extracted
                    if isinstance(item, dict)
                ]
                state["message"] = ""
        state["busy"] = False
        render()

    async def analyze_confirmed_prescription(_: ft.ControlEvent) -> None:
        ocr_result = state["ocr_result"]
        if not isinstance(ocr_result, dict):
            show_message("Upload a prescription before confirming medications.")
            return

        confirmations: list[dict[str, Any]] = []
        for item in state["ocr_confirmations"]:
            name = item["name"].value.strip()
            if (
                item["identity_confirmed"].value is True
                and item["dosage_confirmed"].value is True
            ):
                if not name:
                    show_message("A confirmed medication name cannot be empty.")
                    return
                dosage = item["dosage"].value.strip()
                confirmations.append(
                    {
                        "ocr_name": item["ocr_name"],
                        "name": name,
                        "identity_confirmed": True,
                        "dosage_confirmed": True,
                        "dosage": dosage or None,
                    }
                )
        if len(confirmations) != len(state["ocr_confirmations"]):
            show_message(
                "Confirm the name and dosage of every extracted medication "
                "before continuing."
            )
            return

        resolution = state["identity_resolution"]
        if not isinstance(resolution, dict) or resolution.get("kind") != "ocr":
            state["busy"] = True
            state["message"] = ""
            render()
            try:
                preflight = await asyncio.to_thread(
                    _resolve_medications_for_ui,
                    resolver,
                    [item["name"] for item in confirmations],
                )
            except (OSError, RuntimeError, TypeError, ValueError):
                preflight = error_result(
                    "The RxNorm candidates could not be loaded. Please try again."
                )
            state["busy"] = False
            if preflight.get("status") == "error":
                state["result"] = preflight
                state["active_tab"] = 1
            else:
                state["identity_resolution"] = {
                    "kind": "ocr",
                    "medications": preflight.get("medications", []),
                    "confirmations": confirmations,
                }
                state["identity_selections"] = {}
                state["message"] = (
                    "Select one RxNorm correspondence for every medication."
                )
            render()
            return

        await confirm_identity_selection()

    async def confirm_identity_selection(_: ft.ControlEvent | None = None) -> None:
        resolution = state["identity_resolution"]
        if not isinstance(resolution, dict):
            show_message("Load RxNorm correspondences before confirming a selection.")
            return

        records, missing_selection = _confirmed_identity_records(
            resolution.get("medications", []),
            state["identity_selections"],
        )
        if missing_selection:
            show_message(
                "Select one suitable RxNorm correspondence for every medication. "
                "If none is suitable, choose 'None of these correspondences'."
            )
            return

        state["busy"] = True
        state["message"] = ""
        render()
        await refresh_network_status()
        try:
            result = await asyncio.to_thread(
                sync_manager.analyze,
                [record["original_name"] for record in records],
                confirmed_identities=records,
                foods=selected_foods(),
            )
        except (OSError, RuntimeError, TypeError, ValueError):
            result = error_result(
                "The confirmed RxNorm identities could not be analyzed. "
                "Please try again."
            )
        state["result"] = result
        state["last_mode"] = result.get("mode")
        state["busy"] = False
        state["active_tab"] = 1
        render()

    def modify_identity_selection(_: ft.ControlEvent) -> None:
        state["active_tab"] = 0
        state["message"] = "Modify your RxNorm selection, then confirm it again."
        render()

    def message_control() -> ft.Control:
        message = state["message"]
        if not message:
            return ft.Container()
        return ft.Container(
            content=ft.Text(message, color=_BLUE_DARK, size=14),
            bgcolor=_GREEN,
            border_radius=12,
            padding=14,
        )

    def results_page() -> ft.Control:
        result = state["result"]
        if result is None:
            return ft.Column(
                controls=[
                    ft.Text(
                        "Results",
                        size=24,
                        weight=ft.FontWeight.W_700,
                        color=_TEXT,
                    ),
                    ft.Container(
                        content=ft.Text(
                            "Your medication check will appear here.",
                            color=_MUTED,
                        ),
                        bgcolor="#FFFFFF",
                        border_radius=14,
                        padding=18,
                    ),
                    ft.Button(
                        content="Back to Home",
                        icon=ft.Icons.HOME_OUTLINED,
                        color=_BLUE,
                        bgcolor=_GREEN,
                        height=50,
                        on_click=lambda _: switch_tab(0),
                    ),
                ],
                spacing=14,
                expand=True,
            )
        controls = [
            build_results_view(
                result,
                engine_label="Cloud Engine",
                foods=selected_foods(),
                on_copy=copy_text,
            ),
        ]
        if state["identity_resolution"] is not None:
            controls.append(
                ft.Button(
                    content="Modify RxNorm selection",
                    icon=ft.Icons.EDIT_OUTLINED,
                    color=_BLUE,
                    bgcolor=_GREEN,
                    height=50,
                    on_click=modify_identity_selection,
                )
            )
        return ft.Column(controls=controls, spacing=12, expand=True)

    def settings_page() -> ft.Control:
        gemini_active = has_gemini_key()
        status_text = (
            "Explications Gemini activées"
            if gemini_active
            else "Explications Gemini désactivées"
        )
        status_color = "#137333" if gemini_active else "#805B00"
        return ft.Column(
            controls=[
                ft.Text(
                    "Paramètres",
                    size=24,
                    weight=ft.FontWeight.W_700,
                    color=_TEXT,
                ),
                ft.Container(
                    content=ft.Column(
                        controls=[
                            ft.Text(
                                "Clé API Google Gemini",
                                size=18,
                                weight=ft.FontWeight.W_600,
                                color=_TEXT,
                            ),
                            ft.Text(
                                status_text,
                                size=14,
                                weight=ft.FontWeight.W_600,
                                color=status_color,
                            ),
                            ft.Text(
                                "Sans clé Gemini, l'application fonctionne avec "
                                "RxNorm et OpenFDA en utilisant des explications "
                                "prédéfinies.",
                                size=14,
                                color=_MUTED,
                            ),
                            gemini_key_field,
                            ft.Row(
                                controls=[
                                    ft.Button(
                                        content="Enregistrer",
                                        icon=ft.Icons.SAVE_OUTLINED,
                                        bgcolor=_BLUE,
                                        color="#FFFFFF",
                                        on_click=save_gemini_key,
                                    ),
                                    ft.OutlinedButton(
                                        content="Effacer",
                                        icon=ft.Icons.DELETE_OUTLINE,
                                        on_click=clear_gemini_key,
                                    ),
                                ],
                                spacing=10,
                            ),
                        ],
                        spacing=12,
                    ),
                    bgcolor="#FFFFFF",
                    border_radius=16,
                    padding=18,
                ),
            ],
            spacing=16,
            expand=True,
        )

    def about_page() -> ft.Control:
        return ft.Column(
            controls=[
                ft.Text(
                    "About MedClash",
                    size=24,
                    weight=ft.FontWeight.W_700,
                    color=_TEXT,
                ),
                ft.Container(
                    content=ft.Column(
                        controls=[
                            ft.Text(
                                "Medication safety, made clearer.",
                                size=18,
                                weight=ft.FontWeight.W_600,
                                color=_TEXT,
                            ),
                            ft.Text(
                                "MedClash checks medication names against "
                                "available drug references and presents the "
                                "safety information those sources provide.",
                                size=15,
                                color=_MUTED,
                            ),
                            ft.Text(
                                "This tool is informational and does not replace "
                                "advice from a doctor or pharmacist. Available "
                                "data may be incomplete; missing information "
                                "does not prove that there is no interaction.",
                                size=15,
                                color=_BLUE_DARK,
                            ),
                        ],
                        spacing=12,
                    ),
                    bgcolor="#FFFFFF",
                    border_radius=16,
                    padding=18,
                ),
                ft.Button(
                    content="Back to Home",
                    icon=ft.Icons.HOME_OUTLINED,
                    color=_BLUE,
                    bgcolor=_GREEN,
                    height=50,
                    on_click=lambda _: switch_tab(0),
                ),
            ],
            spacing=16,
            expand=True,
        )

    def switch_tab(index: int) -> None:
        state["active_tab"] = index
        navigation.selected_index = index
        state["message"] = ""
        render()

    def render() -> None:
        active_tab = state["active_tab"]
        if active_tab == 0:
            view = build_home_view(
                state=state,
                medication_fields=medication_fields,
                food_checks=food_checks,
                on_add_medication=add_medication,
                on_remove_medication=remove_medication,
                on_check_interactions=check_interactions,
                on_upload_prescription=upload_prescription,
                on_analyze_confirmed_prescription=analyze_confirmed_prescription,
                on_confirm_identity_selection=confirm_identity_selection,
                on_identity_selection_change=update_identity_selection,
                message_control=message_control,
                candidate_label=_candidate_label,
            )
        elif active_tab == 1:
            view = results_page()
        elif active_tab == 2:
            view = settings_page()
        else:
            view = about_page()

        top_badges: list[ft.Control] = [
            build_mode_badge(
                state["online"],
                state["last_mode"] == "cache",
            )
        ]
        if not has_gemini_key():
            top_badges.append(
                ft.Container(
                    content=ft.Text(
                        "Explications Gemini désactivées",
                        size=12,
                        weight=ft.FontWeight.W_600,
                        color="#805B00",
                    ),
                    bgcolor="#FFF4D6",
                    border_radius=999,
                    padding=ft.Padding(left=10, top=6, right=10, bottom=6),
                )
            )

        view = ft.Column(
            controls=[
                ft.Container(
                    content=ft.Row(
                        controls=top_badges,
                        spacing=8,
                        wrap=True,
                    ),
                    padding=ft.Padding(left=16, top=10, right=16, bottom=0),
                ),
                view,
                build_legal_notice(),
            ],
            spacing=8,
            expand=True,
        )
        content.content = ft.ResponsiveRow(
            controls=[
                ft.Container(
                    content=view,
                    col={"xs": 12, "md": 10, "lg": 8},
                )
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            expand=True,
        )
        navigation.selected_index = active_tab
        page.update()

    page.navigation_bar = navigation
    page.add(content)
    render()
    asyncio.create_task(load_stored_api_key())
    asyncio.create_task(refresh_network_status())
    asyncio.create_task(network_monitor())
