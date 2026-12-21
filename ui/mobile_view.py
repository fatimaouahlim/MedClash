"""Mobile-first Flet interface for MedClash."""

import asyncio
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import flet as ft

from models.analysis_models import AnalysisMode, InteractionItem
from services.cloud_engine import CloudEngine
from services.cloud_ocr import CloudOCRService
from services.explainer import Explainer
from services.gemini_service import GeminiService
from services.hybrid_engine import HybridAnalysisResult, HybridEngine
from services.ingredient_resolver import IngredientResolver, ResolverError
from services.interaction_store import InteractionStore
from services.local_ocr import extract_drugs_offline
from services.models import Interaction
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


def _status_pill(label: str, fg: str, bg: str) -> ft.Control:
    """Build a compact status badge pill."""
    return ft.Container(
        content=ft.Text(label, size=12, weight=ft.FontWeight.W_600, color=fg),
        bgcolor=bg,
        border_radius=999,
        padding=ft.Padding(left=10, top=5, right=10, bottom=5),
    )


def build_status_indicators(health: Mapping[str, Any]) -> ft.Control:
    """Build status pills for Network, SQLite, and Cloud services availability."""
    online = bool(health.get("online", False))
    sqlite_ok = bool(health.get("local_db_available", False))
    cloud_ok = bool(health.get("cloud_available", False))
    degraded = bool(health.get("degraded", False))

    net_pill = _status_pill(
        "Réseau : En ligne" if online else "Réseau : Hors-ligne",
        "#137333" if online else "#B42318",
        "#E6F4EA" if online else "#FDECEC",
    )
    sqlite_pill = _status_pill(
        "SQLite : Prête" if sqlite_ok else "SQLite : Indisponible",
        "#137333" if sqlite_ok else "#B42318",
        "#E6F4EA" if sqlite_ok else "#FDECEC",
    )
    if cloud_ok:
        cloud_pill = _status_pill("Cloud : Disponible", "#137333", "#E6F4EA")
    elif degraded:
        cloud_pill = _status_pill("Cloud : Dégradé", "#805B00", "#FFF4D6")
    else:
        cloud_pill = _status_pill("Cloud : Indisponible", "#64748B", "#EEF2F6")

    return ft.Row(controls=[net_pill, sqlite_pill, cloud_pill], spacing=6, wrap=True)


def build_mode_selector(
    selected_mode: AnalysisMode,
    on_select_mode: Callable[[AnalysisMode], None],
    *,
    busy: bool = False,
) -> ft.Control:
    """Build the explicit LOCAL / CLOUD mode selector bar."""
    is_local = selected_mode == "LOCAL"
    mode_desc = (
        "Mode actif : LOCAL (SQLite hors ligne, sans RxNorm/OpenFDA/Gemini)"
        if is_local
        else "Mode actif : CLOUD (RxNorm + OpenFDA + Gemini en ligne)"
    )
    return ft.Container(
        content=ft.Column(
            controls=[
                ft.Row(
                    controls=[
                        ft.Button(
                            content="LOCAL (Hors-ligne)",
                            icon=ft.Icons.STORAGE_OUTLINED,
                            bgcolor=_BLUE if is_local else "#FFFFFF",
                            color="#FFFFFF" if is_local else _TEXT,
                            disabled=busy,
                            expand=True,
                            on_click=lambda _: on_select_mode("LOCAL"),
                        ),
                        ft.Button(
                            content="CLOUD (En ligne)",
                            icon=ft.Icons.CLOUD_OUTLINED,
                            bgcolor=_BLUE if not is_local else "#FFFFFF",
                            color="#FFFFFF" if not is_local else _TEXT,
                            disabled=busy,
                            expand=True,
                            on_click=lambda _: on_select_mode("CLOUD"),
                        ),
                    ],
                    spacing=8,
                ),
                ft.Text(mode_desc, size=12, weight=ft.FontWeight.W_600, color=_BLUE_DARK),
            ],
            spacing=6,
        ),
        bgcolor="#FFFFFF",
        border_radius=12,
        padding=10,
    )


_SEVERITY_STYLES: dict[str, tuple[str, str, str]] = {
    "RED": ("#B42318", "#FDECEC", "ROUGE — Risque majeur"),
    "YELLOW": ("#805B00", "#FFF4D6", "JAUNE — Précaution"),
    "GREEN": ("#137333", "#E6F4EA", "VERT — Risque faible"),
    "UNKNOWN": ("#475569", "#EEF2F6", "INCONNU — Non vérifié"),
}


def format_hybrid_results_as_text(
    result: HybridAnalysisResult,
    foods: list[str] | None = None,
) -> str:
    """Format a ``HybridAnalysisResult`` into readable plain text for clipboard copy."""
    timestamp = datetime.now().astimezone().strftime("%d/%m/%Y à %H:%M")
    lines = [
        f"MedClash - Résultat de l'analyse ({result.mode}) - {timestamp}",
        f"Médicaments reconnus : {', '.join(result.normalized_drugs) or 'Aucun'}",
        f"Médicaments non reconnus : {', '.join(result.unknown_drugs) or 'Aucun'}",
        f"Aliments : {', '.join(foods) if foods else 'Aucun aliment sélectionné'}",
        "",
    ]
    if result.fallback_used and result.fallback_notice:
        lines.append(f"[Mode Local explicite] {result.fallback_notice}")
        lines.append("")
    if not result.ok and result.error_message:
        lines.append(f"Erreur ({result.error_code or 'ERREUR'}) : {result.error_message}")
        lines.append("")
    for item in result.interactions:
        if isinstance(item, Interaction):
            lines.append(f"- [{item.severity}] {item.title} (Source : {item.source})")
            lines.append(f"  {item.explanation_fr}")
            if item.original_excerpt:
                lines.append(f"  Extrait OpenFDA : {item.original_excerpt}")
            for q in item.pharmacist_questions:
                lines.append(f"  Question pharmacien : {q}")
        elif isinstance(item, InteractionItem):
            lines.append(f"- [{item.severity}] {item.pair} (Source : {item.source})")
            lines.append(f"  {item.summary}")
            if item.mechanism:
                lines.append(f"  Mécanisme : {item.mechanism}")
            if item.openfda_excerpt:
                lines.append(f"  Extrait OpenFDA : {item.openfda_excerpt}")
            if item.pharmacist_question:
                lines.append(f"  Question pharmacien : {item.pharmacist_question}")
        lines.append("")
    if result.notice:
        lines.append(f"Note : {result.notice}")
        lines.append("")
    lines.append(_LEGAL_NOTICE)
    return "\n".join(lines)


def build_hybrid_results_view(
    result: HybridAnalysisResult,
    *,
    foods: list[str] | None = None,
    on_copy: Any | None = None,
    on_switch_to_local: Callable[[], None] | None = None,
) -> ft.Control:
    """Render a ``HybridAnalysisResult`` preserving Local ``InteractionItem`` and Cloud ``Interaction`` details."""
    controls: list[ft.Control] = []

    header_row = [
        ft.Column(
            controls=[
                ft.Text("Résultats de l'analyse", size=22, weight=ft.FontWeight.W_700, color=_TEXT),
                ft.Text(
                    f"Moteur utilisé : {result.mode} | Statut : {'Succès' if result.ok else 'Erreur'}",
                    size=13,
                    weight=ft.FontWeight.W_600,
                    color=_BLUE_DARK,
                ),
            ],
            spacing=2,
            expand=True,
        ),
    ]
    if on_copy is not None:
        text_payload = format_hybrid_results_as_text(result, foods=foods)
        header_row.append(
            ft.IconButton(
                icon=ft.Icons.COPY_ALL_OUTLINED,
                tooltip="Copier le résultat",
                on_click=lambda _: on_copy(text_payload),
            )
        )
    controls.append(
        ft.Container(
            content=ft.Row(controls=header_row, alignment=ft.MainAxisAlignment.SPACE_BETWEEN),
            bgcolor="#FFFFFF",
            border_radius=14,
            padding=14,
        )
    )

    if result.fallback_used and result.fallback_notice:
        controls.append(
            ft.Container(
                content=ft.Text(result.fallback_notice, size=13, color="#805B00"),
                bgcolor="#FFF4D6",
                border_radius=12,
                padding=12,
            )
        )

    if not result.ok:
        err_controls: list[ft.Control] = [
            ft.Text(
                f"Analyse impossible ({result.error_code or 'ERREUR'})",
                size=16,
                weight=ft.FontWeight.W_700,
                color="#B42318",
            ),
            ft.Text(
                result.error_message or "Une erreur est survenue lors de l'analyse.",
                size=14,
                color=_TEXT,
            ),
        ]
        if result.mode == "CLOUD" and on_switch_to_local is not None:
            err_controls.append(
                ft.Button(
                    content="Passer en mode LOCAL (hors ligne)",
                    icon=ft.Icons.STORAGE_OUTLINED,
                    bgcolor=_BLUE,
                    color="#FFFFFF",
                    on_click=lambda _: on_switch_to_local(),
                )
            )
        controls.append(
            ft.Container(
                content=ft.Column(controls=err_controls, spacing=10),
                bgcolor="#FDECEC",
                border_radius=14,
                padding=14,
            )
        )

    med_lines: list[ft.Control] = [
        ft.Text("Substances analysées", size=16, weight=ft.FontWeight.W_600, color=_TEXT),
        ft.Text(
            "Reconnues : " + (", ".join(result.normalized_drugs) if result.normalized_drugs else "Aucune"),
            size=14,
            color=_TEXT,
        ),
    ]
    if result.rxnorm_ids:
        rx_text = ", ".join(f"{k} (RxCUI {v})" for k, v in result.rxnorm_ids.items())
        med_lines.append(ft.Text(f"Identifiants RxNorm : {rx_text}", size=12, color=_MUTED))
    if result.unknown_drugs:
        med_lines.append(
            ft.Text(
                "Non reconnues (non vérifiées) : " + ", ".join(result.unknown_drugs),
                size=13,
                weight=ft.FontWeight.W_600,
                color="#B42318",
            )
        )
    controls.append(
        ft.Container(
            content=ft.Column(controls=med_lines, spacing=6),
            bgcolor="#FFFFFF",
            border_radius=14,
            padding=14,
        )
    )

    for item in result.interactions:
        if isinstance(item, Interaction):
            fg, bg, sev_label = _SEVERITY_STYLES.get(item.severity, _SEVERITY_STYLES["UNKNOWN"])
            card_controls: list[ft.Control] = [
                _status_pill(sev_label, fg, bg),
                ft.Text(item.title, size=16, weight=ft.FontWeight.W_700, color=_TEXT),
                ft.Text(item.explanation_fr, size=14, color=_TEXT),
                ft.Text(
                    f"Source : {item.source or 'Non précisée'}"
                    + (" (explication de secours sans Gemini)" if item.degraded else ""),
                    size=12,
                    color=_MUTED,
                ),
            ]
            if item.original_excerpt:
                card_controls.append(
                    ft.Container(
                        content=ft.Text(f"Extrait OpenFDA : {item.original_excerpt}", size=12, color=_TEXT),
                        bgcolor="#F5F8FA",
                        border_radius=8,
                        padding=8,
                    )
                )
            for ev in item.evidence:
                if isinstance(ev, Mapping):
                    ev_src = ev.get("source") or ev.get("section") or "Preuve"
                    ev_txt = ev.get("excerpt") or ev.get("text") or ""
                    if ev_txt:
                        card_controls.append(
                            ft.Text(f"Preuve ({ev_src}) : {ev_txt}", size=12, color=_MUTED)
                        )
            if item.pharmacist_questions:
                card_controls.append(
                    ft.Text(
                        "Questions pour le pharmacien :\n• " + "\n• ".join(item.pharmacist_questions),
                        size=13,
                        color=_BLUE_DARK,
                    )
                )
            controls.append(
                ft.Container(
                    content=ft.Column(controls=card_controls, spacing=6),
                    bgcolor="#FFFFFF",
                    border_radius=14,
                    padding=14,
                )
            )
        elif isinstance(item, InteractionItem):
            fg, bg, sev_label = _SEVERITY_STYLES.get(item.severity, _SEVERITY_STYLES["UNKNOWN"])
            card_controls = [
                _status_pill(sev_label, fg, bg),
                ft.Text(item.pair, size=16, weight=ft.FontWeight.W_700, color=_TEXT),
                ft.Text(item.summary, size=14, color=_TEXT),
                ft.Text(f"Source : {item.source}", size=12, color=_MUTED),
            ]
            if item.mechanism:
                card_controls.append(ft.Text(f"Mécanisme : {item.mechanism}", size=12, color=_MUTED))
            if item.openfda_excerpt:
                card_controls.append(
                    ft.Container(
                        content=ft.Text(f"Extrait OpenFDA (cache) : {item.openfda_excerpt}", size=12, color=_TEXT),
                        bgcolor="#F5F8FA",
                        border_radius=8,
                        padding=8,
                    )
                )
            if item.pharmacist_question:
                card_controls.append(
                    ft.Text(f"Question pour le pharmacien : {item.pharmacist_question}", size=13, color=_BLUE_DARK)
                )
            controls.append(
                ft.Container(
                    content=ft.Column(controls=card_controls, spacing=6),
                    bgcolor="#FFFFFF",
                    border_radius=14,
                    padding=14,
                )
            )

    notice_text = result.notice or (
        "Vérification non exhaustive : l'absence de données ne garantit pas l'absence d'interaction."
    )
    controls.append(
        ft.Container(
            content=ft.Text(notice_text, size=13, color=_BLUE_DARK),
            bgcolor="#E8F3F7",
            border_radius=12,
            padding=12,
        )
    )

    return ft.Column(controls=controls, spacing=12, scroll=ft.ScrollMode.AUTO, expand=True)


def build_mobile_app(page: ft.Page) -> None:
    """Build the responsive app shell and connect it to the existing services."""
    page.title = "MedClash"
    page.bgcolor = _BACKGROUND
    page.padding = 0
    page.theme = ft.Theme(color_scheme_seed=_BLUE)

    gemini_service = GeminiService()
    cloud_ocr_service = CloudOCRService()
    resolver = IngredientResolver(cache_db_path="data/medclash_cache.db")
    store: InteractionStore | None = None
    explainer = Explainer(gemini_service)
    openfda = OpenFDAService()
    network_checker = NetworkChecker()
    engine = CloudEngine(
        resolver,
        store,
        explainer,
        openfda=openfda,
        network_checker=network_checker,
    )
    hybrid_engine = HybridEngine(
        cloud_engine=engine,
        network_checker=network_checker,
    )
    sync_manager = SyncManager(network_checker, engine)
    medication_fields = [
        ft.TextField(label="Medication name", hint_text="e.g. ibuprofen")
    ]
    food_checks = [ft.Checkbox(label=food) for food in FOOD_OPTIONS]
    state: dict[str, Any] = {
        "active_tab": 0,
        "selected_mode": "CLOUD",
        "busy": False,
        "message": "",
        "ocr_result": None,
        "ocr_confirmations": [],
        "identity_resolution": None,
        "identity_selections": {},
        "online": True,
        "health": {
            "online": True,
            "cloud_available": False,
            "degraded": False,
            "local_db_available": True,
            "services": {},
            "error": None,
        },
        "last_mode": None,
        "result": None,
        "hybrid_result": None,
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
            engine.config.GEMINI_API_KEY = stored.strip()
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
        engine.config.GEMINI_API_KEY = key_value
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
        health = await asyncio.to_thread(hybrid_engine.health_check)
        state["health"] = health
        state["online"] = bool(health.get("online", False))
        render()

    def select_mode(mode: AnalysisMode) -> None:
        state["selected_mode"] = mode
        state["message"] = ""
        state["identity_resolution"] = None
        render()

    def switch_to_local_mode() -> None:
        state["selected_mode"] = "LOCAL"
        state["active_tab"] = 0
        state["identity_resolution"] = None
        state["message"] = (
            "Mode LOCAL sélectionné. Cliquez sur « Check Interactions » "
            "pour analyser hors ligne avec la base SQLite."
        )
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

        mode: AnalysisMode = state["selected_mode"]
        state["busy"] = True
        state["message"] = ""
        state["result"] = None
        state["hybrid_result"] = None
        state["identity_resolution"] = None
        render()
        if mode == "CLOUD":
            await refresh_network_status()

        foods_arg = (
            [food.lower() for food in selected_foods()]
            if mode == "LOCAL"
            else selected_foods()
        )
        hybrid_result = await asyncio.to_thread(
            hybrid_engine.analyze,
            medication_names,
            foods=foods_arg,
            mode=mode,
        )
        state["hybrid_result"] = hybrid_result
        state["last_mode"] = hybrid_result.mode
        state["busy"] = False
        state["active_tab"] = 1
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

        mode: AnalysisMode = state["selected_mode"]
        if mode == "LOCAL":
            try:
                detected_names = await asyncio.to_thread(
                    extract_drugs_offline,
                    selected_file.path,
                )
            except (OSError, RuntimeError, TypeError, ValueError):
                detected_names = []
            if not detected_names:
                state["message"] = (
                    "Aucun médicament détecté hors ligne sur cette image. "
                    "Saisissez-les manuellement ou passez en mode CLOUD."
                )
            else:
                state["ocr_result"] = {
                    "mode": "LOCAL",
                    "medications": [
                        {"name": name, "dosage": ""} for name in detected_names
                    ],
                }
                state["ocr_confirmations"] = [
                    {
                        "ocr_name": name,
                        "name": ft.TextField(
                            label="Confirm medication name",
                            value=name,
                        ),
                        "dosage": ft.TextField(
                            label="Dosage",
                            value="",
                            hint_text="Leave blank if none is visible",
                        ),
                        "identity_confirmed": ft.Checkbox(
                            label="I verified this medication name"
                        ),
                        "dosage_confirmed": ft.Checkbox(
                            label="I verified the dosage (or none is visible)"
                        ),
                    }
                    for name in detected_names
                ]
            state["busy"] = False
            render()
            return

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

        mode: AnalysisMode = state["selected_mode"]
        state["busy"] = True
        state["message"] = ""
        state["result"] = None
        state["hybrid_result"] = None
        render()
        if mode == "CLOUD":
            await refresh_network_status()

        foods_arg = (
            [food.lower() for food in selected_foods()]
            if mode == "LOCAL"
            else selected_foods()
        )
        hybrid_result = await asyncio.to_thread(
            hybrid_engine.analyze,
            [item["name"] for item in confirmations],
            foods=foods_arg,
            mode=mode,
            source_type="prescription_scan",
        )
        state["hybrid_result"] = hybrid_result
        state["last_mode"] = hybrid_result.mode
        state["busy"] = False
        state["active_tab"] = 1
        render()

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
        hybrid_result = state["hybrid_result"]
        if hybrid_result is not None:
            return build_hybrid_results_view(
                hybrid_result,
                foods=selected_foods(),
                on_copy=copy_text,
                on_switch_to_local=switch_to_local_mode,
            )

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
                    content=ft.Column(
                        controls=[
                            ft.Row(
                                controls=top_badges,
                                spacing=8,
                                wrap=True,
                            ),
                            build_status_indicators(state["health"]),
                            build_mode_selector(
                                state["selected_mode"],
                                select_mode,
                                busy=state["busy"],
                            ),
                        ],
                        spacing=8,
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
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        asyncio.create_task(load_stored_api_key())
        asyncio.create_task(refresh_network_status())
        asyncio.create_task(network_monitor())
