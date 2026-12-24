"""Mobile-first Flet interface for MedClash."""

import asyncio
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import flet as ft

from models.analysis_models import AnalysisMode, HybridInteraction, InteractionItem
from services.hybrid_engine import HybridAnalysisResult, HybridEngine
from services.ingredient_resolver import IngredientResolver, ResolverError
from services.models import Interaction
from services.network_checker import NetworkChecker
from services.ocr_provider import (
    AndroidMLKitOCRProvider,
    OCRMedicationCandidate,
    OCRResult,
    create_android_mlkit_service,
    get_ocr_provider,
    is_android_platform,
)
from services.remote_cloud_client import RemoteCloudClient
from services.sync_manager import SyncManager
from ui.home_view import build_home_view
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
        content=ft.Text(label, size=11, weight=ft.FontWeight.W_600, color=fg),
        bgcolor=bg,
        border_radius=999,
        padding=ft.Padding(left=8, top=3, right=8, bottom=3),
    )


def build_status_indicators(health: Mapping[str, Any]) -> ft.Control:
    """Build compact status pills for Network, SQLite, and Cloud services."""
    online = bool(health.get("online", False))
    sqlite_ok = bool(health.get("local_db_available", False))
    cloud_ok = bool(health.get("cloud_available", False))
    degraded = bool(health.get("degraded", False))

    net_pill = _status_pill(
        "Réseau : En ligne" if online else "Réseau : Hors ligne",
        "#137333" if online else "#B42318",
        "#E6F4EA" if online else "#FDECEC",
    )
    sqlite_pill = _status_pill(
        "Base locale : Prête" if sqlite_ok else "Base locale : Indisponible",
        "#137333" if sqlite_ok else "#B42318",
        "#E6F4EA" if sqlite_ok else "#FDECEC",
    )
    if cloud_ok:
        cloud_pill = _status_pill("Cloud : Disponible", "#137333", "#E6F4EA")
    elif degraded:
        cloud_pill = _status_pill("Cloud : Dégradé", "#805B00", "#FFF4D6")
    else:
        cloud_pill = _status_pill("Cloud : Indisponible", "#475569", "#E2E8F0")

    return ft.Row(controls=[net_pill, sqlite_pill, cloud_pill], spacing=6, run_spacing=6, wrap=True)


def build_mode_selector(
    selected_mode: AnalysisMode,
    on_select_mode: Callable[[AnalysisMode], None],
    *,
    busy: bool = False,
) -> ft.Control:
    """Build the explicit LOCAL / CLOUD mode selector bar."""
    is_local = selected_mode == "LOCAL"
    mode_desc = (
        "Mode LOCAL : analyse hors ligne avec la base SQLite."
        if is_local
        else "Mode CLOUD : analyse en ligne via RxNorm, OpenFDA et Gemini."
    )
    return ft.Container(
        content=ft.Column(
            controls=[
                ft.Row(
                    controls=[
                        ft.Button(
                            content="LOCAL (Hors ligne)",
                            icon=ft.Icons.STORAGE_OUTLINED,
                            bgcolor=_BLUE if is_local else "#F1F5F9",
                            color="#FFFFFF" if is_local else _TEXT,
                            height=42,
                            style=ft.ButtonStyle(
                                shape=ft.RoundedRectangleBorder(radius=10),
                                side=None if is_local else ft.BorderSide(1, "#CBD5E1"),
                            ),
                            disabled=busy,
                            expand=True,
                            on_click=lambda _: on_select_mode("LOCAL"),
                        ),
                        ft.Button(
                            content="CLOUD (En ligne)",
                            icon=ft.Icons.CLOUD_OUTLINED,
                            bgcolor=_BLUE if not is_local else "#F1F5F9",
                            color="#FFFFFF" if not is_local else _TEXT,
                            height=42,
                            style=ft.ButtonStyle(
                                shape=ft.RoundedRectangleBorder(radius=10),
                                side=None if not is_local else ft.BorderSide(1, "#CBD5E1"),
                            ),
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
            tight=True,
        ),
        bgcolor="#FFFFFF",
        border=ft.Border.all(1, "#DCE6EC"),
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
        f"MedClash - Résultat de l'analyse ({result.engine_used or result.mode}) - {timestamp}",
        f"Gravité globale : {result.overall_severity or 'UNKNOWN'}",
        f"Médicaments reconnus : {', '.join(result.medications) or 'Aucun'}",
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
    for item in result.standardized_interactions:
        display_title = item.title or (
            f"{item.drug_a} + {item.drug_b}" if item.drug_b else item.drug_a
        )
        lines.append(f"- [{item.severity}] {display_title} (Source : {item.source or 'Non précisée'} | Moteur : {item.engine})")
        lines.append(f"  {item.description}")
        if item.mechanism:
            lines.append(f"  Mécanisme : {item.mechanism}")
        if item.original_excerpt:
            lines.append(f"  Extrait OpenFDA : {item.original_excerpt}")
        for q in item.pharmacist_questions:
            lines.append(f"  Question pharmacien : {q}")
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

    for item in result.standardized_interactions:
        fg, bg, sev_label = _SEVERITY_STYLES.get(item.severity, _SEVERITY_STYLES["UNKNOWN"])
        display_title = item.title or (
            f"{item.drug_a} + {item.drug_b}" if item.drug_b else item.drug_a
        )
        source_line = f"Source : {item.source or 'Non précisée'} ({item.engine})"
        if item.degraded:
            source_line += " — explication de secours sans Gemini"
        card_controls: list[ft.Control] = [
            _status_pill(sev_label, fg, bg),
            ft.Text(display_title, size=16, weight=ft.FontWeight.W_700, color=_TEXT),
            ft.Text(item.description, size=14, color=_TEXT),
            ft.Text(source_line, size=12, color=_MUTED),
        ]
        if item.mechanism:
            card_controls.append(ft.Text(f"Mécanisme : {item.mechanism}", size=12, color=_MUTED))
        if item.confidence is not None:
            card_controls.append(
                ft.Text(f"Confiance : {round(item.confidence * 100)}%", size=12, color=_MUTED)
            )
        if item.original_excerpt:
            excerpt_prefix = "Extrait OpenFDA (cache) : " if item.engine == "LOCAL" else "Extrait OpenFDA : "
            card_controls.append(
                ft.Container(
                    content=ft.Text(f"{excerpt_prefix}{item.original_excerpt}", size=12, color=_TEXT),
                    bgcolor="#F5F8FA",
                    border_radius=8,
                    padding=8,
                )
            )
        for ev in item.evidence:
            if isinstance(ev, Mapping):
                ev_src = ev.get("source") or ev.get("section") or "Preuve"
                ev_txt = ev.get("excerpt") or ev.get("text") or ""
                if ev_txt and ev_txt != item.original_excerpt:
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

    is_android = is_android_platform(page)
    mlkit_service = create_android_mlkit_service() if is_android else None
    if mlkit_service is not None:
        page.services.append(mlkit_service)
    ocr_provider = get_ocr_provider(page=page)
    network_checker = NetworkChecker()
    remote_cloud_client = RemoteCloudClient()
    hybrid_engine = HybridEngine(
        remote_cloud_client=remote_cloud_client,
        network_checker=network_checker,
        use_remote_only=is_android or True,
    )
    resolver = (
        None
        if is_android
        else IngredientResolver(cache_db_path="data/medclash_cache.db")
    )
    sync_manager = (
        SyncManager(network_checker, hybrid_engine.cloud_engine)
        if hybrid_engine.cloud_engine is not None
        else None
    )
    state: dict[str, Any] = {
        "active_tab": 0,
        "selected_mode": "CLOUD",
        "busy": False,
        "message": "",
        "medications": [],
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
        "show_add_options": False,
    }
    medication_input = ft.TextField(
        hint_text="Nom du médicament",
        expand=True,
        border_radius=10,
        bgcolor="#F8FAFC",
        text_size=14,
    )

    content = ft.Container(expand=True)
    navigation = ft.NavigationBar(
        selected_index=0,
        bgcolor="#FFFFFF",
        indicator_color="#D8EEF2",
        indicator_shape=ft.RoundedRectangleBorder(radius=12),
        label_behavior=ft.NavigationBarLabelBehavior.ALWAYS_SHOW,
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

    def selected_foods() -> list[str]:
        return []

    async def copy_text(text: str) -> None:
        try:
            await clipboard.set(text)
        except Exception:
            page.show_dialog(ft.SnackBar("Copie impossible"))
            return
        page.show_dialog(ft.SnackBar("Résultat copié"))

    status_bar_container = ft.Container(
        content=build_status_indicators(state["health"])
    )

    async def refresh_network_status(*, full_render: bool = False) -> None:
        health = await asyncio.to_thread(hybrid_engine.health_check)
        state["health"] = health
        state["online"] = bool(health.get("online", False))
        status_bar_container.content = build_status_indicators(health)
        if full_render:
            render()
            return
        try:
            status_bar_container.update()
        except Exception:
            pass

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
            "Mode LOCAL sélectionné. Appuyez sur « Vérifier les interactions » "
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
        raw = (medication_input.value or "").strip()
        if not raw:
            show_message("Saisissez un nom de médicament avant d'ajouter.")
            return
        existing_lower = {m.casefold() for m in state["medications"]}
        if raw.casefold() not in existing_lower:
            state["medications"].append(raw)
        medication_input.value = ""
        state["message"] = ""
        render()

    def on_medication_input_change(_: ft.ControlEvent) -> None:
        """Update only the analyze button availability without rebuilding the screen."""
        analyze_button = state.get("_analyze_button")
        if not isinstance(analyze_button, ft.Button):
            return
        has_meds = len(state["medications"]) > 0 or bool(
            isinstance(medication_input.value, str) and medication_input.value.strip()
        )
        should_disable = (not has_meds) or bool(state["busy"])
        if analyze_button.disabled != should_disable:
            analyze_button.disabled = should_disable
            analyze_button.bgcolor = "#94A3B8" if should_disable else _BLUE
            try:
                analyze_button.update()
            except Exception:
                pass

    medication_input.on_change = on_medication_input_change
    medication_input.on_submit = add_medication

    def remove_medication(index: int) -> None:
        if 0 <= index < len(state["medications"]):
            state["medications"].pop(index)
        state["message"] = ""
        render()

    def toggle_add_options(_: ft.ControlEvent) -> None:
        state["show_add_options"] = not bool(state["show_add_options"])
        render()

    def remove_ocr_confirmation(index: int) -> None:
        confirmations = state["ocr_confirmations"]
        if 0 <= index < len(confirmations):
            confirmations.pop(index)
        if not confirmations:
            state["ocr_result"] = None
        state["message"] = ""
        render()

    async def add_ocr_medication(_: ft.ControlEvent) -> None:
        await capture_prescription(_)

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
        pending = (medication_input.value or "").strip()
        if pending:
            existing_lower = {m.casefold() for m in state["medications"]}
            if pending.casefold() not in existing_lower:
                state["medications"].append(pending)
            medication_input.value = ""

        medication_names = list(state["medications"])
        if not medication_names:
            show_message("Ajoutez au moins un médicament avant de lancer l'analyse.")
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

        hybrid_result = await asyncio.to_thread(
            hybrid_engine.analyze,
            medication_names,
            foods=selected_foods(),
            mode=mode,
        )
        state["hybrid_result"] = hybrid_result
        state["last_mode"] = hybrid_result.mode
        state["busy"] = False
        state["active_tab"] = 1
        render()

    async def _run_ocr_on_image(image_path: str, *, cleanup_temp: bool = False) -> None:
        state["busy"] = True
        state["message"] = ""
        render()

        if mlkit_service is not None and isinstance(ocr_provider, AndroidMLKitOCRProvider):
            try:
                response = await mlkit_service.recognize_text(image_path)
            except Exception as exc:
                response = {
                    "ok": False,
                    "error_code": type(exc).__name__,
                    "error_message": f"Erreur OCR native ({type(exc).__name__}) : {exc}",
                }
            if not isinstance(response, dict) or not response.get("ok"):
                ocr_res = OCRResult(
                    ok=False,
                    provider=ocr_provider.name,
                    error_code=str((response or {}).get("error_code") or "OCR_ERROR"),
                    error_message=str(
                        (response or {}).get("error_message")
                        or "Impossible de lire le texte sur cette image."
                    ),
                )
            else:
                ocr_res = ocr_provider.build_result_from_text(
                    str(response.get("text") or ""),
                    image_path=image_path,
                    cleanup_temp=cleanup_temp,
                )
        else:
            ocr_res = await asyncio.to_thread(
                ocr_provider.recognize_medications,
                image_path,
                cleanup_temp=cleanup_temp,
            )
        if not ocr_res.ok:
            state["message"] = ocr_res.error_message or (
                "La lecture OCR de l'image a échoué. Saisissez les médicaments manuellement."
            )
            state["busy"] = False
            render()
            return

        if not ocr_res.medications:
            ocr_res.medications = [
                OCRMedicationCandidate(
                    name="",
                    dosage=None,
                    raw_text=ocr_res.raw_text,
                    confidence=None,
                    source=ocr_res.provider,
                )
            ]

        previous = state.get("ocr_result") if isinstance(state.get("ocr_result"), dict) else {}
        previous_raw = str(previous.get("raw_text") or "").strip()
        combined_raw = "\n".join(part for part in (previous_raw, ocr_res.raw_text.strip()) if part)
        state["ocr_result"] = {
            "mode": state["selected_mode"],
            "provider": ocr_res.provider,
            "raw_text": combined_raw,
        }
        state["ocr_confirmations"].extend(
            {
                "ocr_name": item.name,
                "name": ft.TextField(
                    label="Confirmer le nom du médicament",
                    value=item.name,
                ),
                "dosage": ft.TextField(
                    label="Dosage",
                    value=item.dosage or "",
                    hint_text="Laissez vide si absent",
                ),
                "identity_confirmed": ft.Checkbox(
                    label="J'ai vérifié ce nom de médicament"
                ),
                "dosage_confirmed": ft.Checkbox(
                    label="J'ai vérifié le dosage (ou aucun visible)"
                ),
            }
            for item in ocr_res.medications
        )
        state["message"] = (
            "Une entrée créée pour cette photo. Vérifiez et confirmez chaque entrée "
            "avant de lancer l'analyse."
        )
        state["busy"] = False
        render()

    async def capture_prescription(_: ft.ControlEvent) -> None:
        if mlkit_service is not None and isinstance(ocr_provider, AndroidMLKitOCRProvider):
            try:
                cap = await mlkit_service.capture_image()
            except Exception as exc:
                show_message(
                    f"Erreur caméra native ({type(exc).__name__}) : {exc}"
                )
                return
            if not isinstance(cap, dict) or not cap.get("ok") or not cap.get("path"):
                err_code = str((cap or {}).get("error_code") or "")
                if err_code == "CAMERA_CANCELLED":
                    return
                if err_code == "CAMERA_PERMISSION_DENIED":
                    show_message(
                        "Permission caméra refusée. Autorisez l'accès caméra dans "
                        "les paramètres Android pour scanner un médicament."
                    )
                    return
                show_message(
                    str(
                        (cap or {}).get("error_message")
                        or "Capture photo indisponible. Utilisez « Importer une ordonnance »."
                    )
                )
                return
            await _run_ocr_on_image(str(cap["path"]), cleanup_temp=True)
            return

        if isinstance(ocr_provider, AndroidMLKitOCRProvider):
            cap = await asyncio.to_thread(ocr_provider.capture_image)
            if not cap.get("ok") or not cap.get("path"):
                show_message(
                    str(
                        cap.get("error_message")
                        or "Capture photo indisponible (extension caméra non intégrée à cet APK). "
                        "Utilisez « Importer une ordonnance »."
                    )
                )
                return
            await _run_ocr_on_image(str(cap["path"]), cleanup_temp=True)
            return
        show_message(
            "La caméra native est disponible sur Android. Sur ordinateur, "
            "utilisez « Importer une ordonnance »."
        )

    async def upload_prescription(_: ft.ControlEvent) -> None:
        try:
            selected_files = await file_picker.pick_files(
                dialog_title="Choisir une image d'ordonnance",
                file_type=ft.FilePickerFileType.IMAGE,
                allow_multiple=False,
            )
        except (OSError, RuntimeError, ValueError):
            show_message("Impossible de sélectionner l'image de l'ordonnance.")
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
                "Choisissez une image locale JPG, PNG ou WebP."
            )
            return

        await _run_ocr_on_image(selected_file.path, cleanup_temp=False)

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
        if sync_manager is None:
            hybrid_result = await asyncio.to_thread(
                hybrid_engine.analyze,
                [record["original_name"] for record in records],
                foods=selected_foods(),
                mode=state["selected_mode"],
            )
            state["hybrid_result"] = hybrid_result
            state["last_mode"] = hybrid_result.mode
            state["busy"] = False
            state["active_tab"] = 1
            render()
            return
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
                        "Résultats",
                        size=22,
                        weight=ft.FontWeight.W_700,
                        color=_TEXT,
                    ),
                    ft.Container(
                        content=ft.Text(
                            "Les résultats de votre vérification s'afficheront ici.",
                            color=_MUTED,
                        ),
                        bgcolor="#FFFFFF",
                        border_radius=14,
                        padding=18,
                    ),
                    ft.Button(
                        content="Retour à l'accueil",
                        icon=ft.Icons.HOME_OUTLINED,
                        color=_BLUE,
                        bgcolor=_GREEN,
                        height=48,
                        on_click=lambda _: switch_tab(0),
                    ),
                ],
                spacing=12,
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
        diag_code, diag_msg = remote_cloud_client.diagnose_url()
        if diag_code == "ok":
            backend_status = (
                "Connecté au serveur HTTPS MedClash"
                if state["health"].get("cloud_available")
                else "Serveur Cloud configuré mais actuellement indisponible"
            )
        else:
            backend_status = diag_msg or "URL du backend Cloud non configurée."
        return ft.Column(
            controls=[
                ft.Text(
                    "Paramètres",
                    size=22,
                    weight=ft.FontWeight.W_700,
                    color=_TEXT,
                ),
                ft.Container(
                    content=ft.Column(
                        controls=[
                            ft.Text(
                                "Mode d'analyse",
                                size=16,
                                weight=ft.FontWeight.W_600,
                                color=_TEXT,
                            ),
                            ft.Text(
                                "Choisissez LOCAL pour analyser hors ligne avec la base SQLite "
                                "embarquée, ou CLOUD pour analyser via le serveur MedClash.",
                                size=13,
                                color=_MUTED,
                            ),
                            build_mode_selector(
                                state["selected_mode"],
                                select_mode,
                                busy=state["busy"],
                            ),
                        ],
                        spacing=10,
                    ),
                    bgcolor="#FFFFFF",
                    border_radius=14,
                    padding=16,
                ),
                ft.Container(
                    content=ft.Column(
                        controls=[
                            ft.Text(
                                "Base locale",
                                size=16,
                                weight=ft.FontWeight.W_600,
                                color=_TEXT,
                            ),
                            ft.Text(
                                "Base SQLite disponible"
                                if state["health"].get("local_db_available")
                                else "Base SQLite indisponible",
                                size=13,
                                weight=ft.FontWeight.W_600,
                                color=_BLUE_DARK,
                            ),
                            ft.Text(
                                "La base embarquée permet les analyses hors ligne.",
                                size=13,
                                color=_MUTED,
                            ),
                        ],
                        spacing=8,
                    ),
                    bgcolor="#FFFFFF",
                    border_radius=14,
                    padding=16,
                ),
                ft.Container(
                    content=ft.Column(
                        controls=[
                            ft.Text(
                                "Service Cloud MedClash",
                                size=16,
                                weight=ft.FontWeight.W_600,
                                color=_TEXT,
                            ),
                            ft.Text(
                                backend_status,
                                size=13,
                                weight=ft.FontWeight.W_600,
                                color=_BLUE_DARK,
                            ),
                            ft.Text(
                                "Les analyses Cloud et les explications sont gérées de manière "
                                "sécurisée côté serveur. Aucune clé API n'est requise sur votre téléphone.",
                                size=13,
                                color=_MUTED,
                            ),
                        ],
                        spacing=8,
                    ),
                    bgcolor="#FFFFFF",
                    border_radius=14,
                    padding=16,
                ),
            ],
            spacing=14,
            expand=True,
        )

    def about_page() -> ft.Control:
        return ft.Column(
            controls=[
                ft.Text(
                    "À propos de MedClash",
                    size=22,
                    weight=ft.FontWeight.W_700,
                    color=_TEXT,
                ),
                ft.Container(
                    content=ft.Column(
                        controls=[
                            ft.Text(
                                "La sécurité médicamenteuse, plus claire.",
                                size=17,
                                weight=ft.FontWeight.W_600,
                                color=_TEXT,
                            ),
                            ft.Text(
                                "MedClash compare vos médicaments avec les sources "
                                "disponibles (base locale SQLite hors ligne ou RxNorm, "
                                "OpenFDA et Gemini en ligne).",
                                size=14,
                                color=_MUTED,
                            ),
                            ft.Text(
                                "Cet outil est informatif et ne remplace pas l'avis "
                                "d'un médecin ou d'un pharmacien. L'absence de données "
                                "ne garantit pas l'absence d'interaction.",
                                size=14,
                                color=_BLUE_DARK,
                            ),
                        ],
                        spacing=10,
                    ),
                    bgcolor="#FFFFFF",
                    border_radius=14,
                    padding=16,
                ),
                ft.Button(
                    content="Retour à l'accueil",
                    icon=ft.Icons.HOME_OUTLINED,
                    color=_BLUE,
                    bgcolor=_GREEN,
                    height=48,
                    on_click=lambda _: switch_tab(0),
                ),
            ],
            spacing=14,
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
                medication_input=medication_input,
                medications=state["medications"],
                on_add_medication=add_medication,
                on_remove_medication=remove_medication,
                on_check_interactions=check_interactions,
                on_upload_prescription=upload_prescription,
                on_capture_prescription=capture_prescription,
                on_analyze_confirmed_prescription=analyze_confirmed_prescription,
                on_confirm_identity_selection=confirm_identity_selection,
                on_identity_selection_change=update_identity_selection,
                message_control=message_control,
                candidate_label=_candidate_label,
                on_remove_ocr_confirmation=remove_ocr_confirmation,
                on_add_ocr_medication=add_ocr_medication,
                header_extra=status_bar_container,
                mode_control=build_mode_selector(
                    state["selected_mode"],
                    select_mode,
                    busy=state["busy"],
                ),
                on_toggle_add_options=toggle_add_options,
            )
        elif active_tab == 1:
            view = results_page()
        elif active_tab == 2:
            view = settings_page()
        else:
            view = about_page()

        status_bar_container.content = build_status_indicators(state["health"])
        view = ft.Column(
            controls=[
                ft.Container(
                    content=view,
                    padding=ft.Padding(left=14, top=8, right=14, bottom=0),
                    expand=True,
                ),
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
        asyncio.create_task(refresh_network_status())
        asyncio.create_task(network_monitor())
