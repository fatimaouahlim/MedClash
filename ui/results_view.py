"""Responsive, cautious presentation of local or cloud analysis results."""

import re
import os
from collections.abc import Mapping
from datetime import datetime
from typing import Any

import flet as ft


_BACKGROUND = "#F4F7FB"
_SURFACE = "#FFFFFF"
_TEXT = "#172B4D"
_MUTED = "#64748B"
_ACCENT = "#176B87"
_INFO_BACKGROUND = "#E8F3F7"
_WARNING_BACKGROUND = "#FFF4D6"
_ERROR_BACKGROUND = "#FDECEC"
_SECTION_LABELS = {
    "warnings": "Avertissements",
    "warnings_and_cautions": "Avertissements et précautions",
    "boxed_warning": "Avertissement encadré",
    "contraindications": "Contre-indications",
    "precautions": "Précautions",
    "drug_interactions": "Interactions mentionnées sur l'étiquette",
    "drug_and_or_laboratory_test_interactions": (
        "Interactions avec des médicaments ou des examens"
    ),
    "food_interactions": "Interactions avec des aliments mentionnées",
}
_ERROR_STAGES = {
    "rxnorm": "Identification RxNorm",
    "openfda": "Informations OpenFDA",
    "gemini": "Explication Gemini",
    "ocr": "Lecture OCR",
    "input": "Données fournies",
}
_LEGAL_NOTICE = (
    "Outil éducatif d'aide à la compréhension — ne remplace pas l'avis "
    "d'un médecin ou d'un pharmacien."
)
_SENSITIVE_ERROR_PATTERN = re.compile(
    r"(?i)(?:api[_ -]?key|authorization|(?:access[_ -]?)?token|secret|password)"
    r"\s*[:=]\s*\S+"
    r"|\bbearer\s+\S+"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|\bsk-(?:proj-)?[0-9A-Za-z_-]{20,}"
    r"|\bgh[pousr]_[0-9A-Za-z_]{20,}"
    r"|\bAKIA[0-9A-Z]{16}\b"
    r"|\beyJ[0-9A-Za-z_-]{10,}\.[0-9A-Za-z_-]{10,}\.[0-9A-Za-z_-]{10,}\b"
    r"|\bya29\.[0-9A-Za-z_-]{20,}"
    r"|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    r"|traceback\s*\(most recent call last\)"
    r"|file\s+['\"].*?['\"],\s*line\s+\d+"
)


def build_results_view(
    result: Mapping[str, Any],
    engine_label: str | None = None,
    *,
    foods: list[str] | None = None,
    on_copy: Any | None = None,
) -> ft.Control:
    """Build a scrollable results screen for a Cloud Engine-shaped mapping.

    The function also accepts results from a future local engine as long as
    they provide the same top-level keys. ``engine_label`` overrides the
    engine inferred from the result's ``source`` field.
    """
    if not isinstance(result, Mapping):
        return _page_shell(
            [
                _section_card(
                    "Résultat indisponible",
                    [_body("Les données de résultat ne sont pas valides.")],
                )
            ]
        )

    status = _string(result.get("status")) or "partial"
    source = result.get("source")
    engine = engine_label or _infer_engine(source)
    medications = _mapping_list(result.get("medications"))
    warnings = result.get("warnings")
    interaction_analysis = result.get("interaction_analysis")
    errors = _mapping_list(result.get("errors"))
    requires_confirmation = result.get("requires_user_confirmation") is True
    is_exhaustive = result.get("is_exhaustive") is True

    copy_result = dict(result)
    copy_result["foods"] = list(foods or result.get("foods", []))
    content: list[ft.Control] = [
        _header(status, engine, copy_result, on_copy),
    ]

    if requires_confirmation:
        content.append(
            _notice(
                "Vérification requise",
                "Les médicaments extraits doivent être vérifiés et confirmés. "
                "Cette analyse ne doit pas être considérée comme validée.",
                _WARNING_BACKGROUND,
            )
        )

    pairs = (
        interaction_analysis.get("pairs", [])
        if isinstance(interaction_analysis, Mapping)
        and isinstance(interaction_analysis.get("pairs"), list)
        else []
    )
    documented = [
        pair for pair in pairs
        if isinstance(pair, Mapping)
        and _string(pair.get("status")) == "interaction_found"
    ]
    labels = [_copy_pair_label(pair)[0] for pair in documented]
    severity = "Élevé" if "ROUGE" in labels else ("À vérifier" if documented else "Aucune interaction documentée")
    content.append(
        ft.Container(
            content=ft.Column(
                controls=[
                    ft.Text("Synthèse", size=18, weight=ft.FontWeight.W_700, color=_TEXT),
                    ft.Row(
                        controls=[
                            _summary_metric(str(len(medications)), "médicaments"),
                            _summary_metric(str(len(documented)), "interactions"),
                            _summary_metric(severity, "niveau"),
                        ],
                        spacing=8,
                        wrap=True,
                    ),
                ],
                spacing=10,
            ),
            bgcolor=_SURFACE,
            border_radius=14,
            padding=14,
        )
    )
    content.append(
        _interaction_section(
            interaction_analysis,
            on_copy,
            findings=result.get("interaction_analysis", {}).get("findings", [])
            if isinstance(result.get("interaction_analysis"), Mapping)
            else [],
        )
    )

    if errors:
        content.append(_errors_section(errors))

    if not is_exhaustive:
        content.append(
            _notice(
                "Vérification non exhaustive",
                "Les sources et données disponibles ne couvrent pas "
                "nécessairement toutes les interactions. L'absence "
                "d'information ne signifie pas absence de risque.",
                _INFO_BACKGROUND,
            )
        )

    return _page_shell(content)


def format_results_as_text(result: dict) -> str:
    """Format a result as safe, readable plain text."""
    if not isinstance(result, dict):
        return (
            "MedClash - Résultat de l'analyse\n"
            "Données insuffisantes.\n"
            f"\n{_LEGAL_NOTICE}"
        )

    timestamp = _string(result.get("generated_at"))
    if not timestamp:
        timestamp = datetime.now().astimezone().strftime("%d/%m/%Y à %H:%M")

    medications = [
        name
        for item in _mapping_list(result.get("medications"))
        for name in [
            _string(item.get("display_name"))
            or _string(item.get("normalized_name"))
            or _string(item.get("original_name"))
        ]
        if name
    ]
    foods = [
        item
        for item in result.get("foods", [])
        if isinstance(item, str) and item.strip()
    ]

    lines = [
        f"MedClash - Résultat de l'analyse ({timestamp})",
        f"Médicaments analysés : {', '.join(medications) or 'Non disponible'}",
        f"Aliments : {', '.join(foods) if foods else 'Aucun aliment sélectionné'}",
        "",
    ]

    analysis = result.get("interaction_analysis")
    pairs = (
        [item for item in analysis.get("pairs", []) if isinstance(item, Mapping)]
        if isinstance(analysis, Mapping)
        else []
    )
    findings_list = (
        analysis.get("findings")
        if isinstance(analysis, Mapping) and isinstance(analysis.get("findings"), list)
        else []
    )
    found_pairs = [
        pair
        for pair in pairs
        if _string(pair.get("status")) in ("interaction_found", "no_interaction_found")
    ]
    insufficient_pairs = [
        pair
        for pair in pairs
        if _string(pair.get("status")) not in ("interaction_found", "no_interaction_found")
    ]
    if found_pairs:
        for pair in found_pairs:
            label, title = _copy_pair_label(pair)
            lines.extend(
                [
                    f"[{label}] {title}",
                    f"Explication : {_copy_pair_explanation(pair)}",
                    "Questions à poser au pharmacien ou au médecin :",
                ]
            )
            questions = _copy_pair_questions(pair, findings_list)
            if questions:
                lines.extend(f"- {question}" for question in questions)
            else:
                lines.append(
                    f"- Puis-je associer {title} sans risque dans ma situation ?"
                )
            source = _copy_pair_source(pair)
            lines.extend([f"Source : {source}", ""])
    elif not insufficient_pairs:
        lines.extend(
            [
                "[À VÉRIFIER] Analyse indisponible",
                "Explication : Les données disponibles ne permettent pas de conclure.",
                "Questions à poser au pharmacien ou au médecin :",
                "- Demander conseil avant de modifier ou associer ces traitements.",
                "Source : Sources Cloud disponibles",
                "",
            ]
        )

    if insufficient_pairs:
        pair_names = ", ".join(
            _pair_display_title(pair).casefold() for pair in insufficient_pairs
        )
        lines.extend(
            [
                f"Paires sans information trouvée : {pair_names}. "
                "Cela ne veut pas dire qu'il n'y a pas de risque.",
                "",
            ]
        )

    status = _string(result.get("status"))
    error_kind = _string(result.get("error_kind"))
    if status == "error":
        error_messages = {
            "no_drugs": "Aucun médicament valide n'a été fourni pour l'analyse.",
            "offline": "Appareil hors-ligne et aucune donnée en cache pour cette recherche.",
            "quota": "Quota API temporairement dépassé. Réessayez dans quelques instants.",
            "internal": "Une erreur technique est survenue lors de l'analyse.",
        }
        lines.extend(
            [
                "[À VÉRIFIER] Erreur de l'analyse",
                f"Explication : {error_messages.get(error_kind, 'Une erreur réseau ou API a empêché l\'analyse.')}",
                "",
            ]
        )
    elif result.get("mode") == "cache":
        lines.extend(
            [
                "[À VÉRIFIER] Résultat issu du cache hors-ligne",
                "Explication : Les données mises en cache peuvent être anciennes.",
                "",
            ]
        )

    if os.getenv("MEDCLASH_DEBUG") == "1":
        if found_pairs:
            lines.append("Traçabilité des règles (MEDCLASH_DEBUG=1) :")
            for pair in found_pairs:
                _, title = _copy_pair_label(pair)
                rule_id = _string(pair.get("rule_id")) or "aucune"
                ev_list = pair.get("evidence") if isinstance(pair.get("evidence"), list) else []
                for ev in ev_list:
                    if not isinstance(ev, Mapping):
                        continue
                    ref = ev.get("reference") if isinstance(ev.get("reference"), Mapping) else {}
                    set_id = _string(ref.get("set_id")) or _string(ref.get("id")) or "inconnu"
                    product = _string(ev.get("product")) or "inconnu"
                    section = _string(ref.get("section")) or "inconnue"
                    attributed = ", ".join(_text_values(ev.get("attributed_ingredients"))) or title
                    excerpt = _string(ev.get("text"))[:400]
                    lines.append(
                        f" - [CARD] {title} | rule_id={rule_id} | set_id={set_id} | "
                        f"product={product} | section={section} | attributed={attributed} | excerpt={excerpt!r}"
                    )
            lines.append("")
        discarded_items = [
            disc
            for pair in pairs
            for disc in pair.get("discarded_evidence", [])
            if isinstance(disc, Mapping)
        ]
        if discarded_items:
            lines.append("Candidats écartés (MEDCLASH_DEBUG=1) :")
            for disc in discarded_items:
                reason = _string(disc.get("reason")) or "inconnu"
                set_id = _string(disc.get("set_id")) or "inconnu"
                product = _string(disc.get("product")) or "inconnu"
                section = _string(disc.get("section")) or "inconnue"
                attributed = ", ".join(_text_values(disc.get("attributed_ingredients"))) or "inconnu"
                excerpt = _string(disc.get("excerpt"))[:400]
                lines.append(
                    f" - [DISCARDED] reason={reason} | set_id={set_id} | product={product} | "
                    f"section={section} | attributed={attributed} | excerpt={excerpt!r}"
                )
            lines.append("")
        diagnostics = [
            diagnostic
            for pair in pairs
            for diagnostic in pair.get("source_diagnostics", [])
            if isinstance(diagnostic, Mapping)
        ]
        if diagnostics:
            lines.append("Diagnostic technique (MEDCLASH_DEBUG=1) :")
            for diagnostic in diagnostics:
                lines.append(
                    " - "
                    + ", ".join(
                        f"{key}={value}"
                        for key, value in diagnostic.items()
                        if key
                        in (
                            "active_ingredient",
                            "query_type",
                            "http_status",
                            "result_count",
                            "drug_interactions_present",
                            "parsing_error",
                        )
                    )
                )
            lines.append("")

    lines.append(_LEGAL_NOTICE)
    return "\n".join(lines).strip()


def _pair_display_title(pair: Mapping[str, Any]) -> str:
    """Return a readable 'Name A + Name B' title without dose or form."""
    explicit_title = _string(pair.get("title"))
    if explicit_title:
        return explicit_title
    first = _string(pair.get("first_active_ingredient"))
    second = _string(pair.get("second_active_ingredient"))
    ingredients = _text_values(pair.get("active_ingredients"))
    if not first and ingredients:
        first = ingredients[0]
    if not second and len(ingredients) > 1:
        second = ingredients[1]
    if first and second:
        return f"{first.capitalize()} + {second.capitalize()}"
    drug_a = _string(pair.get("display_drug_a")) or _string(pair.get("drug_a"))
    drug_b = _string(pair.get("display_drug_b")) or _string(pair.get("drug_b"))
    if drug_a and drug_b:
        return f"{drug_a} + {drug_b}"
    return "Paire de médicaments"


def _copy_pair_label(pair: Mapping[str, Any]) -> tuple[str, str]:
    """Map source-backed statuses to a readable label without inventing facts."""
    title = _pair_display_title(pair)
    status = _string(pair.get("status"))
    severity = _string(pair.get("severity")).casefold()
    if status == "interaction_found":
        color = _string(pair.get("color")).casefold()
        if color == "red" or any(
            token in severity
            for token in ("major", "severe", "high", "grave", "élevée")
        ):
            return "ROUGE", title
        if color == "yellow" or any(
            token in severity
            for token in ("moderate", "medium", "modérée", "minor", "mineure", "yellow", "jaune")
        ):
            return "JAUNE", title
        return "À VÉRIFIER", title
    if status == "no_interaction_found":
        return "VERT", title
    return "À VÉRIFIER", title


def _copy_pair_explanation(pair: Mapping[str, Any]) -> str:
    """Use only source-backed French explanation or explicit result limitations."""
    status = _string(pair.get("status"))
    description = _safe_message(pair.get("description"))
    if status == "interaction_found" and not _string(pair.get("severity")):
        if description and description != "Interaction mentionnée dans la notice officielle.":
            return description
        return "Interaction mentionnée dans la notice officielle."
    if description:
        return description
    if status == "insufficient_data":
        return "Les données disponibles ne permettent pas de conclure."
    if status == "no_interaction_found":
        return "Aucune interaction connue dans les sources consultées."
    return "Aucune explication vérifiée n'est disponible."


def _copy_pair_questions(
    pair: Mapping[str, Any],
    findings: list[Any] | None = None,
) -> list[str]:
    """Return up to 2 pair-specific questions supplied by the pair, source, or Gemini."""
    direct_questions = _text_values(pair.get("pharmacist_questions"))
    if direct_questions:
        return direct_questions[:2]
    pair_findings = pair.get("findings", [])
    if not isinstance(pair_findings, list):
        pair_findings = []
    for item in [*pair_findings, *(findings or [])]:
        if isinstance(item, Mapping):
            participants = _text_values(item.get("participants"))
            if participants:
                pair_names = {
                    " ".join(value.casefold().split())
                    for value in [
                        _string(pair.get("drug_a")),
                        _string(pair.get("drug_b")),
                        *_text_values(pair.get("active_ingredients")),
                    ]
                    if value
                }
                if not any(
                    " ".join(participant.casefold().split()) in pair_names
                    for participant in participants
                ):
                    continue
            explanation = item.get("explanation")
            if isinstance(explanation, Mapping):
                questions = _text_values(explanation.get("pharmacist_questions"))
                if questions:
                    return questions[:2]
    title = _pair_display_title(pair)
    return [
        f"Puis-je prendre {title} le même jour ?",
        "Dois-je espacer les prises ou choisir une autre option ?",
    ]


def _copy_pair_source(pair: Mapping[str, Any]) -> str:
    """Format source names and references without creating identifiers."""
    evidence = pair.get("evidence")
    if isinstance(evidence, list):
        for item in evidence:
            if not isinstance(item, Mapping):
                continue
            source = item.get("source")
            source_name = (
                source.strip()
                if isinstance(source, str)
                else _string(source.get("name"))
                if isinstance(source, Mapping)
                else ""
            )
            reference = _evidence_reference(item)
            if source_name or reference:
                return reference or source_name or "Source non précisée"
    sources = _text_values(pair.get("sources_consulted"))
    return ", ".join(sources) if sources else "Source non précisée"


def _page_shell(content: list[ft.Control]) -> ft.Control:
    """Wrap results in a narrow-screen-friendly, scrollable page."""
    return ft.Container(
        content=ft.Column(
            controls=content,
            spacing=14,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        ),
        bgcolor=_BACKGROUND,
        padding=ft.Padding(left=16, top=20, right=16, bottom=24),
        expand=True,
    )


def _summary_metric(value: str, label: str) -> ft.Control:
    """Build one compact results summary metric."""
    return ft.Container(
        content=ft.Column(
            controls=[
                ft.Text(value, size=16, weight=ft.FontWeight.W_700, color=_TEXT),
                ft.Text(label, size=11, color=_MUTED),
            ],
            spacing=1,
            tight=True,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
        ),
        bgcolor=_BACKGROUND,
        border_radius=10,
        padding=ft.Padding(left=10, top=8, right=10, bottom=8),
        expand=True,
    )


def _header(
    status: str,
    engine: str,
    result: Mapping[str, Any],
    on_copy: Any | None,
) -> ft.Control:
    """Render the page title and neutral analysis/engine status labels."""
    status_labels = {
        "success": ("Analyse terminée", _INFO_BACKGROUND, _ACCENT),
        "partial": ("Vérification partielle", _WARNING_BACKGROUND, "#805B00"),
        "error": ("Analyse interrompue", _ERROR_BACKGROUND, "#9B2C2C"),
    }
    label, background, foreground = status_labels.get(
        status,
        ("Statut inconnu", _WARNING_BACKGROUND, "#805B00"),
    )
    chips = ft.Row(
        controls=[
            _chip(label, background, foreground),
            _chip(engine, _INFO_BACKGROUND, _ACCENT),
        ],
        spacing=8,
        wrap=True,
    )
    title_row = ft.Row(
        controls=[
            ft.Text(
                "Résultat de la vérification",
                size=24,
                weight=ft.FontWeight.W_700,
                color=_TEXT,
            ),
        ],
        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
    )
    if on_copy is not None:
        title_row.controls.append(
            ft.Button(
                content="Copier tout",
                icon=ft.Icons.CONTENT_COPY,
                color=_ACCENT,
                bgcolor=_INFO_BACKGROUND,
                on_click=lambda _: on_copy(format_results_as_text(dict(result))),
            )
        )
    return ft.Container(
        content=ft.Column(
            controls=[
                title_row,
                ft.Text(
                    "Informations issues des sources disponibles",
                    size=14,
                    color=_MUTED,
                ),
                chips,
            ],
            spacing=8,
            tight=True,
        ),
        padding=ft.Padding(left=2, top=2, right=2, bottom=4),
    )


def _medications_section(medications: list[dict[str, Any]]) -> ft.Control:
    """Render input names, RxNorm resolution, candidates, and label sections."""
    cards: list[ft.Control] = []
    if not medications:
        cards.append(_body("Aucun médicament n'est disponible dans ce résultat."))
    else:
        cards.extend(_medication_card(item) for item in medications)
    return _section_card("Médicaments", cards)


def _medication_card(medication: dict[str, Any]) -> ft.Control:
    """Render one medication without turning missing fields into known facts."""
    original_name = _string(medication.get("original_name"))
    display_name = _string(medication.get("display_name"))
    normalized_name = _string(medication.get("normalized_name"))
    identity_status = _string(medication.get("identity_status"))
    rxcui = _string(medication.get("rxcui"))
    identity_labels = {
        "matched": "Identité rapprochée par RxNorm",
        "not_found": "Non trouvé dans RxNorm",
        "ambiguous": "Plusieurs correspondances possibles",
        "awaiting_user_confirmation": "En attente de confirmation",
        "invalid_input": "Nom non valide",
        "invalid_response": "Réponse d'identification invalide",
        "error": "Identification indisponible",
    }
    controls: list[ft.Control] = [
        ft.Text(
            display_name or original_name or "Nom d'origine indisponible",
            size=17,
            weight=ft.FontWeight.W_600,
            color=_TEXT,
        )
    ]
    if normalized_name:
        controls.append(_key_value("Nom RxNorm", normalized_name))
    if rxcui:
        controls.append(_key_value("RxCUI", rxcui))
    if identity_status:
        controls.append(
            _chip(
                identity_labels.get(identity_status, "Statut d'identification"),
                _INFO_BACKGROUND
                if identity_status == "matched"
                else _WARNING_BACKGROUND,
                _ACCENT if identity_status == "matched" else "#805B00",
            )
        )

    candidates = medication.get("candidates")
    if isinstance(candidates, list) and candidates:
        controls.append(_body("Correspondances possibles :"))
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            candidate_name = _string(candidate.get("name"))
            candidate_rxcui = _string(candidate.get("rxcui"))
            if candidate_name:
                details = (
                    f"{candidate_name} — RxCUI {candidate_rxcui}"
                    if candidate_rxcui
                    else candidate_name
                )
                controls.append(_body(f"• {details}"))

    safety_information = medication.get("safety_information")
    if isinstance(safety_information, Mapping):
        controls.extend(_safety_information(safety_information))

    ocr_data = medication.get("ocr_data")
    if isinstance(ocr_data, Mapping):
        ocr_dosage = _string(ocr_data.get("dosage"))
        confirmed_dosage = _string(medication.get("confirmed_dosage"))
        if confirmed_dosage:
            controls.append(_key_value("Dosage confirmé", confirmed_dosage))
        elif ocr_dosage:
            controls.append(_key_value("Dosage lu par OCR (à confirmer)", ocr_dosage))

    return ft.Container(
        content=ft.Column(controls=controls, spacing=8, tight=True),
        bgcolor=_SURFACE,
        border_radius=14,
        padding=14,
    )


def _safety_information(safety: Mapping[str, Any]) -> list[ft.Control]:
    """Show OpenFDA sections only when the service actually returned content."""
    controls: list[ft.Control] = []
    status = _string(safety.get("status"))
    if status == "not_found":
        controls.append(
            _body(
                "Aucune étiquette OpenFDA n'a été trouvée. Cela ne permet pas "
                "de conclure à l'absence de risque.",
                color="#805B00",
            )
        )
        return controls
    if status == "error":
        controls.append(
            _body(
                "Les informations d'étiquette OpenFDA n'ont pas pu être obtenues.",
                color="#805B00",
            )
        )
        return controls
    if status == "partial":
        controls.append(
            _body(
                "Les informations OpenFDA sont incomplètes; les sections "
                "manquantes ne prouvent pas l'absence de risque.",
                color="#805B00",
            )
        )

    for section, label in _SECTION_LABELS.items():
        value = _safety_section_value(safety, section)
        texts = _text_values(value)
        if texts:
            controls.append(_field_label(label))
            controls.extend(_body(text) for text in texts)
    return controls


def _safety_section_value(safety: Mapping[str, Any], section: str) -> Any:
    """Read a section from the service's nested warning or flat field shape."""
    warnings = safety.get("warnings")
    if section in ("warnings", "warnings_and_cautions", "boxed_warning"):
        if isinstance(warnings, Mapping):
            return warnings.get(section)
    return safety.get(section)


def _warnings_section(
    warnings: Any,
    medications: list[dict[str, Any]],
) -> ft.Control:
    """Render engine warnings and make missing label results explicit."""
    controls: list[ft.Control] = []
    warning_items = warnings if isinstance(warnings, list) else []
    for item in warning_items:
        if isinstance(item, Mapping):
            message = _safe_message(item.get("message"))
            medication = _string(item.get("medication"))
            if medication:
                message = f"{medication} : {message}"
            if message:
                controls.append(_notice(None, message, _WARNING_BACKGROUND))
        else:
            message = _safe_message(item)
            if message:
                controls.append(_notice(None, message, _WARNING_BACKGROUND))

    if not medications:
        controls.append(
            _body("Aucune donnée d'avertissement n'est disponible dans ce résultat.")
        )
    elif not warning_items and any(
        _string(medication.get("identity_status")) != "matched"
        for medication in medications
    ):
        controls.append(
            _body(
                "Les avertissements ne peuvent pas être consultés tant que "
                "l'identité de certains médicaments n'est pas établie."
            )
        )
    elif not warning_items and not any(
        _has_openfda_data(medication.get("safety_information"))
        for medication in medications
    ):
        controls.append(
            _body(
                "Aucun avertissement OpenFDA n'est disponible dans ce résultat. "
                "Cela ne confirme pas l'absence de risque."
            )
        )
    return _section_card("Avertissements et disponibilité des données", controls)


def _interaction_section(
    analysis: Any,
    on_copy: Any | None = None,
    findings: list[Any] | None = None,
) -> ft.Control:
    """Render only interaction analysis findings actually present in the result."""
    if not isinstance(analysis, Mapping):
        controls = [
            _body(
                "L'interaction n'a pas pu être vérifiée à partir des données "
                "disponibles."
            )
        ]
        return _section_card("Analyse des interactions", controls)

    controls: list[ft.Control] = []
    pairs = analysis.get("pairs")
    pair_list = pairs if isinstance(pairs, list) else []
    documented_count = sum(
        isinstance(pair, Mapping)
        and _string(pair.get("status")) == "interaction_found"
        for pair in pair_list
    )
    insufficient_count = sum(
        isinstance(pair, Mapping)
        and _string(pair.get("status")) == "insufficient_data"
        for pair in pair_list
    )
    sources = sorted(
        {
            source
            for pair in pair_list
            if isinstance(pair, Mapping)
            for source in _text_values(pair.get("sources_consulted"))
        }
    )
    controls.append(
        ft.Container(
            content=ft.Column(
                controls=[
                    ft.Text(
                        "CONCLUSION GLOBALE",
                        size=18,
                        weight=ft.FontWeight.W_700,
                        color=_TEXT,
                    ),
                    _body(
                        "Interaction documentée"
                        if documented_count
                        else "Données insuffisantes"
                    ),
                    _key_value("Paires analysées", str(len(pair_list))),
                    _key_value("Interactions documentées", str(documented_count)),
                    _key_value(
                        "Paires sans preuve suffisante",
                        str(insufficient_count),
                    ),
                    _key_value(
                        "Sources consultées",
                        ", ".join(sources) if sources else "Aucune",
                    ),
                ],
                spacing=8,
                tight=True,
            ),
            bgcolor=_INFO_BACKGROUND,
            border_radius=14,
            padding=14,
        )
    )
    conclusion = _string(analysis.get("conclusion"))
    analysis_status = _string(analysis.get("status"))
    status_labels = {
        "interaction_found": ("Risque d'interaction identifié", _WARNING_BACKGROUND, "#805B00"),
        "no_interaction_found": (
            "Aucune interaction identifiée dans les sources consultées",
            _INFO_BACKGROUND,
            _ACCENT,
        ),
        "insufficient_data": ("Données insuffisantes", _WARNING_BACKGROUND, "#805B00"),
    }
    if analysis_status in status_labels:
        label, background, foreground = status_labels[analysis_status]
        controls.append(_chip(label, background, foreground))
    if conclusion:
        controls.append(
            ft.Text(
                conclusion,
                size=18,
                weight=ft.FontWeight.W_700,
                color=_TEXT,
            )
        )

    found_pairs = [
        pair
        for pair in pair_list
        if isinstance(pair, Mapping)
        and _string(pair.get("status")) in ("interaction_found", "no_interaction_found")
    ]
    insufficient_pairs = [
        pair
        for pair in pair_list
        if isinstance(pair, Mapping)
        and _string(pair.get("status")) not in ("interaction_found", "no_interaction_found")
    ]

    if found_pairs:
        for pair in found_pairs:
            controls.append(_interaction_pair(pair, on_copy, findings))

    if insufficient_pairs:
        controls.append(
            ft.ExpansionTile(
                title=ft.Text(
                    "Paires sans information trouvée",
                    size=15,
                    weight=ft.FontWeight.W_600,
                    color=_TEXT,
                ),
                subtitle=ft.Text(
                    "Cela ne veut pas dire qu'il n'y a pas de risque.",
                    size=13,
                    color=_MUTED,
                ),
                expanded=False,
                controls=[
                    ft.Container(
                        content=ft.Column(
                            controls=[
                                _body(
                                    f"• {_pair_display_title(pair)} — "
                                    "Aucune donnée suffisante trouvée.",
                                    color=_MUTED,
                                )
                                for pair in insufficient_pairs
                            ]
                            + [
                                _body(
                                    "Cela ne veut pas dire qu'il n'y a pas de risque.",
                                    color="#805B00",
                                )
                            ],
                            spacing=6,
                            tight=True,
                        ),
                        padding=10,
                    )
                ],
            )
        )

    message = _safe_message(analysis.get("message"))
    if message and not found_pairs and not insufficient_pairs:
        controls.append(_body(message, color=_MUTED))

    return _section_card("Analyse des interactions", controls)


def _interaction_pair(
    pair: Mapping[str, Any],
    on_copy: Any | None = None,
    findings: list[Any] | None = None,
) -> ft.Control:
    """Render one colored interaction card with title, 2-sentence explanation, questions, and collapsible source."""
    label, title = _copy_pair_label(pair)
    palette = {
        "ROUGE": ("#FDECEC", "#B42318", "ROUGE — Danger critique"),
        "JAUNE": ("#FFF4D6", "#805B00", "JAUNE — Prudence"),
        "VERT": ("#E6F4EA", "#137333", "VERT — Aucune interaction connue"),
        "À VÉRIFIER": ("#F3F4F6", "#374151", "À VÉRIFIER"),
    }
    card_bg, badge_fg, badge_text = palette.get(
        label, ("#F3F4F6", "#374151", "À VÉRIFIER")
    )
    if label == "JAUNE" and "mineur" in _string(pair.get("severity")).casefold():
        badge_text = "JAUNE — Prudence (mineure)"

    title_row = ft.Row(
        controls=[
            ft.Text(
                title,
                size=16,
                weight=ft.FontWeight.W_600,
                color=_TEXT,
                expand=True,
            ),
        ],
        alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
    )
    if on_copy is not None:
        title_row.controls.append(
            ft.IconButton(
                icon=ft.Icons.CONTENT_COPY,
                tooltip="Copier",
                icon_color=badge_fg,
                on_click=lambda _: on_copy(
                    _format_pair_as_text(pair, findings)
                ),
            )
        )

    controls: list[ft.Control] = [
        title_row,
        _chip(badge_text, _SURFACE, badge_fg),
    ]

    explanation = _copy_pair_explanation(pair)
    if explanation:
        controls.append(_body(explanation))

    questions = _copy_pair_questions(pair, findings)
    if questions:
        controls.append(_field_label("Questions à poser au pharmacien ou au médecin"))
        controls.extend(_body(f"• {question}") for question in questions)

    evidence = pair.get("evidence")
    source_controls: list[ft.Control] = []
    if isinstance(evidence, list):
        for item in evidence:
            if not isinstance(item, Mapping):
                continue
            ref = _evidence_reference(item)
            excerpt = _safe_message(item.get("text"))
            if ref:
                source_controls.append(_field_label(ref))
            if excerpt:
                source_controls.append(_body(excerpt, color=_MUTED))

    if os.getenv("MEDCLASH_DEBUG") == "1":
        rule_id = _string(pair.get("rule_id")) or "aucune"
        source_controls.append(_field_label(f"Traçabilité (rule_id={rule_id})"))
        if isinstance(evidence, list):
            for item in evidence:
                if not isinstance(item, Mapping):
                    continue
                ref = item.get("reference") if isinstance(item.get("reference"), Mapping) else {}
                set_id = _string(ref.get("set_id")) or _string(ref.get("id")) or "inconnu"
                section = _string(ref.get("section")) or "inconnue"
                excerpt = _string(item.get("text"))
                source_controls.append(
                    _body(f"set_id={set_id} | section={section} | excerpt={excerpt}", color=_MUTED)
                )
        diagnostics = pair.get("source_diagnostics")
        if isinstance(diagnostics, list) and diagnostics:
            source_controls.append(_field_label("Diagnostic technique"))
            for diagnostic in diagnostics:
                if not isinstance(diagnostic, Mapping):
                    continue
                parts = [
                    f"{k}={v}"
                    for k, v in diagnostic.items()
                    if k
                    in (
                        "active_ingredient",
                        "query_type",
                        "http_status",
                        "result_count",
                        "drug_interactions_present",
                        "parsing_error",
                    )
                ]
                if parts:
                    source_controls.append(_body(" • ".join(parts), color=_MUTED))

    if source_controls:
        controls.append(
            ft.ExpansionTile(
                title=ft.Text("Source", size=13, weight=ft.FontWeight.W_600, color=_MUTED),
                expanded=False,
                controls=[
                    ft.Container(
                        content=ft.Column(controls=source_controls, spacing=4, tight=True),
                        padding=8,
                    )
                ],
            )
        )

    return ft.Container(
        content=ft.Column(controls=controls, spacing=8, tight=True),
        bgcolor=card_bg,
        border_radius=14,
        padding=14,
    )


def _format_pair_as_text(
    pair: Mapping[str, Any],
    findings: list[Any] | None = None,
) -> str:
    """Format one pair using the same safe labels as the full result."""
    label, title = _copy_pair_label(pair)
    lines = [
        f"[{label}] {title}",
        f"Explication : {_copy_pair_explanation(pair)}",
        "Questions à poser au pharmacien ou au médecin :",
    ]
    questions = _copy_pair_questions(pair, findings)
    lines.extend(
        f"- {question}" for question in questions
    )
    if not questions:
        lines.append("- Demander si cette association convient à ma situation.")
    lines.extend(
        [
            f"Source : {_copy_pair_source(pair)}",
            "",
            _LEGAL_NOTICE,
        ]
    )
    return "\n".join(lines)


def _evidence_reference(evidence: Mapping[str, Any]) -> str:
    """Format source provenance without inventing a reference."""
    source = evidence.get("source")
    reference = evidence.get("reference")
    source_name = (
        source.strip()
        if isinstance(source, str)
        else _string(source.get("name"))
        if isinstance(source, Mapping)
        else ""
    )
    if isinstance(reference, str) and reference.strip():
        return f"{source_name or 'Source'} : {reference.strip()}"
    if isinstance(reference, Mapping):
        reference_name = _string(reference.get("name"))
        reference_url = _string(reference.get("url"))
        reference_id = _string(reference.get("id"))
        reference_set_id = _string(reference.get("set_id"))
        values = [
            value
            for value in (
                reference_name,
                reference_url,
                reference_id,
                reference_set_id,
            )
            if value
        ]
        if values:
            return f"{source_name or 'Source'} : {', '.join(values)}"
    return source_name


def _errors_section(errors: list[dict[str, Any]]) -> ft.Control:
    """Display concise error information without technical or secret details."""
    controls: list[ft.Control] = []
    for error in errors:
        stage = _string(error.get("stage"))
        medication = _string(error.get("medication"))
        message = _safe_message(error.get("message"))
        parts = [
            _field_label(_ERROR_STAGES.get(stage, "Erreur de traitement")),
        ]
        if medication:
            parts.append(_body(medication))
        parts.append(
            _body(
                message
                or "Cette partie de la vérification n'a pas pu être effectuée.",
                color="#7F1D1D",
            )
        )
        controls.append(
            ft.Container(
                content=ft.Column(controls=parts, spacing=5, tight=True),
                bgcolor=_ERROR_BACKGROUND,
                border_radius=12,
                padding=12,
            )
        )
    return _section_card("Problèmes rencontrés", controls)


def _section_card(title: str, controls: list[ft.Control]) -> ft.Control:
    """Create a reusable white card with a clear section heading."""
    children: list[ft.Control] = [
        ft.Text(title, size=17, weight=ft.FontWeight.W_700, color=_TEXT)
    ]
    children.extend(controls)
    return ft.Container(
        content=ft.Column(controls=children, spacing=10, tight=True),
        bgcolor=_SURFACE,
        border_radius=16,
        padding=16,
    )


def _notice(title: str | None, message: str, background: str) -> ft.Control:
    """Create a compact notice panel for caveats and warnings."""
    controls: list[ft.Control] = []
    if title:
        controls.append(
            ft.Text(title, size=14, weight=ft.FontWeight.W_700, color=_TEXT)
        )
    controls.append(_body(message))
    return ft.Container(
        content=ft.Column(controls=controls, spacing=5, tight=True),
        bgcolor=background,
        border_radius=12,
        padding=12,
    )


def _chip(label: str, background: str, foreground: str) -> ft.Control:
    """Render a small informational label, not a medical-risk classification."""
    return ft.Container(
        content=ft.Text(label, size=12, weight=ft.FontWeight.W_600, color=foreground),
        bgcolor=background,
        border_radius=20,
        padding=ft.Padding(left=10, top=6, right=10, bottom=6),
    )


def _key_value(label: str, value: str) -> ft.Control:
    """Render an explicitly named value only when present."""
    return ft.Row(
        controls=[
            ft.Text(label, size=13, color=_MUTED),
            ft.Text(value, size=13, color=_TEXT, selectable=True),
        ],
        spacing=8,
        wrap=True,
    )


def _field_label(value: str) -> ft.Control:
    """Render a small label for a returned field or subsection."""
    return ft.Text(
        value,
        size=13,
        weight=ft.FontWeight.W_600,
        color=_TEXT,
    )


def _body(value: str, *, color: str = _TEXT) -> ft.Control:
    """Render readable body text with natural wrapping on mobile."""
    return ft.Text(value, size=14, color=color, selectable=True)


def _mapping_list(value: Any) -> list[dict[str, Any]]:
    """Keep only mapping entries from service result collections."""
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _text_values(value: Any) -> list[str]:
    """Extract displayable source text without serializing unknown objects."""
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        values: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                values.append(item.strip())
            elif isinstance(item, Mapping):
                text = _string(item.get("text"))
                if text:
                    values.append(text)
        return values
    return []


def _string(value: Any) -> str:
    """Return a trimmed string or an empty string for absent/invalid values."""
    return value.strip() if isinstance(value, str) else ""


def _safe_message(value: Any) -> str:
    """Avoid rendering exception traces or common API-secret patterns."""
    message = _string(value)
    if not message:
        return ""
    if _SENSITIVE_ERROR_PATTERN.search(message):
        return "Une erreur technique est survenue. Les détails sensibles sont masqués."
    if (
        "traceback" in message.casefold()
        or "\n  file " in message.casefold()
        or re.search(r"(?im)^\s*at\s+\S+.*(?:\(|:\d+)", message)
        or re.search(r"\b[A-Za-z_]\w*(?:Error|Exception):", message)
    ):
        return "Une erreur technique est survenue. Les détails sont masqués."
    return message


def _has_openfda_data(safety_information: Any) -> bool:
    """Check whether the safety payload contains any returned label sections."""
    if not isinstance(safety_information, Mapping):
        return False
    for section in _SECTION_LABELS:
        if _text_values(_safety_section_value(safety_information, section)):
            return True
    return False


def _source_names(source: Any) -> list[str]:
    """Extract source names only, omitting URLs and query parameters."""
    if isinstance(source, str):
        return [source] if source.strip() else []
    if isinstance(source, Mapping):
        for key in ("name", "provider", "label"):
            value = _string(source.get(key))
            if value:
                return [value]
        return []
    if isinstance(source, list):
        names: list[str] = []
        for item in source:
            names.extend(_source_names(item))
        return list(dict.fromkeys(names))
    return []


def _infer_engine(source: Any) -> str:
    """Infer a friendly engine label from source metadata when possible."""
    names = [name.casefold() for name in _source_names(source)]
    if any("local" in name for name in names):
        return "Moteur local"
    if any(
        any(provider in name for provider in ("rxnorm", "openfda", "gemini"))
        for name in names
    ):
        return "Moteur Cloud"
    return "Moteur non précisé"
