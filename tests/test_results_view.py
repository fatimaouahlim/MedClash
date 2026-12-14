"""Compatibility tests for the Cloud interaction result view."""

from ui.results_view import build_results_view, format_results_as_text


def base_result(status: str = "partial") -> dict:
    """Build a minimal result for plain-text formatting tests."""
    return {
        "status": status,
        "mode": "cloud",
        "generated_at": "13/12/2026 à 17:12",
        "medications": [
            {"original_name": "A", "normalized_name": "A"},
            {"original_name": "B", "normalized_name": "B"},
        ],
        "foods": ["Caféine"],
        "interaction_analysis": {
            "pairs": [],
            "findings": [],
            "unsupported_pairs": [],
            "is_exhaustive": False,
        },
        "errors": [],
        "source": ["OpenFDA"],
    }


def test_format_results_as_text_red_interaction() -> None:
    """A source-defined severe interaction is labeled red."""
    result = base_result()
    result["interaction_analysis"]["pairs"] = [
        {
            "first_active_ingredient": "A",
            "second_active_ingredient": "B",
            "status": "interaction_found",
            "severity": "severe",
            "description": "Source-defined explanation.",
            "evidence": [
                {
                    "source": "OpenFDA",
                    "reference": {"id": "label-1"},
                    "text": "Source-defined explanation.",
                }
            ],
            "sources_consulted": ["OpenFDA"],
        }
    ]

    text = format_results_as_text(result)

    assert "[ROUGE] A + B" in text
    assert "Source : OpenFDA : label-1" in text


def test_format_results_as_text_yellow_interaction() -> None:
    """A moderate interaction is labeled yellow with drug names."""
    result = base_result()
    result["interaction_analysis"]["pairs"] = [
        {
            "first_active_ingredient": "A",
            "second_active_ingredient": "B",
            "status": "interaction_found",
            "severity": "moderate",
            "description": "Documented interaction.",
            "evidence": [],
            "sources_consulted": ["OpenFDA"],
        }
    ]

    assert "[JAUNE] A + B" in format_results_as_text(result)


def test_format_results_as_text_green_no_interaction() -> None:
    """A source-defined no-interaction result is labeled green."""
    result = base_result()
    result["interaction_analysis"]["pairs"] = [
        {
            "first_active_ingredient": "A",
            "second_active_ingredient": "B",
            "status": "no_interaction_found",
            "description": "No interaction was identified by the source.",
            "evidence": [],
            "sources_consulted": ["Source structurée"],
        }
    ]

    assert "[VERT]" in format_results_as_text(result)


def test_format_results_as_text_insufficient_data() -> None:
    """Missing evidence remains explicitly inconclusive."""
    result = base_result()
    result["interaction_analysis"]["pairs"] = [
        {
            "first_active_ingredient": "A",
            "second_active_ingredient": "B",
            "status": "insufficient_data",
            "description": "Les données disponibles ne permettent pas de conclure.",
            "evidence": [],
            "sources_consulted": ["OpenFDA"],
        }
    ]

    text = format_results_as_text(result)
    assert "Paires sans information trouvée : a + b." in text
    assert "Cela ne veut pas dire qu'il n'y a pas de risque." in text


def test_format_results_as_text_network_error() -> None:
    """Network/API errors are readable and never expose technical details."""
    result = base_result("error")
    result["errors"] = [
        {
            "stage": "openfda",
            "code": "network_error",
            "message": "Internal secret details",
        }
    ]

    text = format_results_as_text(result)

    assert "[À VÉRIFIER] Erreur de l'analyse" in text
    assert "Internal secret details" not in text


def test_format_results_as_text_has_notice_and_no_diagnostics() -> None:
    """Copy text always has the legal notice and excludes technical diagnostics."""
    result = base_result()
    result["interaction_analysis"]["pairs"] = [
        {
            "first_active_ingredient": "A",
            "second_active_ingredient": "B",
            "status": "insufficient_data",
            "description": "Insufficient.",
            "source_diagnostics": [
                {
                    "active_ingredient": "A",
                    "query_type": "generic_ingredient",
                    "http_status": 200,
                    "result_count": 10,
                    "drug_interactions_present": True,
                }
            ],
            "sources_consulted": ["OpenFDA"],
        }
    ]

    text = format_results_as_text(result)

    assert "Outil éducatif d'aide à la compréhension" in text
    assert "HTTP=" not in text
    assert "query_type" not in text


def test_format_results_as_text_includes_diagnostics_only_in_debug_mode(
    monkeypatch,
) -> None:
    """Technical diagnostics are opt-in for explicit debugging."""
    result = base_result()
    result["interaction_analysis"]["pairs"] = [
        {
            "first_active_ingredient": "A",
            "second_active_ingredient": "B",
            "status": "insufficient_data",
            "description": "Insufficient.",
            "source_diagnostics": [
                {
                    "active_ingredient": "A",
                    "query_type": "generic_ingredient",
                    "http_status": 200,
                    "result_count": 10,
                    "drug_interactions_present": True,
                }
            ],
            "sources_consulted": ["OpenFDA"],
        }
    ]
    monkeypatch.setenv("MEDCLASH_DEBUG", "1")

    text = format_results_as_text(result)

    assert "Diagnostic technique (MEDCLASH_DEBUG=1)" in text
    assert "http_status=200" in text


def test_format_results_as_text_marks_offline_cache() -> None:
    """A cached result clearly reports its offline origin."""
    result = base_result()
    result["mode"] = "cache"

    text = format_results_as_text(result)

    assert "[À VÉRIFIER] Résultat issu du cache hors-ligne" in text


def test_results_view_accepts_legacy_findings_format() -> None:
    """Existing findings and unsupported-pairs fields remain renderable."""
    view = build_results_view(
        {
            "status": "partial",
            "source": ["RxNorm", "OpenFDA"],
            "medications": [],
            "warnings": [],
            "interaction_analysis": {
                "status": "insufficient_data",
                "findings": [],
                "unsupported_pairs": [
                    {"first": "Ibuprofen", "second": "Aspirin"}
                ],
                "message": "Données insuffisantes.",
                "is_exhaustive": False,
            },
            "errors": [],
            "requires_user_confirmation": False,
            "is_exhaustive": False,
        }
    )

    assert view is not None


def test_results_view_accepts_pair_level_cloud_format() -> None:
    """The new per-ingredient pair format remains compatible."""
    view = build_results_view(
        {
            "status": "partial",
            "source": ["RxNorm", "OpenFDA"],
            "medications": [],
            "warnings": [],
            "interaction_analysis": {
                "status": "interaction_found",
                "conclusion": "Interaction documentée",
                "pairs": [
                    {
                        "drug_a": "Duexis",
                        "drug_b": "Combined analgesic",
                        "first_active_ingredient": "ibuprofen",
                        "second_active_ingredient": "aspirin",
                        "active_ingredients": ["ibuprofen", "aspirin"],
                        "status": "interaction_found",
                        "severity": None,
                        "description": "Source-defined interaction text.",
                        "mechanism": None,
                        "recommendations": [],
                        "evidence": [
                            {
                                "source": "OpenFDA",
                                "reference": {"id": "label-1"},
                                "text": "Source-defined interaction text.",
                            }
                        ],
                        "missing_data": [],
                        "sources_consulted": ["OpenFDA"],
                    }
                ],
                "findings": [],
                "unsupported_pairs": [],
                "message": "Une interaction documentée a été identifiée.",
                "is_exhaustive": False,
            },
            "errors": [],
            "requires_user_confirmation": False,
            "is_exhaustive": False,
        }
    )

    assert view is not None
