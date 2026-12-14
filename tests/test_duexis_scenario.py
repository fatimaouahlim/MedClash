"""Offline end-to-end tests for the Duexis + Aspirin/Codeine scenario."""

from unittest.mock import Mock, patch

from services.cloud_engine import CloudEngine
from services.openfda_service import OpenFDAService
from ui.results_view import format_results_as_text


DUEXIS_NAME = "famotidine 26.6 MG / ibuprofen 800 MG Oral Tablet [Duexis]"
ASPIRIN_CODEINE_NAME = "aspirin 325 MG / codeine phosphate 60 MG Oral Tablet"

LONG_IBUPROFEN_LABEL = (
    "7 DRUG INTERACTIONS 7.1 Aspirin: When Duexis is administered with aspirin, "
    "its protein binding is reduced, although the clearance of free ibuprofen is not altered. "
    "Patients taking aspirin for heart attack or stroke, because ibuprofen may decrease this benefit of aspirin. "
    "The concurrent use of aspirin and an NSAID, such as ibuprofen, increases the risk of serious gastrointestinal GI events. "
    "7.2 Anticoagulants: Monitor patients on warfarin. "
    "7.3 Hypersensitivity: Do not use in patients allergic to aspirin or other NSAIDs. "
    + ("Additional unrelated clinical pharmacology text. " * 20)
)


def _mock_openfda_response_for(active: str, other: str) -> Mock:
    response = Mock()
    response.headers = {}
    response.json.return_value = {"results": [], "meta": {"results": {"total": 0}}}
    response.status_code = 200
    if {active, other} == {"ibuprofen", "aspirin"}:
        response.json.return_value = {
            "results": [
                {
                    "id": "label-duexis-1",
                    "set_id": "set-duexis-1",
                    "openfda": {"generic_name": ["IBUPROFEN"], "brand_name": ["DUEXIS"]},
                    "drug_interactions": [LONG_IBUPROFEN_LABEL],
                },
                {
                    "id": "label-duexis-dup",
                    "set_id": "set-duexis-1",
                    "openfda": {"generic_name": ["IBUPROFEN"], "brand_name": ["DUEXIS"]},
                    "drug_interactions": [LONG_IBUPROFEN_LABEL],
                },
            ],
            "meta": {"results": {"total": 2}},
        }
    return response


def test_duexis_aspirin_codeine_offline_scenario(monkeypatch) -> None:
    """Verify cross-product pairs, short excerpts, deduplication, French text, and grouping."""
    monkeypatch.delenv("MEDCLASH_DEBUG", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    rxnorm = Mock()
    rxnorm.normalize_drug_name.side_effect = lambda name: {
        "status": "matched",
        "rxcui": "111" if "Duexis" in name else "222",
        "name": DUEXIS_NAME if "Duexis" in name else ASPIRIN_CODEINE_NAME,
        "candidates": [],
    }
    rxnorm.get_active_ingredients.side_effect = [
        ["famotidine", "ibuprofen"],
        ["aspirin", "codeine phosphate"],
    ]

    gemini = Mock()
    gemini.explain_interaction.return_value = {
        "status": "error",
        "error": {"code": "missing_api_key", "message": "disabled"},
    }

    openfda = OpenFDAService()
    engine = CloudEngine(
        rxnorm_service=rxnorm,
        openfda_service=openfda,
        gemini_service=gemini,
    )

    def fake_get(url, params=None, timeout=None):
        search = (params or {}).get("search", "")
        if 'generic_name:"ibuprofen"' in search and "aspirin" in search:
            return _mock_openfda_response_for("ibuprofen", "aspirin")
        if 'generic_name:"aspirin"' in search and "ibuprofen" in search:
            return _mock_openfda_response_for("ibuprofen", "aspirin")
        return _mock_openfda_response_for("other", "none")

    with patch("services.openfda_service.requests.get", side_effect=fake_get):
        result = engine.analyze_interactions(
            [DUEXIS_NAME, ASPIRIN_CODEINE_NAME],
            user_confirmed=True,
        )

    pairs = result["interaction_analysis"]["pairs"]
    # Exactly 4 cross-product pairs (no famotidine/ibuprofen, no aspirin/codeine)
    assert len(pairs) == 4
    ingredient_pairs = {tuple(p["active_ingredients"]) for p in pairs}
    assert ingredient_pairs == {
        ("famotidine", "aspirin"),
        ("famotidine", "codeine phosphate"),
        ("ibuprofen", "aspirin"),
        ("ibuprofen", "codeine phosphate"),
    }

    found_pairs = [p for p in pairs if p["status"] == "interaction_found"]
    assert len(found_pairs) == 1
    ibu_asp = found_pairs[0]
    assert ibu_asp["title"] == "Ibuprofène + Aspirine"
    assert ibu_asp["severity"] == "moderate"
    # Deduplicated: same set_id + section appears only once
    assert len(ibu_asp["evidence"]) == 1
    excerpt = ibu_asp["evidence"][0]["text"]
    assert len(excerpt) <= 400
    assert "serious gastrointestinal GI events" in excerpt
    assert "Additional unrelated" not in excerpt
    # Explanation is in French, not English label text
    assert "gastrointestinal GI events" not in ibu_asp["description"]
    assert "saignement" in ibu_asp["description"].casefold()

    text = format_results_as_text(result)
    assert "[JAUNE] Ibuprofène + Aspirine" in text
    assert "Puis-je prendre Ibuprofène et Aspirine le même jour ?" in text
    assert "Paires sans information trouvée :" in text
    assert "Cela ne veut pas dire qu'il n'y a pas de risque." in text
    assert "http_status=" not in text
    assert "query_type=" not in text
    assert "Additional unrelated" not in text
    assert "Outil éducatif d'aide à la compréhension" in text


def test_unstructured_mention_never_becomes_yellow_or_red() -> None:
    """An OpenFDA mention without a sourced rule or structured severity stays À VÉRIFIER."""
    rxnorm = Mock()
    rxnorm.normalize_drug_name.side_effect = lambda name: {
        "status": "matched",
        "rxcui": "1" if name == "DrugA" else "2",
        "name": name,
        "candidates": [],
    }
    rxnorm.get_active_ingredients.side_effect = [["famotidine"], ["metformin"]]

    openfda = Mock()
    openfda.find_pair_evidence.side_effect = [
        {
            "status": "success",
            "evidence": [
                {
                    "text": "Concomitant use of famotidine and metformin may increase metformin levels.",
                    "source": {"name": "openFDA drug labeling", "section": "drug_interactions", "set_id": "s1"},
                }
            ],
            "diagnostic": {},
        },
        {"status": "success", "evidence": [], "diagnostic": {}},
    ]
    gemini = Mock()
    gemini.explain_interaction.return_value = {"status": "error", "error": {"code": "missing_api_key"}}

    engine = CloudEngine(rxnorm_service=rxnorm, openfda_service=openfda, gemini_service=gemini)
    result = engine.analyze_interactions(["DrugA", "DrugB"], user_confirmed=True)
    text = format_results_as_text(result)
    assert "[À VÉRIFIER] Famotidine + Metformine" in text
    assert "[JAUNE]" not in text
    assert "[ROUGE]" not in text
    assert "[VERT]" not in text


def test_errors_never_produce_green() -> None:
    """API errors or missing mentions must never produce VERT."""
    rxnorm = Mock()
    rxnorm.normalize_drug_name.side_effect = lambda name: {
        "status": "matched",
        "rxcui": "1" if name == "DrugA" else "2",
        "name": name,
        "candidates": [],
    }
    rxnorm.get_active_ingredients.side_effect = [["famotidine"], ["aspirin"]]
    openfda = Mock()
    openfda.find_pair_evidence.return_value = {
        "status": "error",
        "error": {"code": "rate_limited", "message": "429"},
        "evidence": [],
        "diagnostic": {},
    }
    engine = CloudEngine(rxnorm_service=rxnorm, openfda_service=openfda, gemini_service=Mock())
    result = engine.analyze_interactions(["DrugA", "DrugB"], user_confirmed=True)
    text = format_results_as_text(result)
    assert "[VERT]" not in text


def test_combination_label_aspirin_nsaid_attributed_only_to_ibuprofen(monkeypatch) -> None:
    """A famotidine+ibuprofen label with an aspirin+NSAID sentence must NOT produce famotidine+aspirin."""
    monkeypatch.setenv("MEDCLASH_DEBUG", "1")
    duexis_combo_record = {
        "id": "duexis-1",
        "set_id": "set-duexis-combo",
        "openfda": {
            "brand_name": ["DUEXIS"],
            "generic_name": ["IBUPROFEN AND FAMOTIDINE"],
            "substance_name": ["IBUPROFEN", "FAMOTIDINE"],
        },
        "drug_interactions": [
            "The concurrent use of aspirin and an NSAID, such as ibuprofen, increases the risk of serious gastrointestinal GI events."
        ],
    }

    rxnorm = Mock()
    rxnorm.normalize_drug_name.side_effect = lambda name: {
        "status": "matched",
        "rxcui": "111" if "Duexis" in name else "222",
        "name": DUEXIS_NAME if "Duexis" in name else ASPIRIN_CODEINE_NAME,
        "candidates": [],
    }
    rxnorm.get_active_ingredients.side_effect = [
        ["famotidine", "ibuprofen"],
        ["aspirin", "codeine phosphate"],
    ]
    gemini = Mock()
    gemini.explain_interaction.return_value = {"status": "error", "error": {"code": "missing_api_key"}}

    def fake_get(url, params=None, timeout=None):
        search = (params or {}).get("search", "")
        resp = Mock()
        resp.status_code = 200
        resp.headers = {}
        if "aspirin" in search and ('generic_name:"famotidine"' in search or 'generic_name:"ibuprofen"' in search):
            resp.json.return_value = {"results": [duexis_combo_record], "meta": {"results": {"total": 1}}}
        else:
            resp.json.return_value = {"results": [], "meta": {"results": {"total": 0}}}
        return resp

    engine = CloudEngine(rxnorm_service=rxnorm, openfda_service=OpenFDAService(), gemini_service=gemini)
    with patch("services.openfda_service.requests.get", side_effect=fake_get):
        result = engine.analyze_interactions([DUEXIS_NAME, ASPIRIN_CODEINE_NAME], user_confirmed=True)

    pairs = {tuple(p["active_ingredients"]): p for p in result["interaction_analysis"]["pairs"]}
    assert pairs[("famotidine", "aspirin")]["status"] == "insufficient_data"
    assert pairs[("ibuprofen", "aspirin")]["status"] == "interaction_found"
    assert pairs[("ibuprofen", "aspirin")]["severity"] == "moderate"

    debug_text = format_results_as_text(result)
    assert "[JAUNE] Ibuprofène + Aspirine" in debug_text
    assert "Famotidine + Aspirine" not in debug_text.split("Paires sans information trouvée")[0]
    assert "[DISCARDED]" in debug_text


def test_combination_label_whole_product_mention_is_discarded() -> None:
    """A combination label naming only the product as a whole must be discarded."""
    duexis_whole = {
        "id": "duexis-whole",
        "set_id": "set-duexis-whole",
        "openfda": {
            "brand_name": ["DUEXIS"],
            "generic_name": ["IBUPROFEN AND FAMOTIDINE"],
        },
        "drug_interactions": [
            "Monitor patients with concomitant use of ibuprofen and famotidine tablet with aspirin."
        ],
    }
    resp = Mock()
    resp.status_code = 200
    resp.headers = {}
    resp.json.return_value = {"results": [duexis_whole], "meta": {"results": {"total": 1}}}

    with patch("services.openfda_service.requests.get", return_value=resp):
        res = OpenFDAService().find_pair_evidence("DUEXIS", "famotidine", "aspirin")

    assert res["evidence"] == []
    assert any(d["reason"] == "combination_product_whole_mention" for d in res["discarded"])
