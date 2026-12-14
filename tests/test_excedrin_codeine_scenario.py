"""Offline tests for the Excedrin + Excedrin PM + Codeine/Ibuprofen scenario."""

from unittest.mock import Mock, patch

from services.cloud_engine import CloudEngine
from services.openfda_service import OpenFDAService
from ui.results_view import format_results_as_text


EXCEDRIN_PACK = (
    "{100 (acetaminophen 250 MG / aspirin 250 MG / caffeine 65 MG Oral Tablet [Excedrin]) / "
    "24 (acetaminophen 250 MG / aspirin 250 MG / diphenhydramine citrate 38 MG Oral Tablet [Excedrin PM]) } "
    "Pack [Excedrin]"
)
EXCEDRIN_PM_NAME = "acetaminophen 250 MG / aspirin 250 MG / diphenhydramine citrate 38 MG Oral Tablet [Excedrin PM]"
CODEINE_IBUPROFEN_NAME = "codeine 20 MG / ibuprofen 300 MG Oral Tablet"


def _resp(results):
    m = Mock()
    m.status_code = 200
    m.headers = {}
    m.json.return_value = {"results": results, "meta": {"results": {"total": len(results)}}}
    return m


def test_self_ingredient_combination_label_is_rejected() -> None:
    """A combination label containing partner B as an active ingredient must be discarded."""
    combo_codeine_acetaminophen = {
        "id": "combo-1",
        "set_id": "set-combo-1",
        "openfda": {
            "generic_name": ["ACETAMINOPHEN AND CODEINE PHOSPHATE"],
            "substance_name": ["ACETAMINOPHEN", "CODEINE PHOSPHATE"],
        },
        "drug_interactions": [
            "Concomitant use of acetaminophen and codeine with CNS depressants may cause respiratory depression."
        ],
    }
    with patch("services.openfda_service.requests.get", return_value=_resp([combo_codeine_acetaminophen])):
        res = OpenFDAService().find_pair_evidence("codeine", "codeine", "acetaminophen")
    assert res["evidence"] == []


def test_excedrin_excedrin_pm_codeine_ibuprofen_offline(monkeypatch) -> None:
    """Verify diphenhydramine+codeine RED, aspirin+ibuprofen YELLOW, no false RED, readable names."""
    monkeypatch.delenv("MEDCLASH_DEBUG", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    rxnorm = Mock()
    rxnorm.normalize_drug_name.side_effect = lambda name: {
        "status": "matched",
        "rxcui": "1" if "Excedrin PM" in name else ("2" if "Excedrin" in name else "3"),
        "name": name,
        "candidates": [],
    }
    rxnorm.get_active_ingredients.side_effect = [
        ["acetaminophen", "aspirin", "caffeine"],
        ["acetaminophen", "aspirin", "diphenhydramine"],
        ["codeine", "ibuprofen"],
    ]
    gemini = Mock()
    gemini.explain_interaction.return_value = {"status": "error", "error": {"code": "missing_api_key"}}

    def fake_get(url, params=None, timeout=None):
        search = (params or {}).get("search", "")
        # Combo label that must be excluded for codeine+acetaminophen and codeine+aspirin
        combo_label = {
            "id": "combo-apap-cod",
            "set_id": "set-combo-apap-cod",
            "openfda": {"generic_name": ["ACETAMINOPHEN AND CODEINE PHOSPHATE"]},
            "drug_interactions": [
                "Acetaminophen and codeine phosphate concomitant use with CNS depressants may cause respiratory depression."
            ],
        }
        single_codeine_label = {
            "id": "cod-single-1",
            "set_id": "set-cod-single-1",
            "openfda": {"generic_name": ["CODEINE SULFATE"]},
            "drug_interactions": [
                "Concomitant use of codeine with other central nervous system (CNS) depressants including sedating antihistamines may result in respiratory depression, hypotension, profound sedation, or coma."
            ],
        }
        single_ibuprofen_label = {
            "id": "ibu-single-1",
            "set_id": "set-ibu-single-1",
            "openfda": {"generic_name": ["IBUPROFEN"]},
            "drug_interactions": [
                "The concurrent use of aspirin and an NSAID, such as ibuprofen, increases the risk of serious gastrointestinal GI events and ibuprofen may decrease this benefit of aspirin."
            ],
        }
        if 'generic_name:"codeine"' in search:
            if "diphenhydramine" in search or "cns depressant" in search:
                return _resp([combo_label, single_codeine_label])
            return _resp([combo_label])
        if 'generic_name:"ibuprofen"' in search and "aspirin" in search:
            return _resp([single_ibuprofen_label])
        return _resp([])

    engine = CloudEngine(
        rxnorm_service=rxnorm,
        openfda_service=OpenFDAService(),
        gemini_service=gemini,
    )
    with patch("services.openfda_service.requests.get", side_effect=fake_get):
        result = engine.analyze_interactions(
            [EXCEDRIN_PACK, EXCEDRIN_PM_NAME, CODEINE_IBUPROFEN_NAME],
            user_confirmed=True,
        )

    pairs = result["interaction_analysis"]["pairs"]
    pair_map = {tuple(sorted(p["active_ingredients"])): p for p in pairs}

    # Same-product pairs must be ignored
    assert ("acetaminophen", "aspirin") not in pair_map
    assert ("acetaminophen", "caffeine") not in pair_map
    assert ("codeine", "ibuprofen") not in pair_map

    # diphenhydramine + codeine -> RED
    diph_cod = pair_map[("codeine", "diphenhydramine")]
    assert diph_cod["status"] == "interaction_found"
    assert diph_cod["severity"] == "severe"
    assert diph_cod["rule_id"] == "opioid_cns_depressant"

    # aspirin + ibuprofen -> YELLOW
    asp_ibu = pair_map[("aspirin", "ibuprofen")]
    assert asp_ibu["status"] == "interaction_found"
    assert asp_ibu["severity"] == "moderate"
    assert asp_ibu["rule_id"] == "nsaid_salicylate_bleeding"

    # False positives must NOT be RED/YELLOW or interaction_found
    for key in (
        ("aspirin", "codeine"),
        ("acetaminophen", "codeine"),
        ("caffeine", "codeine"),
        ("acetaminophen", "ibuprofen"),
        ("caffeine", "ibuprofen"),
        ("diphenhydramine", "ibuprofen"),
    ):
        assert pair_map[key]["status"] == "insufficient_data"
        assert pair_map[key]["severity"] is None

    text = format_results_as_text(result)
    assert "Excedrin (paracétamol, aspirine, caféine)" in text
    assert "Excedrin PM (paracétamol, aspirine, diphénhydramine)" in text
    assert "Codéine + Ibuprofène (comprimé)" in text
    assert "{100" not in text
    assert "[ROUGE] Codéine + Diphénhydramine" in text or "[ROUGE] Diphénhydramine + Codéine" in text
    assert "[JAUNE] Aspirine + Ibuprofène" in text or "[JAUNE] Ibuprofène + Aspirine" in text
    assert "Traçabilité des règles" not in text

    # Check MEDCLASH_DEBUG=1 traceability
    monkeypatch.setenv("MEDCLASH_DEBUG", "1")
    debug_text = format_results_as_text(result)
    assert "Traçabilité des règles (MEDCLASH_DEBUG=1) :" in debug_text
    assert "rule_id=opioid_cns_depressant" in debug_text
    assert "set_id=set-cod-single-1" in debug_text
    assert "section=drug_interactions" in debug_text
