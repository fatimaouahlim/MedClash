"""Comprehensive unit and integration tests for the generalized Cloud engine."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import requests

from services.cache import CloudCache
from services.cloud_engine import CloudEngine
from services.config import CloudConfig
from services.gemini_client import GeminiClient
from services.models import Drug
from services.openfda_client import OpenFDAClient
from services.rxnorm_client import RxNormClient


def _make_config(**overrides: object) -> CloudConfig:
    defaults = dict(
        GEMINI_API_KEY="",
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_FALLBACK_MODELS=["gemini-3.5-flash-lite"],
        GEMINI_MAX_RPM=60,
        OPENFDA_API_KEY="",
        HTTP_TIMEOUT=(1.0, 2.0),
    )
    defaults.update(overrides)
    return CloudConfig(**defaults)  # type: ignore[arg-type]


def _online_checker(online: bool = True) -> MagicMock:
    checker = MagicMock()
    checker.is_online.return_value = online
    return checker


@pytest.fixture()
def cache(tmp_path) -> CloudCache:
    return CloudCache(tmp_path / "cloud_cache.db")


def _make_engine(
    cache: CloudCache,
    *,
    session: MagicMock | None = None,
    gemini_client: GeminiClient | None = None,
    rxnorm_client: RxNormClient | None = None,
    limit: int = 15,
    max_labels: int = 30,
    max_pages: int = 3,
) -> CloudEngine:
    fda = OpenFDAClient(
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(True),
        session=session or MagicMock(),
        limit=limit,
        max_labels=max_labels,
        max_pages=max_pages,
    )
    gem = gemini_client or GeminiClient(
        config=_make_config(),
        network_checker=_online_checker(False),
    )
    return CloudEngine(
        store=None,
        local_db_path=None,
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(True),
        gemini_client=gem,
        rxnorm_client=rxnorm_client,
        openfda_client=fda,
    )


def test_explicit_interaction_preserves_full_provenance_and_metadata(cache: CloudCache) -> None:
    """Explicit drug-drug interaction preserves all required provenance fields."""
    session = MagicMock()
    resp_a = MagicMock(status_code=200)
    resp_a.json.return_value = {
        "meta": {"results": {"total": 1}},
        "results": [
            {
                "id": "lbl-amio-1",
                "set_id": "set-amio-1",
                "drug_interactions": [
                    "Amiodarone inhibits CYP2C9 and increases warfarin plasma concentrations, increasing bleeding risk."
                ],
                "openfda": {
                    "generic_name": ["AMIODARONE HYDROCHLORIDE"],
                    "substance_name": ["AMIODARONE HYDROCHLORIDE"],
                    "brand_name": ["Cordarone"],
                },
            }
        ],
    }
    resp_404 = MagicMock(status_code=404)
    session.get.side_effect = [resp_a, resp_404, resp_404, resp_404]

    engine = _make_engine(cache, session=session)
    drugs = [
        Drug(raw_name="Amiodarone", ingredient="amiodarone", confidence=0.9, source="rxnorm"),
        Drug(raw_name="Warfarin", ingredient="warfarin", confidence=0.9, source="rxnorm"),
    ]
    interactions = engine.check_interactions(drugs, [])
    assert len(interactions) == 1
    inter = interactions[0]
    assert inter.evidence
    ev = inter.evidence[0]
    assert ev["drug_concerned"] == "amiodarone"
    assert ev["associated_drug"] == "warfarin"
    assert ev["normalized_ingredients"] == ["amiodarone", "warfarin"]
    assert "warfarin" in ev["original_excerpt"].lower()
    assert ev["section"] == "drug_interactions"
    assert ev["label_id"] == "lbl-amio-1"
    assert ev["set_id"] == "set-amio-1"
    assert "set-amio-1" in ev["url"]
    assert ev["provenance"] == "OpenFDA"
    assert ev["evidence_type"] == "explicit"


def test_pharmacological_class_verified_via_openfda_metadata(cache: CloudCache) -> None:
    """Verified class membership from OpenFDA pharm_class_epc yields relevant_safety_info without invented severity."""
    session = MagicMock()
    resp_a = MagicMock(status_code=200)
    resp_a.json.return_value = {
        "meta": {"results": {"total": 1}},
        "results": [
            {
                "id": "lbl-a",
                "set_id": "set-a",
                "drug_interactions": [
                    "Concomitant use with alpha-adrenergic blockers may cause additive blood pressure lowering."
                ],
                "openfda": {
                    "generic_name": ["DRUGA"],
                    "substance_name": ["DRUGA"],
                },
            }
        ],
    }
    resp_b = MagicMock(status_code=200)
    resp_b.json.return_value = {
        "meta": {"results": {"total": 1}},
        "results": [
            {
                "id": "lbl-b",
                "set_id": "set-b",
                "drug_interactions": ["Standard precautions apply."],
                "openfda": {
                    "generic_name": ["DRUGB"],
                    "substance_name": ["DRUGB"],
                    "pharm_class_epc": ["alpha-Adrenergic Blocker [EPC]"],
                },
            }
        ],
    }
    session.get.side_effect = [resp_a, resp_b]

    engine = _make_engine(cache, session=session)
    confirmed = {
        "DrugA": {"original_name": "DrugA", "rxcui": "1", "name": "DrugA", "ingredients": ["druga"]},
        "DrugB": {"original_name": "DrugB", "rxcui": "2", "name": "DrugB", "ingredients": ["drugb"]},
    }
    res = engine.analyze(["DrugA", "DrugB"], confirmed_products=confirmed)
    assert res["status"] == "success"
    pairs = res["interaction_analysis"]["pairs"]
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair["status"] == "relevant_safety_info"
    assert pair["severity"] is None
    assert pair["evidence"][0]["evidence_type"] == "pharmacological_class"
    assert res["interaction_analysis"]["status"] == "relevant_safety_info"


def test_drug_mentioned_without_interaction_is_rejected(cache: CloudCache) -> None:
    """Negated interaction or boilerplate mention must not be treated as an interaction."""
    session = MagicMock()
    resp_a = MagicMock(status_code=200)
    resp_a.json.return_value = {
        "meta": {"results": {"total": 1}},
        "results": [
            {
                "id": "lbl-1",
                "set_id": "set-1",
                "drug_interactions": [
                    "No clinically significant interaction was observed when drugx was coadministered with drugy.",
                    "Drugx did not alter the pharmacokinetics of drugy.",
                ],
                "warnings": ["This product contains drugy as an inactive comparison note."],
                "openfda": {"generic_name": ["DRUGX"], "substance_name": ["DRUGX"]},
            }
        ],
    }
    resp_404 = MagicMock(status_code=404)
    session.get.side_effect = [resp_a, resp_404, resp_404, resp_404]

    engine = _make_engine(cache, session=session)
    drugs = [
        Drug(raw_name="DrugX", ingredient="drugx", confidence=0.9, source="rxnorm"),
        Drug(raw_name="DrugY", ingredient="drugy", confidence=0.9, source="rxnorm"),
    ]
    interactions = engine.check_interactions(drugs, [])
    assert len(interactions) == 1
    assert interactions[0].severity == "UNKNOWN"
    assert interactions[0].evidence == []


def test_pagination_finds_proof_on_second_page(cache: CloudCache) -> None:
    """When first page has no proof and total > limit, pagination fetches page 2 and finds the proof."""
    session = MagicMock()
    page1 = MagicMock(status_code=200)
    page1.json.return_value = {
        "meta": {"results": {"total": 2}},
        "results": [
            {
                "id": "lbl-p1",
                "set_id": "set-p1",
                "drug_interactions": ["No relevant partner mentioned here."],
                "openfda": {"generic_name": ["DRUGA"], "substance_name": ["DRUGA"]},
            }
        ],
    }
    page2 = MagicMock(status_code=200)
    page2.json.return_value = {
        "meta": {"results": {"total": 2}},
        "results": [
            {
                "id": "lbl-p2",
                "set_id": "set-p2",
                "drug_interactions": [
                    "Coadministration of druga with drugb increases drugb exposure and risk of toxicity."
                ],
                "openfda": {"generic_name": ["DRUGA"], "substance_name": ["DRUGA"]},
            }
        ],
    }
    resp_404 = MagicMock(status_code=404)
    session.get.side_effect = [page1, page2, resp_404, resp_404, resp_404]

    engine = _make_engine(cache, session=session, limit=1, max_labels=5, max_pages=3)
    drugs = [
        Drug(raw_name="DrugA", ingredient="druga", confidence=0.9, source="rxnorm"),
        Drug(raw_name="DrugB", ingredient="drugb", confidence=0.9, source="rxnorm"),
    ]
    interactions = engine.check_interactions(drugs, [])
    assert len(interactions) == 1
    assert interactions[0].evidence
    assert interactions[0].evidence[0]["label_id"] == "lbl-p2"


def test_synonyms_and_salt_stripping_match_across_labels(cache: CloudCache) -> None:
    """Paracetamol/acetaminophen synonym and salt suffix stripping match FDA evidence."""
    session = MagicMock()
    resp_warfarin = MagicMock(status_code=200)
    resp_warfarin.json.return_value = {
        "meta": {"results": {"total": 1}},
        "results": [
            {
                "id": "lbl-warf",
                "set_id": "set-warf",
                "drug_interactions": [
                    "Concomitant use of acetaminophen with warfarin may increase INR and bleeding risk."
                ],
                "openfda": {"generic_name": ["WARFARIN SODIUM"], "substance_name": ["WARFARIN SODIUM"]},
            }
        ],
    }
    resp_404 = MagicMock(status_code=404)
    session.get.side_effect = [resp_warfarin, resp_404, resp_404, resp_404, resp_404, resp_404, resp_404, resp_404, resp_404, resp_404]

    engine = _make_engine(cache, session=session)
    drugs = [
        Drug(raw_name="Warfarin", ingredient="warfarin sodium", confidence=0.9, source="rxnorm"),
        Drug(raw_name="Doliprane", ingredient="paracetamol", confidence=0.9, source="rxnorm"),
    ]
    interactions = engine.check_interactions(drugs, [])
    assert len(interactions) == 1
    assert interactions[0].evidence
    assert "acetaminophen" in interactions[0].evidence[0]["original_excerpt"].lower()


def test_alternative_safety_sections_without_drug_interactions(tmp_path) -> None:
    """Labels lacking drug_interactions still yield evidence from contraindications, boxed_warning, warnings, or clinical_pharmacology."""
    for section_name in ("contraindications", "boxed_warning", "warnings_and_cautions", "precautions", "clinical_pharmacology"):
        local_cache = CloudCache(tmp_path / f"cache_{section_name}.db")
        session = MagicMock()
        resp = MagicMock(status_code=200)
        text = (
            "Concomitant administration with drugb significantly inhibits CYP3A4 metabolism and increases AUC."
            if section_name == "clinical_pharmacology"
            else "Concomitant use with drugb is contraindicated and increases risk of severe toxicity."
        )
        resp.json.return_value = {
            "meta": {"results": {"total": 1}},
            "results": [
                {
                    "id": f"lbl-{section_name}",
                    "set_id": f"set-{section_name}",
                    section_name: [text],
                    "openfda": {"generic_name": ["DRUGA"], "substance_name": ["DRUGA"]},
                }
            ],
        }
        resp_404 = MagicMock(status_code=404)
        session.get.side_effect = [resp, resp_404, resp_404, resp_404]

        engine = _make_engine(local_cache, session=session)
        drugs = [
            Drug(raw_name="DrugA", ingredient="druga", confidence=0.9, source="rxnorm"),
            Drug(raw_name="DrugB", ingredient="drugb", confidence=0.9, source="rxnorm"),
        ]
        interactions = engine.check_interactions(drugs, [])
        assert len(interactions) == 1
        assert interactions[0].evidence, f"Expected evidence for section {section_name}"
        assert interactions[0].evidence[0]["section"] == section_name


def test_deduplication_and_explicit_priority_over_class_evidence(cache: CloudCache) -> None:
    """Identical excerpts across labels are deduplicated and explicit evidence takes priority over class-only."""
    session = MagicMock()
    resp_a = MagicMock(status_code=200)
    resp_a.json.return_value = {
        "meta": {"results": {"total": 2}},
        "results": [
            {
                "id": "lbl-1",
                "set_id": "set-1",
                "drug_interactions": [
                    "Concomitant use of ibuprofen and warfarin increases the risk of gastrointestinal bleeding."
                ],
                "openfda": {"generic_name": ["IBUPROFEN"], "substance_name": ["IBUPROFEN"]},
            },
            {
                "id": "lbl-2",
                "set_id": "set-2",
                "drug_interactions": [
                    "Concomitant use of ibuprofen and warfarin increases the risk of gastrointestinal bleeding."
                ],
                "openfda": {"generic_name": ["IBUPROFEN"], "substance_name": ["IBUPROFEN"]},
            },
        ],
    }
    resp_b = MagicMock(status_code=200)
    resp_b.json.return_value = {
        "meta": {"results": {"total": 1}},
        "results": [
            {
                "id": "lbl-b1",
                "set_id": "set-b1",
                "drug_interactions": [
                    "NSAIDs may increase bleeding risk when combined with anticoagulants."
                ],
                "openfda": {"generic_name": ["WARFARIN"], "substance_name": ["WARFARIN"]},
            }
        ],
    }
    session.get.side_effect = [resp_a, resp_b]

    engine = _make_engine(cache, session=session)
    drugs = [
        Drug(raw_name="Ibuprofen", ingredient="ibuprofen", confidence=0.9, source="rxnorm"),
        Drug(raw_name="Warfarin", ingredient="warfarin", confidence=0.9, source="rxnorm"),
    ]
    interactions = engine.check_interactions(drugs, [])
    assert len(interactions) == 1
    assert len(interactions[0].evidence) == 1
    assert interactions[0].evidence[0]["evidence_type"] == "explicit"


def test_http_and_network_errors_report_technical_error_never_safe(cache: CloudCache) -> None:
    """HTTP 500 or network timeout produces technical_error, never 'Aucun risque' or GREEN."""
    session = MagicMock()
    session.get.side_effect = requests.Timeout("timed out")

    engine = _make_engine(cache, session=session)
    confirmed = {
        "DrugA": {"original_name": "DrugA", "rxcui": "1", "name": "DrugA", "ingredients": ["druga"]},
        "DrugB": {"original_name": "DrugB", "rxcui": "2", "name": "DrugB", "ingredients": ["drugb"]},
    }
    res = engine.analyze(["DrugA", "DrugB"], confirmed_products=confirmed)
    pair = res["interaction_analysis"]["pairs"][0]
    assert pair["status"] == "technical_error"
    assert pair["color"] != "GREEN"
    assert res["interaction_analysis"]["status"] == "technical_error"
    assert res["is_exhaustive"] is False


def test_multi_drug_and_cloud_drug_food_interaction(cache: CloudCache) -> None:
    """Multiple drugs + food in Cloud-only mode evaluates all drug pairs and OpenFDA drug-food evidence."""
    session = MagicMock()
    resp_sim = MagicMock(status_code=200)
    resp_sim.json.return_value = {
        "meta": {"results": {"total": 1}},
        "results": [
            {
                "id": "lbl-sim",
                "set_id": "set-sim",
                "drug_interactions": [
                    "Grapefruit juice increases simvastatin plasma levels and risk of myopathy.",
                    "Concomitant use of amiodarone increases simvastatin exposure and myopathy risk.",
                ],
                "openfda": {"generic_name": ["SIMVASTATIN"], "substance_name": ["SIMVASTATIN"]},
            }
        ],
    }
    resp_404 = MagicMock(status_code=404)
    session.get.side_effect = [resp_sim, resp_404, resp_404, resp_404, resp_404, resp_404, resp_404]

    engine = _make_engine(cache, session=session)
    drugs = [
        Drug(raw_name="Simvastatin", ingredient="simvastatin", confidence=0.9, source="rxnorm"),
        Drug(raw_name="Amiodarone", ingredient="amiodarone", confidence=0.9, source="rxnorm"),
        Drug(raw_name="Metformin", ingredient="metformin", confidence=0.9, source="rxnorm"),
    ]
    interactions = engine.check_interactions(drugs, foods=["pamplemousse"])
    drug_drug = [i for i in interactions if i.kind == "drug_drug"]
    drug_food = [i for i in interactions if i.kind == "drug_food"]
    assert len(drug_drug) == 3
    assert any(i.evidence and "amiodarone" in (i.item_a, i.item_b) for i in drug_drug)
    assert len(drug_food) == 1
    assert drug_food[0].source == "OpenFDA"
    assert "grapefruit" in (drug_food[0].original_excerpt or "").lower()


def test_rxnorm_client_falls_back_to_second_candidate(cache: CloudCache) -> None:
    """RxNormClient tries subsequent approximateTerm candidates when first lacks IN relation."""
    session = MagicMock()
    approx = MagicMock(status_code=200)
    approx.json.return_value = {
        "approximateGroup": {"candidate": [{"rxcui": "111"}, {"rxcui": "222"}]}
    }
    empty_rel = MagicMock(status_code=200)
    empty_rel.json.return_value = {"relatedGroup": {"conceptGroup": []}}
    pin_empty = MagicMock(status_code=200)
    pin_empty.json.return_value = {"relatedGroup": {"conceptGroup": []}}
    good_rel = MagicMock(status_code=200)
    good_rel.json.return_value = {
        "relatedGroup": {"conceptGroup": [{"conceptProperties": [{"name": "Doxazosin"}]}]}
    }
    session.get.side_effect = [approx, empty_rel, pin_empty, good_rel]

    rx = RxNormClient(
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(True),
        session=session,
    )
    assert rx.normalize("Cardura") == ("222", "doxazosin")
