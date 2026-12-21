"""Unit tests for the MedClash Cloud layer (mocked requests and Gemini SDK)."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from services.cache import CloudCache, TTL_RXNORM_DAYS
from services.cloud_engine import CloudEngine
from services.config import CloudConfig
from services.gemini_client import GeminiClient
from services.models import Drug, Interaction, OcrUnavailableError
from services.openfda_client import OpenFDAClient
from services.rxnorm_client import RxNormClient
from tests.fixtures.create_mini_db import create_mini_interactions_db


def _make_config(**overrides: object) -> CloudConfig:
    defaults = dict(
        GEMINI_API_KEY="test-key",
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_FALLBACK_MODELS=["gemini-3.5-flash-lite", "gemini-2.5-flash"],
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
def mini_db(tmp_path: Path) -> Path:
    return create_mini_interactions_db(tmp_path / "mini_local.db")


@pytest.fixture()
def cache(tmp_path: Path) -> CloudCache:
    return CloudCache(tmp_path / "cloud_cache.db")


def test_normalize_advil_to_ibuprofen_via_rxnorm_and_cache(tmp_path: Path, cache: CloudCache) -> None:
    """Advil normalizes to ibuprofen via RxNorm and subsequent calls hit cache without network."""
    empty_local_db = tmp_path / "empty_local.db"
    session = MagicMock()

    approx_resp = MagicMock(status_code=200)
    approx_resp.json.return_value = {"approximateGroup": {"candidate": [{"rxcui": "153010"}]}}
    related_resp = MagicMock(status_code=200)
    related_resp.json.return_value = {
        "relatedGroup": {"conceptGroup": [{"conceptProperties": [{"name": "Ibuprofen"}]}]}
    }
    session.get.side_effect = [approx_resp, related_resp]

    rx = RxNormClient(
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(True),
        session=session,
    )
    gem = GeminiClient(config=_make_config(GEMINI_API_KEY=""), network_checker=_online_checker(True))
    engine = CloudEngine(
        local_db_path=empty_local_db,
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(True),
        gemini_client=gem,
        rxnorm_client=rx,
    )

    first = engine.normalize_drug("Advil")
    assert first.ingredient == "ibuprofen"
    assert first.rxcui == "153010"
    assert first.source == "rxnorm"
    assert session.get.call_count == 2

    # Second call must hit CloudCache without any HTTP request
    session.get.reset_mock()
    second = engine.normalize_drug("Advil")
    assert second.ingredient == "ibuprofen"
    assert second.rxcui == "153010"
    assert second.source.startswith("cache:")
    assert session.get.call_count == 0


def test_gemini_429_then_success() -> None:
    """Gemini retries on 429 respecting retry delay and succeeds on the next attempt."""
    class RateLimitError(Exception):
        status_code = 429
        retry_delay = 0.01

    mock_sdk = MagicMock()
    mock_sdk.models.list.return_value = [SimpleNamespace(name="models/gemini-3.5-flash-lite")]
    ok_response = SimpleNamespace(
        text='[{"title": "Aspirine + Warfarine", "explanation_fr": "Risque de saignement.", "pharmacist_questions": ["Q1", "Q2", "Q3"]}]'
    )
    mock_sdk.models.generate_content.side_effect = [RateLimitError("429 retry in 0.01s"), ok_response]

    client = GeminiClient(
        config=_make_config(),
        network_checker=_online_checker(True),
        client=mock_sdk,
    )
    with patch("services.gemini_client.time.sleep"):
        res = client.explain_batch(
            [{"item_a": "aspirin", "item_b": "warfarin", "severity": "RED", "description_source": "Bleeding"}]
        )
    assert res is not None
    assert len(res) == 1
    assert res[0]["title"] == "Aspirine + Warfarine"
    assert mock_sdk.models.generate_content.call_count == 2


def test_gemini_unavailable_triggers_local_fallback(mini_db: Path, cache: CloudCache) -> None:
    """When Gemini is completely unavailable, explain() uses local templates and marks degraded=True."""
    gem = GeminiClient(
        config=_make_config(GEMINI_API_KEY=""),
        network_checker=_online_checker(False),
    )
    engine = CloudEngine(
        local_db_path=mini_db,
        config=_make_config(GEMINI_API_KEY=""),
        cache=cache,
        network_checker=_online_checker(False),
        gemini_client=gem,
    )
    interactions = [
        Interaction(
            item_a="aspirin",
            item_b="warfarin",
            kind="drug_drug",
            severity="RED",
            title="aspirin + warfarin",
            explanation_fr="Raw source",
            source="DDInter 2.0",
        )
    ]
    explained = engine.explain(interactions)
    assert len(explained) == 1
    assert explained[0].degraded is True
    assert len(explained[0].pharmacist_questions) == 3
    assert "aspirin" in explained[0].explanation_fr


def test_openfda_404_returns_empty_without_error(cache: CloudCache) -> None:
    """OpenFDA 404 is treated as a normal empty result and cached."""
    session = MagicMock()
    session.get.return_value = MagicMock(status_code=404)

    fda = OpenFDAClient(
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(True),
        session=session,
    )
    texts = fda.get_interaction_text("unknown_substance_xyz")
    assert texts == []
    assert session.get.call_count == 3

    # Cached empty result avoids another network call
    session.get.reset_mock()
    assert fda.get_interaction_text("unknown_substance_xyz") == []
    assert session.get.call_count == 0


def test_unknown_pair_returns_unknown_and_sorts_correctly(mini_db: Path, cache: CloudCache) -> None:
    """A pair absent from local DB and OpenFDA returns UNKNOWN; sorting is RED, YELLOW, UNKNOWN, GREEN."""
    session = MagicMock()
    session.get.return_value = MagicMock(status_code=404)

    fda = OpenFDAClient(
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(True),
        session=session,
    )
    engine = CloudEngine(
        local_db_path=mini_db,
        config=_make_config(GEMINI_API_KEY=""),
        cache=cache,
        network_checker=_online_checker(True),
        openfda_client=fda,
    )
    drugs = [
        Drug(raw_name="Aspirin", ingredient="aspirin", confidence=1.0, source="local_db"),
        Drug(raw_name="Warfarin", ingredient="warfarin", confidence=1.0, source="local_db"),
        Drug(raw_name="Codeine", ingredient="codeine", confidence=1.0, source="local_db"),
        Drug(raw_name="MysteryDrug", ingredient="mysterydrug", confidence=0.5, source="rxnorm"),
    ]
    interactions = engine.check_interactions(drugs, foods=["pamplemousse", "banane"])
    severities = [i.severity for i in interactions]

    # Verify RED comes before YELLOW, UNKNOWN, GREEN
    assert severities == sorted(severities, key=lambda s: {"RED": 0, "YELLOW": 1, "UNKNOWN": 2, "GREEN": 3}[s])
    # MysteryDrug pairs should be UNKNOWN
    mystery_pairs = [i for i in interactions if "mysterydrug" in (i.item_a, i.item_b)]
    assert mystery_pairs and all(i.severity == "UNKNOWN" for i in mystery_pairs)
    # Food without data (banane) is silent (not emitted)
    assert not any(i.kind == "drug_food" and "banane" in i.item_b.casefold() for i in interactions)


def test_cache_hit_without_network_call(mini_db: Path, cache: CloudCache) -> None:
    """Cached normalization and explanation entries are served with zero network calls."""
    cache.set(
        "norm:doliprane",
        {"ingredient": "acetaminophen", "rxcui": "161", "confidence": 0.9, "source": "rxnorm"},
        TTL_RXNORM_DAYS,
    )
    mock_rx = MagicMock()
    mock_gem = MagicMock()
    engine = CloudEngine(
        local_db_path=mini_db,
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(False),
        gemini_client=mock_gem,
        rxnorm_client=mock_rx,
    )
    drug = engine.normalize_drug("Doliprane")
    assert drug.ingredient == "acetaminophen"
    assert drug.rxcui == "161"
    mock_rx.normalize.assert_not_called()
    mock_gem.normalize_drug_name.assert_not_called()


def test_gemini_invalid_json_schema_triggers_fallback(mini_db: Path, cache: CloudCache) -> None:
    """Invalid JSON or wrong schema returned by Gemini triggers degraded local fallback."""
    mock_sdk = MagicMock()
    mock_sdk.models.list.return_value = [SimpleNamespace(name="models/gemini-3.5-flash-lite")]
    # Missing required pharmacist_questions (only 1 instead of 3)
    mock_sdk.models.generate_content.return_value = SimpleNamespace(
        text='[{"title": "Test", "explanation_fr": "Court.", "pharmacist_questions": ["Only one"]}]'
    )
    gem = GeminiClient(
        config=_make_config(),
        network_checker=_online_checker(True),
        client=mock_sdk,
    )
    engine = CloudEngine(
        local_db_path=mini_db,
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(True),
        gemini_client=gem,
    )
    interactions = [
        Interaction(
            item_a="aspirin",
            item_b="ibuprofen",
            kind="drug_drug",
            severity="YELLOW",
            title="aspirin + ibuprofen",
            explanation_fr="Source text",
            source="DDInter 2.0",
        )
    ]
    res = engine.explain(interactions)
    assert res[0].degraded is True
    assert len(res[0].pharmacist_questions) == 3


def test_ocr_unavailable_raises_domain_error(mini_db: Path, cache: CloudCache) -> None:
    """When Gemini Vision and pytesseract both fail, extract_drugs_from_image raises OcrUnavailableError."""
    buf = io.BytesIO()
    Image.new("RGB", (200, 100), color="white").save(buf, format="JPEG")
    gem = GeminiClient(config=_make_config(GEMINI_API_KEY=""), network_checker=_online_checker(False))
    engine = CloudEngine(
        local_db_path=mini_db,
        config=_make_config(GEMINI_API_KEY=""),
        cache=cache,
        network_checker=_online_checker(False),
        gemini_client=gem,
    )
    with patch.object(engine, "_try_pytesseract", return_value=""):
        with pytest.raises(OcrUnavailableError):
            engine.extract_drugs_from_image(buf.getvalue(), "image/jpeg")


def test_gemini_meta_response_preserves_explicit_fda_proof(tmp_path: Path, cache: CloudCache) -> None:
    """When OpenFDA has an explicit proof, a meta Gemini response does NOT suppress the proof."""
    mock_fda = MagicMock()
    mock_fda.get_interaction_labels.side_effect = [
        [
            {
                "label_id": "lbl-1",
                "set_id": "set-1",
                "section": "drug_interactions",
                "texts": ["Concomitant use of ibuprofen and warfarin increases risk of bleeding."],
                "url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=set-1",
                "provenance": "OpenFDA",
            }
        ],
        [],
    ]
    mock_gem = MagicMock()
    mock_gem.classify_fda_text.return_value = {
        "severity": "YELLOW",
        "title": "Meta",
        "explanation_fr": "Le texte fourni ne mentionne pas le médicament.",
    }

    engine = CloudEngine(
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(True),
        gemini_client=mock_gem,
        openfda_client=mock_fda,
    )
    drugs = [
        Drug(raw_name="Advil", ingredient="ibuprofen", confidence=0.9, source="rxnorm"),
        Drug(raw_name="Coumadine", ingredient="warfarin", confidence=0.9, source="rxnorm"),
    ]
    interactions = engine.check_interactions(drugs, [])
    assert len(interactions) == 1
    card = interactions[0]
    assert card.degraded is True
    assert card.source == "OpenFDA"
    assert card.original_excerpt is not None and "warfarin" in card.original_excerpt.lower()
    assert len(card.evidence) == 1


def test_class_only_mention_without_explicit_drug_is_not_confirmed(cache: CloudCache) -> None:
    """Mention of a pharmacological class ('alpha-blockers') without naming the drug returns UNKNOWN."""
    mock_fda = MagicMock()
    mock_fda.get_interaction_labels.side_effect = [
        [
            {
                "label_id": "lbl-sil-1",
                "set_id": "set-sil-1",
                "section": "drug_interactions",
                "texts": ["Caution is advised when PDE5 inhibitors are coadministered with alpha-blockers."],
                "url": "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=set-sil-1",
                "provenance": "OpenFDA",
            }
        ],
        [],
    ]
    mock_gem = MagicMock()
    engine = CloudEngine(
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(True),
        gemini_client=mock_gem,
        openfda_client=mock_fda,
    )
    drugs = [
        Drug(raw_name="Sildenafil", ingredient="sildenafil", confidence=0.9, source="rxnorm"),
        Drug(raw_name="Doxazosin", ingredient="doxazosin", confidence=0.9, source="rxnorm"),
    ]
    interactions = engine.check_interactions(drugs, [])
    assert len(interactions) == 1
    assert interactions[0].severity == "UNKNOWN"
    mock_gem.classify_fda_text.assert_not_called()


def test_sqlite_priority_ibuprofen_warfarin_without_network(mini_db: Path, cache: CloudCache) -> None:
    """When local DB is populated, ibuprofen + warfarin responds from SQLite with zero network calls."""
    mock_fda = MagicMock()
    mock_gem = MagicMock()
    engine = CloudEngine(
        local_db_path=mini_db,
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(False),
        gemini_client=mock_gem,
        openfda_client=mock_fda,
    )
    drugs = [
        Drug(raw_name="Advil", ingredient="ibuprofen", confidence=0.95, source="local_db"),
        Drug(raw_name="Coumadine", ingredient="warfarin", confidence=0.95, source="local_db"),
    ]
    interactions = engine.check_interactions(drugs, [])
    assert len(interactions) == 1
    assert interactions[0].severity == "RED"
    assert interactions[0].source == "DDInter 2.0"
    mock_fda.get_interaction_text.assert_not_called()
    mock_gem.classify_fda_text.assert_not_called()


def test_ui_button_flow_advil_coumadine_integration(tmp_path: Path, cache: CloudCache) -> None:
    """Integration test calling SyncManager.analyze (same entry point as UI Analyser button) with Advil + Coumadine."""
    from services.interaction_store import InteractionStore
    from services.sync_manager import SyncManager
    from ui.results_view import format_results_as_text

    # Point InteractionStore to an unpopulated DB (like data/medclash_local.db currently)
    unpopulated_db = tmp_path / "unpopulated.db"
    unpopulated_db.touch()
    store = InteractionStore(str(unpopulated_db))

    mock_fda = MagicMock()
    mock_fda.get_interaction_text.side_effect = [
        [],
        ["Concomitant use of ibuprofen and warfarin increases the risk of serious bleeding."],
    ]
    mock_gem = MagicMock()
    mock_gem.classify_fda_text.return_value = {
        "severity": "RED",
        "title": "Ibuprofène + Warfarine",
        "explanation_fr": "Risque majeur de saignement.",
    }
    mock_gem.explain_batch.return_value = [
        {
            "title": "Ibuprofène + Warfarine",
            "explanation_fr": "L'association augmente le risque de saignement. Consultez un professionnel de santé.",
            "pharmacist_questions": ["Q1 ?", "Q2 ?", "Q3 ?"],
        }
    ]

    engine = CloudEngine(
        resolver=None,
        store=store,
        explainer=None,
        local_db_path=unpopulated_db,
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(True),
        gemini_client=mock_gem,
        openfda_client=mock_fda,
    )
    sync = SyncManager(_online_checker(True), engine, cache_db_path=str(tmp_path / "sync_cache.db"))

    confirmed_identities = [
        {
            "original_name": "Advil",
            "name": "Ibuprofène",
            "rxnorm_name": "Advil",
            "display_name_fr": "Ibuprofène",
            "rxcui": "153010",
            "ingredients": ["ibuprofen"],
        },
        {
            "original_name": "Coumadine",
            "name": "Warfarine",
            "rxnorm_name": "Coumadin",
            "display_name_fr": "Warfarine",
            "rxcui": "202421",
            "ingredients": ["warfarin"],
        },
    ]

    result = sync.analyze(
        ["Advil", "Coumadine"],
        foods=[],
        confirmed_identities=confirmed_identities,
    )

    assert result["status"] == "success"
    assert result["error_kind"] is None
    assert len(result["medications"]) == 2
    assert {m["active_ingredients"][0] for m in result["medications"]} == {"ibuprofen", "warfarin"}
    pairs = result["interaction_analysis"]["pairs"]
    assert len(pairs) >= 1
    assert pairs[0]["color"] == "RED"

    exported = format_results_as_text(result)
    assert "Non disponible" not in exported
    assert "Erreur de l'analyse" not in exported
    assert "[ROUGE]" in exported


def test_sildenafil_doxazosin_multi_label_explicit_proof_and_gemini_down(cache: CloudCache) -> None:
    """Sildenafil label #2 explicitly naming doxazosin is found and preserved even if Gemini fails."""
    session = MagicMock()
    resp_sil = MagicMock(status_code=200)
    resp_sil.json.return_value = {
        "results": [
            {
                "id": "lbl-0",
                "set_id": "set-0",
                "drug_interactions": ["No mention of alpha blocker here."],
                "openfda": {"generic_name": ["SILDENAFIL CITRATE"]},
            },
            {
                "id": "e785ec65-b5e8-693c-e053-2995a90aa9e7",
                "set_id": "06571775-b651-4e23-a35b-88392aae7e13",
                "drug_interactions": [
                    "In drug-drug interaction studies, sildenafil and the alpha-blocker doxazosin "
                    "were administered simultaneously resulting in additive blood pressure lowering effects (hypotension)."
                ],
                "openfda": {"generic_name": ["SILDENAFIL"], "brand_name": ["Sildenafil"]},
            },
        ]
    }
    resp_404 = MagicMock(status_code=404)
    session.get.side_effect = [resp_sil, resp_404, resp_404, resp_404]

    fda = OpenFDAClient(
        config=_make_config(),
        cache=cache,
        network_checker=_online_checker(True),
        session=session,
    )
    gem_down = GeminiClient(config=_make_config(GEMINI_API_KEY=""), network_checker=_online_checker(False))

    # Cloud-only: no SQLite file, no InteractionStore
    engine = CloudEngine(
        store=None,
        local_db_path=None,
        config=_make_config(GEMINI_API_KEY=""),
        cache=cache,
        network_checker=_online_checker(True),
        gemini_client=gem_down,
        openfda_client=fda,
    )
    assert engine.store is None
    assert engine.local_db_path is None

    drugs = [
        Drug(raw_name="Sildenafil", ingredient="sildenafil", confidence=0.9, source="rxnorm"),
        Drug(raw_name="Doxazosin", ingredient="doxazosin", confidence=0.9, source="rxnorm"),
    ]
    interactions = engine.check_interactions(drugs, [])
    assert len(interactions) == 1
    inter = interactions[0]
    assert inter.degraded is True
    assert inter.source == "OpenFDA"
    assert inter.original_excerpt is not None and "doxazosin" in inter.original_excerpt.lower()
    assert inter.evidence[0]["label_id"] == "e785ec65-b5e8-693c-e053-2995a90aa9e7"
    assert "06571775-b651-4e23-a35b-88392aae7e13" in inter.evidence[0]["url"]

    # Also verify legacy analyze() without InteractionStore preserves the FDA proof
    confirmed = {
        "Sildenafil": {"original_name": "Sildenafil", "rxcui": "136411", "name": "Sildénafil", "ingredients": ["sildenafil"]},
        "Doxazosin": {"original_name": "Doxazosin", "rxcui": "49276", "name": "Doxazosine", "ingredients": ["doxazosin"]},
    }
    res = engine.analyze(["Sildenafil", "Doxazosin"], confirmed_products=confirmed)
    assert res["status"] == "success"
    pairs = res["interaction_analysis"]["pairs"]
    assert len(pairs) == 1
    assert pairs[0]["status"] == "interaction_found"
    assert pairs[0]["severity"] is None  # No invented severity when Gemini/source didn't give one
    assert pairs[0]["evidence"][0]["label_id"] == "e785ec65-b5e8-693c-e053-2995a90aa9e7"


def test_cloud_works_without_sqlite_or_interaction_store(cache: CloudCache) -> None:
    """CloudEngine runs without any SQLite local DB or InteractionStore, and never produces fake GREEN."""
    mock_fda = MagicMock()
    mock_fda.get_interaction_labels.return_value = []
    engine = CloudEngine(
        store=None,
        local_db_path=None,
        config=_make_config(GEMINI_API_KEY=""),
        cache=cache,
        network_checker=_online_checker(True),
        openfda_client=mock_fda,
    )
    with patch("services.cloud_engine.sqlite3.connect") as mock_sql, patch(
        "services.interaction_store.InteractionStore"
    ) as mock_store_cls:
        drugs = [
            Drug(raw_name="DrugA", ingredient="druga", confidence=0.9, source="rxnorm"),
            Drug(raw_name="DrugB", ingredient="drugb", confidence=0.9, source="rxnorm"),
        ]
        interactions = engine.check_interactions(drugs, [])
        assert all("medclash_local" not in str(c) for c in mock_sql.call_args_list)
        mock_store_cls.assert_not_called()
        assert len(interactions) == 1
        assert interactions[0].severity == "UNKNOWN"



