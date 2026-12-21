"""Reproduce the exact UI Analyser flow without Flet UI to trace every step and exception."""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.cloud_engine import CloudEngine
from services.explainer import Explainer
from services.gemini_service import GeminiService
from services.ingredient_resolver import IngredientResolver
from services.interaction_store import InteractionStore
from services.network_checker import NetworkChecker
from services.openfda_service import OpenFDAService
from services.sync_manager import SyncManager
from ui.mobile_view import _confirmed_identity_records, _resolve_medications_for_ui
from ui.results_view import format_results_as_text


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    gemini_service = GeminiService()
    resolver = IngredientResolver(cache_db_path="data/medclash_cache.db")
    store = InteractionStore("data/medclash_local.db")
    explainer = Explainer(gemini_service)
    openfda = OpenFDAService()
    engine = CloudEngine(resolver, store, explainer, openfda=openfda)
    network_checker = NetworkChecker()
    sync_manager = SyncManager(network_checker, engine)

    meds = ["Advil", "Coumadine"]
    foods = [""]

    print("=== STEP 1: _resolve_medications_for_ui ===")
    resolved = _resolve_medications_for_ui(resolver, meds)
    print("resolved:", resolved)

    print("\n=== STEP 2: _confirmed_identity_records ===")
    selections: dict[int, str] = {}
    for idx, med in enumerate(resolved.get("medications", [])):
        cands = med.get("candidates") or []
        if cands:
            selections[idx] = cands[0]["rxcui"]
    records, missing = _confirmed_identity_records(resolved.get("medications", []), selections)
    print("missing_selection:", missing)
    print("records:", records)

    print("\n=== STEP 3: engine.analyze (direct, no silent except) ===")
    confirmed_map = {
        str(item.get("original_name", "")): item
        for item in records
        if isinstance(item, dict) and item.get("original_name")
    } or None
    try:
        direct_res = engine.analyze(
            [r["original_name"] for r in records],
            foods=foods,
            confirmed_products=confirmed_map,
        )
        print("direct engine.analyze result:", direct_res)
    except Exception:
        print("EXCEPTION in engine.analyze:")
        traceback.print_exc()

    print("\n=== STEP 4: sync_manager.analyze ===")
    sync_res = sync_manager.analyze(
        [r["original_name"] for r in records],
        foods=foods,
        confirmed_identities=records,
    )
    print("sync_manager.analyze result:", sync_res)

    print("\n=== STEP 5: format_results_as_text (export) ===")
    print(format_results_as_text(sync_res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
