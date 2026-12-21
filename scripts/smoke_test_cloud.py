"""Real-network smoke test for the MedClash Cloud layer.

Usage:
    python scripts/smoke_test_cloud.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.cloud_engine import CloudEngine
from services.config import load_config
from services.models import Drug, Interaction


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config()
    engine = CloudEngine(config=config)

    print("=== 1. Health Check & Gemini Models ===")
    health = engine.health_check()
    print("Health:", health)
    available_models = engine.gemini_client.list_available_models()
    print(f"Available Gemini models ({len(available_models)}): {available_models[:10]}")
    print("Selected Gemini model:", engine.gemini_client.selected_model or config.GEMINI_MODEL)

    print("\n=== 2. RxNorm Normalization ===")
    for name in ("Advil", "Doliprane", "Coumadine"):
        res = engine.rxnorm_client.normalize(name)
        print(f"RxNorm({name!r}) -> {res}")

    print("\n=== 3. OpenFDA 'warfarin' ===")
    fda_texts = engine.openfda_client.get_interaction_text("warfarin")
    assert isinstance(fda_texts, list)
    print(f"OpenFDA('warfarin') -> {len(fda_texts)} snippet(s); first 160 chars: {(fda_texts[0][:160] if fda_texts else 'NONE')!r}")

    print("\n=== 4. Full Flow: Aspirine + Warfarine ===")
    d_asp = engine.normalize_drug("Aspirine")
    d_war = engine.normalize_drug("Warfarine")
    print("Normalized:", d_asp, d_war)
    assert isinstance(d_asp, Drug) and isinstance(d_war, Drug)

    interactions_1 = engine.check_interactions([d_asp, d_war], foods=[])
    explained_1 = engine.explain(interactions_1)
    for inter in explained_1:
        assert isinstance(inter, Interaction)
        print(
            f"  [{inter.severity}] {inter.title} | source={inter.source} | degraded={inter.degraded}\n"
            f"    explanation: {inter.explanation_fr}\n"
            f"    questions: {inter.pharmacist_questions}"
        )

    print("\n=== 5. Full Flow: Simvastatine + pamplemousse ===")
    d_sim = engine.normalize_drug("Simvastatine")
    print("Normalized:", d_sim)
    interactions_2 = engine.check_interactions([d_sim], foods=["pamplemousse"])
    explained_2 = engine.explain(interactions_2)
    print(f"Found {len(explained_2)} interaction(s):")
    for inter in explained_2:
        assert isinstance(inter, Interaction)
        print(
            f"  [{inter.severity}] {inter.title} | source={inter.source} | degraded={inter.degraded}\n"
            f"    explanation: {inter.explanation_fr}\n"
            f"    questions: {inter.pharmacist_questions}"
        )

    print("\nSmoke test completed without exceptions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
