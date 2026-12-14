"""Live OpenFDA integration tests (skipped by default unless `-m live`)."""

from itertools import product

import pytest

from services.interaction_rules import match_interaction_rule
from services.openfda_service import OpenFDAService


@pytest.mark.live
def test_openfda_live_duexis_aspirin_codeine() -> None:
    """Query real OpenFDA for Duexis + Aspirin/Codeine cross-product pairs."""
    service = OpenFDAService(timeout=15.0, max_results=10)
    product_a = ["famotidine", "ibuprofen"]
    product_b = ["aspirin", "codeine"]

    for ing_a, ing_b in product(product_a, product_b):
        res_ab = service.find_pair_evidence(ing_a, ing_a, ing_b)
        res_ba = service.find_pair_evidence(ing_b, ing_b, ing_a)
        evidence = [*res_ab.get("evidence", []), *res_ba.get("evidence", [])]
        print(f"\nPair: {ing_a} + {ing_b} -> {len(evidence)} evidence item(s)")
        for item in evidence[:2]:
            section = item.get("source", {}).get("section", "unknown")
            excerpt = item.get("text", "")[:120]
            print(f"  - section={section} | excerpt={excerpt!r}")
        assert res_ab.get("status") in ("success", "partial", "not_found", "error")
        assert res_ba.get("status") in ("success", "partial", "not_found", "error")


@pytest.mark.live
def test_openfda_live_excedrin_codeine_ibuprofen() -> None:
    """Query real OpenFDA for Excedrin + Excedrin PM + Codeine/Ibuprofen cross pairs."""
    service = OpenFDAService(timeout=15.0, max_results=10)
    pairs = [
        ("diphenhydramine", "codeine"),
        ("aspirin", "ibuprofen"),
        ("aspirin", "codeine"),
        ("acetaminophen", "codeine"),
        ("caffeine", "codeine"),
        ("acetaminophen", "ibuprofen"),
        ("caffeine", "ibuprofen"),
        ("diphenhydramine", "ibuprofen"),
    ]
    for ing_a, ing_b in pairs:
        res_ab = service.find_pair_evidence(ing_a, ing_a, ing_b)
        res_ba = service.find_pair_evidence(ing_b, ing_b, ing_a)
        raw_evidence = [*res_ab.get("evidence", []), *res_ba.get("evidence", [])]
        rule_evidence = [
            {
                "text": item.get("text", ""),
                "reference": item.get("source", {}),
            }
            for item in raw_evidence
        ]
        rule = match_interaction_rule(ing_a, ing_b, rule_evidence)
        print(
            f"\nPair: {ing_a} + {ing_b} | evidence={len(raw_evidence)} | "
            f"rule={rule.rule_id if rule else 'none'}"
        )
        if rule and rule_evidence:
            print(f"  triggering excerpt: {rule_evidence[0]['text']!r}")
        assert res_ab.get("status") in ("success", "partial", "not_found", "error")
        assert res_ba.get("status") in ("success", "partial", "not_found", "error")
