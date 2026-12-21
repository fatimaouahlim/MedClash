"""Fetch and cache official OpenFDA drug interaction excerpts for offline DB build."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import ssl
import urllib.parse
import urllib.request

import certifi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = PROJECT_ROOT / "data" / "openfda_cache.json"

CORE_GENERICS: tuple[str, ...] = (
    "warfarin",
    "apixaban",
    "rivaroxaban",
    "clopidogrel",
    "acetylsalicylic acid",
    "ibuprofen",
    "naproxen",
    "diclofenac",
    "acetaminophen",
    "tramadol",
    "atorvastatin",
    "simvastatin",
    "amlodipine",
    "ramipril",
    "losartan",
    "furosemide",
    "spironolactone",
    "amiodarone",
    "digoxin",
    "metformin",
    "levothyroxine",
    "omeprazole",
    "amoxicillin",
    "ciprofloxacin",
    "azithromycin",
    "clarithromycin",
    "metronidazole",
    "fluconazole",
    "fluoxetine",
    "sertraline",
    "alprazolam",
    "carbamazepine",
    "lithium carbonate",
)

OPENFDA_QUERY_ALIASES: dict[str, str] = {
    "acetylsalicylic acid": "ASPIRIN",
    "lithium carbonate": "LITHIUM CARBONATE",
    "valproic acid": "VALPROIC ACID",
    "iron": "FERROUS SULFATE",
}

WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(text: str, max_len: int = 1200) -> str:
    cleaned = WHITESPACE_RE.sub(" ", text).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip() + "..."
    return cleaned


def fetch_one_drug(generic_name: str, ssl_ctx: ssl.SSLContext) -> tuple[str, dict[str, str] | None]:
    """Query OpenFDA drug/label.json for a single generic drug."""
    query_name = OPENFDA_QUERY_ALIASES.get(generic_name, generic_name.upper())
    encoded = urllib.parse.quote(f'openfda.generic_name:"{query_name}"', safe="")
    url = f"https://api.fda.gov/drug/label.json?search={encoded}&limit=1"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "MedClash-Builder/1.0"})
        with urllib.request.urlopen(req, timeout=5, context=ssl_ctx) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        results = payload.get("results") or []
        if not results:
            return generic_name, None
        label = results[0]
        openfda_meta = label.get("openfda") or {}
        rxcui_list = openfda_meta.get("rxcui") or []
        interactions_list = label.get("drug_interactions") or []
        boxed_list = label.get("boxed_warning") or []
        warnings_list = label.get("warnings_and_cautions") or label.get("warnings") or []

        interactions_text = _clean_text(interactions_list[0], 1800) if interactions_list else ""
        boxed_text = _clean_text(boxed_list[0], 500) if boxed_list else ""
        if not interactions_text and warnings_list:
            interactions_text = _clean_text(warnings_list[0], 1200)

        if not interactions_text and not boxed_text:
            return generic_name, None

        return generic_name, {
            "rxnorm_rxcui": str(rxcui_list[0]) if rxcui_list else "",
            "drug_interactions_text": interactions_text,
            "boxed_warning": boxed_text,
            "source_url": url,
        }
    except Exception:
        return generic_name, None


def main() -> None:
    """Fetch OpenFDA safety snippets in parallel and save to data/openfda_cache.json."""
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    cache: dict[str, dict[str, str]] = {}

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(fetch_one_drug, drug, ssl_ctx): drug for drug in CORE_GENERICS}
        for future in as_completed(futures):
            generic_name, record = future.result()
            if record is not None:
                cache[generic_name] = record

    ordered = dict(sorted(cache.items(), key=lambda kv: kv[0]))
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(
        json.dumps(ordered, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Cached OpenFDA labels for {len(ordered)}/{len(CORE_GENERICS)} medications -> {CACHE_PATH}")


if __name__ == "__main__":
    main()
