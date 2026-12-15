"""Build the offline MedClash SQLite database from DDInter 2.0 CSV files.

Reads all CSV files from ``data/raw/``, normalizes column names and drug
identifiers, maps DDInter severity levels to MedClash traffic-light levels,
deduplicates interaction pairs, seeds French/international brand synonyms and
drug-food interactions, creates SQLite indexes, and prints summary statistics.
"""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.clinical_explanations import explain_drug_interaction

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OPENFDA_CACHE_PATH = PROJECT_ROOT / "data" / "openfda_cache.json"
DB_PATH = PROJECT_ROOT / "data" / "medclash_local.db"

SEVERITY_MAPPING: dict[str, str] = {
    "major": "RED",
    "moderate": "YELLOW",
    "minor": "GREEN",
}

SEVERITY_PRIORITY: dict[str, int] = {
    "RED": 3,
    "YELLOW": 2,
    "GREEN": 1,
}

SEVERITY_DEFAULT_DESCRIPTIONS: dict[str, str] = {
    "RED": (
        "Interaction majeure détectée entre {drug_a} et {drug_b}. "
        "Cette association présente un risque clinique élevé et nécessite "
        "un avis médical ou pharmaceutique urgent."
    ),
    "YELLOW": (
        "Interaction modérée détectée entre {drug_a} et {drug_b}. "
        "Une surveillance clinique ou un ajustement de prise peut être nécessaire."
    ),
    "GREEN": (
        "Interaction mineure détectée entre {drug_a} et {drug_b}. "
        "Le risque est généralement faible mais mérite d'être signalé."
    ),
}

# Initial dictionary of 90+ common French and international brand/molecule aliases
# mapped to lowercase active molecules compatible with DDInter 2.0.
INITIAL_DRUG_SYNONYMS: dict[str, str] = {
    # Antalgiques / Anti-inflammatoires
    "advil": "ibuprofen",
    "brufen": "ibuprofen",
    "nurofen": "ibuprofen",
    "spifen": "ibuprofen",
    "antarene": "ibuprofen",
    "ibuprofene": "ibuprofen",
    "ibuprofène": "ibuprofen",
    "doliprane": "acetaminophen",
    "dafalgan": "acetaminophen",
    "efferalgan": "acetaminophen",
    "panadol": "acetaminophen",
    "tylenol": "acetaminophen",
    "paracetamol": "acetaminophen",
    "paracétamol": "acetaminophen",
    "aspirine": "acetylsalicylic acid",
    "aspirin": "acetylsalicylic acid",
    "kardegic": "acetylsalicylic acid",
    "aspegic": "acetylsalicylic acid",
    "aspégic": "acetylsalicylic acid",
    "aspro": "acetylsalicylic acid",
    "acide acetylsalicylique": "acetylsalicylic acid",
    "acide acétylsalicylique": "acetylsalicylic acid",
    "voltarene": "diclofenac",
    "voltarène": "diclofenac",
    "flector": "diclofenac",
    "profenid": "ketoprofen",
    "profénid": "ketoprofen",
    "ketum": "ketoprofen",
    "apranax": "naproxen",
    "naprosyne": "naproxen",
    "aleve": "naproxen",
    "celebrex": "celecoxib",
    "topalgic": "tramadol",
    "contramal": "tramadol",
    # Anticoagulants / Antiagrégants
    "coumadine": "warfarin",
    "coumadin": "warfarin",
    "warfarine": "warfarin",
    "sintrom": "acenocoumarol",
    "eliquis": "apixaban",
    "xarelto": "rivaroxaban",
    "plavix": "clopidogrel",
    "brilique": "ticagrelor",
    "lovenox": "enoxaparin",
    # Cardiovasculaires / Statines
    "tahor": "atorvastatin",
    "lipitor": "atorvastatin",
    "atorvastatine": "atorvastatin",
    "zocor": "simvastatin",
    "simvastatine": "simvastatin",
    "crestor": "rosuvastatin",
    "elisor": "pravastatin",
    "vasten": "pravastatin",
    "amlor": "amlodipine",
    "triatec": "ramipril",
    "coversyl": "perindopril",
    "cozaar": "losartan",
    "tareg": "valsartan",
    "cardensiel": "bisoprolol",
    "detensiel": "bisoprolol",
    "avlocardyl": "propranolol",
    "lasilix": "furosemide",
    "aldactone": "spironolactone",
    "cordarone": "amiodarone",
    "digoxine": "digoxin",
    # Métabolisme / Gastro-entérologie / Thyroïde
    "glucophage": "metformin",
    "stagid": "metformin",
    "metformine": "metformin",
    "januvia": "sitagliptin",
    "ozempic": "semaglutide",
    "levothyrox": "levothyroxine",
    "l-thyroxine": "levothyroxine",
    "mopral": "omeprazole",
    "omeprazole": "omeprazole",
    "oméprazole": "omeprazole",
    "inexium": "esomeprazole",
    "pariet": "rabeprazole",
    "ogast": "lansoprazole",
    "inipomp": "pantoprazole",
    "eupantol": "pantoprazole",
    "gaviscon": "aluminum hydroxide",
    "imodium": "loperamide",
    # Anti-infectieux
    "clamoxyl": "amoxicillin",
    "augmentin": "amoxicillin",
    "amoxicilline": "amoxicillin",
    "ciflox": "ciprofloxacin",
    "ciprofloxacine": "ciprofloxacin",
    "tavanic": "levofloxacin",
    "oflocet": "ofloxacin",
    "zithromax": "azithromycin",
    "zeclar": "clarithromycin",
    "bactrim": "sulfamethoxazole",
    "flagyl": "metronidazole",
    "doxylis": "doxycycline",
    "triflucan": "fluconazole",
    "sporanox": "itraconazole",
    # Psychotropes / Neurologie / Allergie
    "prozac": "fluoxetine",
    "seroplex": "escitalopram",
    "zoloft": "sertraline",
    "deroxat": "paroxetine",
    "effexor": "venlafaxine",
    "xanax": "alprazolam",
    "valium": "diazepam",
    "temesta": "lorazepam",
    "stilnox": "zolpidem",
    "imovane": "zopiclone",
    "atarax": "hydroxyzine",
    "zyrtec": "cetirizine",
    "clarityne": "loratadine",
    "aerius": "desloratadine",
    "tegretol": "carbamazepine",
    "depakine": "valproic acid",
    "dépakine": "valproic acid",
    "lamictal": "lamotrigine",
    "lyrica": "pregabalin",
    "neurontin": "gabapentin",
    "teralithe": "lithium carbonate",
    # Corticoïdes / Pneumologie
    "solupred": "prednisolone",
    "cortancyl": "prednisone",
    "celestene": "betamethasone",
    "ventoline": "salbutamol",
    "albuterol": "salbutamol",
    "seretide": "fluticasone",
    "singulair": "montelukast",
}

# Curated drug-food interactions covering pamplemousse, thé vert, alcool,
# caféine, and produits laitiers.
FOOD_INTERACTIONS_SEED: list[tuple[str, str, str, str]] = [
    (
        "atorvastatin",
        "pamplemousse",
        "RED",
        "Le jus de pamplemousse inhibe le métabolisme de l'atorvastatine et "
        "augmente fortement le risque de douleurs musculaires et de rhabdomyolyse. "
        "Évitez le pamplemousse pendant toute la durée du traitement.",
    ),
    (
        "simvastatin",
        "pamplemousse",
        "RED",
        "Le pamplemousse multiplie la concentration sanguine de simvastatine et "
        "expose à une toxicité musculaire sévère. Supprimez totalement le "
        "pamplemousse et son jus sous simvastatine.",
    ),
    (
        "amlodipine",
        "pamplemousse",
        "YELLOW",
        "Le pamplemousse peut augmenter légèrement les taux d'amlodipine et "
        "accentuer la baisse de tension ou les œdèmes. Surveillez votre "
        "pression artérielle et limitez les apports importants.",
    ),
    (
        "amiodarone",
        "pamplemousse",
        "RED",
        "Le pamplemousse bloque l'élimination intestinale de l'amiodarone et "
        "augmente le risque de troubles du rythme cardiaque. Évitez tout "
        "pamplemousse pendant ce traitement.",
    ),
    (
        "carbamazepine",
        "pamplemousse",
        "RED",
        "Le pamplemousse augmente les concentrations de carbamazépine, exposant "
        "à des vertiges, une somnolence ou une toxicité neurologique. Évitez "
        "sa consommation.",
    ),
    (
        "warfarin",
        "pamplemousse",
        "YELLOW",
        "Une consommation importante de pamplemousse peut modifier le "
        "métabolisme de la warfarine et perturber l'INR. Gardez une "
        "consommation modérée ou évitez-le selon l'avis médical.",
    ),
    (
        "warfarin",
        "thé vert",
        "YELLOW",
        "Le thé vert apporte de la vitamine K qui peut réduire l'efficacité "
        "anticoagulante de la warfarine. Maintenez une consommation régulière "
        "sans excès ni changement brutal.",
    ),
    (
        "nadolol",
        "thé vert",
        "YELLOW",
        "Les catéchines du thé vert diminuent l'absorption intestinale du "
        "nadolol et réduisent son effet antihypertenseur. Espacez la prise "
        "d'au moins 2 heures.",
    ),
    (
        "iron",
        "thé vert",
        "YELLOW",
        "Les tanins du thé vert réduisent fortement l'absorption du fer. "
        "Prenez votre supplémentation en fer à au moins 2 heures d'intervalle "
        "d'une tasse de thé.",
    ),
    (
        "warfarin",
        "alcool",
        "RED",
        "L'alcool perturbe la coagulation et augmente nettement le risque "
        "d'hémorragie grave sous warfarine. Évitez l'alcool ou limitez-le "
        "strictement selon les consignes médicales.",
    ),
    (
        "acetaminophen",
        "alcool",
        "RED",
        "L'association régulière ou excessive d'alcool et de paracétamol "
        "majore fortement le risque de toxicité hépatique sévère. Évitez "
        "l'alcool pendant la prise de paracétamol.",
    ),
    (
        "ibuprofen",
        "alcool",
        "YELLOW",
        "L'alcool augmente l'irritation gastrique induite par l'ibuprofène et "
        "le risque de saignement digestif. Évitez l'alcool pendant ce traitement.",
    ),
    (
        "acetylsalicylic acid",
        "alcool",
        "RED",
        "L'association alcool et aspirine augmente significativement le risque "
        "d'ulcère et d'hémorragie digestive. Évitez la consommation d'alcool.",
    ),
    (
        "metformin",
        "alcool",
        "RED",
        "L'alcool augmente le risque d'hypoglycémie et d'acidose lactique "
        "grave sous metformine. Évitez les consommations excessives ou à jeun.",
    ),
    (
        "metronidazole",
        "alcool",
        "RED",
        "L'alcool avec le métronidazole déclenche un effet antabuse sévère "
        "(bouffées de chaleur, nausées, tachycardie). Abstinence stricte "
        "pendant le traitement et 48 heures après.",
    ),
    (
        "alprazolam",
        "alcool",
        "RED",
        "L'alcool potentialise la dépression du système nerveux central par "
        "l'alprazolam (somnolence extrême, risque respiratoire). Ne consommez "
        "aucun alcool.",
    ),
    (
        "diazepam",
        "alcool",
        "RED",
        "L'alcool amplifie l'effet sédatif du diazépam et altère gravement la "
        "vigilance et la respiration. Évitez toute boisson alcoolisée.",
    ),
    (
        "zolpidem",
        "alcool",
        "RED",
        "L'alcool augmente le risque de somnolence profonde, de troubles du "
        "comportement nocturne et de dépression respiratoire sous zolpidem.",
    ),
    (
        "ciprofloxacin",
        "caféine",
        "YELLOW",
        "La ciprofloxacine ralentit l'élimination de la caféine et peut "
        "provoquer nervosité, palpitations et insomnie. Réduisez le café, les "
        "colas et les boissons énergisantes.",
    ),
    (
        "theophylline",
        "caféine",
        "YELLOW",
        "La caféine s'ajoute aux effets de la théophylline et accroît le risque "
        "de tachycardie, tremblements et agitation. Limitez les boissons caféinées.",
    ),
    (
        "fluvoxamine",
        "caféine",
        "RED",
        "La fluvoxamine bloque fortement le métabolisme de la caféine, "
        "pouvant multiplier ses effets (palpitations, anxiété, insomnie). "
        "Évitez la caféine.",
    ),
    (
        "lithium carbonate",
        "caféine",
        "YELLOW",
        "Les variations brusques d'apport en caféine peuvent modifier "
        "l'élimination rénale du lithium. Gardez une consommation stable et "
        "modérée.",
    ),
    (
        "ciprofloxacin",
        "produits laitiers",
        "YELLOW",
        "Le calcium des produits laitiers forme un complexe qui empêche "
        "l'absorption de la ciprofloxacine et réduit son efficacité. Espacez "
        "la prise de 2 heures avant ou 4 heures après les laitages.",
    ),
    (
        "doxycycline",
        "produits laitiers",
        "YELLOW",
        "Les produits laitiers diminuent l'absorption digestive de la "
        "doxycycline. Prenez l'antibiotique à distance d'au moins 2 heures "
        "du lait, yaourt ou fromage.",
    ),
    (
        "levothyroxine",
        "produits laitiers",
        "YELLOW",
        "Le calcium laitier réduit l'absorption de la lévothyroxine. Prenez "
        "votre comprimé à jeun le matin avec de l'eau, 30 à 60 minutes avant "
        "le petit-déjeuner.",
    ),
    (
        "iron",
        "produits laitiers",
        "GREEN",
        "Le calcium des produits laitiers peut freiner l'absorption du fer. "
        "Il est préférable d'espacer la prise de fer de 1 à 2 heures.",
    ),
    (
        "warfarin",
        "aliments riches en vitamine k / légumes verts",
        "YELLOW",
        "Les légumes verts riches en vitamine K (épinards, brocolis, choux) "
        "peuvent diminuer l'effet anticoagulant de la warfarine. Maintenez un "
        "apport régulier sans variation brutale et contrôlez votre INR.",
    ),
    (
        "acenocoumarol",
        "aliments riches en vitamine k / légumes verts",
        "YELLOW",
        "Les apports élevés et irréguliers en vitamine K réduisent l'efficacité "
        "du sintrom (acénocoumarol). Conservez une alimentation stable et "
        "surveillez votre INR.",
    ),
]


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize CSV column names to lowercase snake_case."""
    cleaned = df.copy()
    cleaned.columns = [str(col).strip().lower() for col in cleaned.columns]
    return cleaned


def _load_ddinter_frames(raw_dir: Path) -> pd.DataFrame:
    """Load and concatenate all DDInter CSV files from ``raw_dir``."""
    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    frames: list[pd.DataFrame] = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path, dtype=str)
        df = _clean_columns(df)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    required = {"drug_a", "drug_b", "level"}
    missing = required - set(combined.columns)
    if missing:
        raise ValueError(f"Missing expected CSV columns: {sorted(missing)}")

    return combined


def _prepare_interactions(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, set[str]]:
    """Normalize drug names, map severities, and deduplicate unordered pairs."""
    df = raw_df.copy()
    df["drug_a"] = df["drug_a"].astype(str).str.strip().str.lower()
    df["drug_b"] = df["drug_b"].astype(str).str.strip().str.lower()
    df["level"] = df["level"].astype(str).str.strip().str.lower()

    df = df[(df["drug_a"] != "") & (df["drug_b"] != "")]
    df = df[df["drug_a"] != df["drug_b"]]

    all_drugs: set[str] = set(df["drug_a"]).union(set(df["drug_b"]))

    df["severity"] = df["level"].map(SEVERITY_MAPPING)
    df = df.dropna(subset=["severity"]).copy()

    # Canonicalize unordered pairs (a <= b) so duplicates across letter files collapse.
    swap_mask = df["drug_a"] > df["drug_b"]
    a_norm = df["drug_a"].where(~swap_mask, df["drug_b"])
    b_norm = df["drug_b"].where(~swap_mask, df["drug_a"])
    df["drug_a"] = a_norm
    df["drug_b"] = b_norm
    df["priority"] = df["severity"].map(SEVERITY_PRIORITY)

    has_description_col = "description" in df.columns
    if has_description_col:
        df["description"] = df["description"].fillna("").astype(str).str.strip()
    else:
        df["description"] = ""

    # Keep the highest severity if the same pair appears multiple times.
    df = df.sort_values(by="priority", ascending=False)
    df = df.drop_duplicates(subset=["drug_a", "drug_b"], keep="first").copy()

    explanations = [
        explain_drug_interaction(a, b, sev)
        for a, b, sev in zip(df["drug_a"], df["drug_b"], df["severity"])
    ]
    mechanisms = [mech for _, mech in explanations]
    generated_summaries = [summary for summary, _ in explanations]

    empty_desc_mask = df["description"] == ""
    if empty_desc_mask.any():
        df.loc[empty_desc_mask, "description"] = [
            summary
            for summary, is_empty in zip(generated_summaries, empty_desc_mask)
            if is_empty
        ]
    df["mechanism"] = mechanisms

    df = df[["drug_a", "drug_b", "severity", "description", "mechanism"]].reset_index(drop=True)
    return df, all_drugs


def _load_openfda_cache(cache_path: Path) -> list[tuple[str, str, str, str, str]]:
    """Load cached OpenFDA drug labels and RxNorm RxCUIs if available."""
    if not cache_path.is_file():
        return []
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    rows: list[tuple[str, str, str, str, str]] = []
    for drug_name, entry in sorted(raw.items()):
        rows.append(
            (
                str(drug_name).strip().lower(),
                str(entry.get("rxnorm_rxcui", "")).strip(),
                str(entry.get("drug_interactions_text", "")).strip(),
                str(entry.get("boxed_warning", "")).strip(),
                str(entry.get("source_url", "")).strip(),
            )
        )
    return rows


def _prepare_synonyms(csv_drugs: set[str]) -> list[tuple[str, str]]:
    """Combine CSV generic names with curated French/international brand aliases."""
    synonyms: dict[str, str] = {}

    for drug in sorted(csv_drugs):
        clean_drug = drug.strip().lower()
        if clean_drug:
            synonyms[clean_drug] = clean_drug

    for alias, generic in INITIAL_DRUG_SYNONYMS.items():
        clean_alias = alias.strip().lower()
        clean_generic = generic.strip().lower()
        if clean_alias and clean_generic:
            synonyms[clean_alias] = clean_generic

    return sorted(synonyms.items(), key=lambda item: item[0])


def build_database(
    raw_dir: Path = RAW_DATA_DIR,
    db_path: Path = DB_PATH,
) -> dict[str, int | float]:
    """Build the SQLite database and return summary statistics."""
    raw_df = _load_ddinter_frames(raw_dir)
    interactions_df, csv_drugs = _prepare_interactions(raw_df)
    synonyms_rows = _prepare_synonyms(csv_drugs)
    openfda_rows = _load_openfda_cache(OPENFDA_CACHE_PATH)

    food_rows = sorted(
        {
            (
                drug.strip().lower(),
                food.strip().lower(),
                severity.strip().upper(),
                advice.strip(),
            )
            for drug, food, severity, advice in FOOD_INTERACTIONS_SEED
        }
    )

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")

            conn.executescript(
                """
                CREATE TABLE drug_synonyms (
                    alias_name TEXT PRIMARY KEY,
                    generic_name TEXT NOT NULL
                );

                CREATE TABLE drug_interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    drug_a TEXT NOT NULL,
                    drug_b TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    description TEXT NOT NULL,
                    mechanism TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE food_interactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    drug_name TEXT NOT NULL,
                    food_item TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    advice TEXT NOT NULL
                );

                CREATE TABLE openfda_labels (
                    drug_name TEXT PRIMARY KEY,
                    rxnorm_rxcui TEXT NOT NULL DEFAULT '',
                    drug_interactions_text TEXT NOT NULL DEFAULT '',
                    boxed_warning TEXT NOT NULL DEFAULT '',
                    source_url TEXT NOT NULL DEFAULT ''
                );
                """
            )

            conn.executemany(
                "INSERT INTO drug_synonyms (alias_name, generic_name) VALUES (?, ?)",
                synonyms_rows,
            )

            conn.executemany(
                """
                INSERT INTO drug_interactions (drug_a, drug_b, severity, description, mechanism)
                VALUES (?, ?, ?, ?, ?)
                """,
                interactions_df.itertuples(index=False, name=None),
            )

            conn.executemany(
                """
                INSERT INTO food_interactions (drug_name, food_item, severity, advice)
                VALUES (?, ?, ?, ?)
                """,
                food_rows,
            )

            if openfda_rows:
                conn.executemany(
                    """
                    INSERT INTO openfda_labels (
                        drug_name, rxnorm_rxcui, drug_interactions_text, boxed_warning, source_url
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    openfda_rows,
                )

            conn.executescript(
                """
                CREATE INDEX idx_drug_synonyms_generic ON drug_synonyms (generic_name);
                CREATE INDEX idx_drug_interactions_drug_a ON drug_interactions (drug_a);
                CREATE INDEX idx_drug_interactions_drug_b ON drug_interactions (drug_b);
                CREATE INDEX idx_drug_interactions_pair ON drug_interactions (drug_a, drug_b);
                CREATE INDEX idx_food_interactions_drug_name ON food_interactions (drug_name);
                """
            )
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    # Switch back to DELETE journal mode so the standalone .db file is compact and portable.
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA journal_mode = DELETE;")
        conn.execute("VACUUM;")
        synonym_count = conn.execute("SELECT COUNT(*) FROM drug_synonyms").fetchone()[0]
        generic_count = conn.execute(
            "SELECT COUNT(DISTINCT generic_name) FROM drug_synonyms"
        ).fetchone()[0]
        ddi_count = conn.execute("SELECT COUNT(*) FROM drug_interactions").fetchone()[0]
        food_count = conn.execute("SELECT COUNT(*) FROM food_interactions").fetchone()[0]
        openfda_count = conn.execute("SELECT COUNT(*) FROM openfda_labels").fetchone()[0]

    db_size_bytes = db_path.stat().st_size
    stats: dict[str, int | float] = {
        "synonyms_count": int(synonym_count),
        "unique_generics_count": int(generic_count),
        "drug_interactions_count": int(ddi_count),
        "food_interactions_count": int(food_count),
        "openfda_labels_count": int(openfda_count),
        "db_size_mb": round(db_size_bytes / (1024 * 1024), 2),
        "db_size_bytes": int(db_size_bytes),
    }
    return stats


def main() -> None:
    """Run database build and print summary statistics."""
    stats = build_database()
    print("=== MedClash Local DB Build Summary ===")
    print(f"Database path          : {DB_PATH}")
    print(f"Unique active molecules: {stats['unique_generics_count']}")
    print(f"Total drug synonyms    : {stats['synonyms_count']}")
    print(f"Drug-drug interactions : {stats['drug_interactions_count']}")
    print(f"Food-drug interactions : {stats['food_interactions_count']}")
    print(f"OpenFDA cached labels  : {stats['openfda_labels_count']}")
    print(
        f"Database size          : {stats['db_size_mb']:.2f} MB "
        f"({stats['db_size_bytes']} bytes)"
    )


if __name__ == "__main__":
    main()
