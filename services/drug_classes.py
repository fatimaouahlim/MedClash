"""Drug class and synonym dictionary for OpenFDA free-text interaction matching."""

from __future__ import annotations

import unicodedata

# At least 25 common therapeutic/pharmacological classes and synonyms
DRUG_CLASSES: dict[str, list[str]] = {
    # 1. NSAIDs
    "ibuprofen": ["nsaid", "nsaids", "nonsteroidal anti-inflammatory", "anti-inflammatory", "ibuprofen"],
    "naproxen": ["nsaid", "nsaids", "nonsteroidal anti-inflammatory", "anti-inflammatory", "naproxen"],
    "diclofenac": ["nsaid", "nsaids", "nonsteroidal anti-inflammatory", "anti-inflammatory", "diclofenac"],
    "ketoprofen": ["nsaid", "nsaids", "nonsteroidal anti-inflammatory", "anti-inflammatory", "ketoprofen"],
    "meloxicam": ["nsaid", "nsaids", "nonsteroidal anti-inflammatory", "anti-inflammatory", "meloxicam"],
    "celecoxib": ["nsaid", "nsaids", "nonsteroidal anti-inflammatory", "cox-2", "celecoxib"],
    "indomethacin": ["nsaid", "nsaids", "nonsteroidal anti-inflammatory", "anti-inflammatory", "indomethacin"],
    "piroxicam": ["nsaid", "nsaids", "nonsteroidal anti-inflammatory", "anti-inflammatory", "piroxicam"],
    # 2. Salicylates / Antiplatelets
    "aspirin": ["nsaid", "nsaids", "nonsteroidal anti-inflammatory", "anti-inflammatory", "salicylate", "acetylsalicylic", "antiplatelet", "aspirin"],
    "clopidogrel": ["antiplatelet", "platelet inhibitor", "p2y12", "clopidogrel"],
    "prasugrel": ["antiplatelet", "platelet inhibitor", "p2y12", "prasugrel"],
    "ticagrelor": ["antiplatelet", "platelet inhibitor", "p2y12", "ticagrelor"],
    # 3. Vitamin K antagonists (anticoagulants)
    "warfarin": ["anticoagulant", "anticoagulants", "coumarin", "blood thinner", "vitamin k antagonist", "coumadin", "warfarin"],
    "acenocoumarol": ["anticoagulant", "anticoagulants", "coumarin", "vitamin k antagonist", "acenocoumarol"],
    "fluindione": ["anticoagulant", "anticoagulants", "vitamin k antagonist", "fluindione"],
    # 4. Direct oral anticoagulants (DOACs)
    "apixaban": ["anticoagulant", "anticoagulants", "doac", "factor xa", "blood thinner", "apixaban"],
    "rivaroxaban": ["anticoagulant", "anticoagulants", "doac", "factor xa", "blood thinner", "rivaroxaban"],
    "dabigatran": ["anticoagulant", "anticoagulants", "doac", "thrombin inhibitor", "blood thinner", "dabigatran"],
    "edoxaban": ["anticoagulant", "anticoagulants", "doac", "factor xa", "blood thinner", "edoxaban"],
    # 5. Statins
    "simvastatin": ["statin", "statins", "hmg-coa", "hmg-coa reductase", "cyp3a4", "simvastatin"],
    "atorvastatin": ["statin", "statins", "hmg-coa", "hmg-coa reductase", "cyp3a4", "atorvastatin"],
    "rosuvastatin": ["statin", "statins", "hmg-coa", "hmg-coa reductase", "rosuvastatin"],
    "pravastatin": ["statin", "statins", "hmg-coa", "hmg-coa reductase", "pravastatin"],
    # 6. ACE inhibitors
    "lisinopril": ["ace inhibitor", "ace inhibitors", "angiotensin-converting enzyme", "lisinopril"],
    "enalapril": ["ace inhibitor", "ace inhibitors", "angiotensin-converting enzyme", "enalapril"],
    "ramipril": ["ace inhibitor", "ace inhibitors", "angiotensin-converting enzyme", "ramipril"],
    "perindopril": ["ace inhibitor", "ace inhibitors", "angiotensin-converting enzyme", "perindopril"],
    # 7. ARBs
    "losartan": ["arb", "arbs", "angiotensin receptor blocker", "angiotensin ii", "losartan"],
    "valsartan": ["arb", "arbs", "angiotensin receptor blocker", "angiotensin ii", "valsartan"],
    "irbesartan": ["arb", "arbs", "angiotensin receptor blocker", "angiotensin ii", "irbesartan"],
    # 8. Beta-blockers
    "bisoprolol": ["beta-blocker", "beta blocker", "beta-adrenergic", "bisoprolol"],
    "metoprolol": ["beta-blocker", "beta blocker", "beta-adrenergic", "metoprolol"],
    "propranolol": ["beta-blocker", "beta blocker", "beta-adrenergic", "propranolol"],
    "atenolol": ["beta-blocker", "beta blocker", "beta-adrenergic", "atenolol"],
    # 9. Calcium channel blockers
    "amlodipine": ["calcium channel blocker", "dihydropyridine", "amlodipine"],
    "verapamil": ["calcium channel blocker", "cyp3a4 inhibitor", "p-glycoprotein", "verapamil"],
    "diltiazem": ["calcium channel blocker", "cyp3a4 inhibitor", "diltiazem"],
    # 10. Diuretics
    "furosemide": ["diuretic", "diuretics", "loop diuretic", "furosemide"],
    "hydrochlorothiazide": ["diuretic", "diuretics", "thiazide", "hydrochlorothiazide"],
    "spironolactone": ["diuretic", "diuretics", "potassium-sparing", "aldosterone antagonist", "spironolactone"],
    # 11. SSRIs
    "fluoxetine": ["ssri", "ssris", "selective serotonin reuptake", "serotonergic", "antidepressant", "fluoxetine"],
    "sertraline": ["ssri", "ssris", "selective serotonin reuptake", "serotonergic", "antidepressant", "sertraline"],
    "paroxetine": ["ssri", "ssris", "selective serotonin reuptake", "serotonergic", "antidepressant", "paroxetine"],
    "citalopram": ["ssri", "ssris", "selective serotonin reuptake", "serotonergic", "antidepressant", "citalopram"],
    "escitalopram": ["ssri", "ssris", "selective serotonin reuptake", "serotonergic", "antidepressant", "escitalopram"],
    # 12. SNRIs
    "venlafaxine": ["snri", "snris", "serotonin-norepinephrine", "serotonergic", "antidepressant", "venlafaxine"],
    "duloxetine": ["snri", "snris", "serotonin-norepinephrine", "serotonergic", "antidepressant", "duloxetine"],
    # 13. Tricyclic antidepressants
    "amitriptyline": ["tricyclic", "tca", "antidepressant", "anticholinergic", "amitriptyline"],
    # 14. Benzodiazepines
    "alprazolam": ["benzodiazepine", "benzodiazepines", "cns depressant", "sedative", "alprazolam"],
    "diazepam": ["benzodiazepine", "benzodiazepines", "cns depressant", "sedative", "diazepam"],
    "lorazepam": ["benzodiazepine", "benzodiazepines", "cns depressant", "sedative", "lorazepam"],
    # 15. Opioids
    "codeine": ["opioid", "opioids", "narcotic", "cns depressant", "codeine"],
    "tramadol": ["opioid", "opioids", "narcotic", "serotonergic", "cns depressant", "tramadol"],
    "morphine": ["opioid", "opioids", "narcotic", "cns depressant", "morphine"],
    "oxycodone": ["opioid", "opioids", "narcotic", "cns depressant", "oxycodone"],
    # 16. Proton pump inhibitors (PPIs)
    "omeprazole": ["proton pump inhibitor", "ppi", "ppis", "cyp2c19", "omeprazole"],
    "esomeprazole": ["proton pump inhibitor", "ppi", "ppis", "cyp2c19", "esomeprazole"],
    "pantoprazole": ["proton pump inhibitor", "ppi", "ppis", "pantoprazole"],
    # 17. Macrolide antibiotics
    "azithromycin": ["macrolide", "macrolides", "qt prolongation", "azithromycin"],
    "clarithromycin": ["macrolide", "macrolides", "cyp3a4 inhibitor", "qt prolongation", "clarithromycin"],
    "erythromycin": ["macrolide", "macrolides", "cyp3a4 inhibitor", "qt prolongation", "erythromycin"],
    # 18. Fluoroquinolones
    "ciprofloxacin": ["fluoroquinolone", "fluoroquinolones", "quinolone", "cyp1a2 inhibitor", "ciprofloxacin"],
    "levofloxacin": ["fluoroquinolone", "fluoroquinolones", "quinolone", "qt prolongation", "levofloxacin"],
    # 19. Azole antifungals
    "fluconazole": ["azole", "antifungal", "cyp2c9 inhibitor", "cyp3a4 inhibitor", "fluconazole"],
    "itraconazole": ["azole", "antifungal", "cyp3a4 inhibitor", "itraconazole"],
    "ketoconazole": ["azole", "antifungal", "cyp3a4 inhibitor", "ketoconazole"],
    # 20. Corticosteroids
    "prednisone": ["corticosteroid", "corticosteroids", "steroid", "glucocorticoid", "prednisone"],
    "prednisolone": ["corticosteroid", "corticosteroids", "steroid", "glucocorticoid", "prednisolone"],
    "dexamethasone": ["corticosteroid", "corticosteroids", "steroid", "glucocorticoid", "cyp3a4 inducer", "dexamethasone"],
    # 21. Antidiabetics
    "metformin": ["biguanide", "antidiabetic", "hypoglycemic", "metformin"],
    "gliclazide": ["sulfonylurea", "antidiabetic", "hypoglycemic", "gliclazide"],
    "glimepiride": ["sulfonylurea", "antidiabetic", "hypoglycemic", "glimepiride"],
    # 22. Antihistamines
    "diphenhydramine": ["antihistamine", "anticholinergic", "cns depressant", "diphenhydramine"],
    "cetirizine": ["antihistamine", "cns depressant", "cetirizine"],
    # 23. Anticonvulsants
    "carbamazepine": ["anticonvulsant", "antiepileptic", "cyp3a4 inducer", "carbamazepine"],
    "phenytoin": ["anticonvulsant", "antiepileptic", "cyp inducer", "phenytoin"],
    "valproic acid": ["anticonvulsant", "antiepileptic", "valproate", "valproic acid"],
    "valproate": ["anticonvulsant", "antiepileptic", "valproic acid", "valproate"],
    # 24. Analgesics / Antipyretics
    "acetaminophen": ["acetaminophen", "paracetamol", "analgesic", "antipyretic"],
    "paracetamol": ["paracetamol", "acetaminophen", "analgesic", "antipyretic"],
    # 25. Thyroid hormones
    "levothyroxine": ["thyroid", "thyroid hormone", "levothyroxine"],
    # 26. Cardiac glycosides & antiarrhythmics
    "digoxin": ["digitalis", "cardiac glycoside", "p-glycoprotein", "digoxin"],
    "amiodarone": ["antiarrhythmic", "cyp2c9 inhibitor", "cyp3a4 inhibitor", "qt prolongation", "amiodarone"],
    # 27. Mood stabilizers / Lithium
    "lithium": ["lithium"],
    # 28. Methylxanthines
    "theophylline": ["xanthine", "methylxanthine", "theophylline"],
    "caffeine": ["xanthine", "methylxanthine", "caffeine"],
    # 29. PDE5 inhibitors
    "sildenafil": ["pde5 inhibitor", "pde5 inhibitors", "phosphodiesterase type 5 inhibitor", "phosphodiesterase-5 inhibitor", "sildenafil"],
    "tadalafil": ["pde5 inhibitor", "pde5 inhibitors", "phosphodiesterase type 5 inhibitor", "phosphodiesterase-5 inhibitor", "tadalafil"],
    "vardenafil": ["pde5 inhibitor", "pde5 inhibitors", "phosphodiesterase type 5 inhibitor", "phosphodiesterase-5 inhibitor", "vardenafil"],
    # 30. Alpha-blockers
    "doxazosin": ["alpha-blocker", "alpha-blockers", "alpha blocker", "alpha blockers", "alpha-adrenergic blocker", "alpha-adrenergic antagonist", "doxazosin"],
    "tamsulosin": ["alpha-blocker", "alpha-blockers", "alpha blocker", "alpha blockers", "alpha-adrenergic blocker", "alpha-adrenergic antagonist", "tamsulosin"],
    "terazosin": ["alpha-blocker", "alpha-blockers", "alpha blocker", "alpha blockers", "alpha-adrenergic blocker", "alpha-adrenergic antagonist", "terazosin"],
    "prazosin": ["alpha-blocker", "alpha-blockers", "alpha blocker", "alpha blockers", "alpha-adrenergic blocker", "alpha-adrenergic antagonist", "prazosin"],
    "alfuzosin": ["alpha-blocker", "alpha-blockers", "alpha blocker", "alpha blockers", "alpha-adrenergic blocker", "alpha-adrenergic antagonist", "alfuzosin"],
    # 31. Nitrates
    "nitroglycerin": ["nitrate", "nitrates", "organic nitrate", "organic nitrates", "glyceryl trinitrate", "nitroglycerin"],
    "isosorbide mononitrate": ["nitrate", "nitrates", "organic nitrate", "organic nitrates", "isosorbide mononitrate"],
    "isosorbide dinitrate": ["nitrate", "nitrates", "organic nitrate", "organic nitrates", "isosorbide dinitrate"],
}

SALT_SUFFIXES: tuple[str, ...] = (
    "hydrochloride",
    "hcl",
    "citrate",
    "mesylate",
    "besylate",
    "tartrate",
    "succinate",
    "fumarate",
    "maleate",
    "sodium",
    "potassium",
    "phosphate",
    "sulfate",
    "acetate",
    "bromide",
    "chloride",
    "nitrate",
    "calcium",
    "magnesium",
    "monohydrate",
    "dihydrate",
    "trihydrate",
    "anhydrous",
    "disodium",
    "dipotassium",
)

DIRECT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "aspirin": ("acetylsalicylic acid", "asa"),
    "acetylsalicylic acid": ("aspirin", "asa"),
    "acetaminophen": ("paracetamol", "apap"),
    "paracetamol": ("acetaminophen", "apap"),
    "salbutamol": ("albuterol",),
    "albuterol": ("salbutamol",),
    "adrenaline": ("epinephrine",),
    "epinephrine": ("adrenaline",),
    "noradrenaline": ("norepinephrine",),
    "norepinephrine": ("noradrenaline",),
    "ciclosporin": ("cyclosporine",),
    "cyclosporine": ("ciclosporin",),
    "amoxycillin": ("amoxicillin",),
    "amoxicillin": ("amoxycillin",),
    "frusemide": ("furosemide",),
    "furosemide": ("frusemide",),
    "lignocaine": ("lidocaine",),
    "lidocaine": ("lignocaine",),
    "glyceryl trinitrate": ("nitroglycerin",),
    "nitroglycerin": ("glyceryl trinitrate",),
    "valproate": ("valproic acid", "divalproex"),
    "valproic acid": ("valproate", "divalproex"),
}


def normalize_for_match(text: str) -> str:
    """Lowercase and strip accents for accent-insensitive matching."""
    nfkd = unicodedata.normalize("NFKD", (text or "").strip().lower())
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def strip_salt_suffix(ingredient: str) -> str:
    """Strip common pharmaceutical salt/hydrate suffixes from an ingredient name."""
    norm = normalize_for_match(ingredient)
    parts = norm.split()
    while len(parts) > 1 and parts[-1] in SALT_SUFFIXES:
        parts.pop()
    return " ".join(parts)


def get_direct_synonyms(ingredient: str) -> list[str]:
    """Return normalized direct substance names/synonyms (without broad pharmacological classes)."""
    norm = normalize_for_match(ingredient)
    if not norm:
        return []
    terms: list[str] = [norm]
    base = strip_salt_suffix(norm)
    if base and base not in terms:
        terms.append(base)
    for key in (norm, base):
        for syn in DIRECT_SYNONYMS.get(key, ()):
            syn_norm = normalize_for_match(syn)
            if syn_norm and syn_norm not in terms:
                terms.append(syn_norm)
    return terms


def get_verified_class_terms(ingredient: str) -> list[str]:
    """Return verified pharmacological class terms for ``ingredient`` (excluding direct drug names)."""
    direct = set(get_direct_synonyms(ingredient))
    classes: list[str] = []
    for key in list(direct):
        for term in DRUG_CLASSES.get(key, ()):
            term_norm = normalize_for_match(term)
            if term_norm and term_norm not in direct and term_norm not in classes:
                classes.append(term_norm)
    return classes


def get_search_terms(ingredient: str) -> list[str]:
    """Return normalized [ingredient, ...synonyms/classes] for OpenFDA text search."""
    terms = get_direct_synonyms(ingredient)
    if not terms:
        return []
    for cls_term in get_verified_class_terms(ingredient):
        if cls_term not in terms:
            terms.append(cls_term)
    return terms
