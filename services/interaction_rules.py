"""Explicit, sourced class-based interaction rules for CloudEngine."""

from dataclasses import dataclass
from typing import Any


SALT_SUFFIXES = (
    "phosphate",
    "hydrochloride",
    "hcl",
    "sodium",
    "potassium",
    "maleate",
    "tartrate",
    "sulfate",
    "besylate",
    "citrate",
    "succinate",
    "fumarate",
    "mesylate",
    "acetate",
    "bromide",
    "chloride",
)


def normalize_base_ingredient(ingredient: str) -> str:
    """Normalize whitespace, case, and trailing salt words."""
    cleaned = " ".join(ingredient.strip().casefold().split())
    parts = cleaned.split()
    while len(parts) > 1 and parts[-1] in SALT_SUFFIXES:
        parts.pop()
    return " ".join(parts)


INGREDIENT_CLASSES: dict[str, tuple[str, ...]] = {
    # Opioids
    "codeine": ("opioid",),
    "morphine": ("opioid",),
    "oxycodone": ("opioid",),
    "tramadol": ("opioid",),
    "hydrocodone": ("opioid",),
    "fentanyl": ("opioid",),
    "hydromorphone": ("opioid",),
    "methadone": ("opioid",),
    "buprenorphine": ("opioid",),
    # Sedating antihistamines (CNS depressants)
    "diphenhydramine": ("sedating_antihistamine", "cns_depressant"),
    "doxylamine": ("sedating_antihistamine", "cns_depressant"),
    "chlorpheniramine": ("sedating_antihistamine", "cns_depressant"),
    "promethazine": ("sedating_antihistamine", "cns_depressant"),
    "hydroxyzine": ("sedating_antihistamine", "cns_depressant"),
    "clemastine": ("sedating_antihistamine", "cns_depressant"),
    "cyproheptadine": ("sedating_antihistamine", "cns_depressant"),
    # Benzodiazepines & Z-drugs (CNS depressants)
    "alprazolam": ("benzodiazepine", "cns_depressant"),
    "diazepam": ("benzodiazepine", "cns_depressant"),
    "lorazepam": ("benzodiazepine", "cns_depressant"),
    "clonazepam": ("benzodiazepine", "cns_depressant"),
    "temazepam": ("benzodiazepine", "cns_depressant"),
    "oxazepam": ("benzodiazepine", "cns_depressant"),
    "midazolam": ("benzodiazepine", "cns_depressant"),
    "zolpidem": ("cns_depressant",),
    "zopiclone": ("cns_depressant",),
    # Alcohol (CNS depressant)
    "ethanol": ("alcohol", "cns_depressant"),
    "alcohol": ("alcohol", "cns_depressant"),
    "alcool": ("alcohol", "cns_depressant"),
    # NSAIDs
    "ibuprofen": ("nsaid",),
    "naproxen": ("nsaid",),
    "diclofenac": ("nsaid",),
    "ketoprofen": ("nsaid",),
    "meloxicam": ("nsaid",),
    "celecoxib": ("nsaid",),
    "indomethacin": ("nsaid",),
    "ketorolac": ("nsaid",),
    "piroxicam": ("nsaid",),
    # Salicylates / Antiplatelets
    "aspirin": ("salicylate", "antiplatelet"),
    "acetylsalicylic acid": ("salicylate", "antiplatelet"),
    "clopidogrel": ("antiplatelet",),
    "prasugrel": ("antiplatelet",),
    "ticagrelor": ("antiplatelet",),
    # Anticoagulants
    "warfarin": ("anticoagulant",),
    "apixaban": ("anticoagulant",),
    "rivaroxaban": ("anticoagulant",),
    "dabigatran": ("anticoagulant",),
    "edoxaban": ("anticoagulant",),
    # MAOIs
    "phenelzine": ("maoi",),
    "tranylcypromine": ("maoi",),
    "selegiline": ("maoi",),
    "isocarboxazid": ("maoi",),
    "linezolid": ("maoi",),
    "moclobemide": ("maoi",),
    # SSRIs / SNRIs
    "fluoxetine": ("ssri_snri",),
    "sertraline": ("ssri_snri",),
    "citalopram": ("ssri_snri",),
    "escitalopram": ("ssri_snri",),
    "paroxetine": ("ssri_snri",),
    "venlafaxine": ("ssri_snri",),
    "duloxetine": ("ssri_snri",),
    # Food / Drink
    "grapefruit": ("grapefruit",),
    "pamplemousse": ("grapefruit",),
}


@dataclass(frozen=True)
class InteractionRule:
    """Sourced class-pair interaction rule."""

    rule_id: str
    class_a: str
    class_b: str
    severity: str  # "severe" (RED) or "moderate" (YELLOW)
    confirm_keywords: tuple[str, ...]
    explanation_template: str
    questions_template: tuple[str, str]
    reference: str


INTERACTION_RULES: tuple[InteractionRule, ...] = (
    InteractionRule(
        rule_id="opioid_cns_depressant",
        class_a="opioid",
        class_b="cns_depressant",
        severity="severe",
        confirm_keywords=(
            "respiratory depression",
            "central nervous system",
            "cns depressant",
            "cns depression",
            "sedation",
            "drowsiness",
            "somnolence",
            "coma",
            "fatal",
            "antihistamine",
            "benzodiazepine",
            "alcohol",
            "additive",
        ),
        explanation_template=(
            "L'association de {name_a} et {name_b} additionne leurs effets sédatifs "
            "et peut provoquer une somnolence importante ou ralentir la respiration. "
            "Ne les associez pas sans l'avis d'un médecin ou d'un pharmacien."
        ),
        questions_template=(
            "Puis-je prendre {name_a} et {name_b} ensemble sans risque de somnolence ?",
            "Quelle alternative sans effet sédatif puis-je utiliser ?",
        ),
        reference="FDA Boxed Warning / Notice OpenFDA (opioïdes + dépresseurs du SNC)",
    ),
    InteractionRule(
        rule_id="nsaid_salicylate_bleeding",
        class_a="nsaid",
        class_b="salicylate",
        severity="moderate",
        confirm_keywords=(
            "bleeding",
            "gastrointestinal",
            "gi events",
            "ulcer",
            "heart attack",
            "stroke",
            "decrease this benefit",
            "cardioprotective",
            "antiplatelet",
        ),
        explanation_template=(
            "L'association de {name_a} et {name_b} peut augmenter le risque de "
            "saignement de l'estomac et diminuer l'effet protecteur de l'aspirine pour le cœur. "
            "Demandez conseil avant de les prendre ensemble."
        ),
        questions_template=(
            "Puis-je prendre {name_a} et {name_b} le même jour ?",
            "Dois-je les espacer ou choisir un autre antidouleur ?",
        ),
        reference="Notice OpenFDA (AINS + aspirine)",
    ),
    InteractionRule(
        rule_id="nsaid_anticoagulant_bleeding",
        class_a="nsaid",
        class_b="anticoagulant",
        severity="severe",
        confirm_keywords=(
            "bleeding",
            "hemorrhage",
            "inr",
            "anticoagulant",
            "gastrointestinal",
            "gi",
        ),
        explanation_template=(
            "L'association de {name_a} et {name_b} augmente fortement le risque de "
            "saignement. Demandez l'avis d'un médecin ou d'un pharmacien avant de les associer."
        ),
        questions_template=(
            "Puis-je associer {name_a} et {name_b} sans risque accru de saignement ?",
            "Quelle surveillance ou alternative me conseillez-vous ?",
        ),
        reference="Notice OpenFDA (AINS + anticoagulant)",
    ),
    InteractionRule(
        rule_id="anticoagulant_antiplatelet_bleeding",
        class_a="anticoagulant",
        class_b="antiplatelet",
        severity="severe",
        confirm_keywords=(
            "bleeding",
            "hemorrhage",
            "inr",
            "antiplatelet",
            "anticoagulant",
        ),
        explanation_template=(
            "Prendre {name_a} et {name_b} ensemble augmente nettement le risque de "
            "saignement. Vérifiez cette association avec votre médecin ou pharmacien."
        ),
        questions_template=(
            "L'association de {name_a} et {name_b} nécessite-t-elle une surveillance particulière ?",
            "Quels signes de saignement dois-je surveiller ?",
        ),
        reference="Notice OpenFDA (anticoagulant + antiagrégant)",
    ),
    InteractionRule(
        rule_id="maoi_opioid",
        class_a="maoi",
        class_b="opioid",
        severity="severe",
        confirm_keywords=(
            "serotonin",
            "hyperpyrexia",
            "respiratory depression",
            "coma",
            "contraindicated",
            "maoi",
            "monoamine oxidase",
        ),
        explanation_template=(
            "L'association de {name_a} et {name_b} peut entraîner une réaction grave. "
            "Ne les associez pas sans avis médical."
        ),
        questions_template=(
            "L'association de {name_a} et {name_b} est-elle contre-indiquée pour moi ?",
            "Quel délai respecter entre ces deux traitements ?",
        ),
        reference="Notice OpenFDA (IMAO + opioïde)",
    ),
    InteractionRule(
        rule_id="maoi_ssri_snri",
        class_a="maoi",
        class_b="ssri_snri",
        severity="severe",
        confirm_keywords=(
            "serotonin",
            "contraindicated",
            "maoi",
            "monoamine oxidase",
            "toxicity",
        ),
        explanation_template=(
            "L'association de {name_a} et {name_b} expose à un risque grave lié à la sérotonine. "
            "Ne les associez pas sans avis médical."
        ),
        questions_template=(
            "Puis-je prendre {name_a} et {name_b} ensemble ?",
            "Quel délai est nécessaire avant de changer de traitement ?",
        ),
        reference="Notice OpenFDA (IMAO + ISRS/IRSN)",
    ),
)


def get_ingredient_classes(ingredient: str) -> set[str]:
    """Return the pharmacological classes for a single active ingredient."""
    if not isinstance(ingredient, str) or not ingredient.strip():
        return set()
    cleaned = " ".join(ingredient.strip().casefold().split())
    base = normalize_base_ingredient(cleaned)
    classes: set[str] = set()
    for key in (cleaned, base):
        classes.update(INGREDIENT_CLASSES.get(key, ()))
    return classes


def match_interaction_rule(
    ingredient_a: str,
    ingredient_b: str,
    evidence: list[dict[str, Any]],
) -> InteractionRule | None:
    """Match a sourced class-pair rule only when both classes and an excerpt confirm it."""
    classes_a = get_ingredient_classes(ingredient_a)
    classes_b = get_ingredient_classes(ingredient_b)
    if not classes_a or not classes_b:
        return None

    combined_text = " ".join(
        item.get("text", "").casefold()
        for item in evidence
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    )
    if not combined_text:
        return None

    for rule in INTERACTION_RULES:
        matches_classes = (
            (rule.class_a in classes_a and rule.class_b in classes_b)
            or (rule.class_b in classes_a and rule.class_a in classes_b)
        )
        if not matches_classes:
            continue
        if any(keyword in combined_text for keyword in rule.confirm_keywords):
            return rule
    return None
