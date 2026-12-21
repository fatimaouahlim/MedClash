"""Clinical mechanism and patient-friendly French explanation catalog.

Used by ``scripts/build_local_db.py`` so every offline interaction in
``data/medclash_local.db`` explains *why* the two medications interact.
"""

from __future__ import annotations

# Canonical sorted pair (min, max) -> (summary_fr, mechanism_fr)
PAIR_EXPLANATIONS: dict[tuple[str, str], tuple[str, str]] = {
    ("acetylsalicylic acid", "warfarin"): (
        "La warfarine (anticoagulant) et l'aspirine (antiagrégant plaquettaire) additionnent leurs effets sur la coagulation et irritent la paroi de l'estomac. "
        "Cette double action expose à un risque élevé d'hémorragie grave, notamment digestive.",
        "Potentialisation anticoagulante + inhibition plaquettaire + toxicité gastrique directe",
    ),
    ("acetaminophen", "warfarin"): (
        "Pris de façon répétée ou à forte dose, le paracétamol renforce l'effet anticoagulant de la warfarine en freinant le recyclage de la vitamine K. "
        "Cela peut faire grimper l'INR et provoquer des saignements.",
        "Inhibition de la vitamine K époxyde réductase par le métabolite du paracétamol",
    ),
    ("ibuprofen", "warfarin"): (
        "L'ibuprofène bloque l'agrégation des plaquettes, irrite la muqueuse digestive et déplace la warfarine de ses protéines de transport. "
        "Leur association augmente fortement le risque d'hémorragie digestive sévère.",
        "Synergie hémorragique (AINS + AVK) et fragilisation de la muqueuse gastrique",
    ),
    ("acetylsalicylic acid", "ibuprofen"): (
        "L'ibuprofène et l'aspirine irritent tous deux la muqueuse de l'estomac et diminuent le flux sanguin rénal. "
        "De plus, l'ibuprofène peut bloquer le site d'action de l'aspirine et réduire sa protection cardiaque.",
        "Compétition sur la COX-1 plaquettaire et cumul de toxicité gastro-rénale",
    ),
    ("clopidogrel", "omeprazole"): (
        "L'oméprazole bloque l'enzyme hépatique CYP2C19 nécessaire pour transformer le clopidogrel en sa forme active. "
        "Cela réduit l'effet fluidifiant du clopidogrel et augmente le risque de caillot ou d'accident cardiovasculaire.",
        "Inhibition du CYP2C19 empêchant la bioactivation hépatique du clopidogrel",
    ),
    ("clopidogrel", "esomeprazole"): (
        "L'ésoméprazole inhibe l'enzyme CYP2C19 qui active le clopidogrel dans le foie. "
        "Cette baisse d'activation diminue la protection antiplaquettaire du clopidogrel.",
        "Inhibition du CYP2C19 réduisant l'efficacité du clopidogrel",
    ),
    ("amiodarone", "warfarin"): (
        "L'amiodarone bloque plusieurs enzymes du foie (CYP2C9 et CYP3A4) qui éliminent normalement la warfarine. "
        "La warfarine s'accumule dans le sang, augmentant nettement le risque d'hémorragie.",
        "Inhibition enzymatique CYP2C9/CYP3A4 provoquant une accumulation de warfarine",
    ),
    ("fluconazole", "warfarin"): (
        "Le fluconazole inhibe fortement l'enzyme CYP2C9 responsable de l'élimination de la warfarine. "
        "Cette interaction fait monter rapidement l'INR et expose à des saignements graves.",
        "Inhibition majeure du métabolisme CYP2C9 de la warfarine",
    ),
    ("ciprofloxacin", "warfarin"): (
        "La ciprofloxacine ralentit l'élimination hépatique de la warfarine et réduit la flore intestinale produisant la vitamine K. "
        "Elle peut déclencher une augmentation importante de l'effet anticoagulant et des saignements.",
        "Inhibition métabolique et diminution de la synthèse intestinale de vitamine K",
    ),
    ("amoxicillin", "warfarin"): (
        "L'amoxicilline modifie la flore intestinale qui produit naturellement de la vitamine K indispensable à la coagulation. "
        "Associée à la warfarine, elle peut déséquilibrer l'INR et favoriser les saignements.",
        "Réduction de la synthèse bactérienne de vitamine K dans l'intestin",
    ),
    ("metronidazole", "warfarin"): (
        "Le métronidazole bloque l'élimination hépatique (CYP2C9) de la warfarine. "
        "La concentration d'anticoagulant augmente fortement, exposant à un risque hémorragique majeur.",
        "Inhibition du CYP2C9 augmentant l'exposition systémique à la warfarine",
    ),
    ("atorvastatin", "clarithromycin"): (
        "La clarithromycine bloque l'enzyme CYP3A4 qui élimine l'atorvastatine dans le foie et l'intestin. "
        "L'accumulation de statine expose à des douleurs musculaires sévères et à une rhabdomyolyse.",
        "Inhibition du CYP3A4 et du transporteur OATP1B1 augmentant les taux de statine",
    ),
    ("clarithromycin", "simvastatin"): (
        "La clarithromycine empêche totalement l'élimination de la simvastatine par l'enzyme CYP3A4. "
        "Ce surdosage expose à une atteinte musculaire grave (rhabdomyolyse) et une insuffisance rénale.",
        "Inhibition puissante du CYP3A4 multipliant la concentration de simvastatine",
    ),
    ("amiodarone", "simvastatin"): (
        "L'amiodarone freine l'élimination hépatique de la simvastatine via le CYP3A4. "
        "Cela augmente le risque de crampes, de faiblesse musculaire et de rhabdomyolyse.",
        "Inhibition du CYP3A4 augmentant le risque de myopathie induite par la statine",
    ),
    ("aluminum hydroxide", "ciprofloxacin"): (
        "L'aluminium contenu dans l'antiacide se lie chimiquement à la ciprofloxacine dans l'estomac (chélation). "
        "L'antibiotique n'est plus absorbé dans le sang et risque de devenir inefficace contre l'infection.",
        "Chélation gastro-intestinale par les cations multivalents bloquant l'absorption",
    ),
    ("aluminum hydroxide", "levothyroxine"): (
        "L'hydroxyde d'aluminium fixe la lévothyroxine dans le tube digestif et empêche son passage dans le sang. "
        "Cela réduit l'efficacité du traitement thyroïdien et peut provoquer une hypothyroïdie.",
        "Adsorption digestive réduisant la biodisponibilité de la lévothyroxine",
    ),
    ("iron", "levothyroxine"): (
        "Le fer forme un complexe peu absorbable avec la lévothyroxine dans l'intestin. "
        "Prendre les deux en même temps diminue l'apport en hormone thyroïdienne.",
        "Chélation intestinale diminuant l'absorption de la lévothyroxine",
    ),
    ("ciprofloxacin", "iron"): (
        "Le fer se fixe à la ciprofloxacine dans l'intestin et bloque son passage dans la circulation sanguine. "
        "L'antibiotique perd une grande partie de son efficacité contre l'infection.",
        "Formation d'un complexe insoluble fer-fluoroquinolone bloquant l'absorption",
    ),
    ("amiodarone", "digoxin"): (
        "L'amiodarone bloque la pompe d'élimination (P-gp) qui évacue la digoxine par les reins. "
        "Le taux de digoxine double souvent dans le sang, exposant à des nausées, troubles visuels et arythmies.",
        "Inhibition de la glycoprotéine-P rénale et tissulaire augmentant la digoxinémie",
    ),
    ("digoxin", "furosemide"): (
        "Le furosémide fait fuir le potassium et le magnésium dans les urines. "
        "Une baisse de potassium rend le cœur beaucoup plus sensible à la digoxine et favorise les troubles du rythme.",
        "Hypokaliémie induite par le diurétique potentialisant la toxicité cardiaque de la digoxine",
    ),
    ("ramipril", "spironolactone"): (
        "Le ramipril et la spironolactone freinent tous deux l'élimination du potassium par les reins. "
        "Leur cumul peut provoquer une hyperkaliémie sévère dangereuse pour le rythme cardiaque.",
        "Addition d'effets hyperkaliémiants sur le néphron distal",
    ),
    ("losartan", "spironolactone"): (
        "Le losartan et la spironolactone retiennent tous deux le potassium dans l'organisme. "
        "Cette association augmente le risque d'hyperkaliémie pouvant perturber la conduction cardiaque.",
        "Cumul d'effets épargneurs de potassium (blocage RAA + antagoniste minéralocorticoïde)",
    ),
    ("fluoxetine", "tramadol"): (
        "La fluoxétine et le tramadol augmentent tous deux la sérotonine cérébrale, et la fluoxétine bloque aussi l'activation du tramadol (CYP2D6). "
        "Cela réduit l'effet antalgique et expose à un syndrome sérotoninergique et des convulsions.",
        "Cumul sérotoninergique + inhibition du CYP2D6 diminuant la formation d'O-desméthyltramadol",
    ),
}

# Drug -> set of pharmacological classes
DRUG_CLASSES: dict[str, set[str]] = {
    # Anticoagulants
    "warfarin": {"anticoagulant", "avk"},
    "acenocoumarol": {"anticoagulant", "avk"},
    "apixaban": {"anticoagulant", "doac"},
    "rivaroxaban": {"anticoagulant", "doac"},
    "enoxaparin": {"anticoagulant"},
    # Antiplatelets
    "acetylsalicylic acid": {"antiplatelet", "nsaid"},
    "clopidogrel": {"antiplatelet"},
    "ticagrelor": {"antiplatelet"},
    # NSAIDs
    "ibuprofen": {"nsaid"},
    "diclofenac": {"nsaid"},
    "ketoprofen": {"nsaid"},
    "naproxen": {"nsaid"},
    "celecoxib": {"nsaid"},
    # Corticosteroids
    "prednisolone": {"corticosteroid"},
    "prednisone": {"corticosteroid"},
    "betamethasone": {"corticosteroid"},
    # SSRIs / SNRIs / Serotonergics
    "fluoxetine": {"ssri_snri", "serotonergic", "cyp2d6_inhibitor"},
    "sertraline": {"ssri_snri", "serotonergic"},
    "escitalopram": {"ssri_snri", "serotonergic", "qt_prolonging"},
    "paroxetine": {"ssri_snri", "serotonergic", "cyp2d6_inhibitor"},
    "venlafaxine": {"ssri_snri", "serotonergic"},
    "fluvoxamine": {"ssri_snri", "serotonergic", "cyp_inhibitor"},
    "tramadol": {"opioid", "serotonergic", "cns_depressant"},
    # Benzodiazepines & Z-drugs (CNS depressants)
    "alprazolam": {"cns_depressant", "benzodiazepine"},
    "diazepam": {"cns_depressant", "benzodiazepine"},
    "lorazepam": {"cns_depressant", "benzodiazepine"},
    "zolpidem": {"cns_depressant", "benzodiazepine"},
    "zopiclone": {"cns_depressant", "benzodiazepine"},
    "hydroxyzine": {"cns_depressant", "qt_prolonging"},
    "pregabalin": {"cns_depressant"},
    "gabapentin": {"cns_depressant"},
    # Statins
    "atorvastatin": {"statin"},
    "simvastatin": {"statin"},
    "rosuvastatin": {"statin"},
    "pravastatin": {"statin"},
    # CYP3A4 / CYP inhibitors & inducers
    "clarithromycin": {"cyp3a4_inhibitor", "macrolide", "qt_prolonging"},
    "azithromycin": {"macrolide", "qt_prolonging"},
    "fluconazole": {"azole_antifungal", "cyp_inhibitor", "qt_prolonging"},
    "itraconazole": {"azole_antifungal", "cyp3a4_inhibitor", "qt_prolonging"},
    "amiodarone": {"antiarrhythmic", "cyp_inhibitor", "qt_prolonging"},
    "carbamazepine": {"cyp_inducer", "anticonvulsant"},
    # Cardiovascular / Renal
    "ramipril": {"ace_arb"},
    "perindopril": {"ace_arb"},
    "losartan": {"ace_arb"},
    "valsartan": {"ace_arb"},
    "spironolactone": {"potassium_sparing", "diuretic"},
    "furosemide": {"diuretic"},
    "bisoprolol": {"beta_blocker"},
    "propranolol": {"beta_blocker"},
    "nadolol": {"beta_blocker"},
    "amlodipine": {"ccb"},
    "digoxin": {"digoxin"},
    # Antidiabetics
    "metformin": {"antidiabetic"},
    "sitagliptin": {"antidiabetic"},
    "semaglutide": {"antidiabetic"},
    # Antibiotics / Antiparasitics
    "ciprofloxacin": {"fluoroquinolone", "qt_prolonging"},
    "levofloxacin": {"fluoroquinolone", "qt_prolonging"},
    "ofloxacin": {"fluoroquinolone", "qt_prolonging"},
    "doxycycline": {"tetracycline"},
    "amoxicillin": {"penicillin"},
    "metronidazole": {"nitroimidazole"},
    "sulfamethoxazole": {"sulfonamide"},
    # GI / Minerals / Others
    "omeprazole": {"ppi", "cyp2c19_inhibitor"},
    "esomeprazole": {"ppi", "cyp2c19_inhibitor"},
    "pantoprazole": {"ppi"},
    "rabeprazole": {"ppi"},
    "lansoprazole": {"ppi"},
    "aluminum hydroxide": {"multivalent_cation"},
    "iron": {"multivalent_cation"},
    "levothyroxine": {"thyroid_hormone"},
    "lithium carbonate": {"lithium"},
    "valproic acid": {"anticonvulsant"},
    "lamotrigine": {"anticonvulsant"},
    "theophylline": {"methylxanthine"},
    "loperamide": {"qt_prolonging"},
}

# Canonical sorted class pair (min_class, max_class) -> (summary_template, mechanism)
CLASS_PAIR_EXPLANATIONS: dict[tuple[str, str], tuple[str, str]] = {
    ("anticoagulant", "nsaid"): (
        "L'association d'un anticoagulant ({drug_a}/{drug_b}) avec un anti-inflammatoire (AINS) cumule l'inhibition des plaquettes et l'irritation de la muqueuse gastrique. "
        "Cela augmente fortement le risque d'hémorragie grave, surtout digestive.",
        "Synergie hémorragique et fragilisation de la muqueuse gastrique",
    ),
    ("anticoagulant", "antiplatelet"): (
        "Associer un anticoagulant et un antiagrégant plaquettaire ({drug_a} + {drug_b}) bloque deux voies complémentaires de la coagulation. "
        "Le risque d'ecchymoses sévères et d'hémorragies digestives ou internes est nettement majoré.",
        "Addition d'effets anticoagulants et antiagrégants plaquettaires",
    ),
    ("anticoagulant", "ssri_snri"): (
        "Les antidépresseurs ISRS/IRSN réduisent la sérotonine plaquettaire nécessaire à l'hémostase primaire. "
        "Avec un anticoagulant ({drug_a} + {drug_b}), ils augmentent le risque de saignements digestifs.",
        "Déplétion en sérotonine plaquettaire majorant le risque hémorragique sous anticoagulant",
    ),
    ("antiplatelet", "nsaid"): (
        "L'association d'un antiagrégant et d'un AINS ({drug_a} + {drug_b}) fragilise la protection gastrique tout en altérant la coagulation. "
        "Elle accroît significativement le risque d'ulcère et de saignement digestif.",
        "Cumul d'agression gastrique et d'inhibition plaquettaire",
    ),
    ("nsaid", "nsaid"): (
        "Prendre deux anti-inflammatoires ensemble ({drug_a} + {drug_b}) n'apporte pas plus d'efficacité mais additionne leurs effets toxiques. "
        "Le risque d'ulcère gastrique, de saignement digestif et d'atteinte rénale double.",
        "Addition de toxicité gastro-duodénale et rénale par inhibition COX",
    ),
    ("nsaid", "ssri_snri"): (
        "Les antidépresseurs ISRS/IRSN gênent l'agrégation des plaquettes, tandis que les AINS irritent l'estomac. "
        "Leur association ({drug_a} + {drug_b}) multiplie le risque de saignement gastro-intestinal.",
        "Synergie hémorragique digestive (inhibition COX + déplétion sérotonine plaquettaire)",
    ),
    ("corticosteroid", "nsaid"): (
        "Les corticoïdes associés aux AINS ({drug_a} + {drug_b}) fragilisent conjointement la barrière protectrice de l'estomac. "
        "Cette combinaison augmente nettement le risque d'ulcère gastrique et d'hémorragie digestive.",
        "Potentialisation de l'agression ulcérogène sur la muqueuse digestive",
    ),
    ("ace_arb", "nsaid"): (
        "Les AINS réduisent la perfusion sanguine des reins et freinent l'action vasodilatatrice de l'antihypertenseur ({drug_a} + {drug_b}). "
        "Cela peut faire remonter la tension artérielle et déclencher une insuffisance rénale aiguë.",
        "Vasoconstriction de l'artériole afférente rénale annulant l'effet antihypertenseur",
    ),
    ("diuretic", "nsaid"): (
        "Les AINS diminuent la filtration rénale et s'opposent à l'effet diurétique ({drug_a} + {drug_b}). "
        "En cas de déshydratation, ce duo augmente fortement le risque d'insuffisance rénale aiguë.",
        "Diminution du débit de filtration glomérulaire et réduction de la natriurèse",
    ),
    ("ace_arb", "potassium_sparing"): (
        "Ces deux médicaments ({drug_a} + {drug_b}) diminuent l'élimination du potassium par les reins. "
        "Leur association expose à une hyperkaliémie dangereuse pouvant perturber le rythme du cœur.",
        "Addition d'effets hyperkaliémiants sur le rein",
    ),
    ("qt_prolonging", "qt_prolonging"): (
        "Ces deux traitements ({drug_a} + {drug_b}) ralentissent la repolarisation électrique du cœur (allongement de l'intervalle QT). "
        "Leur cumul augmente le risque de troubles du rythme cardiaque graves (torsades de pointes).",
        "Allongement additif de l'intervalle QT cardiaque",
    ),
    ("cns_depressant", "cns_depressant"): (
        "Ces deux médicaments ({drug_a} + {drug_b}) dépriment l'activité du système nerveux central. "
        "Leur combinaison provoque une somnolence intense, un risque de chute et une dépression respiratoire.",
        "Potentialisation de la dépression du système nerveux central",
    ),
    ("serotonergic", "serotonergic"): (
        "L'association de deux médicaments sérotoninergiques ({drug_a} + {drug_b}) augmente excessivement la sérotonine dans le cerveau. "
        "Elle expose à un syndrome sérotoninergique (agitation, sueurs, tremblements, fièvre, raideur).",
        "Hyperstimulation sérotoninergique centrale et périphérique",
    ),
    ("cyp3a4_inhibitor", "statin"): (
        "L'inhibiteur enzymatique ralentit l'élimination hépatique de la statine ({drug_a} + {drug_b}). "
        "La hausse du taux sanguin de statine augmente le risque de douleurs musculaires et de rhabdomyolyse.",
        "Inhibition du métabolisme hépatique CYP3A4 augmentant l'exposition à la statine",
    ),
    ("azole_antifungal", "anticoagulant"): (
        "L'antifongique azolé bloque les enzymes hépatiques qui dégradent l'anticoagulant ({drug_a} + {drug_b}). "
        "L'effet anticoagulant s'amplifie rapidement et augmente fortement le risque hémorragique.",
        "Inhibition des cytochromes hépatiques (CYP2C9/CYP3A4) ou de la P-gp",
    ),
    ("cyp_inducer", "statin"): (
        "L'inducteur enzymatique accélère l'élimination de la statine par le foie ({drug_a} + {drug_b}). "
        "Cela réduit la concentration de statine et diminue son efficacité sur le cholestérol.",
        "Induction métabolique accélérant la clairance hépatique de la statine",
    ),
    ("anticoagulant", "cyp_inducer"): (
        "L'inducteur enzymatique accélère la dégradation de l'anticoagulant dans le foie ({drug_a} + {drug_b}). "
        "La protection contre les caillots diminue fortement, exposant à un risque de thrombose.",
        "Induction des enzymes hépatiques réduisant l'exposition à l'anticoagulant",
    ),
    ("fluoroquinolone", "multivalent_cation"): (
        "Les sels minéraux (fer, aluminium, calcium) forment un complexe insoluble avec l'antibiotique ({drug_a} + {drug_b}) dans l'intestin. "
        "L'antibiotique est mal absorbé et risque de ne pas traiter efficacement l'infection.",
        "Chélation gastro-intestinale empêchant l'absorption de l'antibiotique",
    ),
    ("multivalent_cation", "tetracycline"): (
        "Les minéraux comme le fer ou l'aluminium empêchent le passage digestif de la tétracycline ({drug_a} + {drug_b}). "
        "Il faut espacer leur prise d'au moins 2 heures pour éviter une perte d'efficacité.",
        "Chélation intestinale diminuant la biodisponibilité de la tétracycline",
    ),
    ("lithium", "nsaid"): (
        "Les AINS réduisent l'élimination du lithium par les reins ({drug_a} + {drug_b}). "
        "Le taux sanguin de lithium peut grimper vers un niveau toxique (tremblements, nausées, confusion).",
        "Réduction de la clairance rénale du lithium via l'inhibition des prostaglandines",
    ),
    ("ace_arb", "lithium"): (
        "Les antihypertenseurs de type IEC/ARA2 diminuent l'excrétion rénale du lithium ({drug_a} + {drug_b}). "
        "Cela favorise une accumulation toxique de lithium et nécessite un dosage sanguin rapproché.",
        "Augmentation de la réabsorption tubulaire rénale du lithium",
    ),
    ("diuretic", "lithium"): (
        "En favorisant la perte de sodium, le diurétique pousse les reins à réabsorber davantage de lithium ({drug_a} + {drug_b}). "
        "Le risque de surdosage au lithium augmente nettement.",
        "Réabsorption rénale compensatrice du lithium lors de la déplétion sodée",
    ),
    ("antidiabetic", "beta_blocker"): (
        "Le bêtabloquant masque les signes d'alerte de l'hypoglycémie (comme les palpitations) sous antidiabétique ({drug_a} + {drug_b}). "
        "Il peut aussi retarder la remontée du taux de sucre sanguin.",
        "Masquage des symptômes adrénergiques d'hypoglycémie et frein à la glycogénolyse",
    ),
    ("antidiabetic", "fluoroquinolone"): (
        "Les fluoroquinolones peuvent perturber la sécrétion d'insuline et provoquer des variations brutales de glycémie avec {drug_a}/{drug_b}. "
        "Surveillez plus fréquemment votre glycémie pendant le traitement.",
        "Dysglycémie induite par perturbation des canaux potassiques des cellules bêta",
    ),
}

SEVERITY_FALLBACK_EXPLANATIONS: dict[str, tuple[str, str]] = {
    "RED": (
        "L'association entre {drug_a} et {drug_b} entraîne une interaction pharmacologique majeure documentée (addition d'effets toxiques ou modification importante des concentrations sanguines). "
        "Elle présente un risque clinique élevé et nécessite un avis médical ou pharmaceutique urgent.",
        "Interaction pharmacodynamique ou pharmacocinétique majeure documentée (DDInter 2.0)",
    ),
    "YELLOW": (
        "L'association entre {drug_a} et {drug_b} peut modifier l'efficacité ou la tolérance de l'un des traitements par interférence métabolique ou cumul d'effets. "
        "Une surveillance clinique ou un espacement/ajustement de prise peut être nécessaire.",
        "Interaction pharmacodynamique ou pharmacocinétique modérée documentée (DDInter 2.0)",
    ),
    "GREEN": (
        "L'association entre {drug_a} et {drug_b} présente une interaction mineure avec un impact clinique généralement limité. "
        "Parlez-en à votre pharmacien si vous ressentez un effet inhabituel.",
        "Interaction mineure de faible impact clinique documentée (DDInter 2.0)",
    ),
}


def explain_drug_interaction(
    drug_a: str,
    drug_b: str,
    severity: str,
) -> tuple[str, str]:
    """Return ``(summary_fr, mechanism_fr)`` explaining why the pair interacts.

    Returns ``("", "")`` when no specific pair or class rule matches so the
    SQLite database remains compact and ``local_engine`` synthesizes the
    severity fallback at query time.
    """
    a = drug_a.strip().lower()
    b = drug_b.strip().lower()
    pair = (a, b) if a <= b else (b, a)

    if pair in PAIR_EXPLANATIONS:
        return PAIR_EXPLANATIONS[pair]

    classes_a = DRUG_CLASSES.get(a, set())
    classes_b = DRUG_CLASSES.get(b, set())
    for c_a in sorted(classes_a):
        for c_b in sorted(classes_b):
            class_pair = (c_a, c_b) if c_a <= c_b else (c_b, c_a)
            if class_pair in CLASS_PAIR_EXPLANATIONS:
                summary_tpl, mechanism = CLASS_PAIR_EXPLANATIONS[class_pair]
                return (
                    summary_tpl.format(drug_a=a, drug_b=b),
                    mechanism,
                )

    return "", ""
