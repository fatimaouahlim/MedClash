# MedClash

MedClash est une application mobile destinée à aider les utilisateurs à mieux
comprendre les médicaments qu'ils utilisent, les interactions possibles entre
leurs principes actifs et les informations disponibles dans les sources
médicales.

L'application est un outil éducatif. Elle ne pose pas de diagnostic et ne
remplace pas l'avis d'un médecin ou d'un pharmacien.

## Architecture hybride

MedClash utilise une architecture hybride :

- **Cloud** : RxNorm, OpenFDA, Gemini et Cloud OCR.
- **Local** : moteur DDInter 2.0, base SQLite locale et cache hors-ligne.
- **Synchronisation** : le moteur Cloud est utilisé lorsqu'une connexion est
  disponible. Le moteur local ou le cache est utilisé en cas d'indisponibilité
  réseau.

Le moteur local, sa base DDInter 2.0 et leurs fichiers appartiennent à la partie
locale du projet. Le moteur Cloud ne les modifie pas.

## Fonctionnalités

- Identification des médicaments avec RxNorm.
- Confirmation explicite des correspondances RxNorm.
- Extraction des principes actifs, y compris pour les médicaments combinés.
- Recherche de preuves d'interactions dans les sources Cloud.
- Explication des preuves vérifiées avec Gemini.
- Lecture OCR des ordonnances avec confirmation humaine.
- Analyse des aliments et boissons sélectionnés.
- Conservation des résultats dans un cache SQLite.
- Affichage des sources, références et limites de chaque analyse.

## Prérequis

- Windows, macOS ou Linux.
- Python **3.11 ou 3.12**.
- Python 3.15 n'est pas pris en charge pour cette installation.
- Git, facultatif pour obtenir le projet.
- Une clé API Gemini pour les fonctions Cloud et OCR.

## Installation

Depuis la racine du projet, créez un environnement virtuel :

```powershell
python -m venv .venv
```

Activez l'environnement virtuel sous Windows :

```powershell
.\.venv\Scripts\Activate.ps1
```

Sous macOS ou Linux :

```bash
source .venv/bin/activate
```

Installez les dépendances :

```powershell
python -m pip install -r requirements.txt
```

## Configuration

Copiez `.env.example` vers `.env` :

```powershell
Copy-Item .env.example .env
```

Renseignez les variables suivantes dans `.env` :

```dotenv
GEMINI_API_KEY=votre_cle_api_gemini
GEMINI_MODEL=gemini-3.8-flash
OPENFDA_API_KEY=
```

- `GEMINI_API_KEY` : clé utilisée par Gemini pour l'OCR et les explications.
- `GEMINI_MODEL` : modèle Gemini à utiliser. La valeur par défaut est
  `gemini-3.8-flash`.
- `OPENFDA_API_KEY` : clé optionnelle pour l'API OpenFDA (limite de requêtes plus élevée).

Ne versionnez jamais `.env` ni vos clés API.

## Lancement

Depuis la racine du projet avec l'environnement virtuel actif :

```powershell
python main.py
```

## Tests

Les tests utilisent des données simulées et ne réalisent aucun appel API réel :

```powershell
python -m pytest tests/ -v
```

## Build APK

Installez les outils Flet requis, puis lancez :

```powershell
flet build apk
```

Le fichier APK généré est placé dans le dossier produit par Flet. Testez
l'installation sur un appareil Android réel avant toute distribution.

## Test en mode avion

1. Lancez l'application avec une connexion réseau disponible.
2. Effectuez au moins une analyse afin de remplir le cache SQLite.
3. Activez le mode avion sur l'appareil ou désactivez la connexion réseau.
4. Relancez la même analyse.
5. Vérifiez que l'application affiche le mode hors-ligne et utilise le cache ou
   le moteur local lorsqu'ils sont disponibles.
6. Si aucune donnée locale ou mise en cache n'est disponible, vérifiez que
   l'application affiche clairement une erreur hors-ligne.

Une absence de données ne signifie jamais l'absence de risque.

## Sources médicales

- **RxNorm** : identification des produits et extraction des principes actifs.
- **OpenFDA** : textes de notices, avertissements et informations de sécurité.
- **DDInter 2.0** : données locales d'interactions lorsque le moteur local est
  disponible.
- **Gemini** : reformulation uniquement des preuves déjà vérifiées.

Les sources Cloud ne couvrent pas toutes les interactions possibles. Une
conclusion `Données insuffisantes` doit être interprétée comme une limite de
l'analyse, pas comme une absence de risque.

## Cloud

### Pourquoi l'API d'interactions RxNav n'est pas utilisée

L'endpoint d'interactions RxNav (`/REST/interaction/...`) a été supprimé le
2 janvier 2024. Dans MedClash, RxNorm est utilisé **uniquement** pour la
normalisation des noms de médicaments (`approximateTerm`, `rxcui/{id}/related?tty=IN`,
`spellingsuggestions`). Les interactions proviennent d'abord de la base locale
SQLite (DDInter), complétée si besoin par OpenFDA (`drug_interactions`) et
l'extraction structurée via Gemini.

### Configurer la clé API

Copiez `.env.example` vers `.env` et renseignez votre clé Gemini :

```dotenv
GEMINI_API_KEY=votre_cle_api_gemini
OPENFDA_API_KEY=
```

Ne commitez jamais `.env` ni vos clés API.

### Changer de modèle Gemini

Aucun nom de modèle n'est codé en dur : définissez `GEMINI_MODEL` (par défaut
`gemini-3.5-flash-lite`) et `GEMINI_FALLBACK_MODELS` (liste séparée par des
virgules) dans `.env`. Au premier appel, le client interroge `client.models.list()`
et sélectionne automatiquement le premier modèle disponible dans votre liste de
préférence. En cas d'erreur 404, il bascule sur le modèle suivant.

## Avertissement médical

MedClash est un outil éducatif d'aide à la compréhension. Il ne remplace pas
l'avis d'un médecin, d'un pharmacien ou de tout autre professionnel de santé.
Ne modifiez pas un traitement sans avis médical.

## Structure du projet

- `services/` : services Cloud, OCR, réseau et synchronisation.
- `ui/` : vues Flet, notamment l'accueil et les résultats.
- `models/` : modèles et structures partagés.
- `tests/` : tests unitaires hors ligne.
- `data/` : cache SQLite local.
- `main.py` : point d'entrée Flet.

## Licence

Ce projet est distribué sous licence MIT. Voir [LICENSE](LICENSE).
