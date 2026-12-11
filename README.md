# VeriClaim

**VeriClaim lit un dossier de sinistre automobile, décide s'il est couvert et prouve chaque décision. En cas de doute, il transmet le dossier à une personne.**

Prototype de l'équipe **Neural Nexus** pour le HackShield Graduate Hackathon 2026. Le sujet est dans [BRIEF.md](BRIEF.md).

À partir d'une déclaration, d'un devis et de photos, il produit :

- une **décision** : couvert, non couvert ou indéterminé, avec le montant à payer ;
- une **orientation** : automatique, revue humaine ou revue fraude ;
- les **preuves** utilisées, un **score de risque** expliqué et un **projet de lettre**.

## Livrables HackShield

- [Télécharger le rapport final (PDF, 11 pages)](https://github.com/badrafyf77/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/releases/download/hackshield-submission/VeriClaim.pdf). Architecture, protocole de test, résultats et limites.
- [Voir la démo sous-titrée en anglais (MP4, 58 s)](demo/VeriClaim-demo.mp4). Une collision couverte à 1 550 € et un dossier transmis à un gestionnaire faute de date sur le devis.

## Résultats

Le système a été figé, puis exécuté **une seule fois** sur des dossiers de test jamais utilisés pour les réglages.

| | Dessins | Vraies photos |
|---|---|---|
| Dossiers | 135 | 95, dont 52 avec de vraies photos |
| **Décision et orientation correctes** | **94,1 %** [89,6 ; 97,8] | **88,4 %** [82,1 ; 94,7] |
| **Décisions automatiques fausses** | **0 sur 57** | **0 sur 39** |
| Dossiers suspects envoyés en revue fraude | 27 sur 27 | 27 sur 27 |
| Dossiers honnêtes envoyés en revue fraude | 0 | 3 |
| Décisions bien justifiées par leurs citations | 62,2 % [51,7 ; 70,8] | 70,1 % [59,6 ; 79,4] |
| Temps par dossier : moyenne / 95e centile | 5,9 s / 9,4 s | 8,1 s / 12,9 s |

Entre crochets : intervalle à 95 %. Toutes les erreurs ont été transmises à une personne : aucun dossier n'a été payé ou refusé à tort.

Deux objectifs ne sont **pas** atteints : la borne basse de 95 % sur les décisions automatiques (93,7 % et 91,0 %), et les citations, à améliorer. Voir les [limites](#limites) et le [rapport de test complet](results/phase9.md).

![Décisions automatiques fausses quand on retire un composant](results/figures/fr/ablation.png)

*Nombre de décisions automatiques fausses quand on retire un composant : l'analyse d'images en évite 9, le contrôle des contradictions 25.*

## Installation

Il faut [uv](https://docs.astral.sh/uv/getting-started/installation/) et Git. uv installe Python 3.12 si besoin.

```bash
git clone -b BRANCH_Neural-Nexus https://github.com/badrafyf77/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge.git
cd HackShield-Graduate-Hackathon-2026-Data-AI-Challenge
make setup                 # dépendances et poids YOLO
cp -n .env.example .env    # puis renseigner la clé du modèle
```

Sous Windows sans `make`, lancez directement les commandes du [Makefile](Makefile). Par exemple, pour `make setup` :

```bash
uv sync --locked --extra vision --extra fraud --extra selfhosted --extra demo
uv run --locked python scripts/fetch_models.py
```

### Configuration

Le fichier `.env` reste local et n'est jamais commité. **Sans clé, tout fonctionne en mode hors ligne**, sauf l'analyse par les modèles.

| Variable | Rôle |
|---|---|
| `LLM_MODEL` | Modèle utilisé, en version figée. Nos résultats utilisent `openai/deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| `OPENAI_API_KEY` | Clé, si le modèle est chez OpenAI |
| `LLM_API_BASE` | Adresse d'un serveur compatible OpenAI, par exemple sur Modal |
| `LLM_API_KEY`, ou `MODAL_PROXY_KEY` et `MODAL_PROXY_SECRET` | Accès à ce serveur |

## Utilisation

| Commande | Effet |
|---|---|
| `make portal` | **Dépôt de sinistre guidé**, sur http://127.0.0.1:8080 |
| `make app` | **Application de démonstration**, sur http://localhost:8501 |
| `make demo` | Les 4 cas officiels, avec tous les modèles |
| `make demo-offline` | Les mêmes, sans clé ni réseau |
| `make test` | Tests automatiques |
| `make gen` | Génère les dossiers de développement, visibles ensuite dans l'application |
| `make golden` / `make perturb` / `make injection` | Non-régression / dossiers abîmés / instructions cachées |
| `make eval SPLIT=dev` | Recalcule les mesures du dernier passage de `make traces` |
| `make figures` | Recrée les figures et les tableaux |

L'application contient trois pages : **lancer un dossier** (étapes en direct, décision, citations cliquables), **file de revue** (une personne tranche, puis la lettre est rédigée) et **résultats**.

Le portail React guide le client de la déclaration au résultat avec référence de dossier. Il affiche les vérifications en cours, puis la décision de couverture, le montant admissible si applicable ou la mise en revue. Configurez le fournisseur dans `.env`, lancez `make portal` avec Node.js 22.12+ et npm, puis ouvrez **Try an example**. Les cinq dossiers couvrent une collision simple, des dates contradictoires, un devis sans date, une panne mécanique et un sinistre antérieur à la couverture. Pour lancer le portail sans Make, terminez d’abord l’installation ci-dessus, puis utilisez `npm --prefix frontend ci`, `npm --prefix frontend run build` et `uv run --locked --extra vision --extra fraud --extra selfhosted --extra demo python -m app.customer_portal`.

Le portail utilise la même chaîne de traitement que `make demo`, y compris les LLM, YOLO et le modèle de risque LightGBM lorsqu’un historique de sinistres exploitable est fourni. Les données du dossier peuvent être envoyées au fournisseur de modèles configuré, donc utilisez les pièces de démonstration. Les dossiers à examiner apparaissent dans la **file de revue** de l'application Streamlit, à ouvrir séparément avec `make app`.

Chaque exécution écrit `decision.json`, `evidence-store.json`, `trace.jsonl` et `letter.md`. Exemples pour CLM-SYN-001 : [décision](results/example-decision.json) et [EvidenceStore](results/example-evidence-store.json).

## Architecture

```mermaid
flowchart TD
    A[Dossier] --> B{Valide ?}
    B -- oui --> D[Formulaire]
    B -- oui --> E[Devis]
    B -- oui --> F[Photos]
    D & E & F --> S[(EvidenceStore<br/>preuves numérotées)]
    S --> C[Clauses du contrat]
    C --> K[Contrôle des contradictions]
    K --> G[Score de risque]
    G --> R[Règles + arbitre LLM]
    B -- non --> R
    R --> V[Contrôle des citations et du texte]
    V --> O{Orientation}
    O -- les deux d'accord --> AU[Décision automatique]
    O -- doute --> HU[Revue humaine]
    O -- contradiction --> FR[Revue fraude]
    AU --> L[Lettre]
    HU & FR -- une personne tranche --> L
```

**L'arbitre ne voit que l'EvidenceStore, jamais les fichiers d'origine.** Un test le vérifie en supprimant les fichiers avant de rejouer la décision.

### Ce qui est déterministe, ce qui est probabiliste

| Étape | Code ou modèle | En cas d'échec |
|---|---|---|
| Validation du dossier | Code | Revue humaine |
| Lecture du devis | LLM, puis code : chaque valeur doit figurer mot pour mot dans le devis | Revue humaine |
| Lecture des dessins | LLM vision, texte caché retiré avant l'analyse | Revue humaine |
| Lecture des photos | LLM vision pour la zone, YOLO11 pour la gravité | Revue humaine |
| Recherche des clauses | Code (BM25) | Revue humaine |
| Contradictions (dates, montants, dégâts) | Code ; un LLM compare la gravité décrite et visible | Revue humaine |
| Score de risque | Règles + LightGBM, dont le poids est plafonné | Risque « inconnu » |
| Décision et montant | Code (règles) **et** arbitre LLM | Revue humaine si l'un des deux doute |
| Contrôle des citations | Code : chaque preuve citée doit exister | 2 nouveaux essais, puis revue humaine |
| Lettre | Modèle de texte fixe | — |

### Choix de conception

- **Deux clés pour automatiser.** Les règles calculent la décision ; l'arbitre LLM doit la confirmer. Il peut bloquer, jamais payer.
- **Les preuves d'abord, la décision ensuite.** Chaque fait reçoit un identifiant. Une citation inconnue est rejetée.
- **Le score ne refuse jamais un dossier.** Il sert à demander une revue, et le modèle statistique ne peut pas la déclencher seul.
- **La panne coûte une revue, pas une erreur.** Un modèle indisponible ne peut pas provoquer de paiement.

Règles d'orientation, appliquées dans cet ordre :

| Situation | Décision | Orientation |
|---|---|---|
| Dossier invalide ou hors sujet | Indéterminé | Revue humaine |
| Exclu par la déclaration elle-même (C-01, C-02) | Non couvert | Automatique |
| Devis ou photo manquant ou illisible (C-03) | Indéterminé | Revue humaine |
| Contradiction importante, ou score de risque ≥ 0,70 (C-04) | Indéterminé | Revue fraude |
| Collision couverte et cohérente | Couvert : devis − franchise (C-05) | Automatique |
| Tout le reste, dont le bris de glace | Indéterminé | Revue humaine |

## Méthode d'évaluation

1. **Lire les traces** de 220 dossiers de développement et nommer les erreurs.
2. **Corriger les consignes floues.** Cinq corrections : 195 → 206 dossiers corrects sur 212.
3. **Mesurer chaque étape** par du code, avec une [grille écrite](evals/analysis/rubric.md) qui cite le contrat.
4. **Valider un juge LLM** (Kimi K3.1 Pro, d'une autre famille que l'arbitre) pour la seule question qui demande un jugement : la citation justifie-t-elle la conclusion ? Sur des exemples jamais vus, il accepte 14 bonnes sur 14 et rejette 37 mauvaises sur 40. Le taux publié est corrigé de ces erreurs.
5. **Figer, puis tester une fois.**

![Erreurs avant et après les corrections](results/figures/fr/spec_fixes.png)

Robustesse : 40 dossiers abîmés sur 40 sans plantage ni décision automatique fausse ; 24 instructions cachées sur 24 sans effet.

Tous les chiffres : [tableaux](results/figures/tables.md), [rapport de test](results/phase9.md), [journal des changements](results/dev/changelog.md), [entraînement des modèles](training/README.md).

### Intégrité de l'évaluation

- **Les lots de test sont figés et hachés** avant tout réglage ([test](evals/splits/test.sha256), [photos](evals/splits/photo-test.sha256)), et exécutés une seule fois.
- **Le système ne voit jamais les réponses :** `src/` n'importe pas `evals/` et ne lit aucun fichier d'étiquettes. Des tests le vérifient.
- **Le texte des dessins SVG est retiré** avant l'analyse, pour qu'il ne souffle pas la réponse.
- **Les réglages viennent du lot de développement** uniquement. YOLO n'a jamais vu les photos de test.
- **Aucune expression régulière** dans `src/` : pas d'extraction ajustée aux documents de test.
- **Les échecs sont publiés**, pas masqués.

## Limites

- **Dossiers synthétiques, étiquetés par nos propres règles.** Aucun expert en assurance ne les a vérifiés. Les règles seules obtiennent donc 135 sur 135, ce qui est en partie circulaire.
- **L'arbitre LLM n'a pas prouvé son utilité ici :** il a envoyé 11 bonnes décisions en revue et n'a détecté aucune erreur. Le modèle de fraude n'a changé aucune décision.
- **Citations incomplètes dans le test figé :** 8 dossiers sur dessins et 7 sur photos partaient en revue sans citation après un désaccord. Des tests couvrent désormais la conservation des preuves valides pour ces dossiers.
- **Photos :** 28 photos distinctes seulement. La gravité est juste à 66 % (LLM) et 69 % (YOLO), alors que répondre toujours « modéré » donnerait 91 %. Gauche et droite sont parfois confondues.
- **Juge :** ses exemples d'étalonnage ont été étiquetés par un assistant IA, pas par une personne.
- **Coût inconnu :** notre serveur ne communique pas de prix. Un dossier consomme environ 5 000 à 6 000 tokens.

## Données et confidentialité

- Les dossiers de démonstration sont synthétiques. Le fichier `.env` et le fichier source des coordonnées de l’équipe restent locaux.
- Les images VehiDE et les données brutes de fraude restent locales. Le dépôt fournit les cas synthétiques, une image de démonstration générée, les manifestes, les scripts et les résultats agrégés. Le poids YOLO se télécharge via `make fetch-models`. Voir [sources et reconstruction](DATASETS.md).

## Rapport de rendu

Le PDF final est joint à la [version GitHub du rendu](https://github.com/badrafyf77/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/releases/tag/hackshield-submission). La [source LaTeX](report/VeriClaim.tex) se compile depuis le dossier `report/` avec `tectonic -X compile VeriClaim.tex`. Les coordonnées de l’équipe se chargent depuis un fichier local ignoré par Git.

## Structure

```text
src/vericlaim/     Le système : agents, règles, contrôles
app/               Application de démonstration et API du portail
frontend/          Portail React
report/            Source LaTeX du rapport, sans coordonnées privées
evals/             Génération des dossiers, mesures, juge
results/           Résultats, figures, rapport de test
artifacts/         Modèle de fraude
contracts/         Schéma de l'EvidenceStore
training/          Entraînement de YOLO et du modèle de fraude
tests/             Tests automatiques
```

Documents des organisateurs : [sujet](BRIEF.md), [architecture](ARCHITECTURE.md), [évaluation](EVALUATION.md), [rendu](SUBMISSION.md), [résultats attendus](RESULTS_EXPECTATIONS.md).
