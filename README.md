# VeriClaim Hackathon

VeriClaim est un prototype de tri et d'arbitrage de sinistres d'assurance. Le systeme recoit un dossier de sinistre automobile et produit une decision traceable, un score de risque de fraude et un projet de lettre.

Ce depot est le kit de depart des equipes. Il contient le sujet, le perimetre recommande, les contrats d'echange, un dossier de demonstration et la grille d'evaluation.

## Installation pour Neural Nexus

Installez [uv](https://docs.astral.sh/uv/getting-started/installation/) et ouvrez la branche `BRANCH_Neural-Nexus`. Les commandes suivantes installent le projet et créent le fichier `.env` local.

```bash
uv sync --locked
cp -n .env.example .env
```

Le projet utilise Python 3.12. Pour le mode API, renseignez `OPENAI_API_KEY` dans votre fichier `.env` local.

Les [modèles partagés](src/vericlaim/schemas.py) suivent le [contrat EvidenceStore](contracts/evidence-store.schema.json). Exécutez `uv run --locked pytest` pour vérifier leur compatibilité avec l'exemple fourni et la fusion des résultats des agents.

## Démonstration hors ligne

```bash
make demo
uv run --locked vericlaim data/sample-claim
make test
```

Chaque exécution crée un dossier `results/run-*/` avec `decision.json`, `trace.jsonl` et un `evidence-store.json` conforme au schéma, y compris quand le risque est inconnu (`fraud.score = 0.0`, `risk_level = "unknown"`, `decision.fraud_score = null`). Le mode hors ligne valide la lisibilité des images et recoupe le formulaire avec le devis. L'analyse visuelle des dommages dépend du spécialiste image.

Les sorties de `CLM-SYN-001` sont disponibles dans [example-decision.json](results/example-decision.json) et [example-evidence-store.json](results/example-evidence-store.json). Le montant de 1 550 EUR provient du total vérifié de 1 850 EUR et de la franchise de 300 EUR.

Pour exercer l'extracteur DSPy avec OpenAI, renseignez `OPENAI_API_KEY` dans `.env`, puis exécutez `uv run --locked vericlaim data/sample-claim --mode api` pour un seul dossier. Le modèle par défaut est `openai/gpt-6-luna`. `LLM_MODEL` permet de choisir un autre modèle OpenAI. Ce mode envoie le texte du devis synthétique à OpenAI. Le dossier `data/sample-claim` est orienté vers une revue humaine car sa police intégrée ne comporte pas de dates d'effet.

## Contrat, arbitrage et revue

- La recherche de clauses utilise BM25 et les sections du contrat Markdown. Installez `uv sync --extra local-models` et lancez `uv run --locked --extra local-models vericlaim data/synthetic-dataset --local-models` pour activer les embeddings BGE et le reranker sur CPU. Les poids sont téléchargés au premier lancement de ce mode.
- Le mode `--mode api --llm-agents` active l'arbitre et la rédaction assistée. L'arbitre reçoit seulement l'EvidenceStore validé, avec les références de fichiers retirées de la copie envoyée au modèle. Il peut corriger sa réponse deux fois à partir des erreurs de citation. Le journal `trace.jsonl` contient la durée, les états d'erreur et l'usage de tokens signalé par les modèles.
- Pour mettre les dossiers en attente de revue, lancez `uv run --locked vericlaim data/synthetic-dataset --review-db results/review.sqlite`. Le CLI affiche les identifiants des revues en attente et les enregistre dans `review-pending.json`.

```bash
uv run --locked vericlaim --review-db results/review.sqlite --resume THREAD_ID \
  --review-decision not_covered --review-note 'Pièces et contrat vérifiés.'
```

La reprise écrit `review.json` et `letter.md` dans une nouvelle exécution. Le champ `route` conserve l'orientation initiale pour l'audit.

`build_graph` accepte le spécialiste image via `analyze_images` (retour `AgentOutput`) et le modèle de risque via `score_fraud` (retour `FraudAssessment` ou `None` si indisponible). Les règles de routage restent communes à ces variantes. L'optimisation des seuils et des programmes DSPy utilise uniquement le lot `dev` de l'évaluation.

## Choix techniques et intégrité de l’évaluation

- Le coordinateur, les exclusions, le calcul de franchise et les seuils de routage sont en Python. L'arbitre LLM peut confirmer ou renvoyer une proposition automatique en revue. Les citations publiées proviennent des preuves directement utilisées par les règles.
- L'automatisation est calibrée sur les clauses du contrat synthétique fourni. Une modification de la portée d'une clause citée déclenche une revue. Le devis doit fournir un total final unique et des champs explicitement libellés en français ou en anglais.
- Le score de risque combine (noisy-OR, plafond 0,95) les constats de cohérence codés (`C04-DATE`, `C04-AMOUNT`, `C04-SEVERITY`, …) et un a priori LightGBM de faible poids, qui s'abstient sans historique et ne route jamais seul. Une exclusion établie par le formulaire reste hors du circuit de paiement. Les contradictions observées restent visibles dans le dossier.
- Les quatre cas officiels font partie de la démonstration et des tests de régression. Les métriques, l'analyse d'erreurs et les ablations suivent les phases 4 à 9 de [PLAN_V2.md](PLAN_V2.md) : réglage sur `dev` uniquement, lot de test gelé exécuté une seule fois.

## Demarrage rapide

1. Lire [BRIEF.md](BRIEF.md), puis choisir un niveau d'ambition.
2. Prendre connaissance du contrat [contracts/evidence-store.schema.json](contracts/evidence-store.schema.json).
3. Executer la chaine sur [data/sample-claim](data/sample-claim/).
4. Mesurer le resultat avec [EVALUATION.md](EVALUATION.md).
5. Pour noter les equipes, suivre [EVALUATOR_GUIDE.md](EVALUATOR_GUIDE.md).
6. Completer [SUBMISSION.md](SUBMISSION.md) avant la soutenance.
7. Pour le workflow des branches et les acces directs, suivre [COLLABORATION.md](COLLABORATION.md).
8. Pour les resultats et metriques a fournir, suivre [RESULTS_EXPECTATIONS.md](RESULTS_EXPECTATIONS.md).

## Travail demande aux equipes

Construire un prototype qui transforme un dossier de sinistre automobile en decision exploitable et verifiable.

Le prototype doit au minimum :

- recevoir et valider un dossier de sinistre ;
- analyser au moins deux modalites, par exemple formulaire + image ou formulaire + document ;
- produire des conclusions structurees dans l'EvidenceStore ;
- rechercher les clauses pertinentes du contrat et citer les preuves utilisees ;
- calculer un score de risque de fraude avec des signaux explicables ;
- prendre une decision ou orienter le dossier vers une revue humaine ;
- gerer au moins un fichier manquant, une information contradictoire ou une sortie invalide ;
- fournir une demonstration, des tests et des mesures ;
- documenter les choix techniques, les limites, la latence et le cout estime.

Les equipes peuvent choisir le niveau de base, intermediaire ou avance decrit dans [BRIEF.md](BRIEF.md). Elles doivent privilegier une chaine complete et mesuree plutot qu'une couverture superficielle de toutes les modalites.

## Dataset principal recommande

Le projet recommande **VehiDE** pour l'analyse des dommages automobiles. Il contient environ 13 945 photos haute resolution et plus de 32 000 instances annotees. La page du dataset indique une licence Apache 2.0. Les instructions de telechargement reproductibles sont dans [data/vehide/README.md](data/vehide/README.md).

Les images ne sont pas incluses dans GitHub en raison de leur taille ; chaque equipe les telecharge localement.

Le pack de cas synthetiques inclut aussi des declarations, polices, clauses de contrat et resultats attendus pour tester le flux complet : [data/synthetic-dataset/README.md](data/synthetic-dataset/README.md).



## Principes non negociables

- Les donnees de demonstration sont synthetiques : ne jamais deposer de donnees personnelles reelles.
- L'arbitre ne lit que l'EvidenceStore, jamais les pieces brutes.
- Toute affirmation de decision doit citer un `evidence_id` existant.
- Une sortie invalide doit etre rejetee explicitement et rester observable.
- Les secrets restent dans un fichier `.env` local et ne sont jamais commites.

## Structure

```text
BRIEF.md                 Sujet et objectifs
ARCHITECTURE.md          Architecture cible et flux de demo
DATASETS.md              Donnees autorisees et regles de confidentialite
EVALUATION.md            Mesures et grille de notation
SUBMISSION.md            Checklist de rendu des equipes
EVALUATOR_GUIDE.md       Procedure de notation commune
contracts/               Contrats JSON de l'interface entre agents
data/sample-claim/       Dossier synthetique de demonstration
data/synthetic-dataset/  Cas, polices et contrat synthetiques
data/vehide/             Instructions pour le dataset image principal
```

## Services optionnels

Une implementation locale est acceptable. Les services suivants sont facultatifs : un fournisseur LLM, Supabase pour la persistance et Langfuse pour la tracabilite. Les equipes doivent documenter leurs choix et les limites de leur prototype.

## Licence des donnees

Chaque equipe doit verifier la licence des jeux de donnees externes utilises et l'indiquer dans sa presentation. Le dossier `data/sample-claim` est synthetique et fourni uniquement pour la demonstration.
