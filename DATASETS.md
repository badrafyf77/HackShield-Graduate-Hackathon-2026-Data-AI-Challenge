# Données et reproduction

Les exemples livrés sont synthétiques. Les données d’entraînement brutes et les photos VehiDE restent sur la machine qui exécute les expériences. Le dépôt contient les scripts, les manifestes et les mesures nécessaires pour comprendre les résultats.

| Source | Utilisation | Reproduction |
| --- | --- | --- |
| [Dossiers synthétiques du challenge](data/synthetic-dataset/README.md) | Les quatre cas officiels, avec déclarations, devis, dessins et clauses du contrat. | `make demo-offline` |
| Cas synthétiques de l’équipe | Développement, perturbations et jeu de test sur dessins. | `make gen`, puis `make freeze-test` pour reconstruire le jeu figé. |
| [VehiDE](https://www.kaggle.com/datasets/hendrichscullen/vehide-dataset-automatic-vehicle-damage-detection) | Segmentation des dommages et évaluation sur photos. Les photos de cette évaluation n’ont pas servi à l’entraînement. | Obtenir les images auprès de la source. Construire les banques locales à partir du répertoire de validation avec `python -m evals.photo_bank build RAW_DIR`. Voir le [protocole photo](evals/README.md). |
| [Vehicle Insurance Claim Fraud Detection](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) | Entraînement du signal statistique LightGBM. Les cas d’évaluation de VeriClaim sont synthétiques. | Placer le CSV obtenu auprès de la source dans `data/fraud/fraud_oracle.csv` pour exécuter les notebooks. Voir [entraînement](training/README.md). |

Le portail et les tests utilisent des images de démonstration distinctes du jeu de test. Les poids YOLO sont téléchargés et vérifiés par `make fetch-models`. Pour analyser les résultats sans les données brutes, voir le [rapport de test figé](results/phase9.md) et les [tableaux de mesures](results/figures/tables.md).
