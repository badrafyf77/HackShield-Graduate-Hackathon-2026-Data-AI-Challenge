# Trained models: fraud prior (M2) and YOLO damage segmentation (M1)

Owner: B (Ayman). How the two models were trained, how well they do, and how to re-run them. The pipeline loads the fraud model from `artifacts/fraud/` and the YOLO weights from the GitHub Release `vericlaim-yolo-v1` (`make fetch-models`).

## Fraud model (M2): `training/fraud_gbm.ipynb`
- LightGBM on the Kaggle *Vehicle Insurance Claim Fraud Detection* data (CC0): 15,420 claims, 6% fraud.
- Probabilities are calibrated (isotonic regression) and **capped at 0.95**, so we never present fraud as a certainty.
- Explanations come from SHAP as plain sentences, e.g. *"the policy started about 4 days before the accident (+0.8)"*.
- There are two versions:
  - **full** uses all 28 features; it shows the best this dataset allows.
  - **bridge** uses only the 12 features our claims can supply (days from policy start to accident, past claims, police report, witness, deductible, …). **The pipeline uses this one.**

| Model | Test PR-AUC [95% CI] | ROC-AUC | Precision / recall at the review threshold |
|---|---|---|---|
| **bridge, Optuna-tuned LightGBM (used in the pipeline, run 3)** | **0.203** [0.156–0.259] | 0.802 | 0.15 / 0.48 |
| bridge, first LightGBM (run 2) | 0.190 [0.145–0.245] | 0.794 | 0.16 / 0.38 |
| full (28 features, ceiling) | 0.214 [0.163–0.271] | 0.807 | 0.15 / 0.52 |
| random | 0.060 | 0.5 | – |

**What this means:** about 3× better than random, but weak, since roughly 5 in 6 flags are false alarms. So in the pipeline it is **one input to the fraud score, never the decision**. Contradiction rules (clause C-04) carry most of the weight. The report turns this into an argument: *"a high score is not proof, which is why it routes to a human."*

- The exported model is in `artifacts/fraud/`: **load `fraud_model_manifest.json`**, which names the model file (`fraud_bridge_lightgbm_tuned.lgb.txt`, native LightGBM text), the calibration points and the threshold. No pickle.
- `training/fraud_features.py` is the shared feature encoding, so training and inference encode claims the same way.
- `training/fraud_model_selection.ipynb` compares 8 model families (logistic regression, random forest, HistGB, LightGBM, XGBoost, CatBoost, SMOTE, class weighting), Optuna tuning and an ensemble, all chosen by cross-validation only. Result: every family lands within ±0.02 PR-AUC. **Optuna-tuned LightGBM** wins under the one-standard-error rule (CV 0.216 vs 0.202 untuned); the ensemble is no better (0.216) and more complex. SMOTE and class weighting don't help. That's a rigor point for the report.

## YOLO damage segmentation (M1): `training/yolo_train.ipynb`
- Trained on VehiDE (Apache 2.0) on a Modal A100. Split: 10,459 train / 1,162 val / **2,324 test** (VehiDE's official Val, never trained on).
- 7 classes: scratch, paint_chip, dent, puncture, broken_glass, broken_lamp, missing_part.
- **Done: 60 epochs, best val epoch 45.** Test results (2,322 photos never trained on):

| | mAP50 | mAP50-95 |
|---|---|---|
| **Masks** | **0.443** | 0.245 |
| Boxes | 0.485 | 0.308 |

  Per class (mask mAP50): broken_glass 0.77, missing_part 0.65, puncture 0.46, broken_lamp 0.46, scratch 0.26, dent 0.25, paint_chip 0.25. **Big, clear-edged damage is found well; small scratches, chips and dents are hard.** Inference takes 1.3 ms per image on an A100.
- **Limits for the report:** (1) VehiDE photos have assessor pen marks drawn around the damage, so the model may partly rely on them. (2) The photos contain **licence plates and assessor emails burned into the image**, so we never commit them and the demo must crop or blur that overlay. (3) Severity comes from mask area, which is a heuristic (there are no severity labels).
- The weights go on a GitHub Release, never in git.

## Files

| Path | What | In git? |
|---|---|---|
| `training/vehide_to_yolo.py` | VehiDE VIA polygons → YOLO-seg; writes the split manifest | ✅ |
| `training/yolo_train.ipynb` | YOLO notebook: download → convert → mask check → smoke → train → test eval | ✅ |
| `training/run_notebook_modal.py` | Runs that notebook headless on a Modal A100 (detached) | ✅ |
| `training/modal_fetch.py` | Downloads a Kaggle dataset into our Modal Volume | ✅ |
| `training/fraud_features.py` | Shared fraud feature encoding (training **and** pipeline) | ✅ |
| `training/fraud_gbm.ipynb` | Fraud model runs 1–2: LightGBM, calibration, SHAP, error gallery | ✅ |
| `training/fraud_model_selection.ipynb` | 8 families + Optuna + ensemble, CV-only selection, run 3 | ✅ |
| `artifacts/fraud/` | **Fraud model used by the pipeline**; start from `fraud_model_manifest.json` | ✅ |
| `results/fraud/` | Fraud metrics, CV table, curves, SHAP plot, error gallery | ✅ |
| `results/yolo/` | YOLO test metrics, training curves, PR curve, confusion matrix | ✅ |
| `evals/generator/scenarios.yaml` | The 15 scenarios + labels | ✅ |
| `models/yolo/best.pt` | YOLO weights (20 MB) | ❌ goes on a GitHub Release |
| `data/fraud/`, VehiDE images | Datasets | ❌ never (licence + size) |

## How to re-run everything

```powershell
pip install modal lightgbm shap optuna xgboost catboost imbalanced-learn
python -m modal setup                                    # once
python -m modal secret create kaggle KAGGLE_USERNAME=... KAGGLE_KEY=...   # once

# YOLO (A100, ~2 h, about $10-20)
python -m modal run --detach training/run_notebook_modal.py --epochs 60 --run-name full
python -m modal volume get vericlaim vericlaim/runs/full/weights/best.pt models/yolo/

# Fraud model (CPU, laptop)
python -m modal run training/modal_fetch.py --dataset shivamb/vehicle-claim-fraud-detection --dest fraud
python -m modal volume get vericlaim vericlaim/datasets/fraud data/
cd training
jupyter nbconvert --to notebook --execute --inplace fraud_gbm.ipynb              # ~1 min
jupyter nbconvert --to notebook --execute --inplace fraud_model_selection.ipynb  # ~45 min (Optuna)
```

Everything is seeded (42), so re-runs reproduce the same splits.
## What went wrong and how it was fixed (material for the report's "Challenges" section)

| Problem | Fix |
|---|---|
| `modal launch jupyter` no longer exists in Modal 1.x | Wrote `run_notebook_modal.py`: runs the notebook headless with papermill and saves it after every cell |
| The Kaggle 2.2.5 package is missing its own dependency (`six`) | Added `six` to the image |
| Ultralytics 8.3.40 calls `np.trapz`, which NumPy 2.4 removed | Pinned `numpy<2.4` |
| A local network drop killed the "detached" run | The runner now submits with `.spawn()` and returns, so the run no longer depends on the laptop |
| Reading 14k images from the network Volume was very slow | Copy the dataset to the container's local disk first (~1 min) |
| 3 corrupt JPEGs in VehiDE (out of ~14k) | YOLO skips them automatically; noted |
| Fraud run 1: early stopping halted after 4–7 trees (class weighting + two metrics watched at once) | Chose the fix **on val only**; the test score is reported as "run 2", **not hidden** |
| Calibrated fraud score reached 1.000 on a handful of claims | Capped at 0.95: a fraud prior is never presented as certainty (C-04) |
| VehiDE photos show licence plates / assessor emails | Kept out of git; the demo must crop or blur them |

**Honesty note:** the fraud test split was scored 3 times in total (run 1 buggy, run 2 fixed, run 3 after CV-only model selection). Every run is logged in the notebooks and `results/fraud/model_selection.json`. Nothing was chosen by looking at test.
