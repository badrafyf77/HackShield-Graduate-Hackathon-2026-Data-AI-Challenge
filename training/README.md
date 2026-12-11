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

## Vision v2 training

Photo disagreements about a damaged panel go to ordinary review and do not add to the risk score. Reviewers can compare the cited photo with the verified estimate. The three original side and panel error patterns are covered by regression tests.

The local intake at `data/raw/vision-development-intake` contains development candidates and a label template. The 117 photos at `evals/splits/real-photo-intake` stay reserved for independent evaluation. Review each file at full size, clear privacy, and group views of the same vehicle or incident before assigning splits. Record damaged panel boxes in normalized `[left, top, right, bottom]` coordinates on the displayed photo, using the vehicle's own left and right. Use an empty panel list for an assessed negative, and null when panel localization was not assessed. Judge severity independently from the visible damage. The four categories are no visible damage, minor cosmetic damage, moderate localized damage, and major extensive damage. Keep uncertain severity null. Test labels need a second reviewer to confirm the final labels.

Cover front, rear, both sides, both oblique angles, and detail views within severity classes. The preparation report breaks down photos by panel, angle, and severity so the collection can fill thin categories. In particular, keep confirmed no-damage and major cases in each severity split and avoid using photo source as a proxy for severity.

```sh
python -m training.vision_dataset data/raw/vision-labels.json \
  --photos data/raw/vision-development-intake \
  --reserve evals/splits/real-photo-intake/photos.json --out data/raw/vision-v2
python -m training.vision_train panel data/raw/vision-v2 unused --check
python -m training.vision_train severity data/raw/vision-v2 unused --check
```

The prepared dataset hashes the photo and label artifacts. Training and validation are grouped by vehicle; the separate test pass uses a fixed checkpoint. The panel detector reports box mAP, per-panel support and angle slices. The severity classifier reports balanced accuracy, class recall, a confusion matrix, and majority-class and always-moderate baselines. Horizontal augmentation is disabled for both so the input retains vehicle orientation.

The Modal runner requests one H100 per task and can run both concurrently. Modal can allocate an H200 at the H100 rate. Each job has a configurable time limit and zero configured retries. It copies input to local container disk and saves checkpoints and metrics under `vericlaim/vision-runs/<run>/<task>` in the `vericlaim` Volume. Use an authenticated Modal CLI profile in the workspace and environment that own that Volume. GPU execution and uploading reviewed photos require approval. [Modal GPU guide](https://modal.com/docs/guide/gpu)

```sh
modal volume put vericlaim data/raw/vision-v2 /vericlaim/datasets/
modal run --detach training/run_vision_modal.py --dataset-name vision-v2 --run-name vision-smoke --task both --epochs 1 --minutes 12
modal run --detach training/run_vision_modal.py --dataset-name vision-v2 --run-name vision-fit --task both --minutes 55
modal run --detach training/run_vision_modal.py --dataset-name vision-v2-holdout --run-name vision-test --task both --checkpoint-run vision-fit --minutes 15
```

For a later held-out pass, build a new prepared dataset from the reviewed development labels and reserved test labels together, with `--photos` pointing to their common local root. Give that dataset a distinct Volume path and use its name for the test command. Select checkpoints using validation data before opening the held-out set.

The public-data baselines use a separate importer. It checks fingerprints against both photo holdouts, removes near duplicate photos and duplicate severity conflicts, screens faces and text locally, and masks annotated license plates when available. Photos with large redaction masks are excluded. The panel model learns visible panel boxes from Humans in the Loop, with the source vocabulary collapsed to unsided vehicle parts. The independent severity model learns minor, moderate, and major visible damage from the publisher's severity labels. This severity checkpoint is a non-commercial research baseline for photos that already show damage. The validation counts and source provenance live in each prepared dataset's `manifest.json`. [Panel source](https://humansintheloop.org/resources/datasets/car-parts-and-car-damages-dataset/) · [Severity source](https://www.kaggle.com/datasets/prajwalbhamere/car-damage-severity-dataset)

```sh
swiftc -O training/vision_privacy.swift -o /tmp/vericlaim-vision-privacy
python -m training.import_public_vision panel data/raw/vision-public-sources/panel data/raw/vision-public-panel-v3 \
  --reserve evals/splits/real-photo-intake/photos.json --scanner /tmp/vericlaim-vision-privacy
```

### Severity from polygon area

The photo benchmark defines severity by the largest annotated damage region's share of the frame. The polygon-based model learns damage segmentation and applies those pre-existing cutoffs to the predicted mask. The training manifest records source hashes and train-only detail crops. The fresh evaluation labels come from publisher polygons joined to records with matching source image bytes. Photos with no verified polygon match stay unscored.

At inference, a mask that meets the existing major threshold retains its major classification when calibration estimates a smaller area. The original detector label, raw calibrated label, and effective severity remain available in the evidence store.

For live CLI or demo runs with vision agents, set `VERICLAIM_SEVERITY_MODEL` to the directory containing `best.pt` and `calibration.json`. The CLI also accepts `--severity-model` for a specific run. It checks the fingerprints of both checkpoints at startup. Photo evidence records the calibrated severity, the original model observations, and any inference fallback. With the original photo test available locally, run `python -m evals.rerun_photo_severity MODEL_DIR OUTPUT_DIR` to capture a live end-to-end run.

```sh
python -m training.prepare_severity_masks data/raw/vision-public-sources/damage-polygons \
  data/raw/vision-severity-masks-v2 --reserve evals/splits/real-photo-intake/photos.json \
  --scanner /tmp/vericlaim-vision-privacy
tar -cf data/raw/vision-severity-masks-v2.tar -C data/raw/vision-severity-masks-v2 .
modal volume put --env main vericlaim data/raw/vision-severity-masks-v2.tar /vericlaim/datasets/vision-severity-masks-v2.tar
modal run --env main --detach training/run_severity_masks_modal.py::main \
  --dataset-name vision-severity-masks-v2 --run-name severity-masks-20261211 --epochs 24
```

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
