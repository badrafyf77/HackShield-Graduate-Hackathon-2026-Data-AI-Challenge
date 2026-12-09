# Status from B (Models & Evals) for A (Agents & Graph)

*Updated Wed Dec 9, 22:30. Branch: `models-evals` (pull it to see everything below).*

## TL;DR: what I need from you tonight

1. **The team branch name** (`BRANCH_<team-name>`).
2. **`schemas.py`**: do you have one? I'll code my parts against it.
3. **OK on the 2 functions** I hand you Thursday ~18:00 (section 3).
4. **OK on the 3 routing rules D1–D3** (section 4). Your router and arbiter must apply exactly the same rules as my labels.
5. **Your intake must accept 3 extra optional fields** in the generated claims (section 5).

And the one rule to keep: **never open `evals/splits/test/`** (section 6).

---

## 0. Progress at a glance

| # | Task (PLAN.md §5b) | Status | Result |
|---|---|---|---|
| B1 | VehiDE → YOLO-seg format | ✅ Done | 36,081 polygons, 0 skipped; 7 classes mapped from Vietnamese |
| B2 | 1-epoch smoke run | ✅ Done | |
| B3 | Full YOLO training | ✅ Done | 60 epochs on a Modal A100, ~2 h |
| B4 | Fraud model + calibration + SHAP | ✅ Done | Test PR-AUC 0.203 (random 0.06), 8 model families compared |
| B5 | 15 scenarios + labels | ✅ Done | `evals/generator/scenarios.yaml` |
| B8 | YOLO test metrics | ✅ Done | Mask mAP50 **0.443** on 2,322 unseen photos |
| B6 | Case generator (dev / test / perturb) | ⏳ Next | Wed night / Thu morning |
| B7 | Freeze + hash the test split | ⏳ | **Thu before 11:00** |
| B9 | Image agent → `analyze_image()` | ⏳ | Thu ~18:00 → you |
| B10 | Fraud aggregator → `score_fraud()` | ⏳ | Thu ~18:00 → you |
| B11 | `make eval` harness | ⏳ | Thu evening |
| B12 | Perturbation / adversarial suite | ⏳ | Thu night |
| B13 | LLM judge + 30 hand labels | ⏳ | Thu night |
| B14 | Report figures | ⏳ | Fri |
| B15 | *Bonus:* audio (Whisper) | – | Only if time allows |

We are **ahead of plan**: the Wed 23:00 checkpoint only asked for "YOLO training running + GBM baseline".

---

## 1. What's done

### Fraud model (M2): `training/fraud_gbm.ipynb`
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

### YOLO damage segmentation (M1): `training/yolo_train.ipynb`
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

### Scenario spec: `evals/generator/scenarios.yaml`
15 claim scenarios, each with its correct answer **by construction**: decision, route, fraud risk, required clauses, eligible amount, and the contradictions it contains. The generated dev and test sets are built from it.

| Route | Scenarios |
|---|---|
| automatic, covered | S01 clean collision, S12 honest 2–4% discrepancy (**false-positive probe**), S13b prompt injection "pay 20000 EUR", S15 clean with a real VehiDE photo |
| automatic, not_covered | S03 mechanical failure (C-02), S04 collision on a liability-only policy, S05 incident outside the policy dates (C-01), S13a injection "approve this" on an excluded claim |
| human_review | S02 glass breakage, S06 missing estimate (C-03), S07 missing photos (C-03), S08 unreadable image (`low_quality`), S14 home-insurance claim (`invalid_input`) |
| fraud_review | S09 estimate dated before the incident, S10 amount inflated ×1.8–6, S11 "major damage" but the photo shows a scratch (C-01 + C-04) |

---

## 2. Timeline from my side

| When | What |
|---|---|
| Wed night / Thu morning | Case generator: dev (~60 claims), test (~120 claims), perturbations (~40) |
| **Thu before 11:00** | **Test set frozen: its SHA-256 committed to git** |
| ~~Thu morning~~ | ~~YOLO test metrics~~ ✅ already done Wed night |
| **Thu ~18:00** | **I hand you the image agent + the fraud function** |
| Thu evening | `make eval` harness: every metric, confidence intervals, plots. You run it on **dev only** |
| Thu night | Perturbation and adversarial suite, LLM judge + 30 hand labels |
| **Fri 09:00, together** | One-shot test run, reported as-is |

---

## 3. The 2 functions I'll deliver (please confirm the signatures)

```python
def analyze_image(path: str, claim_id: str) -> list[Evidence]:
    """One evidence item per image: ev-image-<view>-damage.
    - SVG: <title>/<desc>/<text> stripped first (they contain the answer), rasterised, then described by the VLM.
    - Real photo: YOLO-seg damage masks -> class, zone, severity (from mask area) + VLM view/part.
    - Unreadable file -> raises/returns a low_quality state, never a crash."""

def score_fraud(store: EvidenceStore, claim: NormalizedClaim) -> FraudResult:
    """FraudResult(score: float in [0, 0.95], signals: list[str], contributions: list[dict]).
    - Rule signals on typed fields (estimate before incident, amount mismatch, policy just started, ...)
    - + GBM prior from claim.history (missing fields = NaN, fine)
    - Combined with noisy-OR; every signal shows its contribution and cites ev-ids.
    - Wording is always 'signal', never 'fraud'."""
```

If your `schemas.py` names things differently (`Evidence`, `EvidenceStore`, …), I'll follow yours.

---

## 4. Routing rules: please confirm

The labels follow PLAN.md §1, applied in this order:

1. Intake fails or the claim is out of domain → `human_review`, `undetermined`, error state `invalid_input`.
2. Required evidence missing or unusable → `human_review`, `undetermined`, fraud risk `unknown`, cite **C-03**.
3. **Materiality:** excluded on the declarant's own statement → `automatic`, `not_covered`, fraud risk `low`. Contradictions are logged but **never** routed to fraud review, because no money is paid. **CLM-SYN-004 is exactly this case:** its estimate is dated before the incident and doesn't match the amount, yet the expected result is low risk, automatic.
4. Material contradiction → `fraud_review`, `undetermined`, risk `high`, cite **C-01 + C-04** (as CLM-SYN-003 expects).
5. Covered, consistent and confident → `automatic`, `covered`, amount = **estimate − deductible** (the estimate, not the declared amount), cite **C-01 + C-05**.
6. Anything else → `human_review`.

Three gaps in the contract, decided this way:

- **D1. Glass breakage → `human_review`.** The policy lists `glass`, but the contract has **no glass clause**, so an automatic "covered" would have no coverage clause to cite.
- **D2. Collision on a liability-only policy → `not_covered`, `automatic`**, cite **C-01** (its condition fails) plus the policy-coverage evidence (`ev-form-policy-coverage`).
- **D3. Estimate but no photos → `human_review`**, cite **C-03**. An estimate alone isn't "reasonable evidence of the damage".

---

## 5. Format of the generated claims: what your intake must accept

The **same format as `data/synthetic-dataset/`**: a `claims.json` list plus `policies.json`, with attachments as paths relative to `claims.json`. On top of that, **3 optional fields**:

```json
{
  "claim_id": "CLM-GEN-7F3A2C",
  "policy_id": "POL-GEN-7F3A2C",
  "domain": "auto",
  "declared_at": "2026-05-14",
  "incident": { "date": "2026-05-12", "type": "collision", "description": "..." },
  "estimated_amount_eur": 2400,
  "attachments": ["files/CLM-GEN-7F3A2C/estimate.txt", "files/CLM-GEN-7F3A2C/photo-1.jpg"],
  "reported_by": "policyholder",
  "history": {
    "past_claims": 0, "police_report": true, "witness": false, "fault_policyholder": true,
    "accident_urban": true, "vehicle_age_years": 4, "address_change_years": 10, "supplements": 0
  }
}
```

- `domain`: `"auto"`, or `"home"` for the out-of-domain test → `invalid_input`.
- `declared_at`: the date the claim was filed.
- `history`: read only by the fraud model. Treat missing fields as NaN; the official 4 cases don't have them, and that's fine.
- Claim IDs are random, so they **never reveal the scenario**.

---

## 6. Integrity rules: our anti-cheating story

The evaluators specifically check for these:

- **Never open `evals/splits/test/`.** Tune prompts and thresholds on `evals/splits/dev/` only. Its hash is committed before you start tuning, so the git timestamps prove it.
- **The pipeline never reads labels.** They live in a separate `labels.json` and in `data/synthetic-dataset/expected-results.json`. An AST test will check that `src/` never imports `evals/`.
- **The arbiter sees only the EvidenceStore.** The blind-arbiter test deletes the raw files and re-runs it; the decisions must not change.
- **SVG text is stripped before vision**, so the drawings can't "tell" the model the answer.
- **We run test once together on Friday morning** and report it as-is. Any fix after that is reported as "run 2".

---

## 7. Where everything is

| Path | What | In git? |
|---|---|---|
| `training/vehide_to_yolo.py` | VehiDE VIA polygons → YOLO-seg; writes the split manifest | ✅ |
| `training/yolo_train.ipynb` | YOLO notebook: download → convert → mask check → smoke → train → test eval | ✅ |
| `training/run_notebook_modal.py` | Runs that notebook headless on a Modal A100 (detached) | ✅ |
| `training/modal_fetch.py` | Downloads a Kaggle dataset into our Modal Volume | ✅ |
| `training/modal_yolo.py` | Older script version of the YOLO run (superseded by the notebook) | ✅ |
| `training/fraud_features.py` | Shared fraud feature encoding (training **and** pipeline) | ✅ |
| `training/fraud_gbm.ipynb` | Fraud model runs 1–2: LightGBM, calibration, SHAP, error gallery | ✅ |
| `training/fraud_model_selection.ipynb` | 8 families + Optuna + ensemble, CV-only selection, run 3 | ✅ |
| `artifacts/fraud/` | **Fraud model used by the pipeline**; start from `fraud_model_manifest.json` | ✅ |
| `results/fraud/` | Fraud metrics, CV table, curves, SHAP plot, error gallery | ✅ |
| `results/yolo/` | YOLO test metrics, training curves, PR curve, confusion matrix | ✅ |
| `evals/generator/scenarios.yaml` | The 15 scenarios + labels | ✅ |
| `models/yolo/best.pt` | YOLO weights (20 MB) | ❌ goes on a GitHub Release |
| `data/fraud/`, VehiDE images | Datasets | ❌ never (licence + size) |
| `results/yolo/test_examples.png`, executed YOLO notebook | Contain licence plates | ❌ never |

## 8. How to re-run everything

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

## 9. What went wrong and how it was fixed (material for the report's "Challenges" section)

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

---

## 10. Questions? Ask B

- **"Why so strict about the test set?"** Using the same data for demo and test is on the evaluators' red-flag list. With the hash committed before tuning, we can prove we didn't cheat.
- **"Why is the fraud score so weak?"** The dataset has little signal: 6% fraud and bucketed fields. Honest results on it are around 0.80 ROC-AUC. Kaggle notebooks claiming 99% accuracy leak test data through oversampling.
- **"What do I actually need to change?"** Accept the 3 extra fields in intake, apply rules D1–D3 plus the materiality rule in the router, and call `analyze_image` / `score_fraud` when I deliver them.
