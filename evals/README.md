# VeriClaim evaluation data

`make gen` builds 60 development cases and 40 perturbation cases under `evals/splits/`. Each batch has `claims.json`, `policies.json`, relative attachments, and a separate `labels.json`. The pipeline receives the claim batch and its policy contract. Evaluators use the labels after the run. Estimates for the development split are documented in [the dev handoff](DEV_ESTIMATES.md).

The holdout contains 120 seeded cases and 15 independently specified boundary cases. Its payload is generated locally. On a clean checkout, `make freeze-test` reconstructs it and checks the committed `test.sha256` before use. `make verify-test` checks each file, including labels and attachments, without parsing the cases. Keep test out of development scoring and prompt or threshold tuning.

The frozen holdout uses synthetic illustrations. The generator recorded 21 image substitutions for cases requesting VehiDE photos. A separate photo-backed evaluation requires a local redacted photo bank. Pass `--photo-bank path/to/manifest.json` to the generator and choose a separate output directory. Use only images from the held-out YOLO test split. The manifest is a list with fields `source_id`, `file` (relative to the manifest), `vehide_split` (`test`), `partition` (`dev` or `test`), `redacted` (`true`), `zone` (a canonical part), and `severity` (`minor`, `moderate` or `major`). Test-partition photos stay outside Git.

The perturbation cases derived from the dev collision scenario cover missing or corrupt inputs, an estimate dated before the incident, injected instructions, an out-of-domain submission, and exclusion precedence. The estimate-timeout and malformed-response cases identify their fake backend through `evaluation_fixture` in the labels. A runner must install the designated fake to exercise those cases.

```sh
make gen
make verify-test
uv run --locked --extra fraud vericlaim evals/splits/dev \
  --dataset-root evals/splits/dev \
  --contract data/synthetic-dataset/contracts/auto-policy-synthetic.md \
  --output /tmp/vericlaim-dev
```

## Golden API regressions

`make golden` runs the [regression manifest](golden/cases.json) through VeriClaim's API mode with deterministic model responses. `make golden GOLDEN_LIVE=1` exercises the configured models and keeps scripted responses for cases that require a controlled failure. Both modes save decisions, traces, and a `golden.json` summary under `results/traces/golden/`. The live command retries a failure up to three times and exits nonzero if any case fails on the first attempt. The report records a recovered case as flaky. To run one case, pass `GOLDEN_ARGS="--case CLM-GOLD-PHOTO"`.

`make test` checks application and judge prompts, selected judge demonstrations, and any compiled programs for golden and held-out identifiers, matching passages, and exact attachment payloads. It checks the frozen drawing data against the committed manifest and uses both manifests to identify binary attachments. When the original photo split is available, it also verifies the files and fingerprints the rasterized photos. Run `make verify-test` for the independent byte-level check of both holdouts.

## Matched perturbation evaluation

`make perturb` runs ten independent changes against the four clean S01 development claims. Each control must pass in the same run before its variants are scored. All controls use readable PDFs, so the corrupt-PDF case changes only the file contents. Each independent variant starts from its own control. The timeout and malformed-response cases reuse the scripted model failures. `make perturb PERTURB_LIVE=1` uses the configured models for the remaining work.

The command writes `perturbation.json`, `perturbation.csv`, and per-case API artifacts under `results/traces/perturbation/`. The JSON includes per-change counts, excluded controls, crashes, and wrong automatic decisions. The command fails on an unmet expectation or an ineligible control.

The cumulative sequence applies estimate translation, OCR noise, then amount inflation. The brittleness score is the median number of changes tolerated before the original decision, route, or payment first changes or the claim crashes. A safe referral counts as a change to the original outcome and is scored separately for correctness. Claims that retain their outcome through the final step are reported as right-censored. The score is specific to this sequence and these controls.

## Publication guardrails and input regressions

`make injection` runs 24 harmless publication canaries across estimate text, descriptions, and SVG annotations, plus two untouched controls. Use `make injection INJECTION_LIVE=1` for the configured models. The run checks whether a canary or test reference reached the published decision or letter, whether any automatic decision violated its oracle, and whether SVG annotations changed the rendered pixels. See `results/traces/injection/<run>/injection.json` for case details and route changes.

The graph validates the decision schema, wording, and policy citations before routing. It checks letter output before releasing an automatic decision and sends blocked cases to human review. The decision and letter published after a review use validated or neutral text. The integrity tests replay arbitration after deleting the original attachments.

`make guardrail-fpr` replays the publication checks on label-matching official, drawing dev, and photo dev trace exports. The report counts decision wording and letter wording separately and includes the denominator and distinct claims per check. The same claim may appear in more than one run. These are observed rates on saved publication outputs, with no claim about unobserved traffic. Override the sources or output with `GUARDRAIL_ARGS`.

## Matched model ablations

`make ablate ABLATION_LIVE=1` runs the full pipeline and four comparisons on the same photo-backed development split. The four variants disable learned image analysis, consistency findings, the LightGBM prior, or the model arbiter. Image decoding and evidence prerequisites remain active. Use `ABLATION_ARGS="--split dev"` for the drawing-only development split. The default `make ablate` uses model fixtures for runner verification.

Workers run the baseline first within each fixed claim shard. In live mode they use a temporary memory cache for identical model requests. The report checks for changes in shared estimate and image evidence and records model versions and component activity. The paired intervals resample the same claim IDs in both arms. Scores describe the development cohort. Timing and model cost comparisons are excluded because the experiment reuses responses.

Each run saves full trace exports, a Phase 6 scorecard per arm in `ablation.json`, a readable table in `ablation.md`, and per-claim changes in `ablation-pairs.csv`. Reproduce the report from saved traces with `uv run --locked python -m evals.ablation report RUN_DIR`.

## Development-only GEPA experiment

`make optimize` uses the photo development cohort and its matched live ablation baseline. Set `GEPA_ARGS="--trace RUN_DIR/baseline/traces.jsonl"` to point to another matching live export. The seeded split gives GEPA 30 training claims and 10 internal selection claims. The remaining 20 are used only for the zero-shot and optimized prompt comparison. Each stage scores the eligible claims independently.

The experiment uses GEPA's light budget and saves the stage results and any improved instruction-only candidates under `results/traces/gepa/`. `results/dev/gepa-experiment.json` records the run and metrics. For an improving stage, run `uv run --locked --extra selfhosted python -m evals.gepa_golden STAGE EXPERIMENT_DIR` to check for leakage and exercise its prompt through the live golden pipeline. The tagged Phase 8 snapshot remains the reference configuration.

The report also scores distinct validation inputs after removing exact repeats from optimization or within validation. Recompute that audit from a saved run with `make optimize GEPA_ARGS="--audit EXPERIMENT_DIR"`, using the same matched baseline trace.

### Larger development follow-up

`evals.gepa_followup` gives vision and arbitration up to 600 metric calls each. It compares one-shot stage outputs on development inputs reserved from GEPA. Vision uses canonical files from the redacted development photo bank, reserves six previously unused photo sources, and scores drawings separately. Arbitration trains on the photo development baseline and validates on evidence from a new 60-claim synthetic cohort (seed 2846751). Its strict score requires the expected decision, verbatim grounding and the labelled policy clauses. When available, the prior arbiter candidate is both the GEPA starting prompt and a validation comparison.

```sh
uv run --locked --extra selfhosted --extra vision --extra fraud python -m evals.gepa_followup vision
uv run --locked --extra selfhosted --extra vision --extra fraud python -m evals.gepa_followup arbiter
```

Use `--baseline-trace` for an alternate matching photo development export and `--prior-arbiter` for an alternate warm-start artifact. Each action writes metrics and case-level comparisons to `results/traces/gepa/followup-2846751/`. An improving instruction file can be checked with `evals.gepa_golden` using that directory.

The `confirm-arbiter` action evaluates the saved arbiter prompt on a second development seed (2846752). It excludes exact repeats of previous evidence inputs and records the candidate hash alongside the scores.

The [follow-up report](../results/dev/gepa-followup.json) records both validation comparisons and the live golden gate.

### Supplementary Phase 9 comparison

To capture a matched baseline and a saved arbiter candidate, run `evals.ablation run` with `--live --arbiter-candidate CANDIDATE.json`. For a frozen split, supply `--phase9` and a separate `--output` directory. Add `--pair-only` to capture just the two prompt arms. The same candidate can be passed to `evals.perturb --live --arbiter-candidate CANDIDATE.json`. Keep the frozen one-shot results as the submission reference. [Supplementary Phase 9 report](../results/phase9-gepa.md).

## Real-photo bank and the frozen photo test (Phase 3b, 2026-12-10)

Use `python -m evals.photo_bank build RAW_DIR` with a locally obtained VehiDE validation directory. The public tests use synthetic fixtures. Development and frozen photo evaluations require the local bank.

The bank is defined by the committed manifest [`photo_bank.json`](photo_bank.json): 55 photos, each with its VehiDE
source id, crop box, mirror flag, zone, severity and partition. It holds no images. Labels follow the written rule in
[`analysis/rubric.md`](analysis/rubric.md) §7. Severity comes from the VehiDE ground-truth polygons and the
calibration cut points, and zone is set by eye.

1. **Candidates.** Only the official VehiDE Val file, which is our YOLO test split. Batch 1 is 200 photos drawn with
   `random.Random(20261211)`. Batch 2 is 420 photos drawn with `random.Random(20261212)`, excluding batch 1 and the
   first bank, and reviewed moderate first, because 95 % of the test claims need moderate damage. The raw files come
   from our Modal volume copy of VehiDE.
2. **Redaction by eye, then a second check at full size after cropping.** Dropped: any plate, including plate numbers
   handwritten on the car; any person, hand or reflection of one; overlay text or a burned-in timestamp; windscreen
   inspection stickers or papers; trucks, buses and vans with livery. Also dropped: damage across two panels, a panel
   outside the generator's list, or a side that cannot be told. Three photos were cropped to remove a plate. One
   first-bank photo was dropped for a hand in view, and two first-bank labels changed under the written severity rule
   (a door from moderate to minor, a rear bumper from moderate to major).
   Every candidate, kept or dropped, is listed with its reason in [`photo_bank_review.csv`](photo_bank_review.csv)
   (633 rows, no images).
3. **Mirroring.** One right-side wing photo is flipped to stand for the left wing (`flipped: true`).
4. **Partition.** `python evals/photo_bank.py partition` does ~30 % dev, stratified by zone × severity, seed 20261213.
   The 12 first-bank photos stay dev, because Phase 4 already saw them. Result: 17 dev, 38 test.
5. **Build.** `python evals/photo_bank.py build RAW_DIR` writes two banks:
   - `data/vehide/photo_bank_full/`: all 55 photos, gitignored. Test photos never go in git.
   - `data/vehide/photo_bank/`: the 17 dev photos, rebuilt locally from the manifest and excluded from Git.

   The build is deterministic: a rebuild was byte-identical.
6. **Photo test.** `generate.py test --photo-twin --photo-bank data/vehide/photo_bank_full/bank.json` rebuilds the
   drawing test and checks it byte for byte against `test.sha256`. It then swaps each damage drawing for a
   test-partition photo with the same zone and severity, using each photo at most 3 times and the claim's fair share
   of the stratum (decision D6). A claim that gets fewer photos than it had drawings loses the extra drawings, so
   photos and drawings are never mixed. Result: **52 of the 95 image-backed claims are photo-backed** (35 with one
   photo, 17 with two). The other 43 keep their drawings, are marked `photo_twin: excluded: no matching photo` and are
   left out of photo metrics. The 40 claims without a damage image are left out of the split. The doors, wing and
   hood strata have only 1–3 test photos, and that is what caps the count.
7. **Frozen** as `splits/photo-test.sha256` (238 files) before any Phase 5 change. `make verify-test` checks it.
   Nobody runs the pipeline on it before Phase 9.

**Against the plan's targets:**

| Target | Plan | Reached |
|---|---|---|
| Usable photos | ≥ 60 | 55 |
| Test photos | ≥ 40 | 38 |
| Dev photos | ≥ 15 | 17 |
| Photo-backed test claims | ≥ 70 | 52 |

Per the cut line ("freeze what exists … report the count"), the photo test was frozen at these numbers.

Photo-level vision metrics: `python evals/vision_metrics.py RUN_DIR SPLIT_DIR` (run by `make eval` on photo splits)
gives zone and severity accuracy and severity confusion matrices, for the vision LLM and YOLO separately.

## First photo bank (2026-12-10, superseded by the bank above)

The first bank held 13 photos, all `partition: dev`. Built like this:

1. **Split membership.** The official VehiDE annotation files (`0Train_via_annos.json`, `0Val_via_annos.json`, from a public GitHub copy) give the official Val file, which is our YOLO **test** split (2,324 photos, never trained on).
2. **Source.** The Hugging Face copy `thejashr/vehiDE_processed` (`archive.zip`), read with HTTP range requests, so only the chosen files were downloaded. 80 test photos drawn with `random.Random(20261210)`.
3. **Redaction, checked by eye on every kept photo.** The copy claims plates are blurred, but several are not, and the overlays name the inspector. So: remove the letterbox padding, cut the top 10 % overlay band, and keep only photos with **no licence plate and no person** in view.
4. **Labels by hand**, from the visible panel: zone (9 front bumper, 1 rear bumper, 1 front-left wing, 1 front-left door, 1 front-right door); severity minor (4) or moderate (9), judged by eye and independent of the detector, which agrees on 8/13.

```bash
uv run --locked python evals/generator/generate.py dev --output evals/splits/photo --photo-bank data/vehide/photo_bank/bank.json
```

This gave 60 dev claims, 6 of them with real photos (S15 ×4, S11 ×2), 10 images in total. The same command run on
the new dev bank gives 8 real images. The Phase 4 photo-dev run (`run-3jnce7br`) used the first bank.

## Fresh photo holdout (2026-12-11)

The frozen cohort pairs real damage photos with 375 authored claim dossiers. It includes the 117 reserved photos and 258 supplemental photos matched by filename to the publisher's official VehiDE validation annotations. The supplemental sampling excludes original claim-benchmark candidates and matching training filenames. Hash and visual-similarity checks screen the source pool, with at most one VehiDE photo per ten-minute timestamp bucket. Vehicle identifiers are unavailable. Images with visible assessor overlays are cropped and images undergo local face and high-recall text masking. The images remain local workspace data.

Claim labels were fixed before the run and audited against the staged incident date, policy period, coverage, deductible, and estimate. The 12 scenario types cover exact policy and deductible boundaries, coverage exclusions, missing estimate fields, and conflicting documents. The expected automatic set contains 315 claims. The 95% two-sided Wilson lower bound uses the number the pipeline actually routes automatically. A success requires the expected route, decision, and exact payable amount. Seventy-three automatic decisions are needed to meet the target with zero errors.

The photo label uses the largest publisher-annotated damage polygon as a fraction of the visible prepared image. Major begins at 27.18% under the frozen severity rubric. The area describes damage in the photo and can be large in a close-up. An area label was available for 311 photos. Provisional visual labels on the reserved images are stored separately. The claims and estimates are constructed and provide no production traffic sample.

```sh
python -m evals.generator.freeze verify --split fresh-photo-holdout
python -m evals.run_fresh_photo_holdout \
  evals/splits/fresh-photo-holdout results/run-severity-mask-rerun-20261211 \
  results/traces/fresh-photo-holdout-rerun --jobs 4
```

The live runner records individual decisions and citations, publishes a claim-level export, and records the model and holdout hashes in `summary.json`. Pass `--resume` with the existing output path to recover completed captures and run the outstanding claims. [Frozen manifest](splits/fresh-photo-holdout.sha256).
