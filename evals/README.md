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

## Real-photo bank and the frozen photo test (Phase 3b, 2026-12-10)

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
   - `data/vehide/photo_bank/`: the 17 dev photos, committed like the first dev bank.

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
