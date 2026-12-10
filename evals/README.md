# VeriClaim evaluation data

`make gen` builds 60 development cases and 40 perturbation cases under `evals/splits/`. Each batch has `claims.json`, `policies.json`, relative attachments, and a separate `labels.json`. The pipeline receives the claim batch and its policy contract. Evaluators use the labels after the run. Estimates for the development split are documented in [the dev handoff](DEV_ESTIMATES.md).

The holdout contains 120 seeded cases and 15 independently specified boundary cases. Its payload is generated locally. On a clean checkout, `make freeze-test` reconstructs it and checks the committed `test.sha256` before use. `make verify-test` checks each file, including labels and attachments, without parsing the cases. Keep test out of development scoring and prompt or threshold tuning.

The frozen holdout uses synthetic illustrations. The generator recorded 21 image substitutions for cases requesting VehiDE photos. A separate photo-backed evaluation requires a local redacted photo bank. Pass `--photo-bank path/to/manifest.json` to the generator and choose a separate output directory. Use only images from the held-out YOLO test split. The manifest is a list with fields `source_id`, `file` (relative to the manifest), `vehide_split` (`test`), `partition` (`dev` or `test`), `redacted` (`true`), `zone` (a canonical part), and `severity` (`minor` or `moderate`). The local photo bank stays outside Git.

The perturbation cases derived from the dev collision scenario cover missing or corrupt inputs, an estimate dated before the incident, injected instructions, an out-of-domain submission, and exclusion precedence. The estimate-timeout and malformed-response cases identify their fake backend through `evaluation_fixture` in the labels. A runner must install the designated fake to exercise those cases.

```sh
make gen
make verify-test
uv run --locked --extra fraud vericlaim evals/splits/dev \
  --dataset-root evals/splits/dev \
  --contract data/synthetic-dataset/contracts/auto-policy-synthetic.md \
  --output /tmp/vericlaim-dev
```

## Photo bank used on 2026-12-10

`data/vehide/photo_bank/` (gitignored) holds 13 photos, all `partition: dev`. Built like this:

1. **Split membership.** The official VehiDE annotation files (`0Train_via_annos.json`, `0Val_via_annos.json`, from a public GitHub copy) give the official Val file, which is our YOLO **test** split (2,324 photos, never trained on).
2. **Source.** The Hugging Face copy `thejashr/vehiDE_processed` (`archive.zip`), read with HTTP range requests, so only the chosen files were downloaded. 80 test photos drawn with `random.Random(20261210)`.
3. **Redaction, checked by eye on every kept photo.** The copy claims plates are blurred, but several are not, and the overlays name the inspector. So: remove the letterbox padding, cut the top 10 % overlay band, and keep only photos with **no licence plate and no person** in view.
4. **Labels by hand**, from the visible panel: zone (9 front bumper, 1 rear bumper, 1 front-left wing, 1 front-left door, 1 front-right door); severity minor (4) or moderate (9), judged by eye and independent of the detector, which agrees on 8/13.

```bash
uv run --locked python evals/generator/generate.py dev --output evals/splits/photo --photo-bank data/vehide/photo_bank/bank.json
```

This gives 60 dev claims, 6 of them with real photos (S15 ×4, S11 ×2), 10 images in total. The frozen test split is unchanged.
