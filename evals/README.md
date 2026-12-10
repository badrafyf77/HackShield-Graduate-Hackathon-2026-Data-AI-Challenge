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
