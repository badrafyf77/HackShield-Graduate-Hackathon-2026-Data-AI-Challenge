# Citation benchmark review

Run the existing review UI in citation mode from the repository root.

```sh
uv run --locked python app/review.py --citations evals/judges/pairs.jsonl
```

Start with the first 12 cards and use the [rubric](citation_support.md). Use **P** for Pass, **F** for Fail, and **D** for Defer. Record the question for any Defer in the review note, then resolve it with the team in the [decision log](decisions.md). The UI saves verdicts in `evals/judges/labels.jsonl` and opens at the first unreviewed card. After the pilot, adjust the rubric if needed and revisit any earlier labels affected by the change.

The queue has 120 pairs from saved DeepSeek dev traces. It includes 55 original citation bundles, 55 bundles with unrelated clauses, and 10 original bundles with one decisive item removed. The review screen shows the conclusion and the evidence text. Provenance and split assignments are available in the local artifacts for audit after review. The 12 pilot cards are all from judge-train.

The [split manifest](splits.json) records the run, trace hash, and seed. It assigns 18 train, 48 dev, and 54 test pairs by claim, so variants stay together. After review, check for at least 30 Pass and 30 Fail overall, both classes in every split, and zero unresolved Defers before freezing the binary labels. Take any prompt examples from judge-train only.

To reproduce the queue:

```sh
uv run --locked python -m evals.judges.prepare results/traces/dev/run-jupikyf3/traces.jsonl
```

## Judge development

The offline judge and calibration code is in `calibration.py`. It builds two Pass and two Fail examples from reviewed train pairs, validates binary responses, and reports TPR, TNR, false passes, false fails, and invalid responses on judge-dev. Each calibration result records the model ID and prompt fingerprint. Invalid responses count against the labelled class's rate. Live calibration requires reviewed train and dev pairs and a pinned judge from a model family distinct from the DeepSeek pipeline.

Run the task-specific tests:

```sh
uv run --locked pytest -v tests/test_citation_review.py tests/test_citation_judge.py
```

The December 11 benchmark contains 36 Pass and 84 Fail labels from an assistant applying the synthetic policy rubric. Each row records the reviewer type and reasoning. The 55 original-bundle pairs had 36 Pass and 19 Fail. The benchmark totals also include 65 deliberately weakened or unrelated evidence bundles.

The live DeepSeek diagnostic uses only judge-train for examples and judge-dev for scoring. Its output is flagged as same-family. The holdout and measurement code require a distinct judge family, a frozen model and prompt, and an independent dev report clearing the calibration target. The holdout artifact reserves a single evaluation and records a five-judgment stability check for ten pairs.

Once independent holdout and split predictions exist:

```sh
make judge SPLIT=dev JUDGE_VALIDATION=<holdout.json> JUDGE_PREDICTIONS=<dev-predictions.json>
```

The report keeps both the raw and Rogan–Gladen corrected support rates. It resamples evaluated claims and held-out claim groups to include uncertainty in the prevalence and classifier performance.

## DeepSeek judge-dev diagnostic

| Prompt | TPR | TNR | Change |
|---|---:|---:|---|
| `59f49ed995b9` | 16/16 | 26/32 | Initial rubric and four train examples |
| Iteration 2 | 16/16 | 28/32 | Clarified the difference between a policy condition and evidence that the condition holds |
| `9a7d1f919789` | 15/16 | 31/32 | Required explicit coverage evidence and judged the stated review reason |

These diagnostic results are from the same model family as the pipeline.

## Independent Kimi results

Kimi K3.1 Pro served as the citation judge for the DeepSeek pipeline. The endpoint returned the pinned model ID, and the runner checks that ID on each accepted response. The benchmark digest and prompt fingerprint carry through calibration, holdout, and prediction.

| Check | Result |
|---|---|
| Judge-dev, prompt `9a7d1f919789` | TPR 16/16 (100%), TNR 32/32 (100%) |
| One-shot judge-test | TPR 14/14 (100%), TNR 37/40 (92.5%) |
| Stability | Zero flips across 10 pairs with five judgments each |
| Pipeline dev | 39/56 passed (69.6% raw), 67.2% corrected with a 95% CI of 53.2–79.8% |

The three holdout errors were false passes on liability-only exclusions. The judge accepted the policy's lack of collision coverage even though the cited evidence omitted the incident type. The benchmark's weak-evidence variants and single assistant reviewer limit how far those holdout rates generalize.

The pipeline dev sample includes 56 eligible claims, including one uncited decision. Four intake rejections were outside the citation rubric. Two responses initially failed JSON parsing and were retried with the frozen prompt. The first prediction artifact preserves the errors, and the final artifact preserves the 54 valid first verdicts.

To reproduce the report from the saved one-shot holdout and final predictions, run `make judge SPLIT=dev`. The inputs default to `results/dev/judge-kimi-holdout.json` and `results/dev/judge-kimi-predictions.json`. The output is `results/dev/judge.json`. Reproduction uses the saved verdicts and keeps holdout judgments fixed.
