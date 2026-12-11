# Phase 6 dev scorecard

Score a saved trace export from the repository root. The command reads the model outputs already saved in the trace.

```sh
uv run --locked python -m evals.scorecard results/traces/dev/run-EXAMPLE/traces.jsonl
```

The input is the `traces.jsonl` produced by `evals/traces.py`. The command writes `metrics.json` and `per_claim.csv` next to it. Use `--out DIR` to choose another destination. Run the scorecard separately for drawing dev and photo dev.

| Failure mode | Reference-based check | Reference-free check | Where it runs |
|---|---|---|---|
| [Arbiter disagrees with rules](arbiter_disagreement.py) | Compare the citation-valid judgment with the expected coverage in the claim label. | Compare every parsed judgment with `decide(store)` before routing, including judgments later rejected by citation validation. | Offline scorecard and CI fixtures |
| [Invalid arbiter citations](arbiter_citations.py) | No human citation labels are needed for this check. The exact source quote and supported clause IDs come from the saved EvidenceStore. | Replay the pipeline citation validator for each typed judgment. Separate invalid citations from malformed or failed calls and report recovery, exhaustion, and unavailable traces. | Pipeline validation, offline scorecard, and CI fixtures |
| [Vision predicts the wrong part](vision_part.py) | Check whether the labelled part appears among the predicted parts. A labelled undamaged image requires an empty part list. | Check that the observation contains a list of parts from the shared vocabulary. | Offline scorecard and CI fixtures |
| [Vision predicts the wrong severity](vision_severity.py) | Compare the labelled severity with the saved vision LLM and YOLO predictions independently. | Check that the saved LLM severity is within the defined vocabulary. | Offline scorecard and CI fixtures |

## Denominators

- Each rate reports its numerator and denominator. Zero eligible observations produce a JSON null rate. The CSV leaves unscored checks blank.
- Intake domain measures acceptance of declared auto inputs and explicit domain rejection. Other intake rejections are unscored for domain. Classification measures agreement with the labelled or declared incident type. Generated claim headers supply the reference where labels omit these fields.
- Document scoring covers labelled fields when the document stage ran. Missing predicted fields count as misses. Amount and date use exact match. Parts use exact set match after vocabulary and generator translation normalization.
- Vision accuracy covers available predictions for labelled readable images. Coverage shows how many eligible images supplied a prediction. YOLO produces a severity score on photos.
- The consistency metrics use the four labelled finding codes. Other emitted codes are counted without precision or recall because the split has no reference for them.
- Arbiter attempt agreement uses parsed judgments from accepted inputs. Agreement with the rules and the expected decision uses the citation-valid judgment. Claims rejected at intake are excluded. The rules are replayed from saved evidence using the current implementation, so keep the code revision with the report when comparing runs.
- Routing accuracy uses the router output. Automatic-route precision counts a final automatic decision as correct only when both final coverage and route match the label. The human-review rate counts the final `human_review` route.

## Hand-scored development example

In archived run `run-_m086idh`, claim `CLM-C422A7B3ACF24F86B456` has a moderate hood drawing and an estimate dated before the incident. The rules return `undetermined` and route to fraud review. Both arbiter attempts agree on coverage. The first fails citation validation and the second passes, so the scorecard records one invalid attempt and a recovery. The image model predicts `trunk` and `moderate`, so the part check fails and the severity check passes.

## Retrieval and first failure

```sh
uv run --locked python -m evals.evidence_checks results/traces/dev/run-EXAMPLE/traces.jsonl
```

This writes `retrieval.json`, `transitions.json`, `first_failure.csv`, and `heatmap.png`. The retrieval score averages across claims with required clauses. Each clause takes its best logged rank across the five contract facets. Hit rate@k asks if any required clause appeared in the union of the top k per facet. Recall@k measures the fraction of required clauses in that union. MRR uses the first relevant rank across the logged results. The current retriever logs only rank 1 per facet, with one chunk per contract clause.

The heatmap uses the earliest evaluated stage that failed. Unavailable checks are skipped, and cases with every scored check passed or with no scorable checks are counted separately. Document and image run in parallel, with document taking precedence when both fail. A recovered citation error still counts as an arbiter-stage failure.

## Live context swap

```sh
uv run --locked --extra selfhosted python -m evals.context_swap \
  results/traces/official/run-EXAMPLE data/synthetic-dataset/expected-results.json
```

The paired experiment uses the configured Modal DeepSeek model and saves `context_swap.json`. It holds non-contract evidence constant and replaces the required clauses with an equal number of other clauses. It reports changes in the first parsed answer separately from changes in the citation-valid decision. If the raw decision stays the same and citation validation blocks it, the result records a validator intervention. Coverage and exclusion cases are eligible for this diagnostic.

## Complete Phase 6 report

```sh
make traces SPLIT=dev
make eval SPLIT=dev
make eval SPLIT=dev RUN=results/traces/dev/run-EXAMPLE
```

The first command captures a run with the configured models. The second selects the latest completed export and writes `results/dev/metrics.json`, the claim and operations CSVs, the retrieval and first-failure artifacts, and the fraud score histogram. Pin a run with `RUN` for reproduction. Evaluation only reads saved traces. It includes the latest saved official retrieval and context-swap checks when present. The blind-arbiter attachment-removal and retry checks live in `tests/test_integrity.py` and `tests/test_day_two.py`. The frozen holdouts are reserved for Phase 9.

The report uses 1,000 seeded claim-level percentile bootstrap resamples. Claims are the sampling unit so images and attempts from the same claim stay together. It reports a null interval when no eligible observations exist. The automatic-route gate uses the smaller of the bootstrap lower bound and the Wilson 95% lower bound, so a small all-success sample cannot establish 95% precision by itself.

Claim latency sums node times and can include overlap across parallel stages. Model cost is unpriced when the trace lacks a price. The top ten priced claims include the stages, calls, tokens, and costs that contributed to each total. A separate top-token table remains available for unpriced runs. EUR values use the fixed reporting factor recorded alongside the USD figures.
