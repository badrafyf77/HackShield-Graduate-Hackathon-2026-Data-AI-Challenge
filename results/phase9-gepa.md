# Phase 9 supplementary GEPA evaluation, December 11

The submission reference is the [original Phase 9 one-shot report](phase9.md). This follow-up compares the frozen zero-shot arbiter with the larger Phase 8 GEPA candidate on the two frozen datasets. Both arms ran the same pipeline, shared identical upstream requests, and produced identical EvidenceStores for all 230 matched claims. Only the arbiter prompt version changed. The current dependency lock adds the demo extra and keeps every existing package version from the freeze.

## Matched results

| Evaluation | Original one-shot | Frozen baseline rerun | GEPA arbiter | Paired change, 95% CI |
|---|---:|---:|---:|---:|
| Drawing split, decision and route | 127/135 | 129/135 | 128/135 | −0.7 pp [−6.7, +4.4] |
| Photo-test split, decision and route | 84/95 | 83/95 | 83/95 | 0.0 pp [−7.4, +7.4] |
| Wrong automatic decisions, drawings | 0/57 | 0/59 | 0/58 | |
| Wrong automatic decisions, photo-test | 0/39 | 0/39 | 0/39 | |
| Corrected citation support, drawings | 62.2% | 64.0% | 63.1% | |
| Corrected citation support, photo-test | 70.1% | 68.9% | 67.8% | |

Both arms missed the 95% automatic-precision lower-bound target. The lower bounds were 93.9% and 93.8% on drawings, and 91.0% for both on photo-test. Neither arm recorded a connection error.

GEPA repaired 6 drawing outcomes and regressed 7. It repaired 7 photo-test outcomes and regressed 7. Twelve of the repaired outcomes were liability-only exclusions. All 14 regressions referred a covered claim to human review. On 13, the arbiter chose a different coverage decision. On one, it returned the expected decision below the 0.75 confidence threshold.

On the 52 claims with real photos, the frozen baseline matched 50/52 on drawings and 46/52 on photos. GEPA matched 49/52 and 47/52. The same images and vision results fed both matched arms. The vision LLM found the labelled zone in 49/67 assessed images and classified severity correctly in 42/67. YOLO severity was correct in 46/67. The report data includes the matched outcome changes and a 30-trace review sample.

## Ablations on the drawing split

| Configuration | Correct decision and route | Wrong automatic decisions |
|---|---:|---:|
| Full frozen baseline | 129/135 | 0 |
| Without model-based image analysis | 119/135 | 8 |
| Without consistency checks | 102/135 | 27 |
| Without LightGBM prior | 129/135 | 0 |
| Rules only | 135/135 | 0 |

The rules-only result shares assumptions with the generated labels. It therefore measures agreement with the rubric on these claims. The full pipeline provides the submission reference.

## Robustness and development diagnosis

- Baseline live perturbations passed 4/4 controls and 40/40 independent variants. The original GEPA candidate passed 3/4 controls and 30/30 eligible variants, which left 10 variants unevaluated. Both runs had zero crashes and zero wrong automatic decisions.
- On the failed control, both arbiters confirmed coverage and supplied valid quotes. The baseline confidence was 0.90 and the GEPA confidence was 0.72. The graph sent the candidate's case to review at the existing 0.75 threshold.
- A development-only confidence clarification restored all four controls and 40/40 independent variants. It still missed one cumulative control variant and reduced strict arbiter results from 42/56 to 38/56 on the broader development comparison. Expected automatic confirmations fell from 26/28 to 24/28. The frozen baseline scored best overall for submission.
- The saved GEPA candidate passed its leakage scan and all 22 live golden cases on the first attempt in the new run. Its earlier 21/22 first-attempt result remains in the [Phase 8 experiment record](dev/gepa-followup.json). The deterministic golden suite passed 22/22.

## Verification

The updated workspace passed 313 tests, including 34 focused checks. A fresh clone of commit `cf048db` passed setup, model checksum verification, both frozen dataset manifests, and 307 tests. The offline and live demos each matched all four official cases. The fresh clone used the current machine. The confidence assessment used development cases exclusively.

The [machine-readable report](phase9-gepa.json) records candidate and dataset hashes, case-level comparisons, confidence intervals, and the local trace locations.
