# Data-analysis patterns (task 4.7)

Source: the 4.5 traces with DeepSeek V4.1 Flash (self-hosted on Modal, thinking off), every model on:
dev `run-ttkfpgvp` (60), photo dev `run-3jnce7br` (60), perturb `run-lddb43dr` (40, minus the 8 fixture claims, which
were rerun with the fake backend: `perturb-fixtures/*`, 8/8 pass), official `run-sdj5k50l` (4/4 rubric pass).
152 claims in the counts below. Plots and tables: `results/analysis/` (`python evals/trace_stats.py …`).

Rule for this file (PLAN_V2 4.7): each candidate pattern gets a **testable criterion** checked on its traces; it is
**kept** if the criterion holds for ≥ 70–80 % of them, otherwise **dropped** with one line. This file states criteria
and counts only. **Why** a pattern happens is not written here: that is for open coding (4.6) and axial coding (4.8).

## Kept (go to 4.8)

| # | Pattern | Testable criterion | Holds for | Also seen |
|---|---|---|---|---|
| K1 | Estimate extraction fails | Estimate text uses U+00A0 (no-break space) as thousands separator **and** at least one quote returned by `ExtractRepairEstimate` is not a verbatim substring of the estimate text | **23 / 23** `document: extraction_failed` claims (checked by code on all 23, not a sample). 0 / 101 successful extractions have a non-verbatim quote. 23 of the 27 U+00A0 estimates fail | Covers **12 / 12** wrong decisions (excluding fixtures). All 12 go to human_review: 7 expected covered/automatic, 4 expected fraud_review, 1 injected-estimate perturbation |
| K2 | The arbiter (second key) does not agree with `decide()` | arbitrate trace detail contains "The arbiter disagreed" | **68 / 152** claims (45 %), all with final decision undetermined | The rules key holds the outcome, so the decision is still right in these claims: right answer, unreliable path. Phase 0 status had 51/60 agreement with the previous model |
| K3 | The arbiter needs regenerations | arbitrate `attempts` > 1 | **34 / 152** claims (16 reach the 3-attempt limit; 12 of those end "could not verify its citations") | 3 of the 34 are wrong decisions (all also in K1). Regenerations histogram: `results/analysis/hist_regenerations.png` |

## Dropped

| # | Candidate | Reason dropped |
|---|---|---|
| X1 | French estimates fail more (19 % vs 5 %) | Fully contained in K1: every wrong French claim has a U+00A0 estimate; French estimates with plain spaces are not wrong. Not a separate criterion |
| X2 | Unreadable images (`PIL.UnidentifiedImageError`, 9 claims) | All 9 are corrupt-image cases by design (scenario S08 ×6 across dev/photo dev, perturbation `corrupt_image` ×3); 9 / 9 decisions right (human_review) |
| X3 | Arbiter returns no fields ("Actual output fields parsed from the LM response: []", 4 claims) | 4 / 4 decisions right; under 20 traces and already inside K3 (same node, a failed attempt) |
| X4 | Latency outliers (6 claims above the IQR fence 15.3 s; max 79.6 s) | 0 / 6 wrong, 1 / 6 with an error, no shared scenario (S04 ×2, S15 ×2, S10, S11). No criterion holds for 70 % |
| X5 | Photo vs drawing | Same wrong rate (photo 1 / 10 vs drawing 4 / 50 on photo dev); the one photo miss is in K1 |
| X6 | Cost (€) | Not measurable: the self-hosted endpoint has no price, so every claim's cost is empty. Reported as a limit |

## For the reader in 4.6

- K1 traces to read first: the 12 wrong claims listed in `results/analysis/crosstabs.md` ("wrong decisions"), then a
  few of the 11 K1 claims whose decision was still right.
- K2/K3: compare the arbiter's judgment with `decide()` in the arbitrate node; note what the arbiter said, not why.
