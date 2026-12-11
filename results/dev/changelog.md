# Dev changelog

Every change made after looking at **dev** results. The test split is frozen (`evals/splits/test.sha256`) and was never run.

## 2026-12-10: Phase 5, specification fixes

**In short:** 195/212 → **206/212** claims correct (decision + route), official cases still 4/4, no wrong automatic decision before or after. All 6 remaining misses are exclusions sent to a person by fix 5 (D7); fixes 1–4 alone would get all 212 right.

### Fixes (5.2)

| # | Failure mode | Cause | Change |
|---|---|---|---|
| 1 | `estimate-quote-not-verbatim` | Grounding treated a no-break space as a change of wording, so a correct quote was rejected and the estimate was lost | `document.py`: quotes and source lines are compared after whitespace normalisation, and the evidence stores the verbatim source line. A changed word still fails |
| 2 | `type-parts-missed` | The signature named only some of the part labels; the model skipped `Damage location:` | `document.py`: `ExtractRepairEstimate` names every accepted label |
| 3 | `arbiter-concludes-against-rules` | `Arbitrate` said which clause to cite, never which decision to return | `arbiter.py`: the docstring states the decision rules in order |
| 4 | `arbiter-on-rejected-claim` | The arbiter ran on claims that intake had already rejected (R1) | `graph.py`: the arbiter is skipped when the claim has no valid form |
| 5 | `exclusion-without-second-key` | The workflow requires both keys before automating; the code asked for the second key only on `covered` | `graph.py`: an unconfirmed exclusion goes to human review (decision D7) |

### Before / after (5.3)

Same claims, same model (DeepSeek V4.1 Flash), one run each. Each cell is before → after, in claims, counted from the traces by `evals/spec_modes.py`.

| Failure mode | dev (60) | photo dev (60) | seed 2 (60) | perturb (32) | total (212) |
|---|---|---|---|---|---|
| `estimate-quote-not-verbatim` | 8 → 0 | 10 → 0 | 11 → 0 | 5 → 0 | **34 → 0** |
| `type-parts-missed` | 1 → 0 | 0 → 0 | 0 → 0 | 1 → 0 | **2 → 0** |
| `arbiter-concludes-against-rules` | 29 → 5 | 36 → 7 | 33 → 8 | 17 → 4 | **115 → 24** |
| `arbiter-on-rejected-claim` | 4 → 0 | 4 → 0 | 4 → 0 | 4 → 0 | **16 → 0** |
| `exclusion-without-second-key` | 5 → 0 | 7 → 0 | 8 → 0 | 0 → 0 | **20 → 0** |
| **Claims correct** | 55 → 59 | 55 → 58 | 55 → 57 | 30 → 32 | **195 → 206** |
| **Wrong automatic decisions** | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | **0 → 0** |

How to read it:

- **All five modes moved, so all five fixes count.** Fix 2 rests on 2 claims only. Fixes 4 and 5 reach 0 by construction: the code no longer allows the mode.
- **Fix 5 costs automation.** Fix 3 already cut unconfirmed exclusions from 20 to 6. Those 6 (all S04, a liability-only policy) were refused correctly and now go to a person. Fix 5 caught no wrong refusal on dev.
- **What is left of `arbiter-concludes-against-rules`** is 16 claims with a missing image or estimate, 6 with a liability-only policy (S04) and 2 glass claims (S02). In 22 of the 24 the arbiter answers `covered`. Its instructions now state all three cases. It is therefore a generalization failure from here on: Phase 6 evaluator.
- **Limits:** one run per set and the model is not deterministic, so differences of one or two claims are noise. dev and photo dev share their claims, so the 212 are not all independent. Photo dev uses the old 13-photo bank, to match the before run.

Runs, before → after:

| Set | Before | After |
|---|---|---|
| official | `run-sdj5k50l` | `run-bqqc4eqp` |
| dev | `run-ttkfpgvp` | `run-k4tavngy` (fixes 1–4 only: `run-s4hzziac`, 60/60) |
| photo dev | `run-3jnce7br` | `run-nm6qqiuj` |
| seed 2 | `run-c6z9uka5` | `run-j_aqvxcv` |
| perturb | `run-lddb43dr` | `run-a99u73g8` (fixes 1–4; this set has no unconfirmed exclusion, so fix 5 does not apply) |
| fixtures | `run-l2puoxnn`, `run-z5d__2k_` | `run-m6b4q6cj`, `run-57fhaihk`: 8/8 in human review |

Two runs were discarded because the network was down and model calls failed with connection errors: official `run-atzx7w2u` (1/4) and dev `run-o5yjuvj_` (55/60). Even then nothing was paid or refused wrongly; affected claims went to human review.

### Thresholds (5.4)

Every threshold is now in `src/vericlaim/config.py` with its reason. **No value changed.** Dev cannot tune most of them: no dev outcome depends on τ_fraud or the confidence of cited facts, and the amount tolerance could be anything from 4 % to 147 %. They stay as reasoned choices.

## 2026-12-10: two-key arbiter on every route; info findings do not block (Phase 3.1)

- **Seen on dev:** the 3–4 remaining misses (S01, S12, S15) were honest claims sent to `human_review` because the LLM arbiter read a logged `info` PARTS-MISMATCH as a reason not to confirm coverage.
- **Change (specification failure, no evaluator):** the `Arbitrate` instructions now say that only `material` findings are contradictions and `info` findings never block an otherwise covered, consistent claim. The arbiter now also runs on review routes; there its verdict is logged for the reviewer and never changes the route (only the automatic route needs both keys).
- **Result** (`make traces SPLIT=dev`, API, every model on, run `run-_m086idh`): **60/60** decision + route, automatic precision 28/28, fraud risk 60/60, $0.047 for the split. Arbiter agrees with the rules on 51/60. Disagreements, all overridden safely by the rules key: S04 ×4 (no collision coverage; arbiter does not confirm the exclusion, claim stays `not_covered`/automatic as R3 allows) and S02 ×3, S07 ×2 (rules say review, arbiter says covered; claim stays in review). Input for Phase 4.
- **Photo dev** (`make traces SPLIT=photo/dev`, run `run-sbva_pk6`): **60/60**, automatic precision 28/28, fraud risk 60/60, $0.044.

## 2026-12-10: PARTS-MISMATCH on drawings is informational

- **Seen on dev** (60 claims, API mode with every LLM agent on): 53/60 correct; automatic-route precision 23/23. All 7 errors were honest claims (S01 ×2, S02 ×2, S12, S15 ×2) sent to `fraud_review` by a material `PARTS-MISMATCH`.
- **Cause:** on the generated drawings the front and rear views share one outline and differ only by lamp colour. The vision model read every front view as the rear (hood → trunk, front bumper → rear bumper, windscreen → rear window) with confidence 0.90–0.98, so the confidence floor did not help.
- **Change:** `PARTS-MISMATCH` is `info` (logged, not blocking) unless every compared image is a photograph; on photographs it keeps its material/minor rule. This follows the development cut line "Vision LLM unreliable on SVGs: its findings are never material".
- **Not changed:** C04-SEVERITY (S11 4/4) and NO-VISIBLE-DAMAGE (no dev error).
- **Result after the change** (same command): 56/60; automatic-route precision 24/24; fraud risk level 60/60. No honest claim reaches `fraud_review` any more. The 4 remaining errors (S01, S12, S15 ×2) go to `human_review` because the LLM arbiter sees the logged `info` mismatch and does not confirm coverage: a safe failure, left for the two-key arbiter work (3A.2) and Phase 4 tuning.

## 2026-12-10: LightGBM isolated from torch

- **Seen:** with the `vision` and `fraud` extras installed, a LightGBM prediction followed by a torch import aborts the process (`OMP: Error #15`, two libomp copies). A run with every model on would die on the first photo claim after a claim with history.
- **Change:** the LightGBM prior runs in one spawned worker process (`models/fraud_prior.py`); the pipeline process never imports `lightgbm`. Same predictions (0.35 on the interface-test history before and after). No routing or threshold change.

## 2026-12-10: real VehiDE photos, calibrated mask severity

- **Change:** mask-area severity thresholds are now 0.05 (moderate) and 0.27 (major), down from the placeholders 0.02 and 0.10. They come from our VehiDE **val** split (`results/calibration/severity_thresholds.json`), not dev and not test.
- **Photo bank:** 13 redacted VehiDE test-split photos; `evals/README.md` explains how they were chosen and redacted. Generated photo dev split (`evals/splits/photo/dev`): 60 claims, 6 of them with real photos.
- **Run** (API mode, every LLM agent, `vision` and `fraud` extras together):
  - 57/60 correct, automatic precision 25/25, fraud risk 60/60, no crash;
  - 6/6 photo claims right: both S11 photo claims caught by C04-SEVERITY, all 4 S15 automatic;
  - the 3 errors are the known arbiter refusals on drawings (S01 ×2, S12), all sent to human review.
