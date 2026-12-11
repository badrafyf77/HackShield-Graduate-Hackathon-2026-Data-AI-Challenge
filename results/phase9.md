# Phase 9: one-shot test results (Dec 11)

The frozen pipeline (tag `phase-8-config-freeze`) ran **once** on each frozen test set. No network error, no crash, no rerun.

| | Drawings (`test`) | Real photos (`photo-test`) |
|---|---|---|
| Claims | 135 | 95 (52 with real photos, 43 still drawings) |
| **Decision + route correct** | **127/135 = 94.1 %** [89.6, 97.8] | **84/95 = 88.4 %** [82.1, 94.7] |
| **Wrong automatic decisions** | **0 of 57** | **0 of 39** |
| Automatic precision, 95 % lower bound (target 95 %) | 93.7 %: **missed** | 91.0 %: **missed** |
| Suspicious claims sent to fraud review | 27/27 | 27/27 |
| Honest claims sent to fraud review | 0 | 3 |
| Citations support the conclusion (judge, corrected) | **62.2 %** [51.7, 70.8] | **70.1 %** [59.6, 79.4] |
| Time per claim, mean / p95 | 5.9 s / 9.4 s | 8.1 s / 12.9 s |

Brackets are bootstrap 95 % intervals. The lower bound misses 95 % because there are too few automatic decisions, not because
one was wrong: with no error at all, it takes at least 73 to reach it.

**Main cost: rule D7** (an unconfirmed refusal goes to a person). It sent 7 of the 9 S04 test claims to review, more than the 6 in 212 seen on dev.
All were correct refusals.

## Why claims were missed

Every miss went to a person. None was paid or refused wrongly.

| Cause | Drawings | Photos |
|---|---|---|
| Liability-only refusal the arbiter did not confirm (S04, rule D7) | 7 | 6 |
| Arbiter read an incident on the policy's last day as outside the policy (S01) | 1 | 1 |
| Vision read the wrong side of the car on a real photo, so an honest claim went to fraud review | 0 | 3 |
| The estimate's amount was not extracted | 0 | 1 |
| **Total** | **8** | **11** |

## Drawings vs real photos, same claims

| Claims | On drawings | On photos |
|---|---|---|
| All 95 | 88 correct | 84 correct |
| The 52 with real photos | 51 correct, 22 automatic | 46 correct, 17 automatic |
| The 43 with the same drawings in both | 37 correct | 38 correct |

- Eight claims changed outcome. Four are S04 claims flipping at random (two each way; three of them have no photo).
- **Three are a real photo effect:** vision confused left/right or front/rear with 0.85–0.90 confidence, above our 0.70 floor.
- One is an extraction miss unrelated to the photo.

Per photo (67 assessed): the right zone is among the predicted parts 82 % of the time. Severity is right 66 % (vision LLM) and 69 % (YOLO).
**Always answering "moderate" would score 91 %**, so neither severity model is useful on this set. It has no major photo.

## Which parts of the system matter (ablations on `test`)

| Version | Correct | Wrong automatic decisions |
|---|---|---|
| Full pipeline (second capture, for comparison only) | 124/135 | 0 |
| Without image analysis | 115/135 | **9** |
| Without consistency checks | 98/135 | **25** |
| Without the fraud model prior | 124/135 | 0 |
| Rules only, without the LLM arbiter | 135/135 | 0 |

- **Consistency checks and image analysis earn their place.** They prevent 25 and 9 wrong automatic decisions.
- **The LLM arbiter shows no benefit here.** It costs 11 correct automatic decisions and catches no error.
- **Do not read 135/135 as "the rules are perfect".** The test labels come from the same written rules, so this is partly circular.
- **The fraud model prior changes nothing.** It did not affect a single decision.
- **Run-to-run noise:** this capture gives 124 and the official run 127, with the same configuration. Five claims changed route.

## Two numbers to explain in the report

**Citation support (62 %).** On drawings, automatic decisions are well supported: the judge passed 56 of 57.
42 of its 44 failures are claims sent to a person:

- "Evidence is missing" cites C-03 but no fact showing what is missing.
- When the arbiter disagrees, the decision is cleared and cites **nothing**: 8 drawing claims and 7 photo claims. The organisers
  ask for zero decisions without a citation, so this is a real gap. It is frozen and not fixed.

**Fraud recall at the score threshold (0/27).** It looks alarming and is misleading. One material contradiction scores 0.60, under the 0.70
threshold, but the rules send the claim to fraud review because of the contradiction itself. Actual routing caught 27 of 27.

## Limits

- Claims are synthetic, and their labels come from our own rules. No insurance expert checked them.
- The citation judge was calibrated on 120 pairs labelled by an AI assistant, not a person.
- Only 28 distinct photos, and 52 photo claims: the photo numbers are indicative.
- Cost per claim is unavailable, because the endpoint reports no price.

## Other checks (Dec 11)

- Golden set with scripted model answers: 22/22.
- Broken inputs on live models: 40/40, no crash, no wrong automatic decision.
- The run used a working copy with no uncommitted code, not a fresh clone. The fresh-clone test is in Phase 11.

Files: `results/test/`, `results/photo-test/` (`run-1.json`, `metrics.json`, `judge.json`, `traces.csv`), `results/test/ablation.md`.
