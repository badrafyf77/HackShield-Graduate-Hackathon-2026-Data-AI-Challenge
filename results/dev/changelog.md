# Dev changelog

Every change made after looking at **dev** results. The test split is frozen (`evals/splits/test.sha256`) and was never run.

## 2026-12-10: PARTS-MISMATCH on drawings is informational

- **Seen on dev** (60 claims, API mode with every LLM agent on): 53/60 correct; automatic-route precision 23/23. All 7 errors were honest claims (S01 ×2, S02 ×2, S12, S15 ×2) sent to `fraud_review` by a material `PARTS-MISMATCH`.
- **Cause:** on the generated drawings the front and rear views share one outline and differ only by lamp colour. The vision model read every front view as the rear (hood → trunk, front bumper → rear bumper, windscreen → rear window) with confidence 0.90–0.98, so the confidence floor did not help.
- **Change:** `PARTS-MISMATCH` is `info` (logged, not blocking) unless every compared image is a photograph; on photographs it keeps its material/minor rule. This follows the PLAN_V2 cut line "Vision LLM unreliable on SVGs: its findings are never material".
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
