# Decision log

A **Defer** case is one the rubric (`rubric.md`) and its sources do not settle. Each one is decided by both of us, turned
into a rubric rule or a label, and logged here with the reason. D1–D3 were decided by both of us. D4 and D5 were
decided by Claude Code on Ayman's instruction, strictly from the written sources (§3, evals/README.md); review them.

| ID | Date | Question | Decision | Becomes | Source / reason |
|---|---|---|---|---|---|
| D1 | 2026-12-09 | Glass breakage: the policy lists `glass`, but the contract has no glass clause. Covered? | Human review (undetermined, no automatic payout) | Scenario S02 label; §3 R6 | An automatic "covered" could not cite a coverage clause (rubric T1/D4). **Our assumption** |
| D2 | 2026-12-09 | Liability-only policy, own damage claimed: which clause refuses it? | not_covered, automatic, citing C-01 + `ev-form-policy-coverage` | Scenario S04 label; §3 R3 | No clause says "liability does not cover own damage"; C-01 is the coverage clause whose condition fails. **Our assumption** |
| D3 | 2026-12-09 | Estimate but no image: is that "reasonable evidence of the damage"? | No: human review citing C-03 | Scenario S07 label; §3 R2 | Contract C-03; reading "reasonable" as "at least one image" is **our assumption** |
| D4 | 2026-12-10 | Intake failed / out of domain (§3 R1) cites nothing, but the organisers want "zero decisions without a valid citation" (rubric T1). 12 of 160 dev/perturb/photo claims fail T1, all of them R1 cases | **T1 is N/A on R1.** §3 (written before tuning) says R1 cites nothing and sets the state `invalid_input`: no coverage decision is taken, so there is nothing to cite. Citing C-03 would claim the evidence was judged, which it was not. Reported as an assumption | rubric T1 |  Expect "taux de décisions sans citation valide, qui doit être nul" vs §3 R1 "— (state invalid_input)" |
| D5 | 2026-12-10 | Perturbations `model_timeout` / `malformed_model_output` were run against the real model, so the failure never happened and the claims were auto-paid (rubric P2 fails 6/8) | Not a rubric question: these cases are only valid with the fake backend named in `evaluation_fixture` (evals/README.md). **Resolved:** `evals/run_fixtures.py` installs the fake (DSPy `LMTimeoutError` / `AdapterParseError`); rerun 8/8 pass the rubric, all human_review. The 8 real-model rows of the perturb run are dropped from Phase 4 counts | Harness (`evals/run_fixtures.py`) | evals/README.md |
