# Status from A (Agents & Graph) for B (Models & Evals)

Read with `PLAN_V2.md` (the plan for Thu/Fri). This file covers what you need to start Thursday without asking.

## 1. Branch

- Work on **`BRANCH_Neural-Nexus`** only. `models-evals` is merged into it; pull it and stop using `models-evals`.
- `uv sync --locked` then `make test` must stay green before every push.

## 2. What changed tonight (Phase 1)

- **Store first, decide second.** Graph order: `intake → classify → {form, document, image} → contract → consistency → fraud → evidence_gate → arbitrate → citation_check → router → (review) → letter`.
- **`decide(store)`** in `routing.py` takes only the `EvidenceStore`. Nothing reads the claim object after the specialists. The blind test deletes `data/` and replays `decide` from the saved store (`tests/test_integrity.py`).
- **Every claim writes a schema-valid `evidence-store.json`**, including unknown-risk claims (`fraud.score = 0.0`, `fraud.risk_level = "unknown"`, `decision.fraud_score = null`) and invalid input (empty evidence list). `review-evidence.json` is gone.
- **Contract RAG is real:** one BM25 query per facet (coverage, exclusion, evidence, review, deductible). Clauses enter the store with `attributes.retrieved_for`. A rule that cites a clause that is not in the store → `citation_invalid` → human review.
- **Consistency findings** now have codes and ev-ids: `C04-DATE`, `C04-AMOUNT` (material), `VISUAL-MISMATCH` (minor, LLM mode only). More codes come in Phase 2 (2A.5).
- **Unreadable photos** are now evidence too (`ev-image-attachment-<n>`, `attributes.analysis = "unreadable"`, confidence 0) so routing sees them from the store.
- **Confidence** = min confidence of the cited evidence (× the LLM arbiter's confidence when it runs).

## 3. Your two hooks (stubs are in place, replace the bodies only)

```python
# src/vericlaim/agents/fraud.py
def score_fraud(evidences: list[Evidence], consistency: ConsistencyAssessment) -> FraudAssessment: ...
```
- Stub today = `rules_fraud`: noisy-OR over `consistency.findings` (material 0.6, minor 0.15), capped at 0.95. Keep calling it and add the GBM prior as one more `FraudContribution(source="model", ...)`.
- Read history **from the evidence** `ev-form-claim-history` (`attributes` = the 8 history fields, missing ones are `null` → NaN). Policy dates, coverage, deductible and filing date are in `ev-form-policy-period`, `ev-form-policy-coverage`, `ev-form-policy-deductible`, `ev-form-declared-at`.
- Set `risk_level` (`low`/`medium`/`high`; never `unknown`, the graph handles that). Any material finding must give `high`.
- Signals say "signal", never "fraud". Every contribution cites ev-ids that exist in `evidences`.
- Raise nothing. If you do raise `OSError/ValueError/RuntimeError/TimeoutError/ImportError`, the graph falls back to `rules_fraud` and writes it in the trace.
- `FRAUD_REVIEW_THRESHOLD = 0.70` lives in `fraud.py`. A score ≥ τ alone routes to `fraud_review` (R4), so **the prior alone must never reach τ** (small capped weight).
- The graph does **not** call `score_fraud` when the claim is excluded (R3) or evidence is missing (R2).

```python
# src/vericlaim/models/yolo.py
class Detection(BaseModel): damage_class, confidence, area_ratio, bbox
def detect_damage(path: Path) -> list[Detection]: ...
```
- Stub raises `ModelUnavailable`. Keep raising it when the weights are missing (`make fetch-models` not run). A wires it into the image agent in Phase 2 (2A.3).

**Before handing over: `uv run pytest tests/test_interfaces.py`.** It fails on a wrong signature, ev-ids not in the store, a non-zero score without contributions, a score > 0.95, "fraud" in a signal, or a clean claim without history flagged.

## 4. Routing order: fix `scenarios.yaml`

Precedence is **R1 → R3 → R2 → R4 → R5 → R6** (PLAN_V2 §3). `scenarios.yaml` applies R2 (missing evidence) before R3 (exclusion); swap them. CLM-SYN-004 has no photo but is `not_covered / automatic`, so R3 must win. Labels must follow this order.

## 5. GBM prior: what I measured and what must change (2B.1)

| Claim | GBM (calibrated) | Expected |
|---|---|---|
| CLM-SYN-001 clean, history missing | **0.70** | low |
| CLM-SYN-002, history missing | **0.70** | unknown |
| CLM-SYN-003 suspicious, history missing | **0.09** | high |
| CLM-SYN-004 | 0.08 | low |
| CLM-SYN-001 + your "neutral" history, policyholder at fault | **0.19** (> τ 0.136) | low |
| CLM-SYN-001 + your "neutral" history, third party at fault | 0.07 | low |

1. **Abstain when `ev-form-claim-history` is absent** (no model contribution at all). NaN history is not neutral for this model.
2. Pick "neutral" histories the model really scores below its own τ (check `fault_policyholder`).
3. Keep the policy/deductible encoding inside the training range: our deductibles 0 and 750 are outside Kaggle's 300–700.

## 6. Generated claim format (your §5): accepted as is

`domain`, `declared_at` (date or timestamp), `history{...}` are parsed. `domain: "home"` → `invalid_input` (tested). Unknown history keys are ignored, so tell me if you add one.

## 7. Dev estimate format

Today the offline parser reads the sample layout (`data/sample-claim/repair-estimate.txt`):

```
Zone: aile avant gauche et portiere avant gauche
Montant total TTC: 1850 EUR
Date du devis: 2026-11-18
```

Phase 2 (2A.4) adds FR/EN labels, `18/11/2026` / `18 novembre 2026`, `1 850,00 €` / `1,850.00 EUR`, and the "one final total" rule. **Send me the dev template variants (never test)** and I'll make sure they extract.

## 8. Don't touch (ask first)

`schemas.py`, `graph.py`, `routing.py`, `intake.py`, `agents/arbiter.py`. Yours: `agents/fraud.py` (body of `score_fraud`), `models/yolo.py`, `evals/`, `training/`, `artifacts/`, `scripts/`.
