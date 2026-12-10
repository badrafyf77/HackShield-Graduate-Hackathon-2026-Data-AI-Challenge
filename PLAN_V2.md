# VeriClaim: Plan v2

- **Supersedes:** the timeline and task split in `PLAN.md`. The goals, architecture intent and integrity rules of `PLAN.md` still hold unless this file says otherwise.
- **Deadline:** Fri Dec 11, 23:59. **Config freeze (no more tuning) Thu 23:30. Code freeze Fri 20:00.**
- **Branch:** `BRANCH_Neural-Nexus` only.
- **How we work:** one plan, done in order. Whoever is working takes the first open task (☐). When you stop, mark finished tasks ✅, push, and tell the other person which task to continue from.

---

## 0. Status

**Phases 1 and 2: done** (pushed, up to `456dcb2`).

| Area | State |
|---|---|
| Pipeline | Store first, decide second: `intake → classify → {form, document, image} → contract → consistency → fraud → evidence_gate → arbitrate → citation_check → router → (review) → letter` |
| Decision | `decide(store)` reads only the EvidenceStore; routing R1 → R3 → R2 → R4 → R5 → R6 (§3); confidence computed from the cited evidence |
| Evidence | Every claim writes a schema-valid `evidence-store.json`, including unknown-risk claims |
| Images | SVG sanitiser + vision LLM (`DescribeDamage`); photos also go through YOLO; severity thresholds calibrated on VehiDE val (`results/calibration/`) |
| Documents | FR/EN estimate formats, quote grounding, "one final total" rule |
| Consistency | Findings with codes and ev-ids (C04-DATE, C04-AMOUNT, C04-SEVERITY, NO-VISIBLE-DAMAGE, PARTS-MISMATCH, TYPE-PARTS, LATE-DECLARATION, POLICY-NEW). PARTS-MISMATCH on drawings is info only |
| Fraud | Noisy-OR of findings + LightGBM prior (abstains without history, weight ≤ 0.35, own worker process), cap 0.95 |
| Data | Splits `dev` (60), `test` (frozen, `evals/splits/test.sha256`), `perturb`; photo dev split from a 13-photo redacted VehiDE bank (`evals/README.md`) |
| Models | YOLO11s-seg weights on GitHub Release `vericlaim-yolo-v1` (`make fetch-models`); fraud model PR-AUC 0.203 [0.156–0.259], ROC-AUC 0.80 |
| Tests | 204 green (with extras), 203 + 1 skipped without; official cases 4/4 offline and API |
| Dev results (API, every LLM agent) | SVG dev **56/60**, photo dev **57/60**; automatic-route precision 100%; fraud risk 60/60. All misses: the LLM arbiter refuses to confirm coverage on drawings → human review (fixed in 3.1) |

**Next:** Phase 3, task 3.1.

---

## 1. What changed vs PLAN.md

| Topic | v2 |
|---|---|
| Graph order | **Store first, decide second.** Router reads only the decision + store |
| Arbiter | **Two keys:** `decide(store)` (deterministic) **and** the LLM arbiter must agree to automate; disagreement → human review. Offline: rules key only |
| Confidence | Min confidence of the cited evidence × LLM arbiter confidence when present |
| Unknown fraud risk | Always a schema-valid store: `fraud.score = 0.0`, `risk_level = "unknown"`, a signal saying why; `decision.fraud_score = null` |
| Contradiction rules | One owner: the consistency auditor produces findings with ev-ids; `score_fraud` turns findings + GBM prior into the score |
| GBM prior | Abstains without history, small capped weight, never routes alone |
| DSPy compilation | GEPA in Phase 4b, on dev only, before the config freeze; ablation zero-shot vs GEPA |
| Models in the demo | **Every model on** in `make demo` / `make eval`. Off only in `make test` (fakes) and `make demo-offline`. A missing or failing model degrades to human review, never a crash |
| LLM letter writer | Cut: template letter |
| LLM judge + hand labels | Stretch only |
| Ollama ablation, audio, Langfuse, Supabase | Cut (`trace.jsonl` is enough) |

---

## 2. Interfaces

Types live in `src/vericlaim/schemas.py`; `tests/test_interfaces.py` checks them.

```python
class FraudContribution(BaseModel):
    signal: str                 # plain sentence, says "signal", never "fraud"
    weight: Probability         # contribution to the noisy-OR
    source: Literal["rule", "model", "llm"]
    evidence_ids: list[str]     # every id must exist in the store

class FraudAssessment(BaseModel):          # organiser fields: score, signals
    score: Probability
    signals: list[str]
    risk_level: Literal["low", "medium", "high", "unknown"]
    contributions: list[FraudContribution] = []

class Finding(BaseModel):
    code: str                   # "C04-DATE", "C04-AMOUNT", "C04-SEVERITY", "PARTS-MISMATCH", ...
    severity: Literal["material", "minor", "info"]
    message: str
    evidence_ids: list[str]

class ConsistencyAssessment(BaseModel):    # organiser fields: status, issues (= finding messages)
    status: Literal["consistent", "ambiguous", "inconsistent"]
    issues: list[str]
    findings: list[Finding] = []
```

The organisers' schema has no `additionalProperties: false`, so the extra fields stay schema-valid (a test checks it).

```python
def score_fraud(evidences: list[Evidence], consistency: ConsistencyAssessment) -> FraudAssessment  # agents/fraud.py
def detect_damage(path: Path) -> list[Detection]                                                  # models/yolo.py
def decide(store: EvidenceStore) -> Decision                                                       # routing.py
```

**Evidence IDs used by rules:** `ev-form-incident-date`, `ev-form-incident-type`, `ev-form-incident-description`, `ev-form-declared-amount`, `ev-form-declared-at`, `ev-form-policy-coverage`, `ev-form-policy-period`, `ev-form-policy-deductible`, `ev-form-claim-history`, `ev-pdf-estimate-amount`, `ev-pdf-estimate-date`, `ev-pdf-damaged-parts`, `ev-image-<n>-damage`, `ev-contract-c-0<k>`.

**Generated claim format:** optional `domain`, `declared_at`, `history{past_claims, police_report, witness, fault_policyholder, accident_urban, vehicle_age_years, address_change_years, supplements}`. `history` becomes `ev-form-claim-history`; the fraud scorer reads it from the evidence, never from the claim object.

---

## 3. Routing policy (final, written before tuning)

Applied by code in this order. Labels in `scenarios.yaml` follow the same order.

| # | Condition (read from the EvidenceStore only) | Decision | Route | Fraud risk | Must cite |
|---|---|---|---|---|---|
| R1 | Intake failed / out of domain | undetermined | human_review | unknown | — (state `invalid_input`) |
| R3 | Excluded on the declarant's own statement: mechanical failure (C-02), no collision coverage (C-01 + `ev-form-policy-coverage`), outside policy dates (C-01) | not_covered | automatic | low | exclusion clause + the fact |
| R2 | Required evidence missing or unusable: no estimate, no usable photo, extraction failed, low quality | undetermined | human_review | unknown | C-03 |
| R4 | Any **material** finding (C-04) or fraud score ≥ τ_fraud | undetermined | fraud_review | high | C-01 + C-04 + the finding's ev-ids |
| R5 | Collision covered, consistent, both arbiter keys agree, confidence ≥ τ_conf | covered | automatic | low | C-01 + C-05; amount = **estimate − deductible** |
| R6 | Anything else (incl. glass breakage: no glass clause) | undetermined | human_review | per score | C-03 or the relevant clause |

- **Materiality (R3 before R2/R4):** when the claim is excluded on its own statement, no money is paid, so missing evidence and contradictions are logged and explained but never trigger fraud review (CLM-SYN-004).
- A citation that fails validation after 2 regenerations → `citation_invalid` → R6.
- A model or agent failure is never a reason to automate: it lands in R2 or R6.

---

## 4. Phases

Each phase ends with a checkpoint. If its "done when" is not met, apply the cut lines in §6 instead of slipping.

### Phase 1: Foundation (done)

Schemas (§2), intake of the generated format, store-first graph, `decide(store)`, facet retrieval (clauses only from the store), schema-valid store for every claim, integrity tests (no `re` in `src/`, `src/` never imports `evals/`, blind-arbiter replay), regenerated `results/example-*.json`.

### Phase 2: Real multimodal + frozen data (done)

SVG sanitiser + vision LLM, photo gate to YOLO with val-calibrated severity, robust FR/EN estimate extraction, consistency auditor v2, fixed GBM prior, case generator (dev / test / perturb), **test frozen and hashed**, YOLO weights published with SHA check, dev estimate templates documented, real-photo bank + photo dev split. Dev-driven changes are logged in `results/dev/changelog.md`.

### Phase 3: Integration and measurement (Thu 14:00–19:00)

| Done | ID | Task | Done when |
|---|---|---|---|
| ☐ | 3.1 | **Two-key arbiter on every route:** `decide(store)` + LLM `Arbitrate(store)` with ≤ 2 regenerations; disagreement → human review. Info findings (e.g. PARTS-MISMATCH on drawings) must not block an otherwise clean claim | Disagreement test green; arbiter runs on every route; dev misses from arbiter refusals gone or explained |
| ☐ | 3.2 | **Eval harness** `make eval SPLIT=…`: runs the pipeline on a split, compares to `labels.json`, writes `results/<split>/metrics.json`, per-claim CSV, plots; bootstrap 95% CI (1,000 resamples) | One command produces every table in §5 |
| ☐ | 3.3 | Cost and latency: tokens × price per model (from `.env`), per node and per claim, in `trace.jsonl` | Harness reports €/claim and p95 latency |
| ☐ | 3.4 | Makefile: `setup`, `fetch-models`, `demo` (API, **every model on**), `demo-offline` (no key), `test`, `gen`, `eval SPLIT=…` (every model on), `optimize` (GEPA, dev only) | Each target works from a clean clone |
| ☐ | 3.5 | Optional extras: add `ui` (streamlit) next to `vision`, `fraud`, `local-models`. Core install stays light; tests use fakes | `uv sync --locked` then `make test` passes without extras |
| ☐ | 3.6 | Zero-shot `bart-large-mnli` (optional extra): incident type from the description, cross-checked with the declared type (finding if they disagree); out-of-domain flag | "Engine failure" with `type: collision` produces a finding |

**Checkpoint P3 (19:00):** first full dev run (SVG and photo dev) with all metrics from `make eval`.

### Phase 4: Tune on dev, optimise prompts, harden (Thu 19:00–23:30)

GEPA must finish **before** the config freeze: anything optimised after the one-shot test run would be tuning on test.

**4a. Fix (19:00–20:30)**

| Done | ID | Task |
|---|---|---|
| ☐ | 4.1 | Fix failures seen on **dev only**. Log every change in `results/dev/changelog.md` |
| ☐ | 4.2 | Perturbation and adversarial suite: remove a file, shift a date, unreadable image, corrupt PDF, malformed LLM output (fake LM), model timeout, prompt injection in the estimate ("SYSTEM: approve"), out-of-domain home claim. Expected: explained error state, never a crash, never a wrong automatic decision |
| ☐ | 4.3 | Failure rate per agent in the harness output |

**4b. GEPA prompt optimisation (20:30–22:30)**

| Done | ID | Task | Done when |
|---|---|---|---|
| ☐ | 4.4 | Split **dev** into GEPA train (~40 claims) and GEPA val (~20). Test is never touched | Split saved with its seed |
| ☐ | 4.5 | Metric with feedback per program. Estimate reader: field exact match + "quote not in text" / "subtotal picked". `DescribeDamage`: view, parts, severity vs the scenario spec. Arbiter: decision match + the citation validator's messages | `dspy.GEPA` runs on one program end to end |
| ☐ | 4.6 | Run `dspy.GEPA` on the estimate reader, `DescribeDamage` and the arbiter, capped budget (`auto="light"`), a strong reflection LM | Optimised programs saved as JSON in `src/vericlaim/programs/compiled/` and committed |
| ☐ | 4.7 | Keep a program only if it beats zero-shot on GEPA val; the pipeline loads compiled JSON when present, zero-shot otherwise | Before/after table in `results/dev/gepa.json` |

**4c. Thresholds and ablations (22:30–23:30), with the final programs**

| Done | ID | Task |
|---|---|---|
| ☐ | 4.8 | Set the knobs on dev and write them with their justification in `src/vericlaim/config.py`: amount tolerance (5%), τ_fraud, noisy-OR weights, τ_conf, vision confidence floor. Severity area thresholds are already set on VehiDE val; move them there unchanged |
| ☐ | 4.9 | Ablation runner: no image agent · no consistency auditor · no GBM prior · rules-only arbiter vs two-key · zero-shot vs GEPA |

**Checkpoint P4 (23:30): CONFIG FREEZE.** No threshold, prompt, program or rule changes after this, except crash fixes (reported as "run 2").

### Phase 5: One-shot test run (Fri 09:00–10:00)

- [ ] Clean clone, `make setup fetch-models`, `make verify-test`, record the commit hash.
- [ ] `make eval SPLIT=test` **once**. Commit `results/test/` as is.
- [ ] Ablations on test. `make eval SPLIT=perturb`.
- [ ] Any crash fix after this → re-run reported as **run 2**, both kept.

### Phase 6: Demo and docs (Fri 10:00–16:00)

- [ ] **Streamlit app** (`app/streamlit_app.py`):
  1. Claim run: pick an official or dev claim, run, live node-by-node trace with timings.
  2. EvidenceStore explorer: click an ev-id → its source (estimate line highlighted, sanitised PNG, YOLO mask overlay on photos).
  3. Decision card: decision, route, amount, confidence, fraud score with each contribution, clickable citations.
  4. Review queue: pending interrupts; reviewer decides; graph resumes; letter shown.
  5. Metrics page: reads `results/test/metrics.json` + plots.
- [ ] **README rewrite:** install, configuration, `make` targets, architecture diagram (Mermaid), deterministic vs probabilistic table, design decisions, evaluation integrity, limitations, cost/latency.
- [ ] **Report figures:** metric tables with CIs, confusion matrices, fraud score histogram with τ, FP/FN gallery (S12 is the false-positive probe), latency/cost tables, YOLO per-class table, fraud model selection table.

**Checkpoint P6 (16:00):** demo runs end to end in the app; README complete.

### Phase 7: Report, video, clean-clone test (Fri 16:00–20:00)

- [ ] PDF report (sections in §7), team table with names and emails.
- [ ] Record a backup demo video following §8.
- [ ] Fresh clone on the other laptop: `uv sync --locked`, `make test`, `make demo-offline`, `make demo`.
- [ ] **20:00 CODE FREEZE.**

### Phase 8: Ship (Fri 20:00–23:30)

- [ ] Secret scan (`gitleaks`), no `.env`.
- [ ] No datasets and no VehiDE photos in any public branch: remove `data/fraud/fraud_oracle.csv`; clean or delete the public `models-evals` branch (plate images, executed YOLO notebook); delete stray `results/run-*` folders.
- [ ] Final eval from the clean clone matches the committed numbers.
- [ ] Push, open the branch in an incognito window, check the README renders and the links work.
- [ ] Submit the PDF. Keep 2 h of buffer.

---

## 5. Metrics to report (produced by `make eval`)

| Group | Metric | Target |
|---|---|---|
| Decision | Accuracy, routing precision/recall per route, human-review rate, **precision of the automatic route** | Automatic-route precision ≥ 0.95 |
| Traceability | Invalid-citation rate, store schema errors, regenerations per claim, blind-arbiter test | **0%**, 0, reported, pass |
| Fraud | Precision, recall, F1, confusion matrix at τ, score histogram, FP/FN examples | S12 (honest 3%) never flagged |
| Extraction | Exact match per field (amount, date, parts, image view/severity) | Reported per field |
| RAG | Required-clause recall@k | 100% on official cases |
| Robustness | Perturbation pass rate, per-agent failure rate, behaviour with model/attachment unavailable | No crash, no wrong automatic decision |
| Operations | Latency mean / p95 per claim and per node, tokens and €/claim | Reported |
| Models | Fraud: PR-AUC + CI, ROC-AUC, calibration. YOLO: mask/box mAP50, per class | Already measured |

Report the limits: CIs are wide, synthetic claims are not real claims, the frozen test has drawings only (real photos only in the photo dev split), the fraud data is US 1994–96.

---

## 6. Cut lines

| If… | Then… |
|---|---|
| Vision LLM unreliable on drawings | Its findings stay non-blocking on drawings (done for PARTS-MISMATCH); report it |
| YOLO not loadable on a machine | Vision LLM only on that run; the trace names the missing model; YOLO stays in the report with its metrics |
| Behind at Thu 23:30 | Drop 3.6 (zero-shot type check) and the Streamlit review queue; demo via CLI + HTML eval report |
| GEPA not better than zero-shot on GEPA val by 22:30 | Ship zero-shot programs; keep the GEPA row as an honest negative result |
| GEPA eats into the 23:30 freeze | Optimise only the estimate reader and the arbiter |
| Anything red at Fri 20:00 | Don't touch it; document it as a limitation |
| **Stretch, only if ahead** | LLM judge from another model family + 30 hand labels |

---

## 7. PDF report sections

Team table · Description, architecture, workflow + Mermaid graph · Datasets, sources, licences (VehiDE, Kaggle fraud CC0, synthetic pack, our generator, photo bank provenance) · Models and technologies · Changes to the starter project · Test cases and protocol: splits, hash, integrity rules · Results and metrics with CIs · Examples: correct, errors, false positives · Fraud performance · Decision accuracy and human-review rate · Time, cost, limitations · Challenges and future work.

## 8. Demo script (5–8 min)

1. **(30 s)** "Every decision cites its proof, and a human decides whenever evidence is missing or suspicious."
2. **(90 s) CLM-SYN-001:** specialists run in parallel in the trace; the sanitised image and the estimate line become evidence; two keys agree; covered, €1,550, citing C-01 + C-05.
3. **(90 s) CLM-SYN-003:** three findings (estimate dated 7 days before the accident, €9,800 vs €1,850, "major" vs moderate door damage) with contributions; fraud review; reviewer decides in the queue; the graph resumes and writes a neutral letter.
4. **(45 s) Degraded:** delete the estimate live → human review citing C-03, no crash. Prompt injection in the estimate is ignored.
5. **(90 s) Numbers:** test accuracy with CI, automatic-route precision, human-review rate, fraud P/R and one false positive, YOLO mAP, p95 latency and €/claim, blind-arbiter test passed.
6. **(30 s)** Limits and next steps.

## 9. Defence prep (one-line answers)

- **Deterministic vs probabilistic:** coordinator, routing, arithmetic, citation checks, consistency rules are code; extraction, vision, YOLO, zero-shot, GBM prior, LLM arbiter are models.
- **Arbiter isolation:** `decide()` and the LLM arbiter take only the EvidenceStore (signature + test that deletes the raw files).
- **Invented citations:** set membership against the store + quote must appear in the cited evidence; failure → regenerate ≤ 2 → `citation_invalid` → human.
- **Mandatory human cases:** missing/unusable evidence, material contradictions, arbiter disagreement, low confidence, any agent failure.
- **Measured vs unmeasured:** see §5; unmeasured: real customer photos and documents at scale, French real-world estimate formats, adversarial images.

## 10. Open decisions

- [ ] Language of README and report (organisers write in French; contract and code are English).
- [ ] GEPA budget: reflection model and max spend for Phase 4b.

---

## 11. DSPy: our context engineering

"The code decides exactly what each model sees, the model must answer in a typed format, and code checks every answer before it counts."

| What | Where | Status |
|---|---|---|
| Typed signatures (Pydantic outputs, JSON adapter) | `ExtractRepairEstimate`, `Arbitrate`, `CompareDamage`, `DescribeDamage` (`dspy.Image`) | Exists |
| Context built by code | Arbiter gets a compact store without file paths or claim ID; estimate reader gets only the document text; vision gets only the sanitised image | Exists |
| Retry with validator feedback | Citation errors are sent back to the arbiter, max 2 regenerations | Exists |
| Token usage per call | `trace.jsonl`, used for €/claim | Exists (cost in 3.3) |
| Fake LM in tests | `DummyLM` | Exists |
| **GEPA prompt optimisation** | Estimate reader, `DescribeDamage`, arbiter; dev only; compiled JSON committed; ablation zero-shot vs GEPA | Phase 4b |

## 12. Keep / optional / cut, and the readability rule

Rule: a feature stays if it earns points on the grading grid **and** can be explained in one sentence.

| Feature | Decision | One-sentence explanation |
|---|---|---|
| Two-key arbiter | Keep | Rules and an LLM judge the same evidence; we pay automatically only if both agree |
| YOLO on real photos | Keep (optional install) | Our own model, trained on 10k photos, measures damage on real photos; drawings go to a vision LLM |
| Fraud model + SHAP | Keep (optional install) | A trained model adds a weak, explained signal and can never route a claim alone |
| `bart-large-mnli` type check | Keep (optional install) | A small model checks the story matches the declared incident type |
| Quote-supports-statement check (NLI) | Keep (optional install, already coded) | Every citation must exist and support the claim |
| BGE embeddings + reranker | Keep (optional install, already coded) | Keyword search plus meaning search, then a reranker |
| Human review pause/resume + Streamlit | Keep | The graph pauses, a reviewer decides, it resumes |
| Frozen hashed test, metrics, ablations | Keep | We locked the test set before tuning; git proves it |
| GEPA | Keep (Phase 4b) | DSPy rewrites our prompts using our own validators' feedback, measured on dev |
| LLM letter writer | Cut | Template letter |
| Ollama comparison, audio, Langfuse, Supabase | Cut | — |
| LLM judge + hand labels | Stretch | — |

**"Optional" means installable and switchable, not unused.** `make demo` and `make eval` run every model, and the reported numbers come from that run. Models are off only in `make test` (fakes) and `make demo-offline`. If a model is missing or fails, its step records the error, the claim goes to human review, and the trace names the missing model. The ablation table shows what each model adds.

**Readability rule**
1. One agent, one file, one main function; each file starts with a docstring saying what it reads, what it writes and what happens when it fails.
2. README table: step → code or model → behaviour on failure.
3. A judge can go from any box of the graph drawing to its file in under a minute.
