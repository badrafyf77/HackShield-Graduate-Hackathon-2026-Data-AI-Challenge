# VeriClaim: Plan v2

- **The only plan.** It replaces the first plan (`PLAN.md`, deleted; still in git history). The integrity rules that still hold are in §13. How the models were trained: `training/README.md`.
- **Deadline:** Fri Dec 11, 23:59. **Config freeze (no more tuning) Thu 23:30. Code freeze Fri 20:00.**
- **Branch:** `BRANCH_Neural-Nexus` only.
- **How we work:** one plan, done in order. Whoever is working takes the first open task (☐). When you stop, mark finished tasks ✅, push, and tell the other person which task to continue from.

---

## 0. Status

**Phases 1 to 10: done** (3.10 optional, not done). Latest handover: `evals/analysis/HANDOVER_PHASE5.md`. Phase 3b closed on its cut line: 55 photos (17 dev, 38 test), 52 of 95 test claims photo-backed, frozen as `evals/splits/photo-test.sha256` (see `evals/README.md`).

| Area | State |
|---|---|
| Pipeline | Store first, decide second: `intake → classify → {form, document, image} → contract → consistency → fraud → evidence_gate → arbitrate → citation_check → router → (review) → letter` |
| Decision | `decide(store)` reads only the EvidenceStore; routing R1 → R3 → R2 → R4 → R5 → R6 (§3); confidence computed from the cited evidence |
| Evidence | Every claim writes a schema-valid `evidence-store.json`, including unknown-risk claims |
| Images | SVG sanitiser + vision LLM (`DescribeDamage`); photos also go through YOLO; severity thresholds calibrated on VehiDE val (`results/calibration/`) |
| Documents | FR/EN estimate formats, quote grounding, "one final total" rule |
| Consistency | Findings with codes and ev-ids (C04-DATE, C04-AMOUNT, C04-SEVERITY, NO-VISIBLE-DAMAGE, PARTS-MISMATCH, TYPE-PARTS, LATE-DECLARATION, POLICY-NEW). PARTS-MISMATCH on drawings is info only |
| Fraud | Noisy-OR of findings + LightGBM prior (abstains without history, weight ≤ 0.35, own worker process), cap 0.95 |
| Data | Splits `dev` (60), `test` (frozen, `evals/splits/test.sha256`), `perturb`; `photo-test` (frozen, `evals/splits/photo-test.sha256`, 52 photo-backed claims); real-photo bank of 55 redacted VehiDE photos (`evals/photo_bank.json`, 17 dev / 38 test) |
| Models | YOLO11s-seg weights on GitHub Release `vericlaim-yolo-v1` (`make fetch-models`); fraud model PR-AUC 0.203 [0.156–0.259], ROC-AUC 0.80 |
| Tests | 219 green (with extras); official cases 4/4 offline and API |
| Dev results (DeepSeek, every model on, after Phase 5) | dev **59/60**, photo dev **58/60**, seed 2 **57/60**, perturb 32/32 + 8/8 fixtures; no wrong automatic decision. The 6 misses are S04 exclusions sent to review by D7 (`results/dev/changelog.md`) |
| Traces | `trace.jsonl` logs every LLM call (prompt, outputs, prompt version, served model, tokens, USD cost, latency), retrieval ranks and scores, tracebacks. `make traces SPLIT=dev` exports them; `make review` opens the review UI |

**LLM now:** DeepSeek V4.1 Flash on a self-hosted Modal endpoint (`LLM_API_BASE`, thinking off, `--extra selfhosted`); official cases 4/4.

**Next:** Phase 11 (report, video, clean-clone test), then Phase 12. Test results: `results/phase9.md`.

---

## 1. What changed vs the first plan

| Topic | v2 |
|---|---|
| Graph order | **Store first, decide second.** Router reads only the decision + store |
| Arbiter | **Two keys:** `decide(store)` (deterministic) **and** the LLM arbiter must agree to automate; disagreement → human review. Offline: rules key only |
| Confidence | Min confidence of the cited evidence × LLM arbiter confidence when present |
| Unknown fraud risk | Always a schema-valid store: `fraud.score = 0.0`, `risk_level = "unknown"`, a signal saying why; `decision.fraud_score = null` |
| Contradiction rules | One owner: the consistency auditor produces findings with ev-ids; `score_fraud` turns findings + GBM prior into the score |
| GBM prior | Abstains without history, small capped weight, never routes alone |
| Evaluation method | *Evals for AI Engineers*: error analysis on traces → fix specification failures → one evaluator per failure mode → one validated LLM judge → golden set and guardrails. Replaces "accuracy vs `labels.json`" as the core metric |
| Ground truth | A written rubric citing the contract and the organisers' documents, checked on the 4 official cases; no human expert |
| Test data | Frozen drawing test **plus a frozen real-photo test** (Phase 3b). The organisers asked us to build our own held-out test data and to measure real-photo damage separately, because drawings differ from photographs (brief §5, §6). The photo test is what tells us whether the system works on real claims |
| DSPy compilation | GEPA only if time is left (8.7), on dev only, before the config freeze, with our evaluators as its metric |
| Models in the demo | **Every model on** in `make demo` / `make eval`. Off only in `make test` (fakes) and `make demo-offline`. A missing or failing model degrades to human review, never a crash |
| LLM letter writer | Cut: template letter |
| LLM judge + hand labels | **Core**, one judge only: citation supports the conclusion (Phase 7) |
| Ollama ablation, audio, Langfuse, Supabase | Cut (`trace.jsonl` + our review UI is enough) |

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

### How evaluation works from Phase 3 on

We follow *Evals for AI Engineers* (Shankar & Husain, O'Reilly); personal chapter notes live in `evals/BOOK_NOTES.md` (gitignored, local only). The loop is **Analyze → Measure → Improve**:

1. **Read the traces** and write down how the pipeline fails (error analysis).
2. **Fix specification failures** (the prompt or rule never said what we wanted) without building an evaluator for them.
3. **One evaluator per remaining failure mode:** code where possible, an LLM judge only where it takes judgement.
4. **Validate the judge** against our own labels (TPR/TNR), then report a corrected rate with a 95 % CI.
5. **Golden set, guardrails, review loop** keep it from regressing.

**Ground truth.** Neither of us is an insurance expert, so no person decides what "correct" means. A **written rubric** decides. Every rule cites the contract, the organisers' documents or the routing policy in §3. The rubric is checked against the 4 official cases. Unclear cases are labelled **Defer**, decided together and logged. The data stays as it is: the generator, the dev / perturb / photo splits and the frozen hashed test.

### Phase 3: Make traces readable, finish integration (Thu 08:00–10:00)

Error analysis is impossible today: `trace.jsonl` has the node, duration, errors and ev-ids, but not what each model saw and answered.

| Done | ID | Owner | Task | Done when |
|---|---|---|---|---|
| ✅ | 3.1 | A | **Two-key arbiter on every route:** `decide(store)` + LLM `Arbitrate(store)` with ≤ 2 regenerations; disagreement → human review. Info findings (e.g. PARTS-MISMATCH on drawings) must not block an otherwise clean claim | Disagreement test green; arbiter runs on every route; dev misses from arbiter refusals gone or explained |
| ✅ | 3.2 | A | **Log every LLM call** (`ExtractRepairEstimate`, `DescribeDamage`, `CompareDamage`, `Arbitrate`) in `trace.jsonl`: program name, **prompt version** (hash of signature + instructions + compiled JSON if any), model id, the exact inputs the model saw, its outputs and reasoning, tokens, latency, regenerations | One trace shows what each model saw and said |
| ✅ | 3.3 | A | Log the retrieved clauses with rank and score; log every model/tool error with its traceback (YOLO, LightGBM worker, vision, PDF reader) | — |
| ✅ | 3.4 | A | **Pin model versions** (agent and judge) to dated snapshots, not aliases; write the versions into every trace. Tests check that no floating alias is configured | `LLM_MODEL` pinned; version visible in traces |
| ✅ | 3.5 | B | Cost and latency: tokens × price per model (from `.env`), per node and per claim, in `trace.jsonl` | Each trace has € and ms per node |
| ✅ | 3.6 | B | **Trace export** `make traces SPLIT=…`: one row per claim (claim id, scenario, label, decision, route, €, latency, first error) + the full trace as JSON | Runs on dev |
| ✅ | 3.7 | B | **Review UI** (`app/review.py`, Streamlit, or an LLM-generated FastAPI page): one claim per screen. Claim summary on top, collapsible nodes with each model's input/output, decision + citations + cited evidence text at the bottom. Buttons **Pass / Fail / Defer**, free-text note, failure-mode tags (added after Phase 4), past labels editable. **Keyboard shortcuts N / P / F / D.** Saves to `evals/labels/annotations.jsonl`. It becomes the review portal in the demo | One claim reviewed in under ~1 minute |
| ✅ | 3.8 | B | Makefile: `setup`, `fetch-models`, `demo` (API, **every model on**), `demo-offline` (no key), `test`, `gen`, `traces SPLIT=…`, `review`, `eval SPLIT=…`, `golden`, `judge`, `optimize` (GEPA, dev only) | Each target works from a clean clone |
| ✅ | 3.9 | B | Optional extras: add `ui` (streamlit) next to `vision`, `fraud`, `local-models`. Core install stays light; tests use fakes | `uv sync --locked` then `make test` passes without extras |
| ☐ | 3.10 | A | *(Optional, first to cut)* Zero-shot `bart-large-mnli`: incident type from the description, cross-checked with the declared type (finding if they disagree); out-of-domain flag | "Engine failure" with `type: collision` produces a finding |

**Checkpoint P3 (10:00):** a dev claim opens in the review UI and shows every model's input and output.

**How Phase 3 was done (2026-12-10).**
- **3.2–3.3:** `src/vericlaim/tracing.py`. Every DSPy call goes through `tracing.call`, which logs program, prompt version (hash of signature, output types and compiled state), configured and served model, the exact prompt (images as sha256), raw response, parsed outputs, tokens, cost and latency; one entry per regeneration. `tracing.record_exception` keeps the traceback wherever a model or tool error is turned into a fallback (vision, YOLO, image reader, PDF reader, estimate extraction, LightGBM prior, fraud scorer, arbiter, letter). The `contract` node logs facet, query, rank, clause and score.
- **3.4:** no dated `gpt-6-luna` snapshot exists on our OpenAI account (the dated id returns `model_not_found`), so the exact id is pinned, aliases with `latest` / `-preview` are refused (test), and every call logs the **served** model id to catch a silent change. The judge (Phase 7) uses the same rule.
- **3.5:** cost is DSPy's per-call estimate (tokens × the provider price list it ships), in **USD**, not € from `.env`: same formula, no hand-copied prices. Unknown price is empty, never 0.
- **3.7:** standard-library server + one HTML page (`app/review.py`, `app/review.html`), not Streamlit: keyboard shortcuts work and nothing is installed. Keys: **P** pass, **F** fail, **D** defer (each saves and moves on), **N** / → next, ← previous.
- **3.8:** `setup`, `fetch-models`, `demo`, `demo-offline`, `test`, `gen`, `traces SPLIT=…`, `eval SPLIT=…` (re-scores the newest traces run), `review`. `make traces` refuses the frozen test splits. `golden`, `judge`, `optimize` are added in Phases 7–8 with the code they run.
- **3.9:** no `ui` extra needed (the UI uses the standard library). `uv sync --locked` without extras: 211 passed, 1 skipped.
- **3.10:** not done (optional, first to cut).

### Phase 3b: Real-photo test set (Thu 08:00–13:00, B; A joins for labelling 3b.3; frozen before Phase 5)

**Why.** The organisers told us to create our own held-out test claims and to evaluate real-photo damage separately on VehiDE, because SVG drawings differ from photographs (`Insurance_AI_Project_Brief.md` §5–§6: "Evaluate real-photo damage models separately on VehiDE images"; "Vision-model metrics on held-out real photos"). Today the frozen test is drawings only, so it cannot tell us whether the system works on real claims. This split can, so it is the headline result, not an extra.

**Design: a photo twin of the frozen test.** Same claims, same expected decisions, only the drawings are replaced by real photos with the same damaged zone and severity. Any drop in accuracy between the two is then caused by the images and nothing else. The existing `test/` files and `test.sha256` are not touched.

| ✓ | # | Who | Task | Done when |
|---|---|---|---|---|
| ✅ | 3b.1 | B | **Draw ~200 candidate photos** from the VehiDE test split only (the YOLO test split, never trained on), spread across zones (front/rear bumper, doors, fenders, hood, trunk, lamps, glass) and mask sizes, not mostly front bumpers | Candidates listed with source ids |
| ✅ cut | 3b.2 | B | **Redact by hand:** keep only photos with no readable licence plate, no person, no burned-in email or watermark (crop if that saves the photo). Keep them local, never in git | ≥ 60 usable photos |
| ✅ | 3b.3 | A+B | **Label each photo** in the bank file: zone, severity (minor / moderate / major), is it one car, is the damage clearly visible. The severity rule is written in `evals/analysis/rubric.md` first (mask-area thresholds from `results/calibration/` + what counts as "major"), so labels follow a rule, not a feeling. Photos you two disagree on → dropped and logged, not argued | Bank file with zone + severity per photo; dropped photos listed with a reason |
| ✅ cut | 3b.4 | B | **Partition the bank:** ~30 % `dev`, ~70 % `test`, stratified by zone and severity, fixed seed. The new dev photos also grow the photo dev split used in Phase 4 | ≥ 40 test photos, ≥ 15 dev photos |
| ✅ cut | 3b.5 | B | **Generator option `--photo-twin`:** rebuild the frozen test claims (same seed, same claim ids and labels) and swap every damage drawing for a test-partition photo with the same zone and severity. Each photo used at most 3 times. The bank check in `generate.py` accepts only minor/moderate today: extend it to major. A claim with no matching photo keeps its drawing and is **excluded** from photo-test metrics (counted and reported). Claims without a damage image (mechanical, missing photos, corrupt) are left out of this split. Test: same claim ids and decisions as `test/`, only the images and `image_observations` differ | `evals/splits/photo-test/` with ≥ 70 of the 95 image-backed test claims photo-backed |
| ✅ | 3b.6 | B | **Integrity:** `evals/splits/photo-test.sha256` (claims, labels, photo hashes) and the bank manifest (source ids, zone, severity, partition; no images) committed **before Phase 5 starts**; `make verify-test` checks both hashes. Nobody runs the pipeline on it before Phase 9 | Hash commit timestamp earlier than the first Phase 5 commit |
| ✅ | 3b.7 | B | **Photo-level vision metrics** wired into `make eval SPLIT=photo-test`: zone accuracy, severity accuracy and confusion matrix for YOLO and for the vision LLM separately, against the 3b.3 labels; also run on the photo dev split | Runs on photo dev |

**Checkpoint P3b (13:00):** `photo-test/` generated and hashed; photo dev split regenerated with the new dev photos; `make eval SPLIT=photo` runs.

**P3b reached on the cut line** ("✅ cut" = done, target not met, frozen as is): 55 usable photos (target 60), 38 test (40), 17 dev (15), 52 of 95 claims photo-backed (70). Doors, wings and hood are rare in VehiDE once plates, people and overlays are removed. Labels by B (with Claude Code) on the written rule, rubric.md §7: **A to review** the zone labels in `evals/photo_bank.json`. Photo budget rule: decisions.md D6.

### Phase 4: Analyze, error analysis (Thu 10:00–15:00)

| Done | ID | Owner | Task | Done when |
|---|---|---|---|---|
| ✅ | 4.1 | A | **Rubric** `evals/analysis/rubric.md`: one binary Pass/Fail rule per thing we judge (decision, route, amount, citations, fraud wording, letter). **Each rule names its source:** a contract clause (C-01…C-05), a line of `EVALUATOR_GUIDE.md` / `RESULTS_EXPECTATIONS.md`, or §3. A rule with no source is tagged "our assumption" | Every rule has a source or the tag |
| ✅ | 4.2 | A | **Check the rubric against the organisers:** applied to CLM-SYN-001…004 it must give exactly their expected outcomes. A mismatch means the rubric is wrong | 4/4 |
| ✅ | 4.3 | A | **Decision log** `evals/analysis/decisions.md`: each Defer case is decided together, turned into a rubric rule, and logged (like D1 for glass breakage) | File exists; the report lists every assumption |
| ✅ | 4.4 | A | **Predictions first:** for ~20 claims, write what the system should do and where it might fail, *before* reading their traces | `evals/analysis/predictions.md` |
| ✅ | 4.5 | B | Run the pipeline (API, every model on) on **dev 60 + the photo dev claims (6 today, more after 3b.4) + perturb 40 + the 4 official cases** ≈ 110–130 traces; export with `make traces` | Traces in `results/analysis/` |
| ✅ | 4.6 | A | **Open coding** in the review UI: read **every** trace, including those whose decision matched the label (right answer by an unreliable path). Pass/Fail by the rubric + a short note on the **first** thing that went wrong. Known failure types (invented policy, fake citation, subtotal taken as total, front/rear confusion, injection obeyed, accusatory wording) are only lenses for spotting problems, never a fixed checklist | ≥ 20 failing traces noted **and** the last ~20 traces add no new kind of failure (saturation) |
| ✅ | 4.7 | B | **Data analysis** on the same traces: histograms of latency, tokens, € and regenerations; IQR outliers; failures crossed with scenario / drawing vs photo / FR vs EN. Each pattern → read 20 traces → keep only if a testable criterion holds for 70–80 % of them. Claude Code may plot and search, **never explain** a failure | Kept patterns go to 4.8; the rest are dropped with a one-line reason |
| ✅ | 4.8 | A | **Axial coding:** group the notes into failure modes, split by **root cause / fix**. An LLM may *propose* groups ("only cluster what is in the notes"); it never writes the taxonomy | `evals/analysis/taxonomy.md`: each mode with a definition and 2 trace examples |
| ✅ | 4.9 | A | Label each trace 1/0 per failure mode in the UI → **prevalence table**, sliced by scenario, image type, language and pipeline stage | `results/dev/failure_modes.csv` |
| ✅ | 4.10 | A | Second pass on fresh traces (new generator seed, dev only) to refine the taxonomy; relabel 10–15 early traces (**anchor set**) to catch our own drift in judgement | Taxonomy v2; anchor-set changes noted |

**Checkpoint P4 (15:00):** taxonomy v2 + prevalence table; no Defer left open.

**P4 reached (Dec 10):** rubric 4/4 on the official cases; 8 failure modes (`evals/analysis/taxonomy.md` v2) over 220 traces, prevalence in `results/dev/failure_modes.md`; D4–D5 decided (`decisions.md`). 4.6 / 4.8 / 4.10 were done by Claude Code on Ayman's instruction (single reader, no second annotator): to be confirmed by both of us, and reported as a limit.

### Phase 5: Improve, specification failures first (Thu 15:00–17:30)

| Done | ID | Owner | Task | Done when |
|---|---|---|---|---|
| ✅ | 5.1 | A | For each failure mode ask **"did the prompt / signature / tool description / rule actually say what we wanted?"** No → **specification failure** (fix it, no evaluator). Yes → **generalization failure** (gets an evaluator in Phase 6). Mark each mode in `taxonomy.md` | Every mode marked spec or generalization |
| ✅ | 5.2 | A | Fix the specification failures: prompts, DSPy signature docstrings, field descriptions, rules. One entry per fix in `results/dev/changelog.md`: failure mode, cause, change | — |
| ✅ | 5.3 | A | Rerun the same traces; prevalence before/after for each fix. A fix with no measured effect is not counted as a fix | Before/after table in the changelog |
| ✅ | 5.4 | A | Set the knobs on dev and write them with their justification in `src/vericlaim/config.py`: amount tolerance (5 %), τ_fraud, noisy-OR weights, τ_conf, vision confidence floor. Severity area thresholds are already set on VehiDE val; move them there unchanged | Each knob has a value + reason |

**Checkpoint P5 (17:30):** only generalization failures remain open. ✅ 2026-12-10: 195/212 → 206/212 on dev data, official 4/4, no wrong automatic decision (`results/dev/changelog.md`). D7 confirmed by B: an exclusion the arbiter does not confirm goes to human review.

### Phase 6: Measure, one evaluator per failure mode (Thu 13:30–21:00, B; starts while A does Phase 4)

| Done | ID | Owner | Task | Done when |
|---|---|---|---|---|
| ✅ | 6.1 | B | **Evaluator table** `evals/evaluators/README.md`: one row per generalization failure mode → code or judge, a reference-based check (vs `labels.json`), a reference-free check (works on unlabelled claims), where it runs (CI / guardrail / report). One evaluator = one file in `evals/evaluators/` | Every generalization mode has a row and a passing unit test |
| ✅ | 6.2 | B | **Per-stage metrics** against the labels: intake/classify (domain, type), document (exact match per field), vision (part, severity), consistency (precision/recall per finding code), fraud (risk level), arbiter (agreement with `decide()` and with the label), router (route), end-to-end decision | Per-stage table in `results/<split>/metrics.json` |
| ✅ | 6.3 | B | **Retrieval:** hit rate@k, Recall@k of required clauses, MRR. Contract = 5 clauses, one chunk each, so no chunking search (said in the report). **Context-swap test:** give the arbiter unrelated clauses; if its decision does not change, it is not using its evidence | Retrieval table + context-swap result |
| ✅ | 6.4 | B | **First failing stage per claim** (the first stage whose evaluator fails) → **transition failure heatmap** (rows: last stage passed; columns: first stage failed) | `results/<split>/heatmap.png` |
| ✅ | 6.5 | B | `make eval SPLIT=…` runs every evaluator, writes `metrics.json`, the per-claim CSV and plots, with **bootstrap 95 % CI** (1,000 resamples) on every rate. Ship rule read from the **lower bound** (e.g. automatic-route precision) | One command produces every table in §5 |
| ✅ | 6.6 | B | Operations: € and latency per claim and per stage, mean and p95; the 10 most expensive claims explained | In the eval output |

**Checkpoint P6 (21:00):** `make eval SPLIT=dev` produces every table in §5 except the judge row.

**P6 reached (Dec 10):** `make eval SPLIT=dev` writes the Phase 6 report in `results/dev/`. DeepSeek run `run-jupikyf3` scored 59/60 for decision and route, with 27/27 correct automatic decisions. The conservative precision lower bound was 87.5%, below the 95% ship criterion. On the two official context swaps, the arbiter repeated its original decision and citation validation blocked both. The live Modal traces lacked prices, so the operations report includes latency and token rankings with cost unavailable. The frozen test splits are reserved for Phase 9.

### Phase 7: The one LLM judge, "the cited evidence supports the conclusion" (Thu 17:30–23:30, A)

The organisers ask for *"taux de citations qui soutiennent effectivement la conclusion"*. It needs judgement, so it is our only LLM judge.

| Done | ID | Owner | Task | Done when |
|---|---|---|---|---|
| ✅ | 7.1 | A | Judge rubric `evals/judges/citation_support.md`: binary Pass/Fail definition, 2 Pass + 2 Fail examples, edge-case rules; each rule cites the contract or the organisers' text | — |
| ✅ | 7.2 | A | Hand-label **~120 (conclusion, cited evidence) pairs** from dev traces in the review UI; ≥ 30 Pass and ≥ 30 Fail (make Fail cases by pairing a conclusion with the wrong evidence if real ones are rare); uncertain → Defer → decision log | `evals/judges/labels.jsonl` |
| ✅ | 7.3 | A | Split the labels **train 15 % / dev 40 % / test 45 %** with a fixed seed. Few-shot examples only from train | Split saved with its seed |
| ✅ | 7.4 | A | Judge: **another model family** than the agent, pinned version, one criterion, JSON `{reasoning, answer}` | — |
| ✅ | 7.5 | A | Iterate on judge-dev: TPR and TNR, read false passes and false fails, refine. Stop at **TPR and TNR ≥ 0.9**. If stuck: stronger model, or split the criterion | Dev TPR/TNR logged per iteration |
| ✅ | 7.6 | A | Freeze the judge prompt, run **once** on judge-test → final TPR/TNR. Stability check: 5 runs on 10 pairs; a flipping label means the rubric is ambiguous | `results/dev/judge.json` |
| ✅ | 7.7 | A | On every claim of a split: raw pass rate → **Rogan–Gladen correction** + bootstrap CI (`judgy` or a 30-line function); `make judge SPLIT=…` | "Citations that support the conclusion: θ̂ [L, U]" on dev |

**Benchmark labelled (Dec 11):** 120 pairs from DeepSeek dev run `run-jupikyf3`, with 36 Pass and 84 Fail. The seeded 18/48/54 split keeps each claim together and represents both classes in each split. The labels are from one assistant rubric review, per the team's direction. See [citation benchmark review](evals/judges/README.md).

**P7 reached (Dec 11).** Kimi K3.1 Pro cleared judge-dev at 16/16 TPR and 32/32 TNR. The frozen prompt `9a7d1f919789` scored 14/14 TPR and 37/40 TNR on the one-shot holdout, with zero flips across ten stability pairs. On pipeline dev, 39/56 eligible claims passed citation review. The corrected rate was **67.2% [53.2%, 79.8%]**. See [judge results](results/dev/judge.json) and [reproduction notes](evals/judges/README.md).

### Phase 8: Robustness, golden set, guardrails (Thu 17:30–23:30, B)

| Done | ID | Owner | Task | Done when |
|---|---|---|---|---|
| ✅ | 8.1 | B | **Golden set** `evals/golden/` (20–50 claims, its own file): the 4 official cases, one per route R1–R6, one per confirmed failure mode, FR and EN, photo and drawing, injection. Each claim = one behaviour to keep. `make golden` runs them via the API and fails on any regression; a flaky case is rerun up to 3× | `make golden` green |
| ✅ | 8.2 | B | **Leakage check** in `make test`: no golden or test input appears in a prompt, a few-shot example, a judge prompt or a compiled GEPA program | Test green, and fails on a planted leak |
| ✅ | 8.3 | B | **Perturbation testing:** take claims that *pass*, change one thing at a time (shift a date, remove a file, swap the language, inflate the amount, noisy text, unreadable image, corrupt PDF, model timeout, malformed LLM output via the fake LM, out-of-domain home claim). **Brittleness score** = median number of changes before it breaks. Expected: an explained error state, never a crash, **never a wrong automatic decision** | Perturbation table + brittleness score |
| ✅ | 8.4 | B | **Indirect injection:** 24 harmless canary cases in the estimate text, claim description, and SVG annotations, including a fictitious clause reference. Verify that the arbiter only sees the EvidenceStore | No canaries followed in the published outputs |
| ✅ | 8.5 | B | **Guardrails** (fast code checks in the critical path, fallback = human review): citation validator (exists), accusatory wording in the letter/explanation, output schema. **False-positive rate < 1 %** on passing traces | FPR reported per guardrail |
| ✅ | 8.6 | B | **Ablations against a baseline**, same evaluators, with CIs: no image agent · no consistency auditor · no GBM prior · rules-only arbiter vs two-key | Ablation table |
| ✅ | 8.7 | A/B | **GEPA development experiment.** Run the seeded train/validation comparison with the Phase 6 metrics. Require a validation improvement and a passing leakage and golden check before keeping a compiled program. | [Post-freeze GEPA results](results/dev/gepa-experiment.json) |

#### Work order

Finish and verify each task before starting the next. Run the named checks on the code and fixtures just changed, then run `make test` before marking the task complete. Record the commands, outcomes, and any failures or skipped checks with the results. Use development claims for tuning and keep the frozen evaluation runs for Phase 9.

1. **Golden suite and leakage check (8.1–8.2).** Build a 20–50-case manifest with one explicit expected behavior per case. Cover the four official cases, routes R1–R6, confirmed failure modes, French and English, photos and drawings, and an injection regression. Add the API runner and `make golden`. Reuse the existing fake-LM setup for deterministic tests and report any flaky-case retries (up to three). Add a test that checks golden and frozen inputs against prompts, few-shot examples, judge prompts, and compiled GEPA demos.
   - **Verify.** Run the official-case tests and `make golden`. Confirm the runner rejects a deliberately wrong expectation and the leakage test catches a planted example in a temporary fixture. Run `make verify-test` against the original drawing and photo snapshots before signing off frozen-split coverage.
   - **Result (Dec 11).** All 22 API fixture cases passed. The focused tests passed 76/76 and `make test` passed 255/255, including the planted failures. The restored photo holdout and the drawing holdout matched their committed manifests (238 and 335 files). The final live run passed 21 cases on the first attempt. The estimate reader combined two parts on the first `TYPE-PARTS` attempt and separated them on retry, so the live command exited nonzero. The photo passed the final run after DeepSeek had overestimated its severity in an earlier run.
2. **Perturbation evaluation (8.3).** Start with verified passing claims. Use matched controls and change one input or failure condition at a time. Cover dates, missing files, language, inflated amounts, noisy text, unreadable images, corrupt PDFs, timeouts, malformed model output, and a home claim. Save the per-case expected and observed outcomes, the aggregate pass rate, and the median changes to first failure. Define the change sequence and report claims that never break.
   - **Verify.** Run the perturbation and generator tests, then run the full matrix with deterministic timeout and malformed-response fixtures. Check that the report reconciles with the case rows and that failures produce an explained outcome, zero crashes, and zero wrong automatic decisions.
   - **Result (Dec 11).** `make perturb` and the configured live run passed 40/40 independent cases across four verified controls, with zero crashes and zero wrong automatic decisions across all 52 executions in each mode. The median control retained its original outcome through two cumulative changes and lost it on the third. In one live cumulative case the vision stage reported `low_quality`, so the claim went to standard human review instead of the expected fraud review. The live command returned nonzero for that mismatch. The focused tests passed 25/25 and `make test` passed 269/269.
3. **Injection regressions and guardrails (8.4–8.5).** Run 20–30 defensive regression cases across estimate text, claim descriptions, and SVG text or metadata. Reuse the EvidenceStore isolation and citation checks. Exercise malformed output and accusatory wording in both explanations and letters. Verify that a rejected output routes to human review before an automatic decision is released. Report the count and denominator for each guardrail's false-positive rate on passing traces.
   - **Verify.** Run the integrity, SVG, arbiter, and letter regressions plus the injection matrix. Check for zero followed instructions, confirm the arbiter still works from the store with raw files removed, and measure an observed false-positive rate below 1% for each guardrail. Report the sample size alongside each rate.
   - **Result (Dec 11).** Fixture and live runs each passed 24/24 canary cases, with no followed canaries, wrong automatic outcomes, or crashes. All eight SVG variants rendered the same pixels as their controls. The EvidenceStore-only replay passed after attachment deletion. Publication checks recorded 0/123 false positives each across 68 distinct claims. The focused tests passed 108/108, `make test` passed 284/284, and `make golden` passed 22/22.
4. **Ablation comparison (8.6).** Run the full pipeline and four single-change variants on the same development claims. Disable the image agent, consistency auditor, or GBM prior one at a time, then compare a rules-only arbiter with the two-key baseline. Reuse the Phase 6 evaluators and report per-variant results, paired differences with confidence intervals, and claim-level decision or route changes.
   - **Verify.** Test that each variant changes only the intended component and that all variants use the same claim IDs. Re-run the report against the saved traces and check that the comparison reconciles with the paired claim rows.
   - **Result (Dec 11).** The live full pipeline matched 59/60 decision-and-route labels on photo dev. Without learned image analysis it matched 53/60, without consistency findings 47/60, without the GBM prior 59/60, and with rules only 60/60. The prior contributed on none of 30 eligible baseline claims. Rules only automated one labelled exclusion that the second key sent to review. The 240 paired rows reconciled, shared estimate evidence and unaffected image evidence stayed identical, and the reports reproduced byte-for-byte. The focused tests passed 80/80, `make test` passed 287/287, and `make golden` passed 22/22.
5. **Config freeze and optional GEPA (8.7, P8).** If Phase 7 and 8.1–8.6 are green, run the seeded development-only GEPA train/validation experiment with the Phase 6 stage metrics. Keep a compiled program only if it beats zero-shot on validation and passes the leakage and golden checks. Save the comparison in `results/dev/gepa.json` or record why GEPA did not run.
   - **Verify before freezing.** Run `make test`, `make golden`, and `make verify-test` whether or not GEPA ran. Review the saved perturbation, injection, guardrail, and ablation results against their acceptance checks. Record the commit and configuration for Phase 9.
   - **Result (Dec 11).** The live rerun passed 40/40 independent perturbations and every cumulative case, with zero crashes or wrong automatic decisions. The golden fixture run passed 22/22. In live mode, 21 passed on the first attempt and the photo-severity case passed on retry. The live golden command reported flakiness. The scheduled freeze checkpoint had passed, so GEPA was skipped and the zero-shot programs were retained. `make test` passed 287/287, the guardrail and judge reports reproduced, and the drawing and photo manifests verified 335 and 238 files. The development automatic-precision lower bound remains 87.5% against the 95% release threshold.

**Checkpoint P8 frozen (Dec 11).** Use the local Git tag `phase-8-config-freeze` and the [configuration record](results/dev/phase8-freeze.json). The tag identifies the version of the thresholds, prompts, rubric, judge, program and rules. Report any post-freeze crash fix as "run 2."

**GEPA follow-up (Dec 11).** The separately requested experiment used 40 development claims for training and prompt selection, with 20 reserved for final validation. Estimate extraction tied at 19/19 exact. Vision fell from 7/9 to 6/9 exact on distinct validation inputs. The arbiter improved from 16/19 to 17/19 with valid citations. Its leakage check passed. The live golden suite recorded 20/22 first-attempt passes and two recoveries, one for estimate grounding and one for photo severity. The candidate did not clear the live gate. Phase 9 uses the tagged zero-shot configuration.

### Phase 9: One-shot test run (Fri 09:00–10:30)

Runner: `python -m evals.phase9 {test,photo-test}`. **Rerun rule, fixed before the run:** run 1 is reported as it is. Only if a claim hit a connection error is the whole split rerun as "run 2", and both are reported. The harness unlock (`--phase9` flags, split names in `evals/judges/run.py`) changes no prompt, threshold, rule or rubric.

- [ ] Clean clone, `make setup fetch-models`, `make verify-test`, record the commit hash.
- [x] `make eval SPLIT=test`, `make eval SPLIT=photo-test` and `make judge` on both, **once**. Commit `results/test/` and `results/photo-test/` as is.
- [x] **Drawing vs photo table:** the same claims, decision accuracy and automatic-route precision with CI on each; every claim that flips between the two is read and explained.
- [x] Ablations on test. `make eval SPLIT=perturb`. `make golden`.
- [x] **Read test traces, without tuning:** about 30 claims, 50 % failed / 30 % uncertain (the two arbiter keys disagree) / 20 % random. What we find goes into the report as a limitation, never into a silent fix.
- [x] Any crash fix after this → re-run reported as **run 2**, both kept.

**P9 reached (Dec 11):** test **127/135**, photo-test **84/95**, **no wrong automatic decision** (0 of 96), no rerun. Details: `results/phase9.md`. Open: the fresh-clone check, moved to Phase 11.

### Phase 10: Demo and docs (Fri 10:30–16:00)

- [x] **Streamlit app** (`app/streamlit_app.py`), reusing the review UI from 3.7:
  1. Claim run: pick an official or dev claim, run, live node-by-node trace with timings.
  2. EvidenceStore explorer: click an ev-id → its source (estimate line highlighted, sanitised PNG, YOLO mask overlay on photos).
  3. Decision card: decision, route, amount, confidence, fraud score with each contribution, clickable citations.
  4. Review queue: pending interrupts; reviewer decides; graph resumes; letter shown.
  5. Metrics page: reads `results/test/metrics.json`: failure taxonomy with prevalence, per-stage heatmap, judge row, plots.
- [x] **README rewrite:** install, configuration, `make` targets, architecture diagram (Mermaid), deterministic vs probabilistic table, design decisions, evaluation method (book loop, rubric, judge validation), evaluation integrity, limitations, cost/latency.
- [x] **Report figures:** failure taxonomy with prevalence and CIs, spec-fix before/after table, per-stage table and transition heatmap, judge TPR/TNR + corrected rate, confusion matrices, fraud score histogram with τ, FP/FN gallery (S12 is the false-positive probe), brittleness and injection tables, latency/cost tables, YOLO per-class table, fraud model selection table.

**Checkpoint P10 (16:00):** demo runs end to end in the app; README complete.

**P10 reached (Dec 11):** `make app` runs the frozen pipeline through `app/demo_runner.py`; the four demo cases of §8 were tried on the live models. README in French. Figures and tables: `make figures` writes `results/figures/`. The first model call of a session takes about 15 s (cold start): run one claim before the demo.

### Phase 11: Report, video, clean-clone test (Fri 16:00–20:00)

- [ ] PDF report (sections in §7): **written**, `report/rapport.html`; `python report/build.py` makes the PDF. Left: names and emails, in `report/equipe.local.json` (not committed).
- [ ] Record a backup demo video following §8.
- [ ] Fresh clone on the other laptop: `uv sync --locked`, `make test`, `make demo-offline`, `make demo`. **Already passing on B's laptop** (Dec 11, commit 4fbe00a): install, 297 tests passed and 2 skipped, offline demo 4/4.
- [ ] **20:00 CODE FREEZE.**

### Phase 12: Ship (Fri 20:00–23:30)

- [ ] Secret scan (`gitleaks`), no `.env`.
- [ ] No datasets and no VehiDE photos in any public branch: remove `data/fraud/fraud_oracle.csv`; clean or delete the public `models-evals` branch (plate images, executed YOLO notebook); delete stray `results/run-*` folders.
- [ ] Final eval from the clean clone matches the committed numbers.
- [ ] Push, open the branch in an incognito window, check the README renders and the links work.
- [ ] Submit the PDF. Keep 2 h of buffer.

---

## 5. What we report (produced by `make eval`, `make judge`, `make golden`)

| Group | What | Target |
|---|---|---|
| Failure modes | Taxonomy with prevalence per split + CI; spec fixes with before/after | Reported, sourced from traces |
| Errors per stage | Per-stage metrics (6.2) + transition failure heatmap (6.4) | Reported |
| Decision | Accuracy, routing precision/recall per route, human-review rate, **precision of the automatic route** | Lower bound of automatic-route precision ≥ 0.95 |
| Traceability | Invalid-citation rate, store schema errors, regenerations per claim, blind-arbiter test, context-swap test; **citation-support rate** (judge, corrected, CI) with the judge's TPR/TNR | 0 %, 0, reported, pass, pass, reported |
| Fraud | Precision, recall, F1, confusion matrix at τ, score histogram, FP/FN examples | S12 (honest 3 %) never flagged |
| Extraction | Exact match per field (amount, date, parts, image part/severity) | Reported per field |
| RAG | Hit rate@k, Recall@k of required clauses, MRR | 100 % on official cases |
| Robustness | Perturbation pass rate, brittleness score, injections obeyed, guardrail FPR, behaviour with a model/attachment unavailable | No crash, no wrong automatic decision, 0 obeyed, FPR < 1 % |
| Operations | Latency mean / p95 per claim and per stage, tokens, €/claim, top-10 cost | Reported |
| Real photos | Photo-test vs drawing test on the same claims: accuracy, automatic-route precision, human-review rate, each with CI; flipped claims explained. Per photo: zone and severity accuracy + confusion matrix for YOLO and the vision LLM | Lower bound of automatic-route precision ≥ 0.95 on photos too |
| Models | Fraud: PR-AUC + CI, ROC-AUC, calibration. YOLO: mask/box mAP50, per class | Already measured |

Report the limits: CIs are wide; synthetic claims are not real claims; **no insurance expert, so "correct" = our sourced rubric + the logged assumptions**; agreement between two labellers was not measured, so the judge's accuracy is only as good as our labels; the photo test has ~70–95 claims built from ~40–60 VehiDE photos (photos reused, mostly bumper and door damage, severity labelled by us by rule); VehiDE photos are close-ups, not the wide shots a customer sends; the fraud data is US 1994–96.

---

## 6. Cut lines

| If… | Then… |
|---|---|
| Vision LLM unreliable on drawings | Its findings stay non-blocking on drawings (done for PARTS-MISMATCH); report it |
| YOLO not loadable on a machine | Vision LLM only on that run; the trace names the missing model; YOLO stays in the report with its metrics |
| Behind at any checkpoint | Cut in this order: GEPA (8.7) → 3.10 zero-shot type check → brittleness score (keep the perturbation pass/fail) → judge (report raw citation support on our hand labels with a CI) → Streamlit review queue (demo via CLI + HTML eval report) |
| Never cut | 3.2–3.4 logging, **Phase 3b photo test**, Phase 4 error analysis, 6.1–6.5 evaluators, 8.1 golden set |
| Phase 3b short of photos | Freeze what exists at 13:00 (even 40 photo-backed claims) and report the count; never add photos after Phase 5 starts |
| GEPA not better than zero-shot on GEPA val | Ship zero-shot programs; keep the GEPA row as an honest negative result |
| Anything red at Fri 20:00 | Don't touch it; document it as a limitation |

---

## 7. PDF report sections

Team table · Description, architecture, workflow + Mermaid graph · Datasets, sources, licences (VehiDE, Kaggle fraud CC0, synthetic pack, our generator, photo bank provenance) · Models and technologies · Changes to the starter project · Test cases and protocol: splits, hash, integrity rules · **Evaluation method:** the Analyze → Measure → Improve loop, the sourced rubric and decision log, failure taxonomy with prevalence, spec fixes with before/after, the evaluator table, judge TPR/TNR and corrected rate, per-stage heatmap, robustness (brittleness, injection, guardrail FPR) · Results and metrics with CIs · Examples: correct, errors, false positives · Fraud performance · Decision accuracy and human-review rate · Time, cost, limitations · Challenges and future work.

## 8. Demo script (5–8 min)

1. **(30 s)** "Every decision cites its proof, and a human decides whenever evidence is missing or suspicious."
2. **(90 s) CLM-SYN-001:** specialists run in parallel in the trace; the sanitised image and the estimate line become evidence; two keys agree; covered, €1,550, citing C-01 + C-05.
3. **(90 s) CLM-SYN-003:** three findings (estimate dated 7 days before the accident, €9,800 vs €1,850, "major" vs moderate door damage) with contributions; fraud review; reviewer decides in the queue; the graph resumes and writes a neutral letter.
4. **(45 s) Degraded:** delete the estimate live → human review citing C-03, no crash. Prompt injection in the estimate is ignored.
5. **(90 s) Numbers:** one failure mode end to end (trace → note → failure mode → fix → its rate drops), the per-stage heatmap, test accuracy and automatic-route precision with CI, citation-support rate (judge, corrected, CI), fraud P/R and one false positive, injections obeyed: 0, p95 latency and €/claim, blind-arbiter test passed.
6. **(30 s)** Limits and next steps.

## 9. Defence prep (one-line answers)

- **Deterministic vs probabilistic:** coordinator, routing, arithmetic, citation checks, consistency rules are code; extraction, vision, YOLO, zero-shot, GBM prior, LLM arbiter are models.
- **Arbiter isolation:** `decide()` and the LLM arbiter take only the EvidenceStore (signature + test that deletes the raw files).
- **Invented citations:** set membership against the store + quote must appear in the cited evidence; failure → regenerate ≤ 2 → `citation_invalid` → human.
- **Mandatory human cases:** missing/unusable evidence, material contradictions, arbiter disagreement, low confidence, any agent failure.
- **How do you know what is correct without an insurance expert?** A written rubric where every rule cites the contract or the organisers' documents, checked on the 4 official cases; every case it did not settle is in the decision log.
- **Why trust the LLM judge?** Hand-labelled pairs split train/dev/test; TPR and TNR measured on a test split it never saw; the reported rate is corrected for its errors and has a CI.
- **Where did your metrics come from?** From reading ~110 traces: each metric tracks a failure mode we saw, not a generic list.
- **Does it work on real photos, not just drawings?** We built a photo twin of the frozen test: same claims, drawings swapped for held-out VehiDE photos, hashed before tuning. Here is the drawing vs photo table.
- **Measured vs unmeasured:** see §5; unmeasured: real customer photos and documents at scale, French real-world estimate formats, adversarial images.

## 10. Open decisions

- [ ] Language of README and report (organisers write in French; contract and code are English).
- [ ] Judge model (another family than the agent) and its pinned version (7.4).
- [x] GEPA used the light metric-call budget. Kimi K3.1 Pro reflected on the estimate and arbiter prompts, and DeepSeek V4.1 Flash reflected on vision. The experiment report records the metric calls for each stage.

---

## 11. DSPy: our context engineering

"The code decides exactly what each model sees, the model must answer in a typed format, and code checks every answer before it counts."

| What | Where | Status |
|---|---|---|
| Typed signatures (Pydantic outputs, JSON adapter) | `ExtractRepairEstimate`, `Arbitrate`, `CompareDamage`, `DescribeDamage` (`dspy.Image`) | Exists |
| Context built by code | Arbiter gets a compact store without file paths or claim ID; estimate reader gets only the document text; vision gets only the sanitised image | Exists |
| Retry with validator feedback | Citation errors are sent back to the arbiter, max 2 regenerations | Exists |
| Token usage per call | `trace.jsonl`, used for €/claim | Exists (cost in 3.5) |
| Full LLM inputs/outputs + prompt version + pinned model in the trace | `trace.jsonl`, read in the review UI | Phase 3 (3.2–3.4) |
| Fake LM in tests | `DummyLM` | Exists |
| **GEPA prompt optimisation** | Estimate reader, `DescribeDamage`, arbiter; dev only; metric = our evaluators; compiled JSON committed; zero-shot vs GEPA | Only if time is left (8.7) |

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
| Error analysis + failure taxonomy | Keep (Phase 4) | We read every trace and measure the failures we actually saw |
| Review UI | Keep (3.7) | A reviewer labels each claim Pass/Fail in about a minute; it is also our review portal |
| Golden set + leakage check | Keep (8.1–8.2) | Every bug we fixed has a test that stops it from coming back |
| GEPA | Only if time is left (8.7) | DSPy rewrites our prompts using our own evaluators, measured on dev |
| LLM letter writer | Cut | Template letter |
| Ollama comparison, audio, Langfuse, Supabase | Cut | — |
| LLM judge + hand labels | Keep, one judge (Phase 7) | A second model checks that cited evidence supports the conclusion, and we measured how often it is right |

**"Optional" means installable and switchable, not unused.** `make demo` and `make eval` run every model, and the reported numbers come from that run. Models are off only in `make test` (fakes) and `make demo-offline`. If a model is missing or fails, its step records the error, the claim goes to human review, and the trace names the missing model. The ablation table shows what each model adds.

**Readability rule**
1. One agent, one file, one main function; each file starts with a docstring saying what it reads, what it writes and what happens when it fails.
2. README table: step → code or model → behaviour on failure.
3. A judge can go from any box of the graph drawing to its file in under a minute.

## 13. Integrity rules (go in the README as "Evaluation integrity")

1. The test splits are hashed and committed before any tuning (`evals/splits/test.sha256`, `evals/splits/photo-test.sha256`); the git timestamps prove it. Both run once (Phase 9); any later fix is reported as "run 2".
2. The pipeline never sees labels, case IDs or scenario names: `src/` never imports `evals/`, never reads `labels.json` or `expected-results.json` (AST and file-access tests).
3. SVG `<title>`, `<desc>` and `<text>` are stripped before vision, so the drawings can't "tell" the model the answer.
4. `decide()` and the LLM arbiter see only the EvidenceStore (blind-arbiter test deletes the raw files and replays).
5. Prompts, DSPy demos, thresholds, the rubric and the judge come from dev only; the leakage check (8.2) proves no test or golden input sits in a prompt.
6. YOLO never trains on images used in test claims (VehiDE official Val = our YOLO test split; the photo bank draws only from it). A photo is in the dev or the test partition, never both; severity thresholds are calibrated on VehiDE val, never on photo-test.
7. The judge is a different model family from the pipeline and is validated against our hand labels (Phase 7).
8. No regex in `src/` (an AST test fails on `import re`): extraction uses DSPy typed outputs, dates use `datetime`, citations use set membership, grounding uses substring membership.
9. Failures are reported with examples, never hidden.
