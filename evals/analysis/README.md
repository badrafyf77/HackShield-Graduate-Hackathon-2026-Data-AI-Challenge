# Phase 4 handover (Dec 10)

> **Newer handover:** [Phases 3b and 5](HANDOVER_PHASE5.md). Start there. Sections 2, 4 and 5 below describe the state before Phase 5.

Phase 4 (4.1 to 4.10) is done and pushed on `BRANCH_Neural-Nexus`. Ayman ran it with Claude Code. **Continue from
task 3b.1** (real-photo test set). It must be frozen before Phase 5 starts.

## 1. The LLM changed: DeepSeek on Modal

The pipeline now runs on **DeepSeek V4.1 Flash**, self-hosted on Ayman's Modal endpoint, instead of OpenAI.

- **`.env`:**
  - `LLM_MODEL=openai/deepseek-ai/DeepSeek-V4.1-Flash-1017`
  - `LLM_API_BASE=<endpoint>/v1`
  - `MODAL_PROXY_KEY` and `MODAL_PROXY_SECRET`: the Modal proxy token pair, which `cli.py` turns into the API key
- **Install:** `uv sync --extra fraud --extra selfhosted --extra vision`. The new `selfhosted` extra installs
  LiteLLM, which is needed to turn the model's "thinking" off. With thinking on, it spent all its tokens and returned
  empty answers.
- **Run:** same commands as before, with `--mode api --llm-agents`. The official cases give **4/4**.
- **Without `LLM_API_BASE`:** the old OpenAI path is unchanged.

## 2. Results

| Split | Decision + route correct | Auto-route precision |
|---|---|---|
| Official | 4/4 | – |
| dev | 55/60 | 25/25 |
| photo dev | 55/60 | 24/24 |
| perturb (fixtures rerun with the fake backend) | 38/40 | – |
| fresh seed dev (4.10) | 55/60 | 24/24 |

No claim was wrongly auto-paid. **Every wrong decision has one cause**, failure mode `estimate-quote-not-verbatim`:

- The estimate writes amounts with a no-break space, as in "4 053,00 €".
- DeepSeek copies the quote with a normal space.
- The grounding check rejects it, so the claim goes to human review instead of automatic or fraud review.

## 3. Files, in plan order

| Task | File | What it is |
|---|---|---|
| 4.1 | `rubric.md` + `../rubric.py` | Pass/fail rules, each with its source. `python evals/rubric.py RUN_DIR LABELS` scores a run |
| 4.2 | (same) | The rubric gives 4/4 on CLM-SYN-001…004 and catches a known wrong run |
| 4.3 | `decisions.md` | D1–D3 (ours from Dec 9) + **D4, D5: please review** |
| 4.4 | `predictions.md` | 18 claims predicted before reading their traces |
| 4.5 | `../run_fixtures.py` | Runs the timeout / malformed-output perturbations with their fake backend (8/8 pass) |
| 4.6 | `../labels/annotations.jsonl` | One note per trace on the first thing that went wrong. Open it with `python app/review.py` |
| 4.7 | `patterns.md` + `../trace_stats.py` | Histograms, outliers, crosstabs in `results/analysis/`. 3 patterns kept, 6 dropped |
| 4.8 | `taxonomy.md` | **8 failure modes**, each with a definition and 2 example traces |
| 4.9 | `../prevalence.py` | Prevalence table: `results/dev/failure_modes.md` (and `.csv`) |
| 4.10 | `taxonomy.md` (end) | Second pass: 60 fresh claims (`generate.py dev --dev-seed 41010`), no new mode; anchor set fixed one tagging error (v2) |

## 4. The 8 failure modes

| Mode | Share of 220 traces | Changes the outcome? |
|---|---|---|
| `arbiter-concludes-against-rules`: arbiter says covered/not_covered when the rules say review | 55 % | No: the rules key overrules it |
| `vision-wrong-part`: left/right or front/rear swapped, wrong zone | 24 % | No |
| `estimate-quote-not-verbatim`: the no-break space problem above | 15 % | **Yes: all wrong decisions** |
| `arbiter-citations-invalid`: the arbiter needs regenerations or fails validation | 15 % | No |
| `exclusion-without-second-key`: not_covered automated while the arbiter disagreed | 9 % | No, but see below |
| `arbiter-on-rejected-claim`: the arbiter still runs after intake rejected the claim | 7 % | No (costs ~4 s) |
| `vision-wrong-severity`: minor ↔ moderate | 6 % | No |
| `type-parts-missed`: no TYPE-PARTS finding on a mechanical claim with body parts | 1 % | No |

## 5. What needs you

1. **Review D4 and D5** in `decisions.md`. They were decided from the written sources, without you.
   - **D4:** claims rejected at intake (R1) don't need a citation.
   - **D5:** the fixture perturbations must run with the fake backend.
2. **Confirm or correct the taxonomy.** The plan wanted two readers; this was one, Claude Code, which is why the
   report will list it as a limit. In `python app/review.py`, spot-check some labels, mainly the arbiter modes, and
   change any tags you disagree with. The newest label wins. Then rerun `python evals/prevalence.py`.
3. **A spec question for Phase 5.1:** `exclusion-without-second-key`. The code automates R3 exclusions even when the
   arbiter disagrees (`graph.py`, `arbitrate`). Plan §1 says both keys must agree **to automate**. Either the code
   or the plan has to change.
4. **Phase 5 order:** fix `estimate-quote-not-verbatim` first. It is the only mode that changes decisions. Then the
   arbiter modes (specification failures?).
