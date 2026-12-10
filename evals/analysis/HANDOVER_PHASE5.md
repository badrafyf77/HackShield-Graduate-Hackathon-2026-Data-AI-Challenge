# Handover for afyf: Phases 3b and 5 (Dec 10)

Phases 3b and 5 are done and pushed on `BRANCH_Neural-Nexus`. This follows the [Phase 4 handover](README.md).

**Next for you: Phase 7, the citation judge (7.1 to 7.7).** Nothing blocks it. Ayman takes Phases 6 and 8. The config
freeze is tonight at 23:30, and the one-shot test run is Friday 09:00.

**Behaviour change in your code:** a refusal the arbiter does not confirm now goes to a person (section 2, D7).

## 1. Results after Phase 5

| Set | Correct before | Correct after | Wrong automatic decisions |
|---|---|---|---|
| Official cases | 4/4 | 4/4 | 0 |
| dev | 55/60 | 59/60 | 0 |
| photo dev (old 13-photo bank) | 55/60 | 58/60 | 0 |
| seed 2 | 55/60 | 57/60 | 0 |
| perturb, real model | 30/32 | 32/32 | 0 |
| perturb, fake backend | 8/8 | 8/8 | 0 |

- "Correct" means decision + route. All 219 tests pass.
- All 6 remaining misses are the same case: S04 (liability-only policy), sent to a person by D7.
- It is one run per set and the model varies, so ignore differences of one or two claims.

Full before/after table: [changelog](../../results/dev/changelog.md).

## 2. What changed in the code

| File | Change | Why |
|---|---|---|
| `agents/document.py` | Quotes are compared after normalising whitespace. A changed word still fails | The no-break space in "4 053,00 €" made us reject 34 correct estimates |
| `agents/document.py` | `ExtractRepairEstimate` names every part label | The model skipped `Damage location:` |
| `agents/arbiter.py` | `Arbitrate` says which decision to return, in order | It only said which clause to cite. Contradictions with the rules fell from 115 to 24 claims |
| `graph.py` | The arbiter is skipped when intake rejected the claim (R1) | There is nothing to judge |
| `graph.py` | **D7:** an unconfirmed exclusion goes to human review | PLAN_V2 §1: both keys must agree to automate |
| `config.py` (new) | All decision thresholds, each with its reason. **No value changed** | Task 5.4. Change thresholds here only |
| `agents/image_input.py` | Image evidence keeps `vision_severity` next to the YOLO severity | To score the vision model separately on photos |

**About D7:** it replaces your Phase 3.1 choice to let R3 refuse alone. Ayman confirmed it.

- **Cost:** 6 of 212 dev claims, all correct refusals, now go to a person. It caught no wrong refusal on dev.
- **Your test changed:** in `test_consistency_v2.py` it is now
  `test_arbiter_disagreement_on_an_exclusion_sends_the_claim_to_review`.
- If you disagree, tell Ayman before the freeze.

## 3. What is left to fix

Only generalization failures remain. Each gets an evaluator in Phase 6 (Ayman):

| Mode | What still happens |
|---|---|
| `arbiter-concludes-against-rules` | 24 of 212 claims. 16 have a missing image or estimate, 6 are S04, 2 are S02 (glass). In 22 of them the arbiter says `covered`. Nothing was paid: the rules key blocks it |
| `arbiter-citations-invalid` | Some claims need a second attempt |
| `vision-wrong-part` | Below 0.70 confidence the model is right on only 45 % of drawings, against 82 % above |
| `vision-wrong-severity` | Minor and moderate get mixed up |

## 4. Phase 3b: the real-photo test

- **Frozen** as `evals/splits/photo-test.sha256` before any Phase 5 change.
- **Smaller than planned:** 55 photos (17 dev, 38 test), and 52 of the 95 damage claims have photos. The targets were 60 and 70.
- **Do not open or run `evals/splits/test/` or `photo-test/`.** Both run once, in Phase 9.

How it was built: [evals/README.md](../README.md).

## 5. What needs you

1. **Phase 7.** Two things to know first:
   - The judge must be a different model family from our agent, so **not DeepSeek**. You need a key for another model.
   - Traces are not in git. Make your own dev run (section 6) or ask Ayman for his `results/traces/` folder.
2. **Review the zone labels** of the photos in `evals/photo_bank.json`. Only open the `dev` photos; they are in `data/vehide/photo_bank/`.
3. **Review the decisions** D4, D5 and D6 in [decisions.md](decisions.md). D6 is the photo budget rule.
4. **Spot-check the Phase 4 tags** with `python app/review.py`. This needs Ayman's traces, because the tags belong to his runs.

If time is short, do 1 first. Items 2 to 4 must be closed before the freeze or listed as limits in the report.

## 6. Run it

Ask Ayman privately for the `.env` values; they are never in git. The variable names are in the
[Phase 4 handover](README.md), section 1.

```bash
uv sync --locked --extra fraud --extra selfhosted --extra vision
uv run --locked pytest -q
uv run --locked python evals/generator/generate.py dev perturb

# dev run on DeepSeek, about 6 minutes
uv run --locked vericlaim evals/splits/dev --dataset-root evals/splits/dev \
  --contract data/synthetic-dataset/contracts/auto-policy-synthetic.md \
  --output results/traces/dev --mode api --llm-agents

# replace run-xxxx with the folder it created
uv run --locked python evals/traces.py results/traces/dev/run-xxxx evals/splits/dev
uv run --locked python evals/spec_modes.py dev=results/traces/dev/run-xxxx
```

- **Check for "Connection error" in the traces before trusting a score.** A network drop gave us 1/4 on the official
  cases; those claims only went to human review.
- **On Windows without `make`:** use the commands above. If `uv` is not found, use `python -m uv`.
