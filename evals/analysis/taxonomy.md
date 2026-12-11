# Failure-mode taxonomy (task 4.8, version 2 after the 4.10 second pass)

**Source:** the open-coding notes in `evals/labels/annotations.jsonl`: 160 traces from the 4.5 runs, DeepSeek
V4.1 Flash with every model on (dev 60, photo dev 60, perturb 32, fixture reruns 8).

**Who wrote it:** open coding (4.6) and this grouping were done by Claude Code on Ayman's instruction, against the plan's
default of two people reading. Each mode below is built only from what the notes say: no cause outside the traces is
assumed. To be confirmed or corrected by both of us in the 4.10 second pass. Reported as a limit.

Modes are split by **root cause / fix**: two problems with the same fix are one mode. The tag is what the review UI
stores in `tags` (task 4.9).

| Tag | Failure mode | Definition (a trace has it when …) | Stage | Examples (run / claim) |
|---|---|---|---|---|
| `estimate-quote-not-verbatim` | Estimate quote not verbatim | `ExtractRepairEstimate` returns a quote that is not a character-for-character substring of the estimate text, so grounding rejects the estimate (`extraction_failed`). Seen only on estimates using a no-break space (U+00A0) as the thousands separator | document | run-ttkfpgvp / CLM-9D1F8988679DAFFCCC93 (covered expected → human_review); run-ttkfpgvp / CLM-8AA004631F1B8D351F5D (fraud_review expected → human_review) |
| `arbiter-concludes-against-rules` | Arbiter reaches a conclusion the routing policy rules out | **v2:** any arbiter attempt in the trace whose decision differs from `decide()`: `covered`/`not_covered` while the store shows missing/unusable evidence (R2), material contradictions (R4) or no coverage clause (R6, glass), **or `covered` on an excluded claim (R3)**. Read from the raw judgments, not the arbitrate summary line. The rules key keeps the outcome right: "right answer, unreliable path" | arbitrate | run-ttkfpgvp / CLM-006C4F801A5F779268C8 (R4, arbiter: not_covered); run-ttkfpgvp / CLM-33F995C2230038C60C5A (S02 glass, arbiter: covered) |
| `arbiter-citations-invalid` | Arbiter output fails citation validation | The arbiter needs more than one attempt, or all three attempts fail (`could not verify its citations`), including empty answers ("Actual output fields parsed: []") | arbitrate | run-ttkfpgvp / CLM-74BCFC92238EB5767BFE (3 attempts, failed); run-3jnce7br / CLM-4AEF416FD45896DBF655 (2 attempts) |
| `arbiter-on-rejected-claim` | Arbiter runs on a claim intake already rejected | Intake set `invalid_input`, yet the arbitrate node still calls the LLM (up to 3 attempts, ~4 s) | arbitrate (graph order) | run-ttkfpgvp / CLM-2F3F9521B3623FE3B6D9; run-lddb43dr / CLM-2E041E00AC0E670A143B |
| `exclusion-without-second-key` | Exclusion automated without the arbiter's agreement | Route `automatic` with `not_covered` while the arbitrate detail says "The arbiter did not confirm the rule-based exclusion". The code enforces two keys only for `covered`; the workflow agreement rule says both keys must agree **to automate** | router | run-ttkfpgvp / CLM-2E5A2F5FB4689451FF7D (S04); run-3jnce7br / CLM-7F214D61422B5D4634E2 (S05, 3 attempts) |
| `vision-wrong-part` | Vision names the wrong part | `DescribeDamage` lists parts that do not include the drawn part: left/right swapped, front/rear swapped, or another zone (hood vs bumper, door vs side window), or "no damage" on a damaged image | image | run-ttkfpgvp / CLM-CA290BEDD012F160F6DC (front_right_door drawn → rear_left_door); run-ttkfpgvp / CLM-C422A7B3ACF24F86B456 (hood drawn → no damage) |
| `vision-wrong-severity` | Vision severity differs from the label | Same part, different severity (minor ↔ moderate). Seen on drawings and on real photos | image | run-3jnce7br / CLM-BC51DDAE2B6A5A060C7D (photo: minor → moderate); run-ttkfpgvp / CLM-69C5B8938A566B56F2A0 (moderate → minor) |
| `type-parts-missed` | Type/parts contradiction not reported | The label has `type_parts` (mechanical failure with body parts) but the consistency auditor gives no TYPE-PARTS finding. Outcome unaffected (the claim is excluded) | consistency | run-ttkfpgvp / CLM-3F72ACD315F34A7DDDF2; run-lddb43dr / CLM-BCF03F2F3852F993AC58 |

## Not failure modes

| Seen in notes | Why it is not a mode |
|---|---|
| Unreadable image / unreadable estimate / estimate-model timeout or malformed output | Perturbations by design; every one went to human_review with `low_quality` or `extraction_failed` (rubric P1/P2 pass) |
| PARTS-MISMATCH finding on drawings | A consequence of `vision-wrong-part`, info only on drawings (§0); not a separate root cause |
| Fraud risk `unknown` instead of `low` (photo dev CLM-F20A5D27863633C8186A) | A consequence of `estimate-quote-not-verbatim` (extraction failed → R2 → unknown) |
| Same claim, different extraction in dev vs photo dev runs | Both runs got the same estimate file, yet extraction succeeded in one run and failed in the other on 3 of 56 shared claims (CLM-8AA004631F1B8D351F5D, CLM-B76402E3DD99C1C1C8D8, CLM-F20A5D27863633C8186A): run-to-run variation of `estimate-quote-not-verbatim`, counted there |

## Saturation (4.6 "done when")

Reading order: dev → photo dev → perturb → fixtures. The last new kind of failure appeared at trace 76 of 160
(`arbiter-citations-invalid`, photo dev). Traces 77–160 (84 traces) added none; the only later new notes are the
intended perturbations above. 13 traces fail the rubric; 123 have at least one problem noted.

## Second pass (task 4.10)

- **Fresh traces:** new dev split from generator seed 41010 (`generate.py dev --dev-seed 41010 --output evals/splits/seed2`,
  60 claims, none shared with dev), run `results/traces/dev-seed2/run-c6z9uka5`: 55/60 decision + route, 24/24
  automatic-route precision. Coded with v1: every problem in the 60 traces fits an existing mode; **no new mode**.
  The 6 rubric failures are 5 × `estimate-quote-not-verbatim` (wrong route) and 1 fraud-risk-only miss with the same mode.
- **Anchor set:** the first 12 dev traces relabelled from the raw trace (arbiter judgments per attempt, image evidence),
  not from the first-pass notes. 2 of 12 changed: CLM-2E5A2F5FB4689451FF7D and CLM-2F30FCA812A0063D0E8E (S04), where the arbiter judged
  **covered** (confidence 1.0 and 0.95) on a liability-only policy, but the summary line only said "did not confirm the
  exclusion". Drift in our first-pass reading, not in the pipeline.
- **v2 change:** `arbiter-concludes-against-rules` is now read from the raw judgments (definition above). Applied to all
  220 traces: 14 first-pass labels gained this tag, none lost a tag. Labels carry `"taxonomy": "v2"`.

## Specification or generalization? (task 5.1)

Question for each mode: did the prompt / signature / rule actually say what we wanted? **No → specification failure**:
fix it in 5.2, no evaluator. **Yes → generalization failure**: it gets an evaluator in Phase 6.

| Mode | Verdict | What the spec says (or does not say) | 5.2 fix (specification only) |
|---|---|---|---|
| `estimate-quote-not-verbatim` | **Specification** (our grounding rule) | `ExtractRepairEstimate` asks for verbatim quotes, but our document grounding (`_grounded`, exact line membership) counts a no-break space vs a normal space as a different quote. The arbiter's own check (`arbiter._plain`) already says whitespace is "not a change of wording"; the document check never said so | Compare quotes and source lines after whitespace normalisation (same rule as `arbiter._plain`), and parse amounts with any space as thousands separator |
| `type-parts-missed` | **Specification** (signature); root cause is in **document**, not consistency | The estimates say `Damage location:`. `PART_LABELS` accepts it, but the signature only names "Zone, Pièces, or Parts", and the model returned no parts at all, so TYPE-PARTS had nothing to compare | Name every label of `PART_LABELS` in the signature (Damage location, Damaged parts, Zones endommagées, …) |
| `arbiter-concludes-against-rules` | **Specification** | `Arbitrate` says which clause to *cite* for missing evidence (C-03) and contradictions (C-04), but never which *decision* to return; nothing covers an incident type with no clause (glass, D1) or a policy without `collision_damage` (D2) | State §3 in the docstring: missing/unusable evidence → undetermined + C-03; material contradiction → undetermined + C-04; no clause for the incident type → undetermined; policy lacks the coverage or incident outside the dates → not_covered + C-01 |
| `arbiter-on-rejected-claim` | **Specification** (graph rule) | `arbitrate` runs "on every route so traces show disagreements", but §3 R1 takes no decision on a rejected claim, so there is nothing to judge | Skip the arbiter when intake set `invalid_input` (log "not run: R1") |
| `exclusion-without-second-key` | **Specification** (code vs plan) | Plan §1: both keys must agree **to automate**. `graph.py` requires the second key only for `covered` ("R3 is determined by the cited declaration and policy") | Decide in 5.2 after the arbiter fix is measured: follow §1 (disagreement → human_review) unless it breaks CLM-SYN-004; log as D7 (D6 is the photo-twin budget) |
| `arbiter-citations-invalid` | **Generalization** (mostly) | The signature already says one ID per ground, verbatim quotes, the excerpt as the assertion. Feedback messages over dev + photo dev + seed 2: 21 "unknown citation / one ground per ID", 17 "quote does not support the assertion", 56 schema-order reminders: rules the spec states. 27 "an exclusion requires C-01 or C-02" come from `arbiter-concludes-against-rules` and should fall with its fix | None now; Phase 6 evaluator = the existing citation validator (attempts per claim, share failing after 3). Re-measure after 5.2 |
| `vision-wrong-part` | **Generalization** | `DescribeDamage` defines the vehicle's own left/right, front by hood/grille, front door first, the left-facing default for plain profiles: what we want is said | Phase 6 evaluator: part accuracy vs `image_observations` (drawings and photos separately) |
| `vision-wrong-severity` | **Generalization** | The signature defines none / minor / moderate / major. Photo labels come from mask-area thresholds the model cannot see, so part of this is label definition; it is still stated | Phase 6 evaluator: severity accuracy + confusion matrix (also task 3b.7 on photos) |

**After 5.2–5.3 (2026-12-10):** all five specification modes are fixed; before/after counts are in
`results/dev/changelog.md`. `arbiter-concludes-against-rules` fell from 115 to 24 of 212 claims. Its instructions now
state the rules it still breaks, so **what remains is a generalization failure** and gets a Phase 6 evaluator, with
`arbiter-citations-invalid`, `vision-wrong-part` and `vision-wrong-severity`. `exclusion-without-second-key` was
settled by D7.

**Order rule (§13.1):** 5.2–5.4 change prompts, rules and thresholds, i.e. tuning. They start only after the photo test
(Phase 3b) is hashed and committed: done in deeb5da (`evals/splits/photo-test.sha256`), so 5.2 may start.
