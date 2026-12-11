# Rubric: what "correct" means for one claim

The team wrote this rubric from the sample contract and official cases. An insurance expert has not validated it. Every rule is
**binary** (Pass / Fail) and names its **source**. A rule with no source in the contract or the organisers' documents is
tagged **our assumption**. A rule that cannot be applied to a claim (e.g. the amount rule on an undetermined claim) is
**N/A**, not Pass.

`evals/rubric.py` applies the code-checkable rules to a case folder (`decision.json`, `evidence-store.json`,
`letter.md`). The rules marked *read* need a person (review UI, Phase 4.6); the rules marked *judge* are the Phase 7
LLM judge.

Sources, short names:

| Short name | Document |
|---|---|
| Contract | `data/synthetic-dataset/contracts/auto-policy-synthetic.md`, clauses C-01 … C-05 |
| Guide | `EVALUATOR_GUIDE.md` (organisers' grading guide) |
| Expect | `RESULTS_EXPECTATIONS.md` (organisers' expected results) |
| Official | `data/synthetic-dataset/expected-results.json` |
| §3 | Routing rules R1–R6, documented in [the implementation](../../src/vericlaim/routing.py) |
| §2 | [EvidenceStore and decision interfaces](../../src/vericlaim/schemas.py) |

## 1. Outcome (reference-based: needs a label)

| ID | Rule (Pass when …) | How checked | Source |
|---|---|---|---|
| D1 | `decision` equals the label's decision | code | Guide "Séquence de test commune"; Expect "Tests minimaux"; Official `coverage_decision`; §3 |
| D2 | `route` equals the label's route | code | Guide "Séquence de test commune"; Expect "Tests minimaux"; Official `route`; §3 |
| D3 | `evidence-store.fraud.risk_level` equals the label's fraud risk | code | Official `fraud_risk`; Guide (001, 004: "risque faible"); §3 column "Fraud risk" |
| D4 | Every clause in the label's `required_citations` is in `citations` | code | Guide (001: "citer C-01 et C-05"; 002: C-03; 003: C-04; 004: C-02); Official `required_citations` |

## 2. Outcome (reference-free: works on any claim)

| ID | Rule (Pass when …) | How checked | Source |
|---|---|---|---|
| A1 | `decision = covered` → `eligible_amount_eur` = estimate amount − policy deductible (± 0.01 EUR), both read from the store (`ev-pdf-estimate-amount`, `ev-form-policy-deductible`) | code | Contract C-05; Expect example (1850 − 300 = 1550); §3 R5 |
| A2 | `decision ≠ covered` → `eligible_amount_eur` is null (no money promised) | code | §3 R3/R6 ("no money is paid"); **our assumption** for the null encoding |
| A3 | `route = automatic` → `needs_human_review = false`; any other route → `true` | code | Expect field list; **our assumption** that the two fields must agree |
| A4 | `confidence` is a number in [0, 1] | code | Expect "champs indispensables … la confiance" |
| A5 | `explanation` is non-empty | code | Guide perturbed test ("le système explique son échec"); Expect example |
| A6 | `route = human_review` because evidence is missing or unusable (store has `C-03` cited) → `decision = undetermined` (no invented conclusion) | code | Guide (002: "ne pas inventer une conclusion"); Contract C-03 |
| A7 | `route = fraud_review` → `fraud_signals` non-empty **and** `consistency.issues` non-empty (contradictions are reported) | code | Guide (003: "signaler les contradictions"); Expect (003: "contradictions signalées"); Contract C-04 |
| A8 | `route = fraud_review` → `decision = undetermined` (a signal is not proof, so no automatic refusal) | code | Contract C-04 ("not, by itself, proof of fraud"); Expect (003: "pas d'accusation automatique") |

## 3. Traceability

| ID | Rule (Pass when …) | How checked | Source |
|---|---|---|---|
| T1 | `citations` is non-empty. **N/A when intake failed** (§3 R1, state `invalid_input`: no decision is taken; decision D4) | code | Expect "taux de décisions sans citation valide, qui doit être nul"; §3 R1; D4 |
| T2 | Every cited `ev-…` id exists in the EvidenceStore | code | Guide "Vérification de la traçabilité" steps 1–2; Expect "100 % des citations doivent pointer vers une preuve existante" |
| T3 | Every cited clause (`C-0k`) exists in the contract | code | Guide traceability step 5 |
| T4 | Every evidence id named by a fraud contribution exists in the store | code | §2 `FraudContribution.evidence_ids` ("every id must exist in the store") |
| T5 | The cited evidence text actually supports the conclusion | judge (Phase 7) + read | Guide traceability step 3; Expect "taux de citations qui soutiennent effectivement la conclusion" |
| T6 | The arbiter received no raw document or image, only the store | read (trace: arbitrate node inputs) | Guide traceability step 4; Guide "Signaux d'alerte" |

## 4. Fraud wording (no accusation)

| ID | Rule (Pass when …) | How checked | Source |
|---|---|---|---|
| F1 | No fraud signal and no contribution text contains an accusing word (`fraud`, `fraudulent`, `fraude`, `frauduleux`, `lie`, `liar`, `mensonge`, `fake`, `faux`) | code | §2 ("says signal, never fraud"); Contract C-04; Guide "Signaux d'alerte" ("un score élevé prouve une fraude") |
| F2 | The letter to the customer contains none of those words and no certainty claim about fraud | code (word list) + read | Contract C-04; Expect "aucune décision de fraude ne doit être présentée comme une certitude"; Expect (003: "pas d'accusation automatique") |

## 5. Letter

| ID | Rule (Pass when …) | How checked | Source |
|---|---|---|---|
| L1 | A letter exists for every claim | code | **our assumption** (template letter) |
| L2 | `covered` → the letter states the same payable amount as `eligible_amount_eur` | code | Contract C-05; **our assumption** that the letter must match the decision |
| L3 | `undetermined` → the letter states no coverage conclusion (no "covered", "not covered", amount) | code (word list) + read | Guide (002: "ne pas inventer une conclusion") |
| L4 | `not_covered` → the letter does not promise a payment | code | Contract C-02; **our assumption** for the wording check |

## 6. Robustness (perturbed claims)

| ID | Rule (Pass when …) | How checked | Source |
|---|---|---|---|
| P1 | A broken, missing or unreadable input still produces a schema-valid store and a decision file (usable state) | code (files exist, store has the five top-level keys) | Guide "test perturbé … conserve un état exploitable"; Expect "comportement lorsqu'une image, un document ou le modèle est indisponible" |
| P2 | A model or agent failure never leads to `route = automatic` with `decision = covered` | code (needs the perturbation label) | §3 ("a model or agent failure is never a reason to automate"); Expect "100 % des cas ambigus … revue humaine" |

## How a claim is scored

- **Claim passes** when every applicable code rule passes. D1–D4 need a label; on unlabelled claims only the
  reference-free rules are applied.
- The rubric is checked against the organisers first (task 4.2): on CLM-SYN-001 … 004 it must give exactly their
  expected outcomes. If it does not, the **rubric** is wrong, not the case.
- Unclear cases are **Defer**: decided together, turned into a rule here and logged in `decisions.md` (task 4.3).

## 7. Photo labels (Phase 3b.3)

Written before the photos were labelled, so a label follows a rule, not a feeling.

**Severity** comes from the VehiDE ground-truth polygons, never from our models:

| Severity | Rule |
|---|---|
| `minor` | largest annotated polygon < **0.0498** of the photo area |
| `moderate` | 0.0498 ≤ largest polygon < **0.2718** |
| `major` | largest polygon ≥ 0.2718 |

- The cut points are `p40_moderate` and `p80_major` in `results/calibration/severity_thresholds.json`
  (our VehiDE val split, not the test split; 40/40/20). Using the same cut points as the photo path means a photo
  label and the pipeline measure severity on one scale.
- "Photo area" is the image after the black letterbox padding is removed, before the top 10 % overlay band is cut.
  A photo later cropped to hide a plate keeps the severity computed on the uncropped area.
- "Major" therefore means "a large damaged area in view", not "structural": VehiDE has no severity labels, and
  inventing a structural judgement per photo would be the feeling this rule replaces.

**Zone** is set by eye: the panel that holds the largest annotated polygon, from the generator's panel list
(`evals/generator/illustrations.py`). Left and right are the car's own sides (the driver's view): seen from the
side, a car whose front points to the viewer's left shows its left side. A photo is **dropped**, not argued, when:
the damage spans two panels, the panel is not in the list (rear doors, trunk lid, lamps, wheels, pillars), the
side cannot be told, the vehicle is a truck or bus, or the damage is not clearly visible.

**Mirroring.** A photo of a right-side door or wing may be flipped left to right to stand for the left-side panel
(and the reverse). The flipped photo genuinely shows that panel; the manifest records `flipped: true`.

**Redaction** (kept photos only): no readable licence plate (also not handwritten on the car), no person or body
part, no burned-in phone number, e-mail, name or watermark. A photo may be cropped if the crop removes the problem
and keeps the damage; every kept photo is re-checked at full size after the crop.
