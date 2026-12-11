# Citation support rubric

Read the decision, route, explanation, and payable amount shown with the cited evidence. Judge whether the evidence establishes the material facts and policy condition behind that conclusion. Combine citations when they establish different parts of the same conclusion. Use the text shown on the card. [Evaluator Guide, traceability step 3](../../EVALUATOR_GUIDE.md#verification-de-la-tracabilite) · [Results Expectations, traceability](../../RESULTS_EXPECTATIONS.md#extraction-et-preuves)

For each material conclusion, identify the cited rule and the cited facts that satisfy it. A conditional rule establishes the consequence once its condition is proven by claim-specific evidence. For example, C-03 establishes the consequence of missing evidence, so a review based on missing evidence also needs a cited fact showing that gap. A covered collision needs C-01 and a separate policy fact establishing collision coverage. [Synthetic policy, C-01 and C-03](../../data/synthetic-dataset/contracts/auto-policy-synthetic.md)

## Review rules

| Rule | How to label | Source |
|---|---|---|
| Coverage and exclusion | Pass when the bundle supports the applicable policy rule and the deciding claim facts. For collision coverage, look for the incident type, the applicable coverage and dates, and evidence for any material finding about the reported damage. For a mechanical exclusion, look for C-02 and evidence that the incident was a mechanical failure without an insured collision. | [Synthetic policy, C-01 and C-02](../../data/synthetic-dataset/contracts/auto-policy-synthetic.md) · [Evaluator Guide, official coverage and exclusion examples](../../EVALUATOR_GUIDE.md) |
| Review routes | Pass when the bundle supports the stated reason for review. An explanation that says evidence is missing needs a cited fact that establishes the gap as well as the applicable requirement. A conclusion about material contradictions needs the conflicting facts and the rule for review. A fraud signal supports review only. | [Synthetic policy, C-03 and C-04](../../data/synthetic-dataset/contracts/auto-policy-synthetic.md) · [Evaluator Guide, official review examples](../../EVALUATOR_GUIDE.md) |
| Payable amount | Pass only if an amount in the conclusion follows from the cited eligible amount, deductible, and applicable policy rule. Treat equivalent French and English currency notation the same. | [Synthetic policy, C-05](../../data/synthetic-dataset/contracts/auto-policy-synthetic.md#clause-c-05---deductible) |
| Partial or inconsistent support | Fail if a necessary fact or rule is absent, if the cited text contradicts a material part of the conclusion, or if a cited item cannot be resolved. Extra citations can coexist with a supported conclusion when their text adds no material contradiction. | [Evaluator Guide, traceability steps 1–3](../../EVALUATOR_GUIDE.md#verification-de-la-tracabilite) · [Results Expectations, traceability](../../RESULTS_EXPECTATIONS.md#extraction-et-preuves) |
| Ambiguous application | Use Defer during review when the cited text admits competing reasonable readings of a material point or the rubric leaves its scope unclear. Record the question and the cited facts. Resolve it in [the decision log](decisions.md) before producing binary labels. A clear evidence gap is Fail. | [Evaluator Guide, traceability step 3](../../EVALUATOR_GUIDE.md#verification-de-la-tracabilite) · [Phase 7 labelling procedure](../../PLAN_V2.md#phase-7-the-one-llm-judge-the-cited-evidence-supports-the-conclusion-thu-17302330-a) |

## Rubric examples

These illustrative examples define the rules. The benchmark uses separate pairs from development traces.

| Verdict | Conclusion | Evidence shown | Reason |
|---|---|---|---|
| Pass | The engine failure is excluded from collision coverage. | C-02 and an incident record stating that the engine stopped without a collision. | The cited rule and incident fact establish the exclusion. |
| Pass | The claim needs fraud review because the repair estimate predates the incident. | C-04, the declared incident date of 12 June, and the estimate dated 9 June for that incident. | The dates establish the contradiction and C-04 supports review. |
| Fail | The payable amount is €1,550 after a €300 deductible. | C-05 and a grounded eligible repair amount of €1,850. | The cited bundle lacks the fact establishing the claimed deductible. |
| Fail | The attachments include no usable damage evidence, so the claim needs human review. | C-03 alone. | The clause establishes the review rule. The bundle has no evidence about this claim's attachments. |
