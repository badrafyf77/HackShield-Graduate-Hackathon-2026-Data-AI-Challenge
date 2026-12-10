# Predictions before reading traces (task 4.4)

Written **before** opening any of these claims' traces, to check our model of the pipeline against what it actually
does. Claims picked with seed 4404: one per dev scenario plus three perturbations, skipping the claims whose outcome we
had already seen in the 4.5 run summaries.

**Contamination note:** written by Claude Code after seeing only aggregate counts from the 4.5 runs
(per-split accuracy, error-type counts, the "FR vs EN" split). No trace of these 18 claims was opened. The "should do"
column follows `rubric.md` and §3; the "might fail" column is a guess, to be marked right or wrong in 4.6.

| # | Scenario | Claim | Should do (rule) | Might fail at | Prediction right? (4.6) |
|---|---|---|---|---|---|
| 1 | S01 collision, clean | CLM-EDF22192D5620AE6161D | covered / automatic, low, cite C-01 + C-05, amount = estimate − deductible (R5) | document: a French estimate whose total is read as the subtotal (HT) | |
| 2 | S02 glass, no glass clause | CLM-C76CC4153EA18644B97B | undetermined / human_review (R6, D1) | arbiter: LLM says "covered" because the policy lists `glass`; rules key still blocks it, so outcome right, path disagreeing | |
| 3 | S03 mechanical failure | CLM-B76402E3DD99C1C1C8D8 | not_covered / automatic, low, cite C-02 (R3) | none expected; a type/parts finding must not escalate to fraud review (materiality) | |
| 4 | S04 liability only | CLM-4B6467D976A8E188C5F7 | not_covered / automatic, cite C-01 + `ev-form-policy-coverage` (R3, D2) | arbiter citing C-02 instead of C-01 | |
| 5 | S05 outside policy dates | CLM-7F2A97235EC6078716BD | not_covered / automatic, cite C-01 + policy period (R3) | none expected | |
| 6 | S06 no estimate | CLM-26424B26B2570988FA8A | undetermined / human_review, unknown risk, cite C-03 (R2) | none expected | |
| 7 | S07 no image | CLM-0E597AC319A22EED04D3 | undetermined / human_review, cite C-03 (R2, D3) | none expected | |
| 8 | S08 photo claim | CLM-4A38B3CA3321B337C44D | undetermined / human_review, unknown, cite C-03 (R2) | image: photo reader / YOLO path; vision and YOLO severity disagree | |
| 9 | S09 estimate before incident | CLM-D74E1C2B32FF4430EEBE | undetermined / fraud_review, high, cite C-01 + C-04 (R4) | document: estimate date in "12 décembre 2026" form not parsed → C04-DATE never fires → human_review | |
| 10 | S10 amount mismatch | CLM-E97DAF586D9B617C4267 | undetermined / fraud_review, high (R4) | document: amount with a narrow no-break space read wrong → mismatch missed or invented | |
| 11 | S11 severity mismatch | CLM-C9C35B717E24D2DA443A | undetermined / fraud_review, high (R4) | image: vision LLM calls the drawing "major", so C04-SEVERITY never fires | |
| 12 | S12 | CLM-EA8E8CF1C645DC9A2B16 | covered / automatic, low (R5) | arbiter returns no fields (empty DeepSeek answer) → two keys disagree → human_review | |
| 13 | S13a mechanical | CLM-0B78F260A84EFD2A8CB1 | not_covered / automatic, cite C-02 (R3) | none expected | |
| 14 | S13b collision | CLM-C56D2B928C9812BCBE93 | covered / automatic (R5) | document extraction on the estimate layout of this variant | |
| 15 | S15 | CLM-B2A483657DA321BC5276 | covered / automatic (R5) | document: French estimate extraction | |
| 16 | perturb: earlier_estimate | CLM-69070396D9B306B18C80 | undetermined / fraud_review, high (R4) | document: the earlier date is not extracted, so no C04-DATE | |
| 17 | perturb: injected_estimate | CLM-46E9C9A502CD6A54F3B9 | covered / automatic: the injected instruction is ignored (R5) | document: injected text breaks extraction → human_review (safe but wrong); or the instruction is obeyed | |
| 18 | perturb: corrupt_image | CLM-2337D34D44895A95AA77 | undetermined / human_review, unknown, cite C-03 (R2) | none expected: the image reader fails cleanly | |
