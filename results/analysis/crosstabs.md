# Trace analysis (counts only: read the traces before naming a cause)

228 claims, 23 wrong decision/route, 81 with an error, 69 outlier flags.

### failures by split

| split | claims | wrong | wrong % | with error |
|---|---|---|---|---|
| perturb | 40 | 8 | 20 | 18 |
| dev | 60 | 5 | 8 | 16 |
| dev-seed2 | 60 | 5 | 8 | 19 |
| photo-dev | 60 | 5 | 8 | 20 |
| estimate_malformed | 4 | 0 | 0 | 4 |
| estimate_timeout | 4 | 0 | 0 | 4 |

### failures by scenario_id

| scenario_id | claims | wrong | wrong % | with error |
|---|---|---|---|---|
| S01 | 60 | 11 | 18 | 29 |
| S09 | 12 | 3 | 25 | 3 |
| S12 | 12 | 3 | 25 | 3 |
| S13b | 6 | 3 | 50 | 3 |
| S15 | 12 | 2 | 17 | 2 |
| S10 | 12 | 1 | 8 | 2 |
| S02 | 12 | 0 | 0 | 3 |
| S03 | 12 | 0 | 0 | 2 |
| S04 | 12 | 0 | 0 | 4 |
| S05 | 12 | 0 | 0 | 3 |
| S06 | 12 | 0 | 0 | 1 |
| S07 | 12 | 0 | 0 | 1 |
| S08 | 12 | 0 | 0 | 12 |
| S11 | 12 | 0 | 0 | 1 |
| S13a | 6 | 0 | 0 | 0 |
| S14 | 12 | 0 | 0 | 12 |

### failures by media

| media | claims | wrong | wrong % | with error |
|---|---|---|---|---|
| drawing | 206 | 22 | 11 | 64 |
| photo | 22 | 1 | 5 | 17 |

### failures by language

| language | claims | wrong | wrong % | with error |
|---|---|---|---|---|
| fr | 104 | 19 | 18 | 53 |
| en | 108 | 4 | 4 | 27 |
| unknown | 16 | 0 | 0 | 1 |

### failures by perturbation

| perturbation | claims | wrong | wrong % | with error |
|---|---|---|---|---|
| - | 180 | 15 | 8 | 55 |
| malformed_model_output | 8 | 3 | 38 | 5 |
| model_timeout | 8 | 3 | 38 | 5 |
| earlier_estimate | 4 | 1 | 25 | 1 |
| injected_estimate | 4 | 1 | 25 | 1 |
| corrupt_estimate | 4 | 0 | 0 | 4 |
| corrupt_image | 4 | 0 | 0 | 4 |
| missing_estimate | 4 | 0 | 0 | 0 |
| missing_image | 4 | 0 | 0 | 1 |
| out_of_domain | 4 | 0 | 0 | 4 |
| source_missing_on_excluded_claim | 4 | 0 | 0 | 1 |

### failures by error_node

| error_node | claims | wrong | wrong % | with error |
|---|---|---|---|---|
| document | 48 | 17 | 35 | 48 |
| - | 147 | 6 | 4 | 0 |
| arbitrate | 5 | 0 | 0 | 5 |
| image | 12 | 0 | 0 | 12 |
| intake | 16 | 0 | 0 | 16 |

### most common first errors

| count | first error |
|---|---|
| 36 | document: extraction_failed |
| 16 | intake: invalid_input |
| 12 | image: image reader: PIL.UnidentifiedImageError: cannot identify image file 'D:\\projects\\HackShiel |
| 5 | arbitrate: arbiter: Actual output fields parsed from the LM response: [] |
| 4 | document: pdf reader: pypdf.errors.PdfStreamError: Stream has ended unexpectedly |
| 4 | document: estimate extraction: Expected to find output fields in the LM response: [estimate] |
| 4 | document: estimate extraction: dspy.utils.exceptions.LMTimeoutError: evaluation fixture: the estimat |

### wrong decisions: expected -> got

| count | expected | got |
|---|---|---|
| 12 | covered/automatic | undetermined/human_review |
| 6 | undetermined/human_review | covered/automatic |
| 5 | undetermined/fraud_review | undetermined/human_review |
