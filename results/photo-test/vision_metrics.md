# Photo-level vision metrics: `D:/projects/HackShield-Graduate-Hackathon-2026-Data-AI-Challenge/evals/splits/photo-test`

Run `run-rllg8yt7`. 68 real-photo images (28 distinct photos); 67 assessed by the vision LLM, 67 by YOLO.

| Metric | Vision LLM | YOLO |
|---|---|---|
| Zone: labelled zone among predicted parts | 55/67 = 82% | n/a (no panels) |
| Zone: labelled zone is the only part | 39/67 = 58% | n/a |
| Severity: exact | 44/67 = 66% | 46/67 = 69% |

## Severity confusion, vision LLM

| label \ predicted | minor | moderate | major | none |
|---|---|---|---|---|
| minor | 3 | 3 | 0 | 0 |
| moderate | 4 | 41 | 16 | 0 |
| major | 0 | 0 | 0 | 0 |

## Severity confusion, YOLO

| label \ predicted | minor | moderate | major | none |
|---|---|---|---|---|
| minor | 6 | 0 | 0 | 0 |
| moderate | 9 | 40 | 7 | 5 |
| major | 0 | 0 | 0 | 0 |

## Zone misses (labelled zone -> predicted parts)

- front_bumper -> rear_bumper: 4
- front_right_door -> front_left_door rear_left_door: 3
- front_left_wing -> front_bumper: 1
- front_left_wing -> front_bumper front_right_wing headlight: 1
- side_window -> front_left_door: 1
- rear_bumper -> front_bumper: 1
- front_bumper -> rear_bumper trunk taillight: 1

Images per labelled zone: front_bumper 30, front_left_door 3, front_left_wing 9, front_right_door 3, hood 5, rear_bumper 13, rear_window 1, side_window 3
