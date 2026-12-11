# Matched test ablations (Phase 9)

test · 135 claims · live

| Variant | Decision + route correct | Change vs baseline (95% CI) | Decision changes | Route changes |
|---|---:|---:|---:|---:|
| Full pipeline | 124/135 | — | — | — |
| no image agent | 115/135 | -6.7 pp [-11.9, -1.5] | 13 | 13 |
| no consistency auditor | 98/135 | -19.3 pp [-26.7, -12.6] | 28 | 30 |
| no gbm prior | 124/135 | +0.0 pp [+0.0, +0.0] | 0 | 0 |
| rules only | 135/135 | +8.1 pp [+3.7, +13.3] | 11 | 11 |

The paired bootstrap resamples claim IDs. The intervals describe the test cohort.
See ablation.json for stage metrics and ablation-pairs.csv for matched claim outcomes.
