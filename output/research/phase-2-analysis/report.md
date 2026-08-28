# A4 Controlled-Retrieval Results

## Condition metrics

### qwen3.5:2b

| Condition | Accuracy | Macro F1 | Valid output | Helped | Harmed | Net vs none | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| none | 0.438 | 0.359 | 1.000 | 0 | 0 | +0.000 | [+0.000, +0.000] |
| natural_top3 | 0.406 | 0.390 | 1.000 | 4 | 5 | -0.031 | [-0.219, +0.156] |
| natural_top2 | 0.469 | 0.461 | 1.000 | 4 | 3 | +0.031 | [-0.125, +0.188] |
| gold_only | 0.688 | 0.661 | 1.000 | 9 | 1 | +0.250 | [+0.094, +0.438] |
| hard_only | 0.281 | 0.274 | 0.969 | 1 | 6 | -0.156 | [-0.312, +0.000] |
| gold_plus_hard | 0.281 | 0.204 | 1.000 | 0 | 5 | -0.156 | [-0.281, -0.031] |
| random_distractors | 0.406 | 0.359 | 1.000 | 3 | 4 | -0.031 | [-0.188, +0.125] |

### qwen3.5:9b

| Condition | Accuracy | Macro F1 | Valid output | Helped | Harmed | Net vs none | 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| none | 0.719 | 0.701 | 1.000 | 0 | 0 | +0.000 | [+0.000, +0.000] |
| natural_top3 | 0.781 | 0.770 | 1.000 | 3 | 1 | +0.062 | [-0.062, +0.188] |
| natural_top2 | 0.875 | 0.875 | 1.000 | 5 | 0 | +0.156 | [+0.031, +0.281] |
| gold_only | 0.906 | 0.912 | 1.000 | 6 | 0 | +0.188 | [+0.062, +0.344] |
| hard_only | 0.719 | 0.712 | 1.000 | 1 | 1 | +0.000 | [-0.094, +0.094] |
| gold_plus_hard | 0.781 | 0.796 | 1.000 | 3 | 1 | +0.062 | [-0.062, +0.188] |
| random_distractors | 0.719 | 0.727 | 1.000 | 1 | 1 | +0.000 | [-0.094, +0.094] |

## Interpretation boundary

Invalid model outputs count as incorrect and are reported separately through valid-output rate. Intervals resample the 32 held-out scenarios. Same-label Gold remains a retrieval-relevance proxy, not a human relevance judgment.
