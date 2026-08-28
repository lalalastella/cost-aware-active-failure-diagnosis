# Phase 1 RAG Help/Harm Analysis

## Scope

- Paired cases: 768
- Independent scenarios represented: 32
- Models: qwen3.5:2b, qwen3.5:9b
- Paired conditions: instruction-only and training-only RAG
- Generated variants are correlated within a base scenario.

## Outcomes by model

| Model | Cases | Helped | Harmed | Both correct | Both wrong | Help rate | Harm rate | Net benefit | Instruction acc. | RAG acc. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3.5:2b | 384 | 49 | 45 | 109 | 181 | 0.128 | 0.117 | +0.010 | 0.401 | 0.411 |
| qwen3.5:9b | 384 | 58 | 14 | 246 | 66 | 0.151 | 0.036 | +0.115 | 0.677 | 0.792 |

## Scenario-level uncertainty

- qwen3.5:2b net-benefit 95% scenario-bootstrap interval: [-0.099, +0.120]
- qwen3.5:9b net-benefit 95% scenario-bootstrap interval: [+0.023, +0.219]
- qwen3.5:9b_minus_qwen3.5:2b: +0.104, 95% interval [-0.062, +0.281]

## Retrieval decomposition

- Cases with retrieval context: 768
- Retrieval failures: 116
- Utilization failures: 252
- Correct outcomes with correct-label retrieval: 400

Correct-label retrieval is a reproducible proxy, not human-judged semantic relevance.

## Qwen 9B + RAG versus TF-IDF by scenario

Qwen 9B + RAG wins 16 scenarios, ties 9, and loses 7 to TF-IDF.

| TF-IDF-favored scenario | 9B + RAG acc. | TF-IDF acc. | Difference |
| --- | ---: | ---: | ---: |
| scenario_005 | 0.000 | 1.000 | -1.000 |
| scenario_007 | 0.917 | 1.000 | -0.083 |
| scenario_017 | 0.917 | 1.000 | -0.083 |
| scenario_020 | 0.917 | 1.000 | -0.083 |
| scenario_026 | 0.500 | 1.000 | -0.500 |
| scenario_028 | 0.500 | 1.000 | -0.500 |
| scenario_032 | 0.333 | 1.000 | -0.667 |

## Interpretation boundary

This report is generated from saved predictions and does not rerun an LLM. The complete canonical 2B and 9B full-session predictions are included. Model-size contrasts remain associations on 32 synthetic causal scenarios; they do not establish that scale alone caused the observed RAG difference.
