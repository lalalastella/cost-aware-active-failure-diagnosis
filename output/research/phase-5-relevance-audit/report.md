# C1-A Automated Retrieval-Relevance Audit

## Scope and boundary

- Clean query scenarios: 32
- Unique query-demonstration pairs: 132
- Conditions audited: Natural Top-3, Gold-only, and hard-only
- Two isolated LLM judges used different frozen rubrics and sample order; a third pass resolved disagreements.
- This is an automated diagnostic audit, not a human relevance study.

## Agreement

- Raw agreement: 0.780
- Quadratic weighted Cohen's kappa: 0.832
- Adjudicated disagreements: 29

## Resolved relevance

| Label | Count |
| --- | ---: |
| irrelevant | 41 |
| partially_relevant | 46 |
| potentially_misleading | 26 |
| relevant | 19 |

## Same-label proxy

Of 64 same-label Gold-proxy pairs, 64 were resolved as relevant or partially relevant (useful precision 1.000).

## By retrieval condition

| Condition | Pairs | Useful rate | Misleading rate |
| --- | ---: | ---: | ---: |
| natural_top3 | 96 | 0.438 | 0.229 |
| gold_only | 64 | 1.000 | 0.000 |
| hard_only | 64 | 0.000 | 0.375 |

## Natural retrieval and saved Help/Harm outcomes

| Model | Outcome | Queries | Useful context rate | Misleading context rate |
| --- | --- | ---: | ---: | ---: |
| qwen3.5:2b | both_correct | 9 | 0.370 | 0.148 |
| qwen3.5:2b | both_wrong | 14 | 0.452 | 0.238 |
| qwen3.5:2b | harmed | 5 | 0.533 | 0.333 |
| qwen3.5:2b | helped | 4 | 0.417 | 0.250 |
| qwen3.5:9b | both_correct | 22 | 0.424 | 0.258 |
| qwen3.5:9b | both_wrong | 6 | 0.389 | 0.278 |
| qwen3.5:9b | harmed | 1 | 0.333 | 0.000 |
| qwen3.5:9b | helped | 3 | 0.667 | 0.000 |

These 32-scenario outcome groups are descriptive. Several Help/Harm cells contain only one to five queries, so they do not support a causal or significance claim.

## Selective gate behavior on clean queries

| Model | Gate | Natural Top-3 group | Queries | RAG invocation rate |
| --- | --- | --- | ---: | ---: |
| qwen3.5:2b | confidence | no_misleading | 18 | 0.222 |
| qwen3.5:2b | confidence | contains_misleading | 14 | 0.143 |
| qwen3.5:9b | learned | no_misleading | 18 | 0.444 |
| qwen3.5:9b | learned | contains_misleading | 14 | 0.071 |

Neither gate was trained on C1-A labels. Lower invocation on queries whose Natural Top-3 contains a judged misleading case is therefore a post-hoc descriptive alignment, not evidence that the gate learned semantic relevance.

## Interpretation

The audit tests whether the benchmark's deterministic same-label proxy corresponds to judged diagnostic usefulness and whether natural retrieval quality differs across saved RAG Help/Harm outcomes. Because all judgments are model-generated, the results support automated error analysis only; a small human calibration subset remains the strongest follow-up.
