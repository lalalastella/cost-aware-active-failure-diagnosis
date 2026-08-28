# A3 Controlled Retrieval Context Audit

## Scope

- Clean held-out queries: 32
- Conditions: 7
- Query-condition sets: 224
- Controlled context length: 2
- Canonical natural reference length: 3
- Held-out scenario leakage: 0
- Gold positions: {1: 16, 2: 16}
- Mean hard-distractor similarity: 0.350
- Mean random-distractor similarity: 0.275

## Conditions

| Condition | Cases | Contract |
| --- | ---: | --- |
| none | 0 | Instruction-only control |
| natural_top3 | 3 | Canonical TF-IDF ranking |
| natural_top2 | 2 | Context-length-matched natural control |
| gold_only | 2 | Both cases share the query label under the frozen proxy |
| hard_only | 2 | Highest-similarity wrong-label cases |
| gold_plus_hard | 2 | One gold proxy plus one hard distractor; order balanced |
| random_distractors | 2 | Deterministically sampled wrong-label cases |

## Example query

- Incident: `incident_001_v00`
- Fold: 0
- Evaluation label: `authentication_authorization`

| Condition | Ordered context labels | Ordered scenario IDs |
| --- | --- | --- |
| none | (none) | (none) |
| natural_top3 | authentication_authorization, inconsistent_system_state, timeout_performance_degradation | scenario_002, scenario_029, scenario_017 |
| natural_top2 | authentication_authorization, inconsistent_system_state | scenario_002, scenario_029 |
| gold_only | authentication_authorization, authentication_authorization | scenario_002, scenario_004 |
| hard_only | inconsistent_system_state, timeout_performance_degradation | scenario_029, scenario_017 |
| gold_plus_hard | authentication_authorization, inconsistent_system_state | scenario_002, scenario_029 |
| random_distractors | network_communication, resource_exhaustion | scenario_013, scenario_022 |

## Interpretation boundary

Gold is defined by the existing same-root-cause-label proxy. It is not human-judged semantic relevance. The context artifact contains hidden labels for offline construction and auditing; only the selected demonstration content is passed to the model. No LLM call was made during A3.
