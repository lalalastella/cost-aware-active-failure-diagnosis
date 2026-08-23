# Qwen 3.5 2B Four-Fold RAG Error Analysis

## Scope

- Independent clean scenarios: 32
- Folds: 0, 1, 2, 3
- Conditions: the same frozen `qwen3.5:2b` model, instruction-only vs. training-only TF-IDF RAG
- Retrieval depth: 3
- This analysis reconstructs retrieval from each saved manifest; it does not rerun the LLM.

## Four-fold results

| Condition | Accuracy mean +/- std | Macro F1 mean +/- std | Top-3 mean +/- std | Brier mean +/- std | Mean latency | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Instruction only | 0.438 +/- 0.217 | 0.367 +/- 0.204 | 0.750 +/- 0.177 | 0.672 +/- 0.089 | 19.60 s | 0 / 32 |
| + RAG | 0.344 +/- 0.062 | 0.255 +/- 0.064 | 0.812 +/- 0.161 | 0.725 +/- 0.047 | 20.89 s | 0 / 32 |

## Paired prediction outcomes

- RAG helped: 4
- RAG harmed: 7
- Both correct: 7
- Both wrong: 14

## Retrieval audit by outcome

| Outcome | Cases | Correct label at rank 1 | Correct label in top 3 | RAG prediction appears in retrieved labels |
| --- | ---: | ---: | ---: | ---: |
| rag_helped | 4 | 75.0% | 100.0% | 100.0% |
| rag_harmed | 7 | 57.1% | 85.7% | 28.6% |
| both_correct | 7 | 57.1% | 100.0% | 100.0% |
| both_wrong | 14 | 50.0% | 78.6% | 57.1% |

## Changed cases

| Outcome | Fold | Incident | Truth | Instruction | RAG | Retrieved labels (ranked) |
| --- | ---: | --- | --- | --- | --- | --- |
| rag_helped | 0 | `incident_005_v00` | configuration_error | network_communication | configuration_error | configuration_error, resource_exhaustion, external_dependency_failure |
| rag_helped | 0 | `incident_031_v00` | inconsistent_system_state | configuration_error | inconsistent_system_state | inconsistent_system_state, inconsistent_system_state, external_dependency_failure |
| rag_harmed | 0 | `incident_019_v00` | timeout_performance_degradation | timeout_performance_degradation | configuration_error | timeout_performance_degradation, configuration_error, timeout_performance_degradation |
| rag_helped | 1 | `incident_032_v00` | inconsistent_system_state | configuration_error | inconsistent_system_state | inconsistent_system_state, inconsistent_system_state, configuration_error |
| rag_harmed | 1 | `incident_018_v00` | timeout_performance_degradation | timeout_performance_degradation | network_communication | timeout_performance_degradation, timeout_performance_degradation, configuration_error |
| rag_helped | 2 | `incident_013_v00` | network_communication | configuration_error | network_communication | external_dependency_failure, network_communication, timeout_performance_degradation |
| rag_harmed | 2 | `incident_022_v00` | resource_exhaustion | resource_exhaustion | network_communication | external_dependency_failure, configuration_error, resource_exhaustion |
| rag_harmed | 3 | `incident_006_v00` | configuration_error | configuration_error | network_communication | timeout_performance_degradation, timeout_performance_degradation, network_communication |
| rag_harmed | 3 | `incident_025_v00` | data_schema_mismatch | data_schema_mismatch | configuration_error | data_schema_mismatch, data_schema_mismatch, network_communication |
| rag_harmed | 3 | `incident_021_v00` | resource_exhaustion | resource_exhaustion | inconsistent_system_state | configuration_error, configuration_error, resource_exhaustion |
| rag_harmed | 3 | `incident_017_v00` | timeout_performance_degradation | timeout_performance_degradation | network_communication | timeout_performance_degradation, timeout_performance_degradation, inconsistent_system_state |

## Interpretation

- For this frozen 2B model, RAG does not improve top-1 accuracy or macro F1 across the four folds.
- RAG improves top-3 recall, so retrieval sometimes moves the correct cause into the candidate set without making it the top prediction.
- The helped/harmed and retrieval-alignment rates above separate useful retrieval from likely retrieval-induced label bias.
- These results cover 32 synthetic causal scenarios and should not be presented as production generalization.
