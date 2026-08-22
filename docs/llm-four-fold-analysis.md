# Qwen 3.5 2B Four-Fold LLM/RAG Analysis

## Experimental scope

This is the canonical four-fold comparison for the local low-memory model. It uses
the same frozen `qwen3.5:2b` model in two conditions: instruction-only and the same
model with training-only TF-IDF retrieval. No model is trained or fine-tuned.

- 32 independent clean scenarios, one held-out scenario per label in each fold
- Four scenario-group folds with eight test scenarios per fold
- Seed 175, temperature 0, thinking disabled
- RAG `k=3`, 4096 context tokens, 512 generated-token ceiling
- Prompt versions `diagnosis-v5` and `rag-diagnosis-v5`
- Strict execution: 64 provider calls, zero provider or prediction errors
- Hardware: the current Apple Silicon Mac; latency is not compared with the earlier
  Windows/NVIDIA smoke test

Canonical run IDs:

1. Fold 0: `20260822T170051Z_6c7db57d6d`
2. Fold 1: `20260822T184517Z_944c2f67b0`
3. Fold 2: `20260822T185041Z_3f944dd556`
4. Fold 3: `20260822T185705Z_8b767acfe7`

## Results

| Condition | Accuracy mean +/- std | Macro F1 mean +/- std | Top-3 recall mean +/- std | Brier mean +/- std | Mean latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instruction only | 0.438 +/- 0.217 | 0.367 +/- 0.204 | 0.750 +/- 0.177 | 0.672 +/- 0.089 | 19.60 s |
| + RAG | 0.344 +/- 0.062 | 0.255 +/- 0.064 | 0.812 +/- 0.161 | 0.725 +/- 0.047 | 20.89 s |

The pooled 32-scenario results are 0.438 accuracy and 0.409 macro F1 for
instruction-only, versus 0.344 accuracy and 0.274 macro F1 for RAG. Fold means are
the primary cross-validation summary; pooled macro F1 is included because macro F1
is nonlinear and should not be reconstructed by averaging per-label counts by hand.

RAG therefore does not support the proposal's hypothesized macro-F1 improvement for
this 2B model. It lowers top-1 accuracy by 0.094 and the fold-mean macro F1 by 0.111.
It does, however, increase top-3 recall by 0.063. Retrieval sometimes moves the true
cause into the candidate set without making it the highest-probability prediction.

## Paired outcome analysis

| Paired result | Count |
| --- | ---: |
| RAG corrected an instruction error | 4 |
| RAG changed a correct answer to an error | 7 |
| Both conditions correct | 7 |
| Both conditions wrong | 14 |

For all four helped cases, the correct label appeared in the retrieved top three.
It was ranked first in three of the four. This shows that relevant retrieval can help
the small model correct some ambiguous decisions.

However, the correct label also appeared in the retrieved top three for six of the
seven harmed cases and was ranked first for four. In only two of the seven harmed
cases did the final RAG prediction match any retrieved label. Direct copying of the
retrieved labels is therefore not the main explanation. The more defensible
interpretation is that the additional demonstrations changed the 2B model's decision
boundary inconsistently, even when retrieval contained strong correct evidence.

## Changed cases

| Outcome | Fold | Incident | Truth | Instruction | RAG | Ranked retrieved labels |
| --- | ---: | --- | --- | --- | --- | --- |
| Helped | 0 | `incident_005_v00` | configuration error | network | configuration error | configuration, resource, dependency |
| Helped | 0 | `incident_031_v00` | inconsistent state | configuration | inconsistent state | state, state, dependency |
| Harmed | 0 | `incident_019_v00` | performance | performance | configuration | performance, configuration, performance |
| Helped | 1 | `incident_032_v00` | inconsistent state | configuration | inconsistent state | state, state, configuration |
| Harmed | 1 | `incident_018_v00` | performance | performance | network | performance, performance, configuration |
| Helped | 2 | `incident_013_v00` | network | configuration | network | dependency, network, performance |
| Harmed | 2 | `incident_022_v00` | resource exhaustion | resource exhaustion | network | dependency, configuration, resource |
| Harmed | 3 | `incident_006_v00` | configuration | configuration | network | performance, performance, network |
| Harmed | 3 | `incident_025_v00` | schema mismatch | schema mismatch | configuration | schema, schema, network |
| Harmed | 3 | `incident_021_v00` | resource exhaustion | resource exhaustion | inconsistent state | configuration, configuration, resource |
| Harmed | 3 | `incident_017_v00` | performance | performance | network | performance, performance, state |

## Conclusions and limitations

1. The local 2B pipeline is operational and schema reliable: all 64 calls completed
   without a fallback or parsing error.
2. Training-only RAG improves candidate coverage but not final top-1 diagnosis for
   this small model and prompt configuration.
3. Retrieval quality alone is insufficient. Several harmed cases retrieved the
   correct label at rank one, indicating that model capacity, prompt sensitivity,
   or evidence integration is a bottleneck.
4. Fold 3 is influential: instruction-only reached 0.750 accuracy while RAG reached
   0.250. Reporting fold variation is essential.
5. The sample contains only 32 synthetic causal scenarios. These findings do not
   establish production generalization.
6. A larger frozen model is the next useful model-capacity comparison if suitable
   hardware is available. Changing prompts after seeing these results would require
   a new, explicitly versioned experiment rather than replacing this canonical run.

The machine-readable audit is generated with:

```bash
python3 scripts/analyze_llm_four_fold.py \
  output/llm-experiments/20260822T170051Z_6c7db57d6d \
  output/llm-experiments/20260822T184517Z_944c2f67b0 \
  output/llm-experiments/20260822T185041Z_3f944dd556 \
  output/llm-experiments/20260822T185705Z_8b767acfe7
```
