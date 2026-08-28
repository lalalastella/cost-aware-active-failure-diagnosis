# A4 Controlled-Retrieval Experiment Decision

## Status

A4 is complete for the frozen 32-clean-scenario pilot. Both Qwen 2B and Qwen 9B
have 224 condition results covering seven conditions. The 9B run has zero prediction
errors. The 2B run has one reproducible invalid all-zero probability response under
`hard_only`; it remained invalid on two identical retries and is counted as incorrect,
not replaced by a fabricated prediction.

## Main measured results

| Model | Condition | Accuracy | Macro F1 | Difference from no retrieval |
| --- | --- | ---: | ---: | ---: |
| 2B | No retrieval | 0.438 | 0.359 | — |
| 2B | Natural Top-3 | 0.406 | 0.390 | -0.031 |
| 2B | Natural Top-2 | 0.469 | 0.461 | +0.031 |
| 2B | Gold only | 0.688 | 0.661 | +0.250 |
| 2B | Hard only | 0.281 | 0.274 | -0.156 |
| 2B | Gold + hard | 0.281 | 0.204 | -0.156 |
| 2B | Random distractors | 0.406 | 0.359 | -0.031 |
| 9B | No retrieval | 0.719 | 0.701 | — |
| 9B | Natural Top-3 | 0.781 | 0.770 | +0.062 |
| 9B | Natural Top-2 | 0.875 | 0.875 | +0.156 |
| 9B | Gold only | 0.906 | 0.912 | +0.188 |
| 9B | Hard only | 0.719 | 0.712 | +0.000 |
| 9B | Gold + hard | 0.781 | 0.796 | +0.062 |
| 9B | Random distractors | 0.719 | 0.727 | +0.000 |

Scenario bootstrap supports a positive Gold-only effect for both models. The 2B
Gold-only difference is +0.250 with 95% CI [+0.094, +0.438]; the 9B difference is
+0.188 with 95% CI [+0.062, +0.344]. The 2B Gold-plus-hard condition is harmful,
-0.156 with 95% CI [-0.281, -0.031]. Other pilot differences remain uncertain.

## Interpretation

- Relevant demonstrations can materially improve both models.
- Qwen 2B is fragile to hard or conflicting retrieved context.
- Qwen 9B is substantially more robust to distractors in this pilot.
- Natural Top-2 outperforming Natural Top-3 suggests retrieval depth/context noise is
  a useful selective-RAG signal, but the 32-scenario pilot does not establish a
  universal optimum.
- Same-label Gold is still a proxy and requires the planned C1 human relevance audit.

## Decision

Proceed to A5 Selective RAG. The controlled results provide useful separation between
helpful and harmful contexts, especially for Qwen 2B. A5 must select thresholds using
development data only and compare Never, Always, heuristic, learned, random, and
Oracle gates. Invalid model output remains an explicit reliability outcome.

Machine-readable metrics and the generated table are stored under
`output/research/phase-2-analysis/`.
