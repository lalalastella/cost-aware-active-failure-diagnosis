# A6 Statistical Analysis and Reporting

## Status

A6 is complete. The pipeline regenerates scenario-bootstrap intervals, four-fold
descriptives, supplementary paired McNemar tests, Markdown and LaTeX tables, and an
accuracy–RAG-invocation figure from validated A5 artifacts.

## Supported conclusions

- For Qwen 2B, the confidence gate improves accuracy over Never RAG by 0.055 with
  scenario 95% CI [0.016, 0.107]. Its +0.044 difference over Always RAG remains
  uncertain because the scenario interval is [-0.042, 0.135].
- For Qwen 9B, the learned gate improves over Never RAG by 0.117 with scenario 95%
  CI [0.029, 0.219]. Its +0.003 difference over Always RAG is not supported as an
  accuracy improvement: CI [-0.021, 0.023].
- The defensible 9B claim is therefore accuracy preservation with much lower RAG
  use (0.344 versus 1.000), fewer harmful switches (6 versus 14), and lower estimated
  sequential latency (2.703s versus 4.050s).

## Interpretation limits

The primary uncertainty unit is the 32 independent scenarios; the 384 variants are
correlated observations. McNemar tests are supplementary only. The benchmark is
synthetic, Gold relevance is a same-label proxy, latency is reconstructed from saved
calls, and the Oracle gate is unattainable. C1 human relevance review remains needed.

## Artifacts

- `output/research/phase-4-statistics/metrics.json`
- `output/research/phase-4-statistics/report.md`
- `output/research/phase-4-statistics/selective-rag-table.tex`
- `output/research/phase-4-statistics/accuracy-invocation-frontier.svg`
- `output/research/phase-4-statistics/validation.json`
