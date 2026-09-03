# Presentation Outline - Selective and Cost-Aware Failure Diagnosis

Use this as an 8-10 minute current-project presentation. Storyline: **problem ->
leakage-safe benchmark -> baseline -> RAG reliability -> controlled evidence ->
Selective RAG -> statistical limits -> conclusion**.

## Slide 1 - Problem and contribution

**Title:** When should a diagnostic system retrieve prior incidents?

- Software incidents begin with incomplete, noisy, or misleading evidence.
- The system predicts one of eight root causes and may acquire additional evidence.
- RAG can help, but irrelevant examples can also distract the model.
- Contribution: a leakage-controlled benchmark plus a Selective RAG gate that trades
  off diagnostic value, harm, latency, and model calls.

**Say:** We study when RAG works and whether the system can avoid retrieval when its
expected value is low.

## Slide 2 - System and evaluation boundary

```text
public incident -> instruction diagnosis -> gate -> keep diagnosis
                                         `-> retrieve -> RAG diagnosis
```

- 32 independent causal scenarios, eight labels, twelve variants each.
- 384 incidents per condition.
- Four scenario-group folds; every variant of a scenario stays in one fold.
- Public evidence, labels, and simulator outcomes remain separated.

**Say:** The scenario, not each generated variant, is the independent unit. Final
uncertainty intervals therefore resample 32 scenarios rather than 384 rows.

## Slide 3 - Original baselines

| Method | Macro F1 | Accuracy |
| --- | ---: | ---: |
| Manual rules | 0.590 | 0.654 |
| TF-IDF logistic regression | 0.583 | 0.630 |
| TF-IDF nearest neighbor | 0.531 | 0.576 |
| Majority | 0.028 | 0.125 |

- After B0 calibration, rule-based, fixed-order, and cheapest-first each reach 0.906
  final active accuracy; rule-based has the lowest average cost at 3.25.
- All six policies now have positive mean entropy reduction (+0.628 to +0.983).

**Say:** B0 fixes the updater's probability behavior. Paired accuracy gains are
resolved for some policies, so we should not claim one universal winner.

## Slide 4 - Frozen LLM and natural RAG

| Model | Instruction accuracy | RAG accuracy | RAG macro F1 |
| --- | ---: | ---: | ---: |
| Qwen 2B | 0.401 | 0.411 | 0.375 |
| Qwen 9B | 0.677 | 0.792 | 0.780 |

- 2B: RAG helps 49 incidents and harms 45.
- 9B: RAG helps 58 incidents and harms 14.

**Say:** A stronger model benefits more consistently, but aggregate accuracy alone
does not separate retrieval failure from failure to use retrieved evidence.

## Slide 5 - Controlled retrieval experiment

Seven conditions: no retrieval; Natural Top-3; Natural Top-2; Gold-only proxy;
hard-only; Gold plus hard; and random distractors.

| Model | No retrieval | Gold only | Hard only | Gold + hard |
| --- | ---: | ---: | ---: | ---: |
| Qwen 2B | 0.438 | 0.688 | 0.281 | 0.281 |
| Qwen 9B | 0.719 | 0.906 | 0.719 | 0.781 |

**Say:** Both models can use relevant examples, but 2B is more fragile to conflicting
evidence. One 2B hard-only response repeatedly returned an invalid all-zero
probability vector and remains counted as a failure.

## Slide 6 - Selective RAG design

Compare Never, Always, Random, instruction-confidence, retrieval-quality, learned
logistic, and Oracle gates.

Deployable features include instruction confidence/entropy, retrieval similarity
and margin, retrieved-label agreement, and whether Top-1 agrees with the instruction
prediction. Test truth, hidden perturbation type, and scenario ID are forbidden.

**Say:** Every deployable threshold and learned weight is fit on three folds and
applied to the held-out fourth fold.

## Slide 7 - Selective RAG results

| Model and policy | Accuracy | RAG rate | Harmed | Mean calls | Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B Always | 0.411 | 1.000 | 45 | 2.000 | 2.066s |
| 2B Confidence | 0.456 | 0.284 | 3 | 1.284 | 1.328s |
| 9B Always | 0.792 | 1.000 | 14 | 2.000 | 4.050s |
| 9B Learned | 0.794 | 0.344 | 6 | 1.344 | 2.703s |

**Visual:** `output/research/phase-4-statistics/accuracy-invocation-frontier.svg`

**Say:** Selective RAG is especially useful for 2B. For 9B, it retains measured
accuracy while using roughly one-third of the RAG calls.

## Slide 8 - What statistics support

- 2B Confidence vs Never: +0.055, scenario 95% CI [+0.016, +0.107].
- 2B Confidence vs Always: +0.044, CI [-0.042, +0.135].
- 9B Learned vs Never: +0.117, CI [+0.029, +0.219].
- 9B Learned vs Always: +0.003, CI [-0.021, +0.023].

**Say:** We can claim improvement over Never RAG. For 9B versus Always RAG, the
supported claim is comparable accuracy with substantially lower retrieval use,
harm, and latency—not statistically higher accuracy.

## Slide 9 - Limitations

- Synthetic benchmark with only 32 independent scenarios.
- Same-label Gold is a proxy, not human semantic relevance.
- C1-A is an automated dual-LLM audit, not a substitute for human judgment; it finds
  Natural Top-3 only 43.8% useful and 22.9% potentially misleading.
- Latency is reconstructed from saved calls and depends on hardware.
- Oracle is unattainable and shown only as an upper bound.
- The legacy updater had negative mean entropy reduction; B0 traced this to text
  dilution and multi-observation distribution shift. The calibrated Bayesian
  updater produces positive mean entropy reduction for all six policies.
- External generalization and optional human calibration remain future work.

**Say:** Sixty-four automated tests and artifact validation establish internal
reproducibility, not production generalization.

## Slide 10 - Conclusion

> RAG is not uniformly beneficial. Smaller models are more vulnerable to distracting
> evidence, while a leakage-controlled Selective RAG policy can preserve diagnostic
> performance and reduce harmful retrieval, model calls, and latency.

Next steps: B1 unified action-policy comparison, optional human calibration of
C1-A, and more independent scenarios or external evaluation.

## Optional demonstration

Replay `incident_021_v00` with `python3 scripts/run_saved_demo.py`. Show the TF-IDF
baseline failure, the saved Qwen 9B + RAG success, and the two-action active correction
at total cost 3. Then show the controlled-retrieval and Selective RAG figures. Prefer
validated saved artifacts over a live 9B dependency, and identify the replay honestly.

## Current presentation assets

- Controlled study: `output/research/phase-2-analysis/report.md`
- Selective RAG: `output/research/phase-3-selective-rag/report.md`
- Statistical report: `output/research/phase-4-statistics/report.md`
- Figure: `output/research/phase-4-statistics/accuracy-invocation-frontier.svg`
- Architecture figure: `output/presentation/figures/figure-1-active-diagnosis-pipeline.svg`
- Offline baseline figure: `output/presentation/figures/figure-2-offline-classifier-macro-f1.svg`
- Active-policy cost figure: `output/presentation/figures/figure-3-average-diagnostic-cost.svg`
- End-to-end demo figure: `output/presentation/figures/figure-4-demo-incident-021-flow.svg`
- Controlled retrieval figure: `output/presentation/figures/figure-5-controlled-retrieval-help-harm.svg`
- Selective RAG trade-off figure: `output/presentation/figures/figure-6-selective-rag-tradeoff.svg`
- Recording guide: `docs/video-demo-guide.md`
- LaTeX table: `output/research/phase-4-statistics/selective-rag-table.tex`
- Current status report: `docs/project-status-report.md`
- Research decisions: `docs/research-expansion-plan.md`
