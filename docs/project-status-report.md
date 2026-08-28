# CS 175: Project in AI, Summer 10w 2026

## Project Progress Report

### Cost-Aware Active Failure Diagnosis with Retrieval-Augmented Language Models

**Group 8**  
Bingxi Jiang (bingxij)  
Stella Jiang (yuxuj10)  
Updated August 29, 2026

## 1. Project Summary

This project develops a decision-support system for diagnosing failures in software
services and APIs when the available evidence is incomplete, noisy, or misleading.
The system ranks eight root-cause categories, retrieves related training incidents,
and selects diagnostic actions while tracking both the information gained and the
cost of each test. A deterministic simulator returns action outcomes so the system
can update its diagnosis over a multi-step episode.

The offline research pipeline is now implemented end to end. It includes a
leakage-controlled synthetic dataset, four scenario-group cross-validation folds,
four non-LLM classifiers, scenario-deduplicated retrieval, six active-diagnosis
policies, robustness experiments, feature ablations, saved diagnostic traces, and
independent artifact validation. The provider-neutral LLM path is also implemented
and locally verified with frozen `qwen3.5:9b` and `qwen3.5:2b` models, each tested
with and without training-only retrieval. No LLM training or fine-tuning is used.

The original validated run `20260814T170401Z_fd72c8094b` establishes the
classification, retrieval, robustness, and legacy active-policy baselines. The
corrected active-diagnosis run is `20260828T214559Z_10474df3d2`. The main findings
are:

- Manual rules have the highest mean macro F1 at 0.590, but their fold standard
  deviation is 0.160. TF-IDF with logistic regression is numerically close at
  0.583 macro F1 and is more stable across folds (standard deviation 0.052).
- Training-only retrieval reaches Precision@3 of 0.423, Recall@3 of 0.634, and MRR
  of 0.689 under a same-root-cause relevance definition.
- B0 traced the legacy updater's negative entropy reduction to repeated TF-IDF
  text dilution and a single-observation versus multi-observation distribution
  shift. A train-only Bayesian outcome updater corrects this behavior: all six
  policies now have positive mean entropy reduction (+0.628 to +0.983).
- Rule-based, fixed-order, and cheapest-first each reach 0.906 final accuracy.
  Rule-based has the lowest average cost at 3.25; cost-adjusted EIG reaches 0.844
  accuracy at 3.31 cost. Because only some paired accuracy differences are
  statistically resolved, the strongest B0 conclusion is improved probability
  quality and cost behavior rather than universal policy superiority.
- In the complete four-fold comparison, frozen 9B + RAG reaches 0.792 +/- 0.134
  accuracy and 0.780 +/- 0.145 macro F1, exceeding TF-IDF at 0.630 and 0.583.
  RAG improves 9B accuracy on every fold. Both full LLM sessions contain 768
  predictions with zero prediction or provider errors.

These are synthetic-data results from 32 independent causal scenarios. The 384
generated incident rows are correlated variants and must not be interpreted as 384
independent production incidents.

The subsequent A0-A6 research expansion is also complete. Controlled retrieval
experiments isolate relevant, hard, mixed, and random contexts. A grouped
cross-fitted Selective RAG policy then decides whether retrieval is worth its
distraction and inference cost. For Qwen 9B, the learned gate preserves Always-RAG
accuracy (0.794 versus 0.792) while reducing the RAG invocation rate from 1.000 to
0.344, harmful switches from 14 to 6, and estimated sequential latency from 4.050
seconds to 2.703 seconds. Scenario bootstrap does not support describing the 0.002
accuracy difference as an improvement; the supported claim is accuracy preservation
with lower retrieval use, harm, and latency.

C1-A subsequently audits retrieval relevance without exposing hidden labels or model
outcomes to the judges. Across 132 unique pairs, two isolated LLM judges achieve
0.780 raw agreement and 0.832 quadratic weighted Cohen's kappa; a third pass resolves
29 disagreements. The same-label Gold proxy is judged useful for 64/64 pairs, while
Natural Top-3 is 43.8% useful and 22.9% potentially misleading. This is explicitly an
automated diagnostic audit, not a human relevance study.

B0 subsequently audits the sequential belief update itself. Outcome likelihoods
are fit from training scenarios only, while additive smoothing and update strength
are selected on validation transitions. Held-out test labels are used only for final
evaluation. The corrected canonical run reproduces the non-active baseline results,
passes 1,040 independent artifact checks with zero failures, and preserves the
legacy updater as a reproducible control.

## 2. Approach/Algorithm

### 2.1 Incident environment and taxonomy

Diagnosis is modeled as a partially observed sequential decision process with a
hidden root cause. The root-cause variable belongs to eight frozen categories:
authentication/authorization, configuration error, network communication, external
dependency failure, resource exhaustion, timeout/performance degradation,
inconsistent system state, and data/schema mismatch.

An incident state contains natural-language evidence, structured system
measurements, prior diagnostic observations, the available action catalog, action
count, and accumulated cost. Every generated incident exposes the same ten action
names and costs so action availability cannot leak the label. Scenario-specific
outcomes remain private in the simulator oracle until an action is executed.

### 2.2 Dataset generation and evaluation design

The dataset contains 32 manually authored causal scenarios, four per root-cause
label. Each scenario produces twelve paired variants: clean, paraphrased, five
single-field missingness conditions, irrelevant noise, numeric jitter, paraphrase
plus noise, multiple missing fields, and combined stress. This creates 384 public
incident states, 48 per label.

Public evidence, ground-truth labels, and future simulator outcomes are stored in
separate artifacts. Feature construction never receives labels, oracle outcomes,
incident IDs, scenario IDs, or perturbation tags. All variants of one causal
scenario stay in the same fold.

The final evaluation replaces the earlier 22/5/5 group split with four stratified
scenario-group folds. Each fold holds out exactly one scenario from every label, or
8 scenarios and 96 generated variants. The other 24 scenarios are available for
training within that outer fold. Rotating the held-out fold evaluates every causal
scenario exactly once while preventing variant leakage.

### 2.3 Classification and retrieval

The offline classification suite compares:

1. majority-class prediction;
2. manually specified diagnostic rules;
3. native TF-IDF features with multinomial logistic regression; and
4. TF-IDF nearest-neighbor classification.

Each classifier returns probabilities over the same eight-label ordering. Macro F1
is the primary classification metric; accuracy, scenario-aggregated accuracy,
top-three recall, Brier score, log loss, per-label support, and confusion matrices
are saved for audit.

The retriever is fit only on training scenarios and returns at most one
representative per scenario. Precision@3, Recall@3, and mean reciprocal rank are
computed using same-root-cause label as the relevance proxy. This definition is
reproducible but broader than expert judgments of incident similarity, so retrieval
scores should be interpreted as an optimistic proxy rather than a production
retrieval assessment.

### 2.4 Active diagnosis and cost-aware selection

At diagnostic step `t`, the state is

```text
s_t = (e_0, o_1, ..., o_t, A_t, n_t, C_t),
```

where `e_0` is the initial evidence, `o_j` is an observation returned by an executed
action, `A_t` is the remaining action set, `n_t` is the action count, and `C_t` is
accumulated cost. An action cannot be executed twice. All policies use the same
maximum of four actions, maximum cost of eight, initial states, and stopping rule.

The six offline policies are random, fixed order, cheapest first, rule based,
expected information gain (EIG), and cost-adjusted expected information gain. For
belief distribution `p_t(y)`, entropy is

```text
H(Y | s_t) = -sum_y p_t(y) log p_t(y).
```

The cost-aware policy selects

```text
a* = argmax_a EIG(a | s_t) / cost(a).
```

Outcome likelihoods are estimated from training-only simulator outcomes. The B0
updater applies a Bayesian correction,

```text
p_(t+1)(y) proportional_to p_t(y) * P(o_t | a_t, y)^lambda,
```

where additive smoothing and update strength `lambda` are selected on validation
transitions. Held-out test labels are used only for final evaluation. This permits
sequential belief updates without exposing held-out outcomes during fitting.

### 2.5 LLM and RAG implementation status

The codebase includes an instruction-only classifier, a retrieval-augmented
classifier, and LLM action-selection adapters. The executable provider adapter
targets local Ollama and uses one frozen model in both conditions. RAG changes only
the prompt by adding TF-IDF cases retrieved from the training split.

The repaired structured-output path disables hidden thinking, declares all eight
probability fields, constrains evidence to at most three IDs visible in the current
incident, and caps generation at 512 tokens. Failed calls and validation errors are
retained in predictions and per-call audits. Balanced smoke sampling selects one
clean held-out scenario per label, and strict mode returns a non-zero exit code for
any fallback.

Both `qwen3.5:9b` and `qwen3.5:2b` completed all four folds and all twelve
variants: 384 unique held-out cases per condition and 768 calls per session, with
zero prediction or provider errors. The 9B + RAG result is the strongest measured
classifier. TF-IDF remains the efficient live-demo baseline for an 8 GB Mac; the
6.6 GB 9B model was evaluated on the Windows/NVIDIA development machine.

## 3. Schedule/Milestones, Remaining Goals and Challenges

### 3.1 Progress against the original schedule

| Milestone | Planned target | Current status | Evidence |
| --- | --- | --- | --- |
| Week 1 | Freeze taxonomy, schema, costs, metrics, and pilot scenarios | Complete | Frozen eight-label schema and validated scenario contracts |
| Week 2 | Expand scenarios; build generator, simulator, and safe split | Complete | 32 scenarios, 384 incidents, four stratified group folds |
| Week 3 | Implement traditional baselines and retrieval | Complete | Four classifiers, retrieval metrics, predictions, confusion matrices |
| Week 4 | Implement active diagnosis, LLM, and RAG paths | Complete | Six offline policies plus verified local LLM/RAG adapters |
| Week 5 | Validate results, finish model runs, report, demo, presentation | Complete | Offline and full 2B/9B results validated; presentation assets generated |
| Expansion A0-A6 | Analyze RAG reliability, control context, implement Selective RAG, add statistics | Complete | Controlled results, grouped gates, bootstrap intervals, reports, tables, and figures |
| Expansion C1-A | Audit retrieval relevance with isolated automated judges | Complete | 132 blind pairs, two judges, adjudication, agreement, and Help/Harm analysis |
| Expansion B0 | Audit and calibrate the sequential belief updater | Complete | Root cause isolated; six calibrated policies validated on held-out scenarios |

The current automated test suite contains 64 tests across classifiers, dataset,
features, generation, LLM contracts, models, policies, quality, retrieval,
scenarios, simulation, LLM sessions, controlled retrieval, selective gates, and
scenario-aware statistics, relevance-audit, and updater contracts. All 64 pass. The independent
experiment validator recomputed 1,040 classification, retrieval, robustness, ablation, active-policy,
budget, confusion-matrix, trace, and SVG checks with zero failures.

### 3.2 Remaining development targets

1. Compare rule-based, LLM-only, RAG-LLM, and hybrid action selection on the frozen
   B0 state under identical action and cost budgets.
2. Optionally calibrate C1-A with a small two-reviewer human subset.
3. Add independently authored scenarios or an external evaluation set to test
   generalization beyond the 32 synthetic causal scenarios.
4. Optionally compare sentence-transformer retrieval after the core Selective RAG
   contribution.

### 3.3 Current limitations and anticipated challenges

The largest limitation is effective sample size. Although the dataset contains 384
rows, only 32 causal scenarios are independent. Four scenarios per label produce
wide fold uncertainty, especially for manual rules. Model rankings should therefore
be described as baseline evidence rather than definitive superiority.

The simulator is deterministic and synthetic. Production diagnostics include
ambiguous, delayed, noisy, and sometimes contradictory observations. The current
environment is suitable for reproducible algorithm comparisons but likely
overstates the clarity of both retrieval and active evidence.

The legacy active updater became less certain after evidence because it repeatedly
appended observations to normalized TF-IDF text and evaluated multi-observation
states outside its single-observation training distribution. B0 replaces that
mechanism with a validation-calibrated Bayesian outcome update. Mean entropy
reduction is now positive for every measured policy, although the deterministic
synthetic oracle still likely overstates how cleanly real evidence updates beliefs.

Finally, retrieval relevance is label-based and may reward cases that share a broad
root-cause category without being operationally similar. The RAG experiment must
separate genuine evidence transfer from retrieved-label copying and must report
parse failures and unsupported explanations instead of silently discarding them.

## 4. Evaluation Results and Interpretation

### 4.1 Data and artifact validation

| Validation measure | Result |
| --- | ---: |
| Generated incidents | 384 |
| Independent base scenarios | 32 |
| Root-cause labels | 8 |
| Incidents / scenarios per label | 48 / 4 |
| Paired variant conditions | 12 |
| Automated tests passing | 64 / 64 |
| Dataset audit checks passing | 8 / 8 |
| Duplicate incident IDs | 0 |
| Duplicate feature rows | 0 |
| Independent experiment checks | 1,040 |
| Experiment-validation failures | 0 |

The validated run is ready to share with caveats. Validation establishes internal
consistency, leakage controls, metric reproducibility, and artifact integrity. It
does not establish real-world performance.

### 4.2 Classification results

| Model | Macro F1 | Accuracy | Scenario accuracy | Top-3 recall |
| --- | ---: | ---: | ---: | ---: |
| Manual rules | 0.590 +/- 0.160 | 0.654 | 0.688 | 0.812 |
| TF-IDF + logistic regression | 0.583 +/- 0.052 | 0.630 | 0.625 | 0.893 |
| TF-IDF nearest neighbor | 0.531 +/- 0.101 | 0.576 | 0.594 | 0.891 |
| Majority class | 0.028 +/- 0.000 | 0.125 | 0.125 | 0.375 |

Rules lead mean macro F1 by only 0.007, while their fold variation is more than
three times larger than TF-IDF logistic regression. TF-IDF also provides the best
top-three recall. For later active-diagnosis experiments, it is therefore the more
stable probabilistic baseline even though rules have a slightly higher mean F1.

### 4.3 Retrieval results

| Metric | Result |
| --- | ---: |
| Precision@3 | 0.423 |
| Recall@3 | 0.634 |
| Mean reciprocal rank | 0.689 |

The first same-label training scenario is often ranked near the top, but the top
three results are not consistently label-matched. In the full 9B experiment, RAG
raises accuracy from 0.677 to 0.792, macro F1 from 0.638 to 0.780, and top-three
recall from 0.872 to 0.945. The improvement is positive on every fold.

### 4.4 Full local LLM and RAG results

Every method uses the same four scenario-group folds, 32 scenarios, twelve
variants, and 384 held-out incidents. The LLM weights remain frozen; RAG adds only
training-fold examples to the prompt.

| Method | Accuracy | Macro F1 | Top-3 recall | Brier | Log loss | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 0.630 +/- 0.071 | 0.583 +/- 0.052 | 0.893 | 0.594 | 1.327 | 0 / 384 |
| qwen3.5:2b instruction only | 0.401 +/- 0.056 | 0.341 +/- 0.059 | 0.771 | 0.743 | 5.567 | 0 / 384 |
| qwen3.5:2b + RAG | 0.411 +/- 0.106 | 0.375 +/- 0.088 | 0.857 | 0.738 | 4.426 | 0 / 384 |
| qwen3.5:9b instruction only | 0.677 +/- 0.110 | 0.638 +/- 0.124 | 0.872 | 0.528 | 4.700 | 0 / 384 |
| qwen3.5:9b + RAG | **0.792 +/- 0.134** | **0.780 +/- 0.145** | **0.945** | **0.347** | 1.394 | 0 / 384 |

Qwen 9B + RAG exceeds TF-IDF accuracy on every fold: 0.698 vs. 0.688,
0.635 vs. 0.542, 0.979 vs. 0.688, and 0.854 vs. 0.604. In the paired
incident comparison, both methods are correct on 205 cases, 9B + RAG alone is
correct on 99, TF-IDF alone on 37, and neither on 43. Across the 32 independent
scenarios, 9B + RAG wins 16, ties 9, and loses 7.

The result supports 9B + RAG as the final measured classifier, but it is not a
universal win. Variants within a scenario are correlated, fold standard deviation
remains material, and 9B + RAG log loss is slightly worse than TF-IDF despite its
higher accuracy, indicating some overconfident remaining errors. Latency was
measured on the Windows/NVIDIA development machine and is not a Mac benchmark.

### 4.5 Active-diagnosis results

The active results aggregate 32 clean held-out episodes across the four folds.

| Policy | Final accuracy | Avg. actions | Avg. cost | Initially wrong cases corrected |
| --- | ---: | ---: | ---: | ---: |
| Rule based | 0.906 | 1.97 | 3.25 | 0.667 |
| Fixed order | 0.906 | 3.25 | 3.88 | 0.708 |
| Cheapest first | 0.906 | 3.19 | 3.81 | 0.708 |
| Cost-adjusted EIG | 0.844 | 2.25 | 3.31 | 0.542 |
| EIG | 0.812 | 2.16 | 4.19 | 0.417 |
| Random | 0.781 | 3.22 | 6.22 | 0.375 |

Initial accuracy is 0.688 for all policies. With the calibrated updater, every
policy improves final accuracy and reduces predictive entropy. Rule-based is the
lowest-cost policy and ties fixed-order and cheapest-first at 0.906 accuracy. Across
paired scenarios, the accuracy gains over the legacy updater are statistically
resolved for fixed-order and rule-based, but not for every policy. Therefore B0
supports a broad calibration and cost correction, not a universal ranking claim.

### 4.6 Robustness and feature ablations

For TF-IDF logistic regression, clean incidents reach 0.604 macro F1. Numeric jitter
does not degrade the result (0.620), but multiple missing fields reduce macro F1 to
0.505 and combined stress reduces it to 0.521. Paraphrase and paraphrase-plus-noise
reach 0.552 and 0.563. The model is therefore more sensitive to missing or reworded
evidence than to small numeric changes.

| Feature configuration | Macro F1 | Accuracy |
| --- | ---: | ---: |
| Truncated to 500 characters | 0.590 +/- 0.027 | 0.628 |
| Full TF-IDF model | 0.583 +/- 0.052 | 0.630 |
| Text only | 0.548 +/- 0.023 | 0.594 |
| Structured only | 0.454 +/- 0.081 | 0.497 |

Truncation is effectively tied with the full model, while structured-only features
lose substantial performance. The main signal is in the text, but structured
evidence still adds value beyond text alone.

### 4.7 Controlled retrieval and Selective RAG expansion

The 32-clean-scenario controlled study compares no retrieval, Natural Top-3,
Natural Top-2, Gold-only, hard-only, Gold-plus-hard, and random distractors. Gold is
defined by the reproducible same-root-cause proxy and is not treated as human-judged
semantic relevance.

| Model | Condition | Accuracy | Macro F1 |
| --- | --- | ---: | ---: |
| Qwen 2B | No retrieval | 0.438 | 0.359 |
| Qwen 2B | Gold only | 0.688 | 0.661 |
| Qwen 2B | Gold + hard | 0.281 | 0.204 |
| Qwen 9B | No retrieval | 0.719 | 0.701 |
| Qwen 9B | Gold only | 0.906 | 0.912 |
| Qwen 9B | Hard only | 0.719 | 0.712 |

The contrast shows that 2B can use relevant demonstrations but is fragile to a
conflicting example, while 9B is more robust. One 2B hard-only case produced an
invalid all-zero probability vector on the original attempt and two identical
retries; it remains an explicit model-output failure and is counted as incorrect.

Selective gates are fit with four-fold grouped cross-fitting. Thresholds and learned
weights use three folds and are applied to the held-out fold, so all twelve variants
of a causal scenario stay on one side of the boundary.

| Model and policy | Accuracy | Macro F1 | RAG rate | Harmed | Sequential latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2B Always RAG | 0.411 | 0.405 | 1.000 | 45 | 2.066s |
| 2B Confidence gate | 0.456 | 0.426 | 0.284 | 3 | 1.328s |
| 9B Always RAG | 0.792 | 0.792 | 1.000 | 14 | 4.050s |
| 9B Learned gate | 0.794 | 0.796 | 0.344 | 6 | 2.703s |

Scenario bootstrap supports the 2B Confidence gate over Never RAG (+0.055, 95% CI
[+0.016, +0.107]) and the 9B Learned gate over Never RAG (+0.117, 95% CI
[+0.029, +0.219]). The 9B Learned-versus-Always interval includes zero (+0.003,
95% CI [-0.021, +0.023]). Selective RAG therefore supports an accuracy-cost and
reliability result, not a claim of significantly higher 9B accuracy.

### 4.8 Automated retrieval-relevance audit

C1-A covers all 132 unique pairs appearing in Natural Top-3, Gold-only, and hard-only
contexts for the 32 clean scenarios. The two judges use different rubrics and sample
orders and cannot inspect true query labels, similarity, selection reason, model
predictions, or Help/Harm outcomes.

| Audit result | Value |
| --- | ---: |
| Raw judge agreement | 0.780 |
| Quadratic weighted Cohen's kappa | 0.832 |
| Adjudicated disagreements | 29 |
| Gold-proxy useful rate | 1.000 (64/64) |
| Natural Top-3 useful rate | 0.438 |
| Natural Top-3 potentially misleading rate | 0.229 |
| Hard-only potentially misleading rate | 0.375 |

The 9B learned gate invokes RAG on 0.071 of clean queries whose Natural Top-3
contains a judged misleading example, versus 0.444 when no retrieved example is
judged misleading. The gate was not trained on C1-A labels, so this is a post-hoc
descriptive alignment rather than evidence that it learned semantic relevance.

### 4.9 Further questions

- Which scenario and perturbation groups explain the seven cases where TF-IDF wins
  at scenario level?
- Does EIG-per-cost remain competitive when observations can be inconclusive or
  contradictory?
- Which confusion pairs persist after adding independent scenarios and
  human-authored wording?
- Do LLM-only, RAG-LLM, or hybrid action selectors improve the calibrated B0 state
  under the same action and cost budgets?

## 5. Resources Used

### 5.1 Implementation and experiment infrastructure

- Python 3.10 or later and the Python standard library implement the data contracts,
  deterministic generation, native TF-IDF models, retrieval, simulation, policies,
  metrics, persistence, and experiment orchestration.
- Pytest runs the 64 automated unit and integration tests. ReportLab generates the
  course PDF; Git and GitHub preserve version history and collaboration.
- Ollama provides local inference for the frozen `qwen3.5:2b` and `qwen3.5:9b`
  model tags. Neither model is trained or fine-tuned in this project. The full
  artifacts record model and prompt identifiers, generation settings, latency,
  cache state, and errors.
- `sentence-transformers` remains an optional adapter and has no formal measured
  result, so it is not treated as an experimental resource used in the conclusions.

Official software and model documentation consulted includes the
[Python documentation](https://docs.python.org/3/),
[pytest documentation](https://docs.pytest.org/en/stable/),
[ReportLab user guide](https://www.reportlab.com/docs/reportlab-userguide.pdf),
[Ollama Qwen3.5 model registry](https://ollama.com/library/qwen3.5/tags), and the
[official Qwen3.5 repository](https://github.com/QwenLM/Qwen3.5).

### 5.2 Research background

The following works provide conceptual background. They motivate retrieval,
cost-sensitive troubleshooting, selective decisions, and distraction analysis;
the project does not claim to reproduce their models or datasets.

1. Patrick Lewis et al. “Retrieval-Augmented Generation for Knowledge-Intensive
   NLP Tasks.” *Advances in Neural Information Processing Systems 33*, 2020.
   [NeurIPS paper](https://papers.nips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)
2. David Heckerman, John S. Breese, and Koos Rommelse. “Decision-Theoretic
   Troubleshooting.” *Communications of the ACM*, 38(3):49-57, 1995.
   [Microsoft Research record](https://www.microsoft.com/en-us/research/publication/decision-theoretic-troubleshooting/)
3. Yonatan Geifman and Ran El-Yaniv. “Selective Classification for Deep Neural
   Networks.” *Advances in Neural Information Processing Systems 30*, 2017.
   [NeurIPS paper](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)
4. Freda Shi et al. “Large Language Models Can Be Easily Distracted by Irrelevant
   Context.” *Proceedings of the 40th International Conference on Machine
   Learning*, PMLR 202:31210-31227, 2023.
   [ICML paper](https://proceedings.mlr.press/v202/shi23a.html)
5. Ori Yoran, Tomer Wolfson, Ori Ram, and Jonathan Berant. “Making
   Retrieval-Augmented Language Models Robust to Irrelevant Context.”
   arXiv:2310.01558, 2023. [arXiv](https://arxiv.org/abs/2310.01558)

### 5.3 Development assistance and evidence provenance

OpenAI Codex was used to assist with basic project components, tests, validation,
and report generation. The team independently developed the system architecture,
research questions, diagnostic taxonomy, scenario catalog, causal data design,
evaluation rules, and primary project logic.

The presentation-ready evidence sources are the validated offline run summary,
row-level predictions and traces, independent validation report, dataset-quality
audit, canonical offline HTML report, the organized full 2B and 9B sessions, and
`output/reports/llm-model-comparison/report.md`. The full 9B session is stored at
`output/llm-experiments/full_run_qwen3.5-9b_20260823T022136Z/` and is complete
with four folds, 768 predictions, and zero prediction or provider errors.
The expansion evidence is stored under `output/research/`: Phase 2 contains the
controlled-context runs and comparison, Phase 3 contains Selective RAG results, and
Phase 4 contains scenario-aware statistics, a LaTeX table, and the
accuracy-invocation frontier. The frozen protocol and decisions are documented in
`docs/research-protocol.md` and `docs/research-expansion-plan.md`.
