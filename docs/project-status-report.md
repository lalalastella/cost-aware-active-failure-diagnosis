# CS 175: Project in AI, Summer 10w 2026

## Project Progress Report

### Cost-Aware Active Failure Diagnosis with Retrieval-Augmented Language Models

**Group 8**  
Bingxi Jiang (bingxij)  
Stella Jiang (yuxuj10)  
August 18, 2026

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

The latest validated offline run is `20260814T170401Z_fd72c8094b`. Its main findings
are:

- Manual rules have the highest mean macro F1 at 0.590, but their fold standard
  deviation is 0.160. TF-IDF with logistic regression is numerically close at
  0.583 macro F1 and is more stable across folds (standard deviation 0.052).
- Training-only retrieval reaches Precision@3 of 0.423, Recall@3 of 0.634, and MRR
  of 0.689 under a same-root-cause relevance definition.
- Cheapest-first is the strongest measured active baseline: 0.750 final accuracy
  at 4.38 average cost. Cost-adjusted expected information gain reaches the same
  0.719 accuracy as cost-agnostic information gain while reducing average cost
  from 6.84 to 5.72, a 16.4% reduction within that policy pair.
- The cost-aware result partially supports the original cost hypothesis, but it
  does not establish cost-adjusted information gain as the best overall policy.
- In an eight-scenario smoke test, 9B + RAG reached 0.750 accuracy versus 0.625
  without RAG; 2B remained at 0.375 in both conditions. All four final conditions
  had zero execution errors. This verifies the implementation and motivates a
  larger run, but the sample is too small to establish the RAG hypothesis.

These are synthetic-data results from 32 independent causal scenarios. The 384
generated incident rows are correlated variants and must not be interpreted as 384
independent production incidents.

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

Outcome likelihoods are estimated from training-only simulator outcomes. The active
updater is trained with initial training incidents plus one single-action state for
each training scenario/action. This permits sequential evaluation without exposing
held-out outcomes during fitting.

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

Final strict smoke runs completed for `qwen3.5:9b` and `qwen3.5:2b`. The 2B model
is the recommended 8 GB Mac demonstration model; the 9B model is the better
accuracy candidate when memory permits. Sentence-transformer retrieval remains an
optional unexecuted comparison, and a four-fold LLM run is still needed before
making a general RAG claim.

## 3. Schedule/Milestones, Remaining Goals and Challenges

### 3.1 Progress against the original schedule

| Milestone | Planned target | Current status | Evidence |
| --- | --- | --- | --- |
| Week 1 | Freeze taxonomy, schema, costs, metrics, and pilot scenarios | Complete | Frozen eight-label schema and validated scenario contracts |
| Week 2 | Expand scenarios; build generator, simulator, and safe split | Complete | 32 scenarios, 384 incidents, four stratified group folds |
| Week 3 | Implement traditional baselines and retrieval | Complete | Four classifiers, retrieval metrics, predictions, confusion matrices |
| Week 4 | Implement active diagnosis, LLM, and RAG paths | Complete | Six offline policies plus verified local LLM/RAG adapters |
| Week 5 | Validate results, finish model runs, report, demo, presentation | In progress | Offline run validated; two-model LLM smoke complete; full LLM folds and presentation remain |

The current automated test suite contains 37 tests across classifiers, dataset,
features, generation, LLM contracts, models, policies, quality, retrieval,
scenarios, and simulation. All 37 pass. The independent experiment validator
recomputed 1,040 classification, retrieval, robustness, ablation, active-policy,
budget, confusion-matrix, trace, and SVG checks with zero failures.

### 3.2 Remaining development targets

1. Extend the 9B instruction-only/RAG comparison from the smoke sample to all 32
   clean scenarios across four group folds.
2. Optionally run one frozen sentence-transformer model on all four folds.
3. Complete confusion-pair and trace-based error analysis for the final report.
4. Add human-authored paraphrases or additional independent scenarios if time
   permits.
5. Prepare the live demo and final presentation using the validated report assets.

### 3.3 Current limitations and anticipated challenges

The largest limitation is effective sample size. Although the dataset contains 384
rows, only 32 causal scenarios are independent. Four scenarios per label produce
wide fold uncertainty, especially for manual rules. Model rankings should therefore
be described as baseline evidence rather than definitive superiority.

The simulator is deterministic and synthetic. Production diagnostics include
ambiguous, delayed, noisy, and sometimes contradictory observations. The current
environment is suitable for reproducible algorithm comparisons but likely
overstates the clarity of both retrieval and active evidence.

The active updater does not become better calibrated after evidence in the current
run: average entropy reduction is negative for every measured policy, meaning final
predictive entropy is higher on average than initial entropy. Some diagnoses are
corrected, but the probability update mechanism needs calibration work before
entropy-based policy claims can be treated as mature.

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
| Automated tests passing | 37 / 37 |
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
three results are not consistently label-matched. The 9B smoke test is directionally
positive for RAG, while the 2B test is flat on accuracy. Because each condition has
only eight clean cases, the retrieval metrics justify a larger RAG evaluation but
do not yet establish general diagnosis improvement.

### 4.4 Local LLM and RAG smoke test

The final like-for-like runs use fold 0, seed 175, temperature zero, thinking
disabled, RAG k=3, a 4096-token context, a 512-token generation ceiling, and one
clean scenario per label. Both models completed with zero prediction errors.

| Frozen model | Condition | Accuracy | Macro F1 | Top-3 recall | Mean latency/call | Errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| qwen3.5:9b | Instruction only | 0.625 | 0.625 | 0.750 | 1.97 s | 0 / 8 |
| qwen3.5:9b | + RAG | 0.750 | 0.708 | 0.875 | 2.01 s | 0 / 8 |
| qwen3.5:2b | Instruction only | 0.375 | 0.286 | 0.625 | 1.04 s | 0 / 8 |
| qwen3.5:2b | + RAG | 0.375 | 0.292 | 0.875 | 1.05 s | 0 / 8 |

For 9B, RAG changes one of eight cases from incorrect to correct and improves
top-three recall. For 2B, RAG improves top-three recall but not top-one accuracy.
One case changes accuracy by 0.125, so the table is a connectivity and feasibility
result rather than a statistically reliable model ranking. Latency was measured
on the Windows/NVIDIA development machine and is not a Mac benchmark.

### 4.5 Active-diagnosis results

The active results aggregate 32 clean held-out episodes across the four folds.

| Policy | Final accuracy | Avg. actions | Avg. cost | Initially wrong cases corrected |
| --- | ---: | ---: | ---: | ---: |
| Cheapest first | 0.750 | 3.53 | 4.38 | 0.167 |
| Fixed order | 0.719 | 3.56 | 4.41 | 0.208 |
| Cost-adjusted EIG | 0.719 | 3.72 | 5.72 | 0.083 |
| Random | 0.719 | 3.47 | 6.62 | 0.125 |
| EIG | 0.719 | 3.38 | 6.84 | 0.083 |
| Rule based | 0.688 | 3.56 | 4.78 | 0.083 |

Initial accuracy is 0.688 for all policies. Cheapest-first improves final accuracy
to 0.750 while remaining low cost. Cost-adjusted EIG reduces average cost by 16.4%
relative to EIG at identical final accuracy, which supports the narrow claim that
cost normalization improves this EIG pair. Because cheapest-first is both cheaper
and more accurate, the broader claim that EIG-per-cost is the best policy is not
supported.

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

### 4.7 Further questions

- Does the 9B RAG gain persist across all 32 independent clean scenarios and the
  twelve robustness conditions?
- Does EIG-per-cost remain competitive when observations can be inconclusive or
  contradictory?
- Which confusion pairs persist after adding independent scenarios and
  human-authored wording?
- Can calibration improve so that informative evidence reduces predictive entropy
  on average?

## 5. Resources Used

The implementation targets Python 3.10 or later. The offline experimental runtime
uses the Python standard library for data contracts, persistence, deterministic
generation, text processing, optimization, simulation, and metrics. Pytest is used
for development tests. ReportLab is used only to build the course PDF. Git and
GitHub provide version control and reproducible project history.

The repository includes optional adapters for `sentence-transformers` and local
Ollama instruction models. The separate LLM smoke artifacts record model
identifier, prompt and schema version, temperature, context and generation limits,
latency, cache status, and failures. They supplement rather than replace the
validated four-fold offline result.

OpenAI Codex was used to assist with basic project components, tests, validation,
and report generation. The team independently developed the system architecture,
research questions, diagnostic taxonomy, scenario catalog, causal data design,
evaluation rules, and primary project logic.

The presentation-ready evidence sources are the validated offline run summary,
row-level predictions and traces, independent validation report, dataset-quality
audit, canonical offline HTML report, and the two final LLM smoke runs under
`output/llm-experiments/`.
