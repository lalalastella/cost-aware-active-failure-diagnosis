# CS 175: Project in AI, Summer 10w 2026

## Project Progress Report

### Cost-Aware Active Failure Diagnosis with Retrieval-Augmented Language Models

**Group 8**  
Bingxi Jiang (bingxij)  
Stella Jiang (yuxuj10)  
August 11, 2026

## 1. Project Summary

This project develops a decision-support system for diagnosing failures in software
services and APIs when the available evidence is incomplete, noisy, or misleading.
Given logs, error messages, HTTP status codes, configuration, resource measurements,
service-health summaries, and previously executed tests, the final system will rank
eight possible root-cause categories, retrieve similar historical incidents, cite
supporting evidence, and recommend the next diagnostic action. A deterministic
simulator returns the outcome of the selected action so the system can update its
diagnosis. The main research goal is to determine whether retrieval-augmented
language models improve classification and whether cost-aware action selection can
reach accurate diagnoses using fewer or less expensive tests. The current
proof-of-concept implements the complete synthetic incident environment, dataset
pipeline, leakage-safe split, and sequential diagnostic simulator. Classification,
retrieval, and action-selection experiments are the next milestone.

## 2. Approach/Algorithm

### 2.1 Incident environment and taxonomy

We model diagnosis as a partially observed sequential decision process with a hidden
root cause. The root-cause variable belongs to eight frozen categories:
authentication/authorization, configuration error, network communication, external
dependency failure, resource exhaustion, timeout/performance degradation,
inconsistent system state, and data/schema mismatch. An incident state contains
natural-language evidence, structured system measurements, available diagnostic
actions, prior observations, and accumulated cost. Each action has a normalized
integer cost from 1 to 5 and a scenario-defined observation. The current catalog has
32 manually designed base scenarios, four for each category, and exactly four
actions per scenario.

### 2.2 Dataset generation and leakage control

For each base scenario, the generator creates 12 variants while preserving the
hidden causal structure. A seeded pseudo-random process changes log wording,
continuous numeric values, evidence order, optional missing fields, and irrelevant
warnings. It does not perturb categorical values such as HTTP status codes. Each
generated incident receives a stable identifier of the form
`<base_scenario_id>__v<variant_index>`. With seed 175, the process produces 384
unique incidents, including 48 examples for each root-cause category.

All variants derived from the same base scenario are assigned to the same split.
Let `g(i)` denote the base-scenario ID for incident `i`, and let `S_train`, `S_val`,
and `S_test` be disjoint sets of scenario IDs. The split constraint is:

```text
g(i) in S_k  =>  i belongs only to split k
S_train intersect S_val = empty
S_train intersect S_test = empty
S_val intersect S_test = empty
```

The closest integer allocation to 70/15/15 for 32 indivisible scenarios is 22/5/5,
which yields 264 training, 60 validation, and 60 test incidents. The splitter is
deterministic and ensures that the union of the two held-out splits covers all eight
labels. This group-level design prevents paraphrased variants of the same causal
template from appearing in both training and evaluation data.

### 2.3 Diagnostic simulator

At diagnostic step `t`, the state is

```text
s_t = (e_0, o_1, ..., o_t, A_t, n_t, C_t),
```

where `e_0` is the initial evidence, `o_j` is an observation returned by an executed
action, `A_t` is the set of available actions, `n_t` is the action count, and `C_t`
is accumulated cost. If policy `pi` selects action `a_t`, the simulator retrieves the
scenario-defined observation `O(a_t)` and applies the deterministic update

```text
s_(t+1) = append(s_t, O(a_t))
n_(t+1) = n_t + 1
C_(t+1) = C_t + cost(a_t).
```

An action cannot be executed twice. The implementation validates that every
available action has an outcome, appends the returned observation, and updates the
count and cost atomically. This provides a common environment in which random,
fixed-order, cheapest-first, rule-based, information-gain, direct-LLM, and
retrieval-augmented policies can be compared under identical evidence and budgets.

### 2.4 Planned diagnosis and action-selection algorithms

The classification stage will first establish four non-LLM baselines: majority
class, manually defined diagnostic rules, TF-IDF with Logistic Regression, and
embedding nearest-neighbor classification. The LLM stage will compare an
instruction-only structured diagnosis against a retrieval-augmented prompt. The
retriever will index training incidents only and supply the top-k similar cases,
their root causes, and useful diagnostic steps. Every approach will return scores
over the same eight labels so that predictions can be compared through one metric
pipeline.

The principal non-LLM active policy will use cost-adjusted expected information
gain. For belief distribution `p_t(y)` over root causes, diagnostic uncertainty is

```text
H(Y | s_t) = -sum_y p_t(y) log p_t(y).
```

For action `a` with possible observations `o`, its expected information gain is

```text
EIG(a | s_t) = H(Y | s_t)
               - sum_o p(o | a, s_t) H(Y | s_t, a, o).
```

The policy selects

```text
a* = argmax_a EIG(a | s_t) / cost(a).
```

Outcome likelihoods will be estimated from simulator definitions and training
scenarios. This separates the contribution of a principled cost-aware policy from
the contribution of an LLM. These classifiers and policies are designed but have
not yet been implemented; no classification or active-policy accuracy is claimed in
this status report.

### 2.5 Changes from the proposal

The proposal allowed 32-40 base scenarios and approximately 350-500 generated
incidents. We fixed the scope at 32 scenarios and 12 variants per scenario, producing
384 incidents. This narrower target preserves category balance and leaves time for
model evaluation. We also formalized the 1-5 action-cost scale, added explicit
schema validation, and made generation and splitting byte-reproducible. Finally, we
documented a limitation that follows from the small number of indivisible groups:
five-scenario validation and test splits cannot each contain all eight labels.

## 3. Schedule/Milestones, Remaining Goals and Challenges

### 3.1 Progress against the original schedule

| Milestone | Planned target | Current status | Evidence |
| --- | --- | --- | --- |
| Week 1 | Freeze taxonomy, schema, costs, metrics, and pilot scenarios | Complete | Specification, typed models, 8 pilot scenarios |
| Week 2 | Expand scenarios; build generator, simulator, and safe split | Complete | 32 scenarios, 384 incidents, 22/5/5 split |
| Week 3 | Implement four traditional baselines | Next | Interfaces and dataset are ready |
| Week 4 | Implement LLM, RAG, information gain, and LLM policies | Pending | Algorithms specified, not implemented |
| Week 5 | Final experiments, analysis, demo, report, and presentation | Pending | Evaluation design documented |

The current implementation includes dataclass-based schemas, scenario loading,
seeded generation, dataset export, validation, and the sequential simulator. Fifteen
automated tests pass. An additional acceptance audit executed all 128 catalog actions
across 32 scenarios and verified returned observations, action counts, and cumulative
costs. Regeneration with seed 175 produces byte-identical incident and split files.

### 3.2 Remaining development targets

1. Build a shared incident-to-text representation and evaluation interface.
2. Implement majority, rule-based, TF-IDF/Logistic Regression, and embedding
   nearest-neighbor baselines.
3. Establish classification and retrieval results before adding LLMs.
4. Define a validated JSON diagnosis schema and versioned prompts.
5. Implement instruction-only and retrieval-augmented LLM classifiers.
6. Implement random, fixed-order, cheapest-first, manual-rule, information-gain,
   direct-LLM, and RAG action policies.
7. Run robustness tests and ablations on missing, irrelevant, noisy, paraphrased,
   and truncated evidence.
8. Produce diagnostic traces, error analysis, an interactive demonstration, the
   final report, and the presentation.

### 3.3 Current limitations and anticipated challenges

The current prototype executes incidents but does not yet infer their root causes.
Consequently, it demonstrates the environment and sequential interaction loop rather
than the complete decision-support system. The most immediate risk is schedule:
traditional baselines should be completed and evaluated before LLM integration so
that later improvements have a trustworthy reference point. We will reduce this risk
by keeping one common prediction format and implementing the simplest baselines
first.

A second challenge is evaluation under grouped data. With only four base scenarios
per label, a 70/15/15 group split cannot place every label in each held-out split.
We will always report the evaluated label set, use an explicit eight-label ordering
for confusion matrices, and avoid interpreting absent-label scores as ordinary model
errors. If time permits, we will add new base scenarios before changing the no-leakage
rule.

A third challenge is separating genuine retrieval benefit from label copying or
prompt sensitivity. Retrieval must search training data only, exclude same-scenario
variants, and record retrieved cases for audit. LLM responses will be schema
validated; parse failures, unsupported explanations, and failure to update after new
evidence will be reported rather than silently removed. Model name, parameters,
prompt version, latency, and random settings will be saved with each run.

## 4. Evaluation Plan

### 4.1 Current prototype validation

The current quantitative evaluation establishes that the experimental environment
is reliable. The generated dataset contains 384 unique incidents and 32 unique base
scenarios. All eight root-cause categories have 48 incidents. The split contains 264
training, 60 validation, and 60 test incidents, with zero base-scenario overlap.
Every generated action has one valid outcome, action costs are within the normalized
range, and visible logs do not contain the exact ground-truth label. Fifteen unit and
integration tests pass, including deterministic generation, grouped splitting,
missing-field schema validity, simulator observations, and accumulated cost.

| Current validation measure | Result |
| --- | ---: |
| Generated incidents | 384 |
| Base scenarios | 32 |
| Incidents per label | 48 |
| Train / validation / test | 264 / 60 / 60 |
| Duplicate incident IDs | 0 |
| Base-scenario split overlap | 0 |
| Automated tests passing | 15 / 15 |
| Catalog actions exercised in acceptance audit | 128 / 128 |

These results validate the data and simulator, not diagnostic accuracy. They support
the claim that the current proof-of-concept is reproducible and suitable for the
planned model comparisons.

### 4.2 Quantitative model evaluation

Root-cause classification will use macro F1 as the primary metric, followed by
accuracy, macro precision, macro recall, top-3 root-cause recall, and an explicitly
ordered per-category confusion matrix. All methods will train on the same training
scenarios; validation data will be used for configuration choices; the test split
will be evaluated only after configurations are fixed. Because each held-out split
contains only five scenario groups, every table will report label support and sample
size. Saved per-incident predictions will allow all metrics to be recomputed.

Retrieval will be evaluated with Precision@K, Recall@K, and Mean Reciprocal Rank.
The retrieval index will contain training incidents only. We will also report how
often a retrieved case has the correct root cause and whether retrieval changes the
LLM prediction. Active diagnosis will be evaluated by final diagnostic accuracy,
average number of actions, accumulated cost, and the fraction solved within fixed
action and cost budgets. Policies will receive identical initial states, action sets,
and stopping rules.

### 4.3 Robustness, ablations, and qualitative analysis

Robustness experiments will compare clean incidents with variants containing missing
evidence, irrelevant warnings, numeric noise, and unfamiliar paraphrases. Planned
ablations compare retrieval versus no retrieval, structured metadata versus text
only, full versus truncated evidence, and cost-aware versus cost-agnostic selection.
The original hypotheses are a 5-10 percentage-point macro-F1 improvement for RAG
over the non-retrieval LLM on ambiguous/paraphrased cases and a 15-25% reduction in
diagnostic cost for cost-aware selection at comparable accuracy. These values remain
hypotheses until measured.

Qualitative evaluation will present complete traces for at least an expired-token
case, a failed dependency-health case, and a memory-pressure case. Each trace will
show the true cause, current evidence, probability distribution, retrieved cases,
selected action, returned observation, entropy change, and accumulated cost. Failure
analysis will cover confusion between related causes, unsupported explanations,
failure to update after new evidence, and actions that do not reduce uncertainty.

## 5. Resources Used

The implementation currently uses Python 3.10 or later. Core modules are based on
the Python standard library: `dataclasses` and `enum` for typed data contracts,
`json` and `pathlib` for persistent artifacts, `random` for seeded generation,
`copy` and `re` for controlled variation, `collections` for validation summaries,
and `unittest` for automated testing. Git and GitHub are used for version control,
collaboration, and reproducible project history. OpenAI Codex was used only to assist
with generating code for basic project components and foundational functionality.
The team independently developed the core system architecture, algorithmic design,
diagnostic logic, scenario and data design, and the project's primary implementation
logic.
The project proposal, course status report instructions, and the team's manually
authored scenario catalog provide the domain and reporting requirements. As of this
report, the team has not identified additional external tutorials, third-party source
code, or other crucial resources used in the current implementation.

The next phase plans to use scikit-learn for TF-IDF, Logistic Regression, metrics,
and confusion matrices, together with a sentence-embedding library or model for
nearest-neighbor retrieval. An LLM API or locally runnable instruction model will be
used for structured diagnosis and action selection. Exact packages, versions, model
identifiers, documentation, and any external examples used will be recorded in the
final report after those components are implemented.
