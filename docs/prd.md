# Product Requirements Document

## Cost-Aware Active Failure Diagnosis with Retrieval-Augmented Language Models

| Field | Value |
| --- | --- |
| Course | CS 175: Project in AI, Summer 10w 2026 |
| Team | Group 8 - Bingxi Jiang and Stella Jiang |
| Status | Active development |
| Primary domain | Software service and API incident diagnosis |
| Primary user | Engineer investigating an unfamiliar incident under limited time or diagnostic budget |

## 1. Product summary

Modern software incidents present incomplete, noisy, and sometimes misleading
evidence. The same symptom, such as an API timeout, may result from an unhealthy
dependency, network instability, resource exhaustion, incorrect configuration, or
inconsistent state.

This project builds a decision-support system that:

1. Ranks likely root causes from the currently available evidence.
2. Retrieves similar historical incidents and their successful diagnostic steps.
3. Identifies evidence supporting the current prediction.
4. Recommends the next diagnostic action when confidence is insufficient.
5. Updates the diagnosis after a simulator returns the selected action's observation.
6. Accounts for diagnostic cost when choosing among available actions.

The system supports engineers; it does not autonomously repair production systems.

## 2. Problem statement

Failure diagnosis is a sequential decision problem. At each step, an engineer must
decide whether the available evidence is sufficient or whether another diagnostic
test is worth its time, compute cost, or operational risk. Existing classifiers may
predict a root cause but do not necessarily explain the prediction, retrieve useful
precedents, revise beliefs after new evidence, or choose cost-effective tests.

The product must therefore combine classification, retrieval, sequential state
updates, and cost-aware action selection in one reproducible evaluation environment.

## 3. Research questions

1. Does retrieval augmentation improve root-cause classification compared with
   rules, traditional text classification, embedding nearest neighbors, and an LLM
   without retrieval?
2. Can the system revise its diagnosis correctly as new diagnostic evidence becomes
   available?
3. Can cost-aware action selection reach an accurate diagnosis using fewer or less
   expensive tests than random, fixed-order, or cheapest-first policies?

## 4. Goals and non-goals

### Goals

- Classify incidents into a frozen eight-category root-cause taxonomy.
- Return a ranked prediction and confidence distribution.
- Retrieve similar labeled training incidents without test-set leakage.
- Surface supporting evidence and relevant prior resolutions.
- Recommend and execute diagnostic actions through a simulator.
- Track action count and accumulated diagnostic cost.
- Compare LLM, retrieval, traditional ML, rule, and action-selection baselines.
- Produce reproducible quantitative results and interpretable diagnostic traces.

### Non-goals

- Automatically changing or repairing production systems.
- Replacing human incident commanders or engineers.
- Claiming that synthetic incidents fully represent production reliability data.
- Training a foundation model from scratch.
- Expanding to other domains before the software-incident experiments are complete.

## 5. Root-cause taxonomy

The frozen labels are:

1. `authentication_authorization`
2. `configuration_error`
3. `network_communication`
4. `external_dependency_failure`
5. `resource_exhaustion`
6. `timeout_performance_degradation`
7. `inconsistent_system_state`
8. `data_schema_mismatch`

Precise definitions, examples, exclusions, standard actions, and normalized costs
are maintained in [spec.md](spec.md). The taxonomy must not change after dataset
generation unless the dataset is versioned and regenerated.

## 6. Inputs

Each incident may contain natural-language and structured evidence:

- Error messages and application or infrastructure logs
- Stack traces
- HTTP status codes
- Request or service traces
- Configuration values
- CPU, memory, disk, pool, and worker usage
- Service-health summaries
- Results from diagnostic actions already completed
- Currently available diagnostic actions and their estimated costs
- Controlled irrelevant or misleading evidence

The canonical schema is implemented by `Incident` and `DiagnosticAction` in
`src/models.py`.

## 7. Outputs

For each incident state, the complete system should return:

- Ranked root-cause candidates
- Confidence distribution across the eight labels
- Evidence supporting the prediction
- Retrieved similar incidents and their resolutions
- Recommended next diagnostic action when confidence is insufficient
- Updated prediction after each returned observation
- Action count and accumulated diagnostic cost

Machine-generated diagnoses should use a validated structured JSON format.

## 8. Functional requirements

### FR-1: Incident representation

The system must load incidents containing both structured and unstructured evidence,
while allowing controlled missing optional fields.

### FR-2: Dataset generation

The generator must produce deterministic variants that change wording, numerical
values, evidence order, missing fields, paraphrases, and irrelevant warnings without
changing the underlying causal structure.

### FR-3: Leakage prevention

All variants of one `base_scenario_id` must remain in exactly one of train,
validation, or test.

### FR-4: Root-cause classification

Every classifier must accept a common incident representation and return predictions
that can be evaluated with the same metric pipeline.

Required baselines:

- Majority class
- Rule-based classifier
- TF-IDF with Logistic Regression
- Embedding nearest neighbor
- Instruction-only LLM
- Retrieval-augmented LLM

### FR-5: Retrieval

The retrieval pipeline must embed the current incident, search training incidents
only, and return the top-k similar cases with their symptoms, labels, and useful
diagnostic steps.

### FR-6: Active diagnosis

The simulator must execute a selected available action, return its defined
observation, append that observation to the incident state, and update action count
and accumulated cost.

Required policies:

- Random
- Fixed order
- Cheapest first
- Manual diagnostic rules
- Direct LLM selection
- Retrieval-augmented LLM selection
- Cost-adjusted expected information gain

### FR-7: Cost-aware selection

For each available action, the information-gain baseline must estimate expected
entropy reduction and rank actions using:

```text
action_score = expected_information_gain / action_cost
```

### FR-8: Reproducibility

Dataset generation, splitting, model configuration, and experiments must record
their random seed and produce machine-readable outputs.

## 9. Dataset requirements

- 32 manually designed base scenarios, four per root-cause category
- Three to five diagnostic actions per scenario
- A valid observation for every action
- One explicitly identified most-informative action per scenario
- Approximately 10-12 variants per base scenario
- Target dataset size of 350-450 incidents
- No duplicate incidents
- Reasonably balanced root-cause labels
- No direct ground-truth label string in visible logs
- Split by base scenario, never by generated incident

The current generated dataset contains 384 incidents and is documented in
[dataset.md](dataset.md).

## 10. Evaluation requirements

### Root-cause classification

- Primary metric: macro F1
- Accuracy
- Macro precision and macro recall
- Top-3 root-cause recall
- Per-category confusion matrix

### Retrieval

- Precision@K
- Recall@K
- Mean Reciprocal Rank

### Active diagnosis

- Final diagnostic accuracy
- Average number of actions
- Average accumulated diagnostic cost
- Percentage solved within fixed action budgets
- Percentage solved within fixed cost budgets

### Robustness and ablations

- Clean versus missing evidence
- Relevant evidence versus irrelevant warnings
- Clean wording versus unfamiliar paraphrases
- Retrieval versus no retrieval
- Structured metadata versus text-only input
- Full versus truncated evidence
- Cost-aware versus cost-agnostic action selection

## 11. Success hypotheses

These are hypotheses to test, not promised results:

- Retrieval augmentation improves macro F1 by approximately 5-10 percentage points
  over the non-retrieval LLM on ambiguous or paraphrased incidents.
- Cost-aware information gain or retrieval-augmented action selection reduces
  average diagnostic cost by approximately 15-25% while maintaining accuracy
  comparable to the strongest cost-agnostic policy.

## 12. Required sanity cases

- An expired-token incident should favor an identity or permission-related cause.
- A failed dependency health check should shift probability toward an unhealthy
  external dependency.
- A memory-usage spike should increase the probability of exhausted resources.

For each complete trace, visualizations should show the probability distribution,
retrieved cases, selected action, entropy reduction, and accumulated cost after each
step.

## 13. Acceptance criteria

The project is complete when:

- All required baselines run on the same leakage-safe split.
- Classification, retrieval, and active-diagnosis metrics are exported reproducibly.
- LLM outputs are schema validated and failures are reported rather than discarded.
- Robustness tests and planned ablations have been run.
- At least several full diagnostic traces are available for qualitative review.
- Incorrect predictions and low-value actions receive documented error analysis.
- A working interactive demonstration presents the diagnosis loop.
- The final report and presentation distinguish measured results from hypotheses.

## 14. Risks and constraints

- Synthetic scenarios may be easier or more regular than real incidents.
- Closely related labels may remain ambiguous without additional evidence.
- With only four scenarios per label, uncertainty remains high even under
  stratified four-fold scenario-group evaluation; metrics must report fold
  variation and scenario-level support.
- LLM results may vary by model version, sampling parameters, and service access.
- Retrieved labels can bias the LLM or create unsupported explanations.
- Simulator-defined outcomes simplify the uncertainty of real diagnostic actions.

## 15. Optional extension

If all core experiments finish early, run a small cross-domain transfer experiment
on simulated equipment incidents. This moonshot must not delay the required software
incident evaluation.
