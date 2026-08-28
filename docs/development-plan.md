# Project Development Plan

## Cost-Aware Active Failure Diagnosis with Retrieval-Augmented Language Models

| Field | Value |
| --- | --- |
| Team | Bingxi Jiang and Stella Jiang |
| Duration | Five project weeks |
| Current phase | Core plan, A0-A6, C1-A, and B0 calibrated active-updater audit complete; B1 is unblocked |
| Source of truth | [prd.md](prd.md), [spec.md](spec.md), and [dataset.md](dataset.md) |

Post-project research expansion is tracked separately in
[research-expansion-plan.md](research-expansion-plan.md). That plan treats the
completed course pipeline and 2B/9B results as the research baseline and records the
automation-first selective-RAG and active-evidence-acquisition work.

## 1. Delivery principles

- Preserve the frozen eight-label taxonomy.
- Split by `base_scenario_id`; never split generated variants independently.
- Keep all generation and experiments reproducible through explicit seeds.
- Use common dataset and metric interfaces across baselines.
- Store experiment inputs, configuration, predictions, metrics, and errors.
- Treat hypotheses as unverified until the final experiments are complete.
- Run automated tests before merging or publishing milestone changes.

## 2. Current repository baseline

Current implemented baseline:

- 32 validated base scenarios, four per root-cause label
- 384 generated incidents, 48 per label
- Seeded variation generation
- Four stratified scenario-group folds with all eight labels in every fold
- Default 192/96/96 train, validation, and test incident split
- Explicit public, label, and simulator-oracle data boundaries
- Four classification baselines and scenario-deduplicated retrieval
- Six offline active policies plus provider-neutral LLM/RAG policies
- Reproducible metrics, robustness results, traces, and SVG figures
- 64 automated tests covering data, models, retrieval, policies, calibrated
  updaters, LLM contracts, controlled contexts, Selective RAG, and statistics

## 3. Milestone overview

| Week | Theme | Status | Exit criterion |
| --- | --- | --- | --- |
| 1 | Specification and pilot design | Complete | Frozen schema and eight pilot scenarios pass tests |
| 2 | Dataset, generator, simulator, and split | Complete | 350-450 validated incidents generated without scenario leakage |
| 3 | Traditional classification and retrieval baselines | Complete | Four baselines and retrieval results run reproducibly |
| 4 | LLM, RAG, and active diagnosis | Complete | Offline policies plus strict 2B/9B local LLM/RAG smoke runs execute end to end |
| 5 | Final experiments and communication | Complete | Full 2B/9B results, validated report assets, and presentation outline complete |
| Expansion A0-A6 | Controlled retrieval, Selective RAG, and statistics | Complete | Frozen protocol, controlled contexts, grouped gates, bootstrap intervals, tables, and figures |

## 4. Week 1 - Freeze the specification

### Deliverables

- `docs/spec.md`
- Stable root-cause enum and incident schema
- Standard diagnostic action catalog and normalized costs
- One pilot scenario for each root-cause label
- Initial simulator behavior

### Tasks

- Define all eight labels with an example and exclusion.
- Define standard incident fields and optional evidence behavior.
- Define `DiagnosticAction`, `Incident`, `BaseScenario`, and `DiagnosticState`.
- Establish the split rule and primary evaluation metrics.
- Validate action costs and outcomes.

### Acceptance checks

- Eight labels are represented exactly once in the pilot set.
- Every scenario contains three to five unique actions.
- Every action has a valid observation.
- Taxonomy labels do not appear directly in visible logs.
- Simulator returns the correct observation and accumulated cost.

### Status

Complete.

## 5. Week 2 - Build the dataset and simulator

### Deliverables

- `data/base_scenarios.json`
- `src/generator.py`
- `src/simulator.py`
- `src/dataset.py`
- `src/validation.py`
- `data/generated/incidents.json`
- Train, validation, test, and metadata JSON files
- Dataset and simulator tests

### Tasks

- Expand to four scenarios per root-cause label.
- Generate 10-12 variants per base scenario.
- Vary wording, numerical values, evidence order, missing fields, and warnings.
- Keep HTTP status and other categorical values semantically valid.
- Split base scenarios using a deterministic seed.
- Validate duplicates, balance, outcomes, leakage, and label exposure.
- Exercise all scenario actions through the simulator.

### Acceptance checks

- 32 base scenarios and 350-450 generated incidents.
- Eight labels are reasonably balanced.
- No duplicate IDs or duplicate incident content.
- No base scenario crosses split boundaries.
- The same seed regenerates byte-identical output files.
- Missing-field variants remain schema valid.
- All automated and independent acceptance checks pass.

### Status

Complete. Current output: 384 incidents, eight labels with 48 incidents each,
four balanced group folds, and separate public/private artifacts.

## 6. Week 3 - Traditional baselines and retrieval

### Deliverables

- Shared feature-building and evaluation pipeline
- Majority-class baseline
- Rule-based baseline
- TF-IDF plus Logistic Regression baseline
- Embedding nearest-neighbor baseline
- Initial classification and retrieval metrics
- Prediction files and confusion matrices

### Recommended implementation structure

```text
src/
  features.py
  evaluation.py
  retrieval.py
  baselines/
    majority.py
    rules.py
    tfidf_logreg.py
    embedding_knn.py
scripts/
  run_baselines.py
experiments/
  week3/
```

### Tasks

1. Define a canonical incident-to-text representation.
2. Define structured feature inclusion and text-only ablation switches.
3. Implement one shared prediction interface for all classifiers.
4. Fit only on the train split; use validation for configuration choices.
5. Evaluate once on test after configurations are fixed.
6. Export macro F1, accuracy, precision, recall, top-3 recall, and confusion matrices.
7. Implement embedding retrieval over train incidents only.
8. Export Precision@K, Recall@K, and MRR.
9. Record runtime, dependencies, seed, and model identifiers.

### Acceptance checks

- All four baselines run from one documented command.
- No validation or test item enters a fitted vectorizer, model, or retrieval index.
- Prediction files contain incident ID, true label, predicted label, and scores.
- Metrics can be regenerated from saved predictions.
- Confusion matrices state the evaluated label set explicitly.
- Tests cover feature determinism and train-only fitting.

## 7. Week 4 - LLM, RAG, and active diagnosis

### Deliverables

- Structured LLM diagnosis schema
- Instruction-only LLM classifier
- Retrieval-augmented LLM classifier
- Random, fixed-order, cheapest-first, and rule action policies
- Cost-adjusted expected information gain policy
- Direct LLM and retrieval-augmented LLM action policies
- Complete multi-step diagnostic traces

### Tasks

1. Define versioned prompts and JSON response validation.
2. Record model name, parameters, prompt version, latency, and failures.
3. Keep retrieved demonstrations restricted to training incidents.
4. Compare LLM and RAG classification on identical states.
5. Implement policy-independent active-diagnosis episodes.
6. Stop episodes using a shared confidence, action, or cost budget rule.
7. Estimate entropy reduction for each available action.
8. Rank information-gain actions using expected gain divided by cost.
9. Persist every state, prediction, action, observation, and cumulative cost.

### Acceptance checks

- Invalid LLM JSON is counted and handled deterministically.
- Retrieval never includes the query incident or held-out scenario variants.
- Every policy receives the same initial state and budget.
- Executed actions cannot be selected twice.
- Episode traces reproduce final accuracy, action count, and cost metrics.
- Sanity cases update probabilities in the expected direction.

## 8. Week 5 - Final experiments, demo, and reporting

### Deliverables

- Final metric tables
- Robustness and ablation results
- Error-analysis report
- Diagnostic trace visualizations
- Interactive demo
- Final written report
- Final presentation

### Tasks

1. Freeze code, prompts, seeds, and model versions for the final run.
2. Run clean, missing-evidence, irrelevant-warning, noisy, and paraphrased variants.
3. Run retrieval/no-retrieval, structured/text-only, full/truncated, and
   cost-aware/cost-agnostic ablations.
4. Compare final diagnostic accuracy, action count, accumulated cost, and
   solved-within-budget rate.
5. Analyze confusion between related labels and unsupported explanations.
6. Identify actions that fail to reduce uncertainty.
7. Create several complete, readable diagnostic traces.
8. Build the demo around a representative end-to-end incident.
9. Separate measured outcomes from the original improvement hypotheses.

### Acceptance checks

- All final tables can be traced to saved predictions or episode files.
- Figures include titles, axes, legends, sample sizes, and evaluated split.
- Error analysis includes both classification and action-selection failures.
- The demo works from a clean documented setup.
- Report and presentation use consistent numbers and terminology.
- Optional cross-domain work begins only after all core deliverables pass.

## 9. Test strategy

### Unit tests

- Schema validation and serialization
- Deterministic feature construction
- Rule precedence and coverage
- Metric calculations
- Retrieval ranking and self-exclusion
- Simulator observations and cost accumulation
- Policy stopping conditions
- LLM response parsing

### Integration tests

- Dataset generation to export
- Train-only model fitting to saved predictions
- Retrieval index to RAG prompt construction
- Multi-step simulator episode to final metrics

### Acceptance tests

- Reproduce the dataset with seed 175.
- Reproduce baseline metrics from a clean environment.
- Verify scenario isolation across every experiment artifact.
- Execute the three required sanity cases.
- Verify that saved traces agree with aggregate cost and accuracy results.

## 10. Experiment artifact convention

Each experiment run should write to a unique directory:

```text
experiments/<phase>/<run_name>/
  config.json
  predictions.jsonl
  metrics.json
  errors.jsonl
  run.log
  figures/
```

The configuration should include the dataset hash, split metadata, seed, feature
mode, model or policy name, dependency/model version, and prompt version when
applicable.

## 11. Immediate next actions

The original five-week development plan is complete. Further work is research
expansion rather than an unfinished core deliverable:

1. B1: compare rule-based, LLM-only, RAG-LLM, and hybrid action selection on the
   frozen calibrated state and shared budgets.
2. Optionally calibrate C1-A on a small independently labeled human subset.
3. Add independently authored scenarios or an external evaluation set before making
   stronger generalization claims.
4. Optionally compare sentence-transformer retrieval after the core Selective RAG
   contribution.

Current expansion status and exit criteria are maintained in
[research-expansion-plan.md](research-expansion-plan.md).
