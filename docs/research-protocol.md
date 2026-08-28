# Phase 1 Research Protocol

## RAG Reliability in Synthetic Failure Diagnosis

| Field | Frozen value |
| --- | --- |
| Protocol version | `phase1-v1` |
| Frozen date | 2026-08-29 |
| Seed | 175 |
| Primary independent unit | `base_scenario_id` |
| Paired conditions | Instruction-only and training-only RAG |
| Canonical models | `qwen3.5:2b`, `qwen3.5:9b` |
| Retrieval depth | 3 |
| Confirmatory scope | Existing frozen full-session predictions only |

## 1. Research questions

1. How do RAG help and harm rates differ between the frozen 2B and 9B models?
2. Which scenario, label, fold, and perturbation groups account for those differences?
3. When RAG is wrong, is the correct-label evidence absent from the top-k retrieval or
   present but not used successfully by the generator?
4. Which measured signals justify controlled-retrieval and selective-RAG experiments?

## 2. Frozen hypotheses

- H1: The 9B model has a larger positive net RAG benefit than the 2B model.
- H2: Retrieval coverage alone is insufficient to explain final RAG correctness;
  utilization failures occur when correct-label evidence is present in the top three.
- H3: RAG help and harm are heterogeneous across independent causal scenarios and
  perturbation types.

H1-H3 are evaluated only after the canonical full-session artifacts are available.
The existing 32-clean-scenario 2B analysis is a development fixture and preliminary
analysis, not a substitute for the confirmatory full-session comparison.

## 3. Outcomes and metrics

For a paired incident:

```text
helped       = instruction wrong and RAG correct
harmed       = instruction correct and RAG wrong
both_correct = instruction correct and RAG correct
both_wrong   = instruction wrong and RAG wrong
```

Primary metrics:

```text
help_rate   = helped / paired cases
harm_rate   = harmed / paired cases
net_benefit = help_rate - harm_rate
```

Retrieval decomposition uses the existing reproducible same-root-cause-label proxy:

```text
retrieval_failure   = correct label absent from retrieved top-k
utilization_failure = correct label present in top-k and RAG wrong
successful_use      = correct label present in top-k and RAG correct
```

This proxy must not be described as human-judged semantic relevance.

Secondary metrics are accuracy, eight-label macro F1, top-three recall, Brier score,
log loss, maximum reported probability, probability entropy, confidence change,
retrieval rank, and latency when available.

## 4. Data and evaluation boundary

- All generated variants of a base scenario remain in the same fold.
- The full evaluation contains 32 independent scenarios and 384 correlated variants
  per condition.
- The clean development fixture contains one clean variant from each scenario.
- Retrieval is reconstructed or read only from training scenarios for the relevant
  fold.
- Test truth may be used for evaluation labels and outcome grouping, never as an input
  feature for a deployable gate.
- Hidden perturbation metadata may be used for post-hoc analysis, never as a deployable
  feature.
- Missing raw predictions cannot be replaced with aggregate report values.

## 5. Canonical inputs

Expected full sessions:

- `full_run_01_qwen3.5-2b_20260819T235312Z`
- `full_run_qwen3.5-9b_20260823T022136Z`

An input is eligible only if its model, folds, conditions, coverage, prediction IDs,
prompt metadata, and error counts pass strict validation. Source hashes are recorded.
No canonical predictions, prompts, or model outputs are modified.

## 6. Statistical protocol

- Primary intervals use a nonparametric bootstrap over the 32 base scenarios.
- When a scenario is sampled, all its variants and both paired conditions remain
  together.
- Use 10,000 bootstrap samples with seed 175 for the final full-session analysis.
- Report 95% percentile intervals for paired metric differences.
- Fold mean and standard deviation are reported descriptively.
- Incident-level tests may be supplementary but are not interpreted as if 384 variants
  were independent production incidents.

## 7. Missing data and exclusions

- Provider or prediction errors remain explicit and are never silently converted to
  an ordinary model prediction.
- A full-session confirmatory analysis requires all four folds and matching
  instruction/RAG incident populations.
- Any exclusion must be recorded with incident ID, reason, condition, and source file.
- Strict mode fails on missing files, duplicate IDs, mismatched truth, invalid
  probabilities, incompatible model metadata, or unexpected coverage.
- Exploratory analysis on incomplete data must state its exact scope in its title and
  report.

## 8. Interpretation rules

- Heterogeneous group results are descriptive unless supported by scenario-aware
  uncertainty estimates.
- Retrieval-label presence does not prove the model causally used that evidence.
- Confidence is not called calibrated unless calibration metrics support that claim.
- Phase 1 does not establish production generalization because the data are synthetic.
- Phase 2 conditions and selective gates are chosen only after Phase 1 measurements
  and are reported as a new experiment, not as part of this frozen analysis.

## 9. Required outputs

- Validated paired case table with provenance
- Help/harm counts and rates by model
- Scenario, label, fold, and perturbation breakdowns
- Retrieval/utilization decomposition
- Scenario-aware uncertainty intervals for the full sessions
- Machine-readable metrics and a generated Markdown report
- A recorded Phase 2 go/no-go decision

