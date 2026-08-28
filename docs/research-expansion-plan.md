# Research Expansion Plan

## Selective and Cost-Aware Evidence Acquisition for Failure Diagnosis

| Field | Value |
| --- | --- |
| Project | Cost-Aware Active Failure Diagnosis |
| Research baseline | `main` at `8aa9cdd` |
| Plan created | 2026-08-29 |
| Plan status | Active |
| Relationship to proposal | Post-project research expansion; the proposal's core implementation and evaluation phase is complete |
| Primary owner | Stella Jiang |
| Collaborator | Bingxi Jiang |
| Update policy | Update task status, evidence links, decisions, and change log whenever research work changes |

## 1. Research position

The existing repository is the completed baseline for this expansion. It already
contains a leakage-controlled synthetic benchmark, four traditional classifiers,
training-only retrieval, frozen 2B and 9B instruction/RAG experiments, active
diagnosis policies, robustness tests, ablations, traces, and validation artifacts.

The next research question is therefore not simply whether RAG works. The expansion
studies when retrieved evidence helps or harms diagnosis, whether those outcomes can
be predicted, and whether retrieval and diagnostic actions can be selected according
to their expected value and cost.

### Scope boundary with the original proposal

The original proposal's core research phase is treated as complete: taxonomy,
dataset, simulator, grouped evaluation, traditional baselines, retrieval, frozen
instruction/RAG comparisons, offline active policies, robustness, ablations, and
validated artifacts are present. This does not mean every optional or communication
item proposed earlier became a measured research result. In particular, a formal
sentence-transformer result, measured LLM-based action-policy comparison, optional
cross-domain moonshot, and any remaining course demo/final-communication work are not
reclassified as completed evidence. They are legacy or optional items, not required
prerequisites for this expansion unless explicitly revived.

All new code, experiments, and claims described below belong to the expansion phase
and should be developed on `stella/research-expansion` before review and merge.

Primary question:

> When does retrieved evidence help or harm failure diagnosis, and can a selective
> policy acquire retrieval and diagnostic evidence only when its expected value
> exceeds its cost and distraction risk?

## 2. Confirmed baseline

The following work is complete and should be reused rather than reimplemented:

- 32 independent causal scenarios across eight labels
- 12 paired variants per scenario and 384 generated incidents
- Four scenario-group folds with no cross-scenario leakage
- Majority, rules, TF-IDF logistic regression, and TF-IDF nearest-neighbor baselines
- Training-only retrieval with Precision@3, Recall@3, and MRR
- Frozen Qwen 2B and 9B instruction-only and RAG runs
- Qwen 9B + RAG accuracy 0.792 and macro F1 0.780
- Six measured offline active-diagnosis policies
- Robustness and feature-ablation experiments
- Saved predictions, traces, manifests, reports, and independent validation

Known research gaps:

- RAG helps the 9B model much more than the 2B model.
- Relevant retrieval does not guarantee correct evidence use by the 2B model.
- Seven scenarios still favor TF-IDF over Qwen 9B + RAG.
- Retrieval relevance currently uses same-label matching rather than human judgment.
- The original text-reclassification updater has negative average entropy reduction
  for every measured policy; B0 isolates and corrects this behavior.
- The 384 generated incidents represent only 32 independent causal scenarios.

## 3. Execution principles

- Reuse canonical artifacts and run only missing experiments.
- Keep all generated variants of a base scenario in the same fold.
- Never tune prompts, thresholds, gates, or policies on held-out test labels.
- Store configuration, model identity, prompts, predictions, latency, failures, and
  validation results for every experiment.
- Generate tables and figures from machine-readable artifacts rather than copying
  values manually.
- Use deterministic seeds and resumable execution.
- Treat 32 scenarios, rather than 384 variants, as the primary independent sample
  count for uncertainty estimates.
- Use a blinded dual-LLM audit for initial retrieval-relevance diagnostics; retain a
  small human calibration subset as optional follow-up and never call automated
  judgments human relevance.

## 4. Milestone overview

| ID | Milestone | Status | Estimate | Exit criterion |
| --- | --- | --- | ---: | --- |
| A0 | Freeze expansion protocol | Complete | 0.5-1 day | RQs, hypotheses, splits, metrics, and exclusions are versioned |
| A1 | Build unified research dataset | Complete | 1-2 days | Existing 2B/9B artifacts form one validated paired case table |
| A2 | Automate RAG help/harm analysis | Complete | 1-2 days | Model, fold, label, scenario, and perturbation reports regenerate automatically |
| A3 | Add controlled retrieval conditions | Complete | 2-4 days | Gold, random, hard, and mixed contexts pass leakage and balance checks |
| A4 | Run controlled RAG experiments | Complete | 1-2 dev days plus runtime | Both models have 224 condition results; failure-aware comparison and scenario intervals are generated |
| A5 | Implement selective RAG | Complete | 2-4 days | Seven gates are compared with four-fold grouped cross-fitting and leakage validation |
| A6 | Add statistical analysis and report generation | Complete | 1-2 days | Scenario intervals, paired tests, fold summaries, tables, and figures regenerate automatically |
| B0 | Audit and calibrate active updater | Complete | 3-5 days | Root cause is isolated; calibrated Bayesian updater and all six policies pass strict rerun validation |
| B1 | Unify retrieval/action/stop decisions | Pending | 5-10 days | Common action space and value/cost evaluation work end to end |
| C1-A | Add automated dual-LLM relevance audit | Complete | 0.5-1 day | Blind exhaustive pairs, independent judgments, agreement, adjudication, and Help/Harm analysis are saved |
| C1-H | Add human calibration subset | Optional | 0.5 day plus annotation | Two humans independently label a small frozen subset and agreement with C1-A is reported |
| C2 | Expand independent scenarios | Optional | 5-10 days | At least 64 independently reviewed scenarios pass validation |
| C3 | Add external evaluation | Optional | 5-20+ days | A documented external set is evaluated without training leakage |

Only status values `Pending`, `In progress`, `Complete`, `Blocked`, and `Optional`
should be used. A task becomes `Complete` only when its exit criterion and validation
checks pass.

Legacy proposal decisions:

- Sentence-transformer baseline: deferred until Track A is complete; useful as a
  secondary modern baseline but not part of the immediate critical path.
- Measured LLM/RAG action-policy comparison: unblocked by B0, but remains a separate
  B1 experiment and is not required for the current Selective RAG contribution.
- Cross-domain synthetic moonshot: not planned because it is optional and has lower
  marginal research value than additional independent software-incident scenarios or
  external evaluation.

## 5. Track A - RAG reliability and selective retrieval

### A0. Freeze the research protocol

Research questions:

1. How does model scale affect the benefit and harm of RAG?
2. How do missing, paraphrased, noisy, irrelevant, and contradictory contexts affect
   retrieval and final diagnosis?
3. Are errors caused by retrieval failure or evidence-utilization failure?
4. Can selective RAG preserve diagnostic quality while reducing retrieval-induced
   errors, latency, and cost?

Required decisions:

- Primary and secondary metrics
- Canonical model and prompt versions
- Development and held-out evaluation boundaries
- Controlled retrieval definitions
- Statistical tests and bootstrap unit
- Go/no-go rule for expanding the pilot to all variants

Planned artifact: `docs/research-protocol.md`.

### A1. Build a unified research dataset

Planned command:

```bash
python3 scripts/build_research_dataset.py \
  --discover-output output/llm-experiments \
  --output output/research/case-table.jsonl \
  --strict
```

The script should discover existing runs and produce paired instruction/RAG records
with incident, scenario, fold, perturbation, prediction, confidence, retrieval, model,
latency, and provenance fields. It must reject incomplete pairing, duplicate records,
fold leakage, and incompatible prompt/model configurations.

### A2. Automate RAG help/harm analysis

Each paired result is categorized as helped, harmed, both correct, or both wrong.
Reports should include model-size, fold, label, scenario, perturbation, retrieval-rank,
and confidence breakdowns.

Planned command:

```bash
python3 scripts/analyze_rag_behavior.py \
  --input output/research/case-table.jsonl \
  --output output/research/rag-analysis
```

Required outputs include machine-readable metrics, paired cases, scenario summaries,
a Markdown report, and publication-ready figures. The analysis must also identify the
seven scenarios where TF-IDF currently beats Qwen 9B + RAG.

### A3. Add controlled retrieval conditions

Conditions:

- No retrieval
- Natural top-k retrieval
- Gold relevant evidence
- Random distractors
- Hard distractors
- Relevant evidence mixed with hard distractors
- Contradictory evidence, if a safe deterministic definition is approved

Gold and distractor selection must use training scenarios only. A deterministic audit
must verify relevance rules, label constraints, scenario separation, balance, and
reproducibility. Human effort is limited to a stratified sample audit.

### A4. Run controlled experiments

Begin with the 32 clean scenarios. Expand to all 384 variants only when the pilot is
valid and demonstrates informative condition differences. Execution must be cached,
resumable, strict, and limited to missing model-condition-fold combinations.

### A5. Implement selective RAG

Compare:

- Never RAG
- Always RAG
- Random gate
- Instruction-confidence gate
- Retrieval-quality gate
- Learned logistic gate
- Oracle upper bound

Permitted deployment features include instruction confidence, entropy, retrieval
score, score margin, retrieved-label agreement, and visible evidence completeness.
True labels and held-out perturbation metadata must not be used as gate features.

Primary outputs:

- Diagnostic accuracy and macro F1
- RAG help and harm rates
- RAG invocation rate
- Mean latency and estimated inference cost
- Accuracy-cost Pareto frontier

### A6. Statistical analysis and automatic reporting

Use scenario-level bootstrap intervals as the primary uncertainty estimate. Include
fold mean and standard deviation, paired differences, and incident-level McNemar tests
only as a supplementary view. Generate Markdown and LaTeX tables and figures directly
from validated artifacts.

## 6. Track B - Cost-aware active evidence acquisition

### B0. Audit the current updater

Complete. The legacy updater appended each observation to the incident text and
re-ran a normalized TF-IDF classifier. Accumulated observations diluted the original
incident features, while training contained only initial and single-observation
states and testing reached four-observation states. Across policies, the legacy
updater reduced true-label probability by 0.040-0.060 on average and increased log
loss.

The replacement estimates \`P(outcome code | action, cause)\` from training scenarios
only and applies a Bayesian update after each executed action. Smoothing and
likelihood strength are selected using validation-transition log loss. Held-out test
labels are never used for fitting or calibration.

All six policies now have positive mean entropy reduction (+0.628 to +0.983),
positive true-label probability movement (+0.242 to +0.437), and lower log loss.
Cheapest-first reaches 0.906 accuracy at cost 3.812, compared with the legacy 0.750
at cost 4.375. Cost-adjusted EIG reaches 0.844 at cost 3.312, compared with legacy
0.719 at cost 5.719. Scenario intervals still include zero for several accuracy
comparisons, so the strongest supported B0 result is the consistent probability-
quality, entropy, and cost correction.

The new canonical run is \`20260828T214559Z_10474df3d2\`; 1,040 independent artifact
checks report zero failures. Full audit artifacts are under
\`output/research/phase-6-updater-audit/\`.

### B1. Unified decision space

After B0, define a common policy state and three decision types:

- Retrieve historical evidence
- Execute a diagnostic action
- Stop and return a diagnosis

Evaluate diagnostic quality, retrieval frequency, action count, accumulated cost,
latency, solved-within-budget rate, and accuracy-cost curves. Learned or POMDP policies
remain optional until deterministic heuristic baselines are trustworthy.

## 7. Track C - Evidence quality and external validity

### C1. Retrieval relevance audit

#### C1-A. Automated dual-LLM audit

Complete. All 132 unique pairs drawn from Natural Top-3, Gold-only, and hard-only
contexts across the 32 clean scenarios were judged independently under two isolated
rubrics. A third isolated pass resolved 29 disagreements. Raw agreement is 0.780 and
quadratic weighted Cohen's kappa is 0.832. The same-label Gold proxy is judged useful
for 64/64 pairs, while Natural Top-3 is 43.8% useful and 22.9% potentially
misleading. These are automated diagnostic judgments, not human semantic labels.

The preferred Selective RAG gates were not trained on these judgments, but their
clean-query invocation rate is descriptively lower when Natural Top-3 contains a
judged misleading case: 0.143 versus 0.222 for the 2B confidence gate and 0.071
versus 0.444 for the 9B learned gate. The 32-query sample does not support a causal
claim.

Artifacts are stored under \`output/research/phase-5-relevance-audit/\`; the frozen
protocol is \`docs/c1a-automated-relevance-audit.md\`.

#### C1-H. Optional human calibration subset

If pursued, freeze a small stratified subset. Two humans independently label each
pair as relevant, partially relevant, irrelevant, or misleading, then resolve
conflicts. This remains the strongest calibration for C1-A but is not required to
describe the automated audit honestly.

### C2. Independent scenario expansion

If publication goals require stronger evidence, expand from 32 to at least 64 truly
independent causal scenarios. New scenarios must add failure mechanisms, systems, and
action/evidence structures rather than merely renaming services or changing numbers.
Generation, validation, duplicate detection, and split assignment remain automated,
but causal design requires human review.

### C3. External evaluation

Optionally construct a small external evaluation set from documented public incidents
or a compatible public benchmark. It should remain evaluation-only and include source,
license, transformation, and domain-mismatch documentation.

## 8. Automation target

The eventual entry point is:

```bash
python3 scripts/run_research_pipeline.py \
  --config configs/selective_rag_research.json \
  --resume \
  --strict
```

It should:

1. Discover and validate canonical existing artifacts.
2. Build the paired research dataset.
3. Run help/harm analysis.
4. Generate and validate controlled contexts.
5. Run only missing experiments.
6. Train and evaluate selective gates without leakage.
7. Compute scenario-aware statistics.
8. Generate tables, figures, and the research report.

## 9. Human-work budget

Manual effort should be reserved for:

- Freezing the research protocol: 2-3 hours
- Auditing controlled contexts: 1-2 hours
- Annotating a relevance sample: 1.5-3 hours per reviewer
- Reviewing representative error cases: 2-3 hours
- Designing and reviewing genuinely independent new scenarios
- Interpreting results and writing defensible claims

All joining, counting, threshold search, experiment discovery, validation, statistics,
and figure generation should be automated.

## 10. Effort estimate

| Scope | Estimated effort |
| --- | ---: |
| Existing-artifact help/harm study | 2-4 person-days |
| Controlled retrieval pilot | 3-6 person-days plus model runtime |
| Selective RAG and statistics | 3-6 person-days |
| Track A complete | 7-13 person-days with automation reuse |
| Active-updater audit and unified heuristics | Additional 8-15 person-days |
| Scenario expansion and relevance annotation | Additional 7-14 person-days |
| External evaluation or learned acquisition policy | Additional 10-30+ person-days |

## 11. Immediate next actions

Detailed A0-A2 execution is maintained in
[research-expansion-phase-1.md](research-expansion-phase-1.md).

1. Complete A0 and create `docs/research-protocol.md`.
2. Implement A1 `scripts/build_research_dataset.py` and its tests.
3. Implement A2 `scripts/analyze_rag_behavior.py` and generate the first full 2B/9B
   paired analysis without new model calls.
4. Review the results before approving controlled LLM runs.

## 12. Change log

| Date | Change | Reason |
| --- | --- | --- |
| 2026-08-29 | Created the research expansion plan | Record the proposal/report-aware, automation-first execution plan in the repository |
| 2026-08-29 | Moved expansion work to a dedicated research branch and clarified the proposal boundary | Keep completed course work separate from new research claims |
| 2026-08-29 | Renamed the branch to `stella/research-expansion` | Identify Stella's ownership of the expansion work |
| 2026-08-29 | Deferred sentence-transformer, blocked LLM action-policy work on B0, and removed the synthetic cross-domain moonshot from the active path | Concentrate effort on selective RAG and trustworthy active-diagnosis evidence |
| 2026-08-29 | Added the detailed A0-A2 Phase 1 execution plan and identified the missing ignored full-session artifacts as a prerequisite | Make the first expansion phase executable without rerunning models or relying on manual analysis |
| 2026-08-29 | Imported cache-free canonical 2B/9B sessions, completed strict input audit, built 768 paired rows, and generated initial help/harm and scenario-bootstrap results | Begin Phase 1 with complete saved predictions and no new model calls |
| 2026-08-29 | Completed automated A2 analysis, TF-IDF scenario comparison, representative-case selection, and regression tests | Make the full Phase 1 measurement reproducible and ready for limited human review |
| 2026-08-29 | Completed P1.4 qualitative review of 12 representative cases and approved six controlled retrieval conditions for A3 | Convert measured failure patterns into a bounded Phase 2 experiment |
| 2026-08-29 | Completed A3 deterministic context generation and strict audit for 32 clean queries and seven conditions | Establish leakage-free, context-length-aware inputs before any new model calls |
| 2026-08-29 | Changed matched controlled conditions from k=3 to k=2 and added Natural Top-2 | The nested split has only two training scenarios per label; k=3 Gold would leak validation data or duplicate a scenario |
| 2026-08-29 | Implemented and dry-ran the A4 resumable exact-context runner | Reuse 64 canonical predictions per model and limit new inference to 160 calls per model while preserving provenance |
| 2026-08-29 | Added the Windows Qwen 9B A4 runbook | Allow the collaborator to execute the identical frozen protocol with preflight, resume, validation, and cache-free handoff instructions |
| 2026-08-29 | Completed A4 controlled retrieval for 2B and 9B and approved A5 | Gold evidence helps both models, while the controlled pilot shows materially greater distractor fragility for 2B |
| 2026-08-29 | Completed A5 grouped cross-fitted Selective RAG evaluation | Learned/confidence gates reduce RAG invocation and harm while preserving or improving measured diagnostic accuracy |
| 2026-08-29 | Completed A6 scenario-aware statistics and automatic reporting | Separate supported accuracy findings from cost-preservation claims and generate reusable publication artifacts |
| 2026-08-29 | Completed C1-A blinded dual-LLM relevance audit over 132 unique pairs | Test the same-label Gold proxy, quantify Natural retrieval quality, and connect judged distraction to saved Help/Harm and gate behavior without claiming human validation |
| 2026-08-29 | Completed B0 updater audit, calibrated Bayesian replacement, paired scenario analysis, and canonical rerun | Correct TF-IDF feature dilution and multi-observation distribution shift before any unified action-policy work |
