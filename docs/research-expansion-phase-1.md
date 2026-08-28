# Research Expansion Phase 1 Execution Plan

## Existing-Artifact RAG Reliability Study

| Field | Value |
| --- | --- |
| Branch | `stella/research-expansion` |
| Scope | A0-A2 only |
| Model calls | None |
| Canonical results modified | No |
| Estimated implementation effort | 2.5-5 person-days |
| Primary owner | Stella Jiang |
| Status | Complete |

## 1. Objective

Phase 1 converts the completed 2B and 9B instruction/RAG experiments into a
validated, sample-level research dataset and uses it to answer:

1. How often does RAG help, harm, or leave a diagnosis unchanged at each model size?
2. Which scenario, label, fold, and perturbation groups explain the difference between
   the 2B and 9B results?
3. When a RAG prediction fails, was relevant evidence absent from retrieval or present
   but not used successfully?
4. Which cases should be selected for controlled-retrieval experiments in Phase 2?

This phase reuses saved artifacts. It does not rerun an LLM, change prompts, tune a
selective gate, or claim results from future controlled experiments.

## 2. Current input audit and prerequisite

The repository contains validated aggregate 2B/9B results and four small 2B clean
four-fold runs. The comparison report references these canonical full sessions:

- `output/llm-experiments/full_run_01_qwen3.5-2b_20260819T235312Z`
- `output/llm-experiments/full_run_qwen3.5-9b_20260823T022136Z`

Those two raw full-session directories were supplied as ZIP archives and imported
without their cache directories. `llm-experiments/` remains ignored by Git. Strict
validation confirmed four folds and 384 matched instruction/RAG cases per model.

No model rerun was required. The imported sessions contain manifests, fold summaries,
instruction predictions, RAG predictions, audits, and execution metadata. Retrieval is
deterministically reconstructed from the frozen dataset and each fold manifest.

The importer will automate validation after the files are supplied. Raw sessions remain
ignored; a compact, privacy-safe derived research table may be versioned after review.

## 3. Deliverables

### Documents

- `docs/research-protocol.md`
- `docs/research-expansion-phase-1.md`
- `output/research/phase-1/report.md`

### Code

- `src/research_artifacts.py`
- `src/rag_behavior.py`
- `scripts/audit_research_inputs.py`
- `scripts/build_research_dataset.py`
- `scripts/analyze_rag_behavior.py`
- Focused unit tests for discovery, validation, pairing, and metrics

### Generated artifacts

```text
output/research/phase-1/
  input-audit.json
  manifest.json
  case-table.jsonl
  case-table.csv
  validation.json
  metrics.json
  paired-outcomes.csv
  scenario-summary.csv
  error-candidates.csv
  report.md
  figures/
    help-harm-by-model.svg
    help-harm-by-perturbation.svg
    scenario-net-benefit.svg
    retrieval-rank-outcome.svg
    confidence-reliability.svg
```

## 4. Work breakdown

### P1.0 - Freeze the protocol

**Estimate:** 0.5-1 day  
**Status:** Complete

Create `docs/research-protocol.md` before inspecting new breakdowns.

Freeze:

- RQ1-RQ4 and directional hypotheses
- Canonical full-session IDs and allowed model/prompt versions
- Scenario-group evaluation boundary
- Primary independent unit: `base_scenario_id`
- Primary metrics: help rate, harm rate, and net benefit
- Secondary metrics: accuracy, macro F1, top-3 recall, confidence, Brier score,
  latency, and retrieval-rank summaries
- Retrieval-utilization definitions
- Missing-data and exclusion policy
- Scenario-level bootstrap procedure and seed
- Rules for exploratory versus confirmatory analysis

Proposed paired outcome definitions:

```text
helped       = instruction wrong and RAG correct
harmed       = instruction correct and RAG wrong
both_correct = instruction correct and RAG correct
both_wrong   = instruction wrong and RAG wrong
```

Proposed retrieval decomposition:

```text
retrieval_failure   = no relevant training case appears in top-k
utilization_failure = relevant evidence appears in top-k but RAG remains wrong
successful_use      = relevant evidence appears in top-k and RAG is correct
```

The protocol must acknowledge that same-label relevance is a proxy rather than a
human judgment.

**Exit criterion:** protocol is internally consistent, references only existing
fields, and is reviewed before Phase 1 results are generated.

### P1.1 - Audit and register canonical inputs

**Estimate:** 0.5 day after raw artifacts are available  
**Status:** Complete

Command:

```bash
python3 scripts/audit_research_inputs.py \
  --config configs/research_phase_1.json \
  --output output/research/phase-1/input-audit.json \
  --strict
```

Checks:

- Required directories and files exist
- Session model is exactly 2B or 9B as configured
- Four folds are present
- Instruction and RAG conditions both exist
- Each condition covers 384 unique incident IDs
- Each fold covers 96 variants and eight scenarios
- Prompt versions and generation settings are recorded
- Provider and prediction errors match the canonical record
- Instruction/RAG incident IDs match within each model/fold
- Dataset IDs resolve against the current generated dataset
- No held-out scenario appears in a retrieval context
- File hashes are stored in the Phase 1 manifest

The audit must fail closed under `--strict`; it must not silently use an aggregate
report as a substitute for missing sample-level predictions.

**Exit criterion:** one validated audit records both full sessions with zero critical
coverage or leakage failures.

### P1.2 - Build the unified paired case table

**Estimate:** 1-2 days  
**Status:** Complete

Command:

```bash
python3 scripts/build_research_dataset.py \
  --config configs/research_phase_1.json \
  --output output/research/phase-1/case-table.jsonl \
  --strict
```

One row represents one model-size and incident pair and contains both instruction and
RAG outcomes. Required schema:

```text
record_version
model_name
model_size
fold
incident_id
base_scenario_id
variant_type
true_label
instruction_prediction
instruction_top3
instruction_probabilities
instruction_confidence
instruction_latency_seconds
rag_prediction
rag_top3
rag_probabilities
rag_confidence
rag_latency_seconds
retrieved_incident_ids
retrieved_scenario_ids
retrieved_labels
retrieval_scores
correct_label_retrieval_rank
paired_outcome
source_session_id
source_hashes
```

Expected coverage is 768 paired rows: 384 incidents for 2B and 384 for 9B. The table
must preserve probabilities and provenance without copying raw prompts or private oracle
action outcomes unless they are required and explicitly approved.

Validation:

- Exactly one row per model-size and incident
- Exactly 384 rows per model size
- Exactly 96 rows per fold and model size
- All 32 scenarios and 12 variants represented per model size
- All eight labels represented in every fold
- Probabilities are finite, nonnegative, and sum to one within tolerance
- Top-1 agrees with the maximum saved probability or a documented tie rule
- Paired outcomes recompute from truth and predictions
- Aggregate metrics reproduce the validated comparison report within tolerance
- Output is deterministic under identical inputs

**Exit criterion:** validation passes and recomputed aggregate numbers match the
existing canonical report.

### P1.3 - Implement automated help/harm analysis

**Estimate:** 1-2 days  
**Status:** Complete

Command:

```bash
python3 scripts/analyze_rag_behavior.py \
  --input output/research/phase-1/case-table.jsonl \
  --output output/research/phase-1 \
  --bootstrap-samples 10000 \
  --seed 175 \
  --strict
```

Required analyses:

1. Overall paired outcomes for 2B and 9B
2. Help rate, harm rate, and net benefit by model size
3. Breakdowns by fold, label, base scenario, and perturbation type
4. Retrieval presence/rank versus final RAG correctness
5. Retriever failure versus utilization failure
6. Confidence changes for helped and harmed cases
7. Scenario-level comparison against TF-IDF where compatible predictions exist
8. Automatic identification of the seven scenarios where TF-IDF beats 9B + RAG
9. Representative-case candidates selected by deterministic criteria

Primary uncertainty calculation:

- Resample the 32 base scenarios with replacement
- Keep all variants and both paired conditions together within a sampled scenario
- Report 95% bootstrap intervals for paired differences
- Treat incident-level tests as supplementary rather than independent-sample evidence

Required report boundaries:

- Do not infer causality from observational case groupings
- Do not describe 384 variants as 384 independent incidents
- Do not call same-label retrieval expert-judged relevance
- Do not interpret confidence as calibrated unless calibration metrics support it
- Separate measured findings from Phase 2 hypotheses

**Exit criterion:** all figures and tables regenerate from the case table, all counts
reconcile, and no manual spreadsheet step is required.

### P1.4 - AI-assisted case review and Phase 2 decision

**Estimate:** 2-3 hours of human review  
**Status:** Complete

The structured artifact review covers:

- Verify 10-15 automatically selected cases against source artifacts
- Confirm that retrieval-rank interpretation is faithful to stored contexts
- Review claims for overstatement
- Select 4-6 cases for future qualitative reporting
- Approve or revise Phase 2 controlled retrieval conditions

Phase 2 should proceed only if Phase 1 establishes at least one interpretable pattern,
such as model-size differences, perturbation-specific harm, retrieval/utilization
failure separation, or confidence behavior suitable for a selective gate.

**Exit criterion:** a short decision record states which controlled conditions Phase 2
will test and why.

## 5. Test plan

### Unit tests

- Discover valid and invalid session layouts
- Reject missing folds and conditions
- Reject duplicate and mismatched incident IDs
- Reject incompatible model or prompt metadata
- Pair instruction and RAG predictions deterministically
- Compute all four paired outcomes
- Compute retrieval-rank categories
- Preserve scenario grouping in bootstrap samples
- Reproduce outputs with seed 175

### Integration tests

- Build a small fixture from existing clean 2B runs
- Run audit, dataset build, and analysis end to end
- Verify generated JSON, CSV, Markdown, and SVG artifacts
- Verify strict mode fails on a deliberately incomplete session

### Regression checks

- Reproduce existing 2B clean paired counts where the scopes match
- Reproduce full aggregate 2B/9B metrics after canonical inputs are available
- Confirm no source experiment artifact is modified

## 6. Automation and human effort

Automated:

- Session discovery and registration
- Coverage, schema, and leakage checks
- Instruction/RAG pairing
- Metric recomputation
- Help/harm classification
- Scenario-aware bootstrap
- Table and figure generation
- Representative-case candidate selection
- Manifest and source-hash generation

Irreducible human steps:

- Supply the ignored canonical full-session files
- Approve the frozen protocol
- Audit a small sample of selected cases
- Interpret results and approve Phase 2 hypotheses

No manual CSV merging, spreadsheet counting, threshold tuning, or chart editing is
part of Phase 1.

## 7. Suggested schedule

### Day 1

- Obtain or locate canonical full-session artifacts
- Complete P1.0 protocol
- Implement input audit and fixtures

### Day 2

- Complete P1.1 audit
- Implement paired schema and dataset builder
- Add coverage and aggregate-regression tests

### Day 3

- Complete dataset validation
- Implement help/harm and retrieval-utilization metrics
- Add scenario-level bootstrap

### Day 4

- Generate figures, tables, and Markdown report
- Run all unit/integration/regression checks
- Perform the limited human case audit
- Record the Phase 2 go/no-go decision

The schedule is 2.5-5 person-days depending primarily on raw artifact consistency.
It should be paused around urgent Video Presentation and Final Report deadlines rather
than competing with required course submissions.

## 8. Completion checklist

- [x] Research protocol frozen before new breakdowns are inspected
- [x] Canonical 2B full session available and hashed
- [x] Canonical 9B full session available and hashed
- [x] Input audit passes in strict mode
- [x] Unified table contains 768 validated paired rows
- [x] Aggregate accuracy reproduces the canonical comparison report
- [x] Help/harm results generated for both model sizes
- [x] Scenario, label, fold, and perturbation breakdowns generated
- [x] Retrieval and utilization failures separated where data permits
- [x] Scenario-level uncertainty intervals generated
- [x] Seven TF-IDF-favored scenarios identified automatically
- [x] AI-assisted qualitative case audit completed; separate human annotation remains C1
- [x] Phase 2 decision recorded
- [x] Research expansion plan and change log updated
