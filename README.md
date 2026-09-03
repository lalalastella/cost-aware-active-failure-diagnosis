# Cost-Aware Active Failure Diagnosis

CS 175 Group 8 research project for root-cause classification, retrieval-augmented
diagnosis, and cost-aware diagnostic action selection over synthetic software
incidents.

## What is implemented

- 32 curated base scenarios covering eight balanced root-cause categories
- 384 deterministic incidents with twelve paired robustness variants per scenario
- Explicit separation between public evidence, labels, and simulator-only outcomes
- Opaque incident and scenario identifiers
- Uniform ten-action catalog so action availability cannot reveal the label
- Four stratified scenario-group folds with every label represented in every fold
- Majority, rules, native TF-IDF/logistic regression, and nearest-neighbor baselines
- Scenario-deduplicated retrieval with Precision@K, Recall@K, and MRR
- Budget-aware simulator and six offline action-selection policies
- Estimated information gain and cost-adjusted expected information gain
- Provider-neutral instruction-only and RAG LLM classifiers and action policies
- Local Ollama adapter with JSON validation, prompt versioning, caching, and audits
- Paired RAG help/harm and retrieval-versus-utilization failure analysis
- Leakage-controlled retrieval experiments with Gold, hard, mixed, and random contexts
- Four-fold cross-fitted confidence, retrieval-quality, and learned Selective RAG gates
- Scenario-level bootstrap intervals, paired tests, and generated Markdown/LaTeX/SVG reports
- Reproducible experiment manifests, predictions, metrics, robustness tables,
  diagnostic traces, confusion matrices, and SVG probability traces

The offline implementation has no required third-party runtime dependency.
Sentence-transformer retrieval remains an optional adapter.

## Quick start

Run the tests:

```bash
pytest -q
```

Regenerate the dataset:

```bash
python3 scripts/generate_dataset.py --seed 175 --variants 12
```

Run the full offline experiment suite:

```bash
python3 scripts/run_experiments.py --seed 175 --epochs 60
```

The command writes a versioned run under `output/experiments/` containing
four-fold classification, retrieval, robustness, and active-diagnosis results.

Audit the generated dataset and independently recompute a saved run before
reporting results:

```bash
python3 scripts/audit_dataset.py
python3 scripts/validate_experiment.py output/experiments/YOUR_RUN_ID
```

Build the canonical JSON report artifact and its reproducible SQLite source snapshot.
Do not use the committed portable HTML report as the `--output` target:

```bash
python3 scripts/build_experiment_report.py output/experiments/YOUR_RUN_ID \
  --output output/reports/offline-validation/artifact-YOUR_RUN_ID.json
```

The original validated portable HTML report, including its three charts, tables,
styles, and source provenance, is preserved at
`output/reports/offline-validation/report.html`. B0 is reported separately in the
new canonical run, [B0 results](docs/b0-active-updater-results.md), and the updated
project-status report so the original report is not destructively regenerated.

## Validated results

### Offline prototype and calibrated active diagnosis

The original run `20260814T170401Z_fd72c8094b` establishes the classification,
retrieval, robustness, and legacy active-policy baselines. Manual rules
reach 0.590 mean macro F1, while TF-IDF/logistic regression reaches 0.583 with
substantially lower fold variation.

B0 identifies a defect in the legacy text-reclassification updater: repeated
observation appends dilute the initial TF-IDF evidence, and the classifier is
trained on only single-observation states but evaluated on multi-observation
states. The corrected canonical run `20260828T214559Z_10474df3d2` uses a
train-only Bayesian outcome model whose smoothing and update strength are selected
on validation transitions. All six policies now reduce entropy on average
(+0.628 to +0.983). Rule-based, fixed-order, and cheapest-first each reach 0.906
final accuracy at average costs 3.25, 3.88, and 3.81, respectively. Paired
scenario intervals support the probability-quality and cost correction broadly;
only some accuracy differences are statistically resolved at 32 scenarios.

The independent validator recomputed 1,040 saved-result and artifact checks with
zero failures. These are synthetic results from 32 independent causal scenarios;
the 384 generated variants are correlated.

### Selective RAG research expansion

The completed A0-A6 expansion studies when retrieved evidence helps or harms an LLM
diagnostician and whether a gate can invoke RAG only when its expected value exceeds
its distraction and inference cost.

Controlled experiments on the 32 clean held-out scenarios show that Qwen 2B is much
more vulnerable to distracting context than Qwen 9B. Gold-only context raises 2B
accuracy from 0.438 to 0.688, while Gold mixed with a hard distractor lowers it to
0.281. Qwen 9B reaches 0.906 with Gold-only context and remains at 0.719 with hard
distractors alone.

On the full 384-incident paired evaluation, grouped four-fold Selective RAG produces:

| Model and policy | Accuracy | Macro F1 | RAG invocation | Harmed switches | Estimated sequential latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen 2B, Always RAG | 0.411 | 0.405 | 1.000 | 45 | 2.066s |
| Qwen 2B, Confidence gate | 0.456 | 0.426 | 0.284 | 3 | 1.328s |
| Qwen 9B, Always RAG | 0.792 | 0.792 | 1.000 | 14 | 4.050s |
| Qwen 9B, Learned gate | 0.794 | 0.796 | 0.344 | 6 | 2.703s |

Scenario bootstrap supports the 2B Confidence gate over Never RAG (+0.055, 95% CI
[+0.016, +0.107]) and the 9B Learned gate over Never RAG (+0.117, 95% CI
[+0.029, +0.219]). The 9B Learned-versus-Always difference is not statistically
resolved (+0.003, 95% CI [-0.021, +0.023]); the defensible result is preservation of
Always-RAG accuracy with fewer retrieval calls, harmful switches, and lower latency.

C1-A adds a blinded automated relevance audit over all 132 unique Natural Top-3,
Gold-only, and hard-only query-demonstration pairs from the 32 clean scenarios. Two
isolated LLM judges reach 0.780 raw agreement and 0.832 quadratic weighted kappa
before adjudication. The same-label Gold proxy is judged useful for 64/64 pairs;
Natural Top-3 is only 43.8% useful and 22.9% potentially misleading. These are
automated diagnostic judgments, not human relevance labels.

Regenerate the committed expansion analyses without new diagnostic LLM calls:

```bash
python3 scripts/analyze_controlled_rag.py
python3 scripts/run_selective_rag.py
python3 scripts/run_a6_statistics.py
python3 scripts/run_c1a_relevance_audit.py analyze
python3 scripts/run_b0_updater_audit.py
```

See the [A4 controlled results](docs/a4-controlled-results.md),
[A5 Selective RAG results](docs/a5-selective-rag-results.md), and
[A6 statistical analysis](docs/a6-statistical-results.md),
[C1-A relevance audit](output/research/phase-5-relevance-audit/report.md), and
[B0 active-updater results](docs/b0-active-updater-results.md). The complete research
protocol and execution record are in [docs/research-expansion-plan.md](docs/research-expansion-plan.md).

To run the actual sentence-embedding baseline, install `sentence-transformers`
in your environment and execute:

```bash
python3 scripts/run_embedding_experiment.py --model all-MiniLM-L6-v2
```

## Local LLM and RAG experiments

No LLM training or fine-tuning is required. The launchers use the same frozen
`qwen3.5:2b` weights with and without training-only RAG, and automatically pull the
model if it is not installed.

Windows:

```powershell
run_qwen2b.bat smoke
run_qwen2b.bat full
run_qwen9b.bat full
```

macOS/Linux:

```bash
chmod +x run_qwen2b.sh
./run_qwen2b.sh smoke
./run_qwen2b.sh full
./run_qwen9b.sh full
```

`smoke` runs eight clean cases on fold 0 with zero-tolerance error handling.
`full` runs all 32 scenarios and all twelve variants across four folds: 384
held-out cases per condition and 768 LLM calls. Full mode records occasional
per-case failures and continues; add `--strict-full` for zero-tolerance behavior.
Both launchers default to `full` when no mode is supplied.

Results now use descriptive folders. A complete launch is grouped as one logical
session, while smoke tests and manually launched single folds remain standalone:

```text
output/llm-experiments/
├── full_run_qwen3.5-2b_<timestamp>/
│   ├── session-manifest.json
│   ├── aggregate-summary.md
│   ├── aggregate-summary.json
│   ├── fold_0/
│   ├── fold_1/
│   ├── fold_2/
│   └── fold_3/
├── smoke_fold_0_qwen3.5-2b_<timestamp>/
└── independent_fold_3_qwen3.5-2b_<timestamp>/
```

The session manifest says `running`, `failed`, or `complete`, so a partial
four-fold launch cannot be mistaken for a complete result. `aggregate-summary.md`
contains the presentation-ready overall and per-fold instruction-vs-RAG table.

The equivalent manual smoke command is:

```bash
ollama pull qwen3.5:2b
python3 scripts/run_llm_experiments.py --model qwen3.5:2b --limit 8 --strict
```

`--limit 8` now selects one clean held-out case per label rather than the first
eight shuffled rows. `--strict` exits non-zero if any prediction uses the explicit
uniform fallback. Calls save predictions, metrics, execution summaries, and
per-call audits.

For an 8 GB Mac, `qwen3.5:2b` with the 4096-context and 512-generation defaults is
the tested low-memory choice. On the Windows/NVIDIA development machine, the full
`qwen3.5:9b + RAG` run reaches 0.792 accuracy and 0.780 macro F1, exceeding the
TF-IDF baseline at 0.630 and 0.583. Its 6.6 GB model file leaves too little
headroom for a reliable 8 GB Mac demo. See the generated
[full model comparison](output/reports/llm-model-comparison/report.md).

## Leakage boundary

Generated artifacts use three distinct surfaces:

- `data/generated/*.json`: public evidence only
- `data/generated/private/labels.json`: evaluation labels
- `data/generated/private/oracle.json`: future action outcomes and perturbation
  annotations used only by the simulator and audit code

The feature builder in `src/features.py` omits identifiers and never receives a
label or oracle object. Historical labels and successful actions enter only the
trusted retrieval context after the retriever has been fit on training scenarios.

## Main modules

| Module | Responsibility |
| --- | --- |
| `src/models.py` | Public/private contracts and result schemas |
| `src/generator.py` | Paired deterministic robustness variants |
| `src/dataset.py` | Stratified group folds and artifact export |
| `src/features.py` | Leakage-safe text and structured features |
| `src/classifiers.py` | Majority, rules, and TF-IDF/logistic regression |
| `src/retrieval.py` | Deduplicated retrieval and nearest neighbors |
| `src/simulator.py` | Budget-aware diagnostic episodes |
| `src/policies.py` | Random, fixed, cheapest, rules, EIG, and EIG/cost |
| `src/llm.py` | Validated instruction, RAG, and LLM action adapters |
| `src/controlled_retrieval.py` | Deterministic controlled-context construction and audit |
| `src/controlled_analysis.py` | Failure-aware controlled RAG comparison |
| `src/selective_rag.py` | Grouped cross-fitted Selective RAG gates and evaluation |
| `src/statistical_analysis.py` | Scenario bootstrap, fold summaries, and paired tests |
| `src/experiments.py` | Reproducible evaluation and artifact orchestration |
| `src/experiment_validation.py` | Independent recomputation and artifact validation |
| `src/quality.py` | Dataset grain, balance, duplicate, and leakage audits |

## Documentation

- [Product requirements](docs/prd.md)
- [Technical specification](docs/spec.md)
- [Dataset card](docs/dataset.md)
- [Experiment guide](docs/experiments.md)
- [Qwen 3.5 2B four-fold LLM/RAG analysis](docs/llm-four-fold-analysis.md)
- [Research expansion protocol](docs/research-protocol.md)
- [Research expansion execution plan](docs/research-expansion-plan.md)
- [Controlled retrieval results](docs/a4-controlled-results.md)
- [Selective RAG results](docs/a5-selective-rag-results.md)
- [Scenario-aware statistical results](docs/a6-statistical-results.md)
- [C1-A automated relevance-audit protocol](docs/c1a-automated-relevance-audit.md)
- [C1-A judge prompt record](docs/c1a-judge-prompts.md)
- [Development plan](docs/development-plan.md)
- [Project Final Report PDF](output/pdf/Project_Final_Report_Group8.pdf)
- [Project Final Report generator](scripts/build_final_report.py)
- [Project Progress Report PDF](output/pdf/Project_Progress_Report_Group8.pdf)
- [Project Progress Report source](docs/project-status-report.md)
- [Presentation outline](docs/presentation-outline.md)
- [Video demonstration and recording guide](docs/video-demo-guide.md)

## Interpretation caveat

The 384 rows derive from only 32 independent causal scenarios. Report both
incident-level and scenario-level results, use the four grouped folds, and do not
treat generated variants as 384 independent real-world incidents.
