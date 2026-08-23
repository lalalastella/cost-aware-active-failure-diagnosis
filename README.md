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
- Reproducible experiment manifests, predictions, metrics, robustness tables,
  diagnostic traces, confusion matrices, and SVG probability traces

The offline implementation has no required third-party runtime dependency.
Sentence-transformer retrieval remains an optional adapter.

## Quick start

Run the tests:

```bash
python3 -m unittest discover -s tests -v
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

Build the canonical report artifact and its reproducible SQLite source snapshot:

```bash
python3 scripts/build_experiment_report.py output/experiments/YOUR_RUN_ID
```

The current validated HTML report is at
`output/reports/offline-validation/report.html`.

## Latest validated result

Run `20260814T170401Z_fd72c8094b` is ready to share with caveats. Manual rules
reach 0.590 mean macro F1, while TF-IDF/logistic regression reaches 0.583 with
substantially lower fold variation. Cheapest-first reaches 0.750 final active
accuracy at 4.38 average cost. Cost-adjusted EIG reduces cost by 16.4% relative
to EIG at the same 0.719 accuracy, but it does not beat cheapest-first overall.

The independent validator recomputed 1,040 saved-result and artifact checks with
zero failures. These are synthetic results from 32 independent causal scenarios;
the 384 generated variants are correlated.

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
| `src/experiments.py` | Reproducible evaluation and artifact orchestration |
| `src/experiment_validation.py` | Independent recomputation and artifact validation |
| `src/quality.py` | Dataset grain, balance, duplicate, and leakage audits |

## Documentation

- [Product requirements](docs/prd.md)
- [Technical specification](docs/spec.md)
- [Dataset card](docs/dataset.md)
- [Experiment guide](docs/experiments.md)
- [Qwen 3.5 2B four-fold LLM/RAG analysis](docs/llm-four-fold-analysis.md)
- [Development plan](docs/development-plan.md)
- [Updated project status report](docs/project-status-report.md)
- [Presentation outline](docs/presentation-outline.md)

## Interpretation caveat

The 384 rows derive from only 32 independent causal scenarios. Report both
incident-level and scenario-level results, use the four grouped folds, and do not
treat generated variants as 384 independent real-world incidents.
