# Experiment Guide

## Offline suite

Run:

```bash
python3 scripts/run_experiments.py --seed 175 --epochs 60
```

The suite executes four outer scenario-group folds. In each fold it fits only the
training scenarios and evaluates:

- majority classification
- manual diagnostic rules
- TF-IDF with multinomial logistic regression
- nearest-neighbor classification
- scenario-deduplicated TF-IDF retrieval
- twelve paired robustness conditions
- random, fixed-order, cheapest-first, rule-based, EIG, and EIG-per-cost policies

The current active-diagnosis path combines the initial classifier probabilities
with a train-only Bayesian action-outcome likelihood model. Additive smoothing and
update strength are selected using validation transitions; validation and test
labels are never used to fit outcome likelihoods. The legacy text-reclassification
updater remains available only as a reproducible B0 control.

The dependency-free suite uses TF-IDF nearest neighbors. The separate semantic
embedding entry point requires `sentence-transformers`:

```bash
python3 scripts/run_embedding_experiment.py --model all-MiniLM-L6-v2
```

## Saved run structure

```text
output/experiments/<timestamp>_<config-hash>/
  manifest.json
  summary.json
  summary.md
  fold_0/
    <classifier>/
      metrics.json
      predictions.json
      robustness.json
      confusion_matrix.svg
    retrieval/
      metrics.json
      results.json
    active/<policy>/
      metrics.json
      traces.json
      example_trace.svg
  fold_1/
  fold_2/
  fold_3/
```

Classification metrics include macro F1, accuracy, macro precision/recall,
top-three recall, Brier score, log loss, per-label support, confusion matrices,
and scenario-aggregated accuracy. Active metrics include initial/final accuracy,
actions, cost, entropy reduction, correction after new evidence, and success
under action and cost budgets.

## Validation and report packaging

Run the data-quality audit and independent result validator before using a run in
the report or presentation:

```bash
python3 scripts/audit_dataset.py
python3 scripts/validate_experiment.py output/experiments/YOUR_RUN_ID
```

The validator recomputes classifier, retrieval, robustness, ablation, active
policy, and fixed-budget metrics from saved row-level artifacts. It also checks
train-only retrieval provenance, trace costs, confusion matrices, and SVG files.

The current validated canonical run is
`output/experiments/20260828T214559Z_10474df3d2/`. Its calibrated updater passes
1,040 independent artifact checks with zero failures. B0 methodology, paired
scenario intervals, and legacy-versus-corrected traces are documented in
[b0-active-updater-results.md](b0-active-updater-results.md).

After validation succeeds, construct the canonical analytical artifact:

```bash
python3 scripts/build_experiment_report.py output/experiments/YOUR_RUN_ID \
  --output output/reports/offline-validation/artifact-YOUR_RUN_ID.json
```

This creates a run-specific JSON artifact plus a run-specific SQLite
snapshot containing the exact executed SQL sources declared by every report
metric, chart, and table. The script writes JSON; it intentionally rejects an
`.html` output path so it cannot overwrite the committed portable report. The
original styled HTML with three charts remains at
`output/reports/offline-validation/report.html`, while B0 has its own run and
audit artifacts.

## LLM suite

The LLM integration is provider-neutral. The included executable adapter targets a
local Ollama server. It uses one frozen model in both conditions; only the RAG
condition adds training-only retrieved cases. No fine-tuning is performed.

Use the low-memory launchers for the complete workflow. They locate Python and
Ollama, pull `qwen3.5:2b` if needed, and run folds sequentially to avoid concurrent
model-memory pressure.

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

The no-argument default is `full`. Use `--dry-run` to print the underlying commands
without contacting Ollama. Smoke mode evaluates eight clean cases on fold 0 and is
always strict. Full mode evaluates all 32 scenarios and twelve variants across four
folds (768 calls across instruction and RAG); it records individual failures and
continues unless `--strict-full` is supplied.

Full mode stores all four folds under one self-describing session directory:

```text
output/llm-experiments/full_run_qwen3.5-2b_<timestamp>/
  session-manifest.json       # running, failed, or complete
  aggregate-summary.md       # presentation-ready comparison
  aggregate-summary.json     # machine-readable combined metrics
  fold_0/
  fold_1/
  fold_2/
  fold_3/
```

Smoke output uses `smoke_fold_0_<model>_<timestamp>`. A direct full-fold command
outside the launcher uses `independent_fold_<N>_<model>_<timestamp>`, which makes
it explicit that the directory is not a complete cross-validation run.

Equivalent manual smoke test:

```bash
ollama pull qwen3.5:2b
python3 scripts/run_llm_experiments.py \\
  --model qwen3.5:2b \\
  --fold 0 \\
  --limit 8 \\
  --rag-k 3 \\
  --num-ctx 4096 \\
  --num-predict 512 \\
  --strict
```

`run_qwen9b.bat full` and `run_qwen9b.sh full` select `qwen3.5:9b` automatically.
The completed full 9B session is
`output/llm-experiments/full_run_qwen3.5-9b_20260823T022136Z/`: four folds,
768 calls, and zero prediction/provider errors. The generated cross-model report
is `output/reports/llm-model-comparison/report.md`.

Thinking is disabled by default because diagnosis needs the JSON result rather
than a hidden reasoning trace. The adapter constrains all eight probabilities and
allows at most three evidence IDs chosen from the current incident. The 512-token
generation ceiling prevents small models from repeating array values until the
context fills. Invalid JSON, missing labels, negative probabilities, invented
evidence IDs, and provider errors remain explicit failures. A run fails if either
condition falls back on every case; `--strict` fails on any fallback.

Each condition saves `metrics.json`, `predictions.json`, `execution.json`, and
`audits.json`; the run root also saves `summary.json` and a reproducibility
manifest. The verified August 18 smoke runs are:

- `qwen3.5:9b`: `20260819T062255Z_3ee069681c`
- `qwen3.5:2b`: `20260819T062223Z_df472c5aea`

Both completed with zero prediction errors. The smoke runs are retained as pipeline
checks; the final measured comparison uses the complete 2B and 9B four-fold
sessions and is summarized in `output/reports/llm-model-comparison/report.md`.

## Fair-comparison rules

- Never fit on validation/test incidents or their action outcomes.
- Never pass incident IDs, base-scenario IDs, labels, perturbation tags, or future
  outcomes to a feature builder or instruction-only prompt.
- Retrieve one representative per training scenario.
- Report fold means and standard deviations rather than selecting the best fold.
- Report both row-level and scenario-level accuracy.
- Compare policy cost at comparable accuracy and disclose shared stopping rules.
- Treat LLM results as model-version-specific and record temperature, prompt
  version, parse failures, latency, and cache status.
