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

An active-diagnosis classifier is trained with initial training incidents plus one
single-action state for each training scenario/action. No validation or test
observation is used for fitting.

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

After validation succeeds, construct the canonical analytical artifact:

```bash
python3 scripts/build_experiment_report.py output/experiments/YOUR_RUN_ID
```

This creates `output/reports/offline-validation/artifact.json` plus a SQLite
snapshot containing the exact executed SQL sources declared by every report
metric, chart, and table.

## LLM suite

The LLM integration is provider-neutral. The included executable adapter targets a
local Ollama server:

```bash
python3 scripts/run_llm_experiments.py \\
  --model YOUR_INSTALLED_MODEL \\
  --fold 0 \\
  --rag-k 3
```

Responses must contain all eight probabilities and visible evidence IDs. Invalid
JSON, missing labels, negative probabilities, invented evidence IDs, and provider
errors are retained as explicit failures. Calls are cached by model, prompt,
schema, and prompt version.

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
