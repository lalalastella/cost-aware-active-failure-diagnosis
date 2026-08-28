# Controlled Retrieval Design

## A3 frozen context-construction rules

The controlled retrieval pilot contains one clean held-out query from each of the 32
independent causal scenarios. Every query uses only the `train` portion of its existing
nested fold. Validation and test scenarios never enter a retrieval context.

Conditions:

1. `none`: no examples.
2. `natural_top3`: canonical three-case TF-IDF retrieval.
3. `natural_top2`: the first two natural cases for a context-length-matched control.
4. `gold_only`: both available same-label training scenarios, ranked by similarity.
5. `hard_only`: the two most similar wrong-label training scenarios.
6. `gold_plus_hard`: the highest-ranked Gold proxy and hard distractor, with Gold
   position balanced 16/16 across positions one and two.
7. `random_distractors`: two deterministic wrong-label training scenarios sampled
   with seed 175.

The nested split has two training scenarios per label, one validation scenario, and
one held-out test scenario. Controlled conditions therefore use `k=2`; constructing
three unique Gold examples would require validation leakage or scenario duplication.
Canonical Natural Top-3 is retained as a reference, while Natural Top-2 controls for
context length.

## Audit requirements

- Exactly 32 unique clean queries and seven conditions
- No query scenario in its training scenario set
- No duplicate scenario within a context
- Gold-only cases match the evaluation label under the frozen proxy
- Hard and random cases have a different label
- Mixed context contains exactly one Gold proxy and one hard distractor
- Gold position differs by no more than one case across positions
- Mean hard-distractor similarity is at least mean random-distractor similarity
- Identical inputs and seed produce byte-equivalent structured content

This design constructs contexts only. A4 performs model calls and must save the exact
ordered contexts, prompt version, model identity, prediction, probabilities, latency,
cache state, and errors.

## A4 execution contract

`scripts/run_controlled_rag_experiments.py` validates the supplied canonical session
before reuse. The `none` condition reuses `diagnosis-v5` predictions and
`natural_top3` reuses `rag-diagnosis-v5` predictions. This contributes 64 of 224
query-condition predictions per model. The five new controlled conditions require
160 model calls per model. Each condition is checkpointed after every prediction,
so an interrupted run resumes without discarding completed work.

Dry-run example:

```bash
python3 scripts/run_controlled_rag_experiments.py \
  --model qwen3.5:2b \
  --source-session output/llm-experiments/full_run_01_qwen3.5-2b_20260819T235312Z \
  --dry-run
```

The completed run must contain 32 predictions for every condition, zero duplicate
incident IDs, the frozen context hash for every new inference, and no fallback error
when `--strict` is used.
