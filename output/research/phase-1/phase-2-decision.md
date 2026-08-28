# Phase 2 Decision Record

## Decision

**Proceed to A3 controlled retrieval design.**

## Evidence from Phase 1

- Qwen 2B: 49 helped, 45 harmed, net benefit +0.010.
- Qwen 9B: 58 helped, 14 harmed, net benefit +0.115.
- Correct-label evidence appears in 34 of 45 2B harmed cases and 12 of 14 9B harmed
  cases.
- For 2B harmed cases, correct-label evidence is rank 1 in 27 of 45 cases.
- For 9B, correct-label evidence is rank 1 in 51 of 58 helped cases but only 2 of 14
  harmed cases.
- Reviewed cases show retrieval failures, correct-evidence utilization failures, and
  plausible hard-distractor competition.
- Scenario-level uncertainty remains material, so Phase 2 starts with a controlled
  pilot rather than all 384 variants.

## Approved conditions

1. **No Retrieval** - frozen instruction-only control.
2. **Natural Top-3** - the existing TF-IDF retrieval condition.
3. **Natural Top-2** - matched-context-length natural retrieval control.
4. **Gold-only (k=2)** - relevant training cases only, used to isolate evidence-utilization
   limits from natural retrieval errors.
5. **Hard-distractor-only (k=2)** - high-similarity cases with an incorrect label, used to
   measure controlled distraction.
6. **Gold + Hard Distractor (k=2)** - one relevant case mixed with one hard distractor,
   used to test competition and context composition.
7. **Random Distractors (k=2)** - secondary control for whether lexical hard negatives are
   more damaging than arbitrary irrelevant context.

The original draft proposed three Gold-only examples. The frozen nested split contains
only two training scenarios per label because one scenario is validation and one is
test. A3 therefore uses matched `k=2` controlled conditions rather than leaking the
validation fold or duplicating a scenario. Canonical Natural Top-3 remains as a
reference, and Natural Top-2 is added as the fair context-length control.

## Pilot scope

- Start with 32 clean scenarios.
- Use frozen Qwen 2B and Qwen 9B, temperature 0, existing context and prediction
  limits, and versioned new prompts only where condition formatting requires it.
- Keep model, query, evidence order policy, and generation settings fixed within a
  paired comparison.
- Balance or rotate evidence order so Gold evidence is not always first.
- Run deterministic context construction checks before any model call.
- Expand to all variants only if the pilot passes strict execution and produces
  informative condition differences.

## Required safeguards

- Retrieval candidates come only from the training portion of the relevant fold.
- Query variants and held-out base scenarios never appear in contexts.
- Gold means same-label training evidence under the current proxy and must be labeled
  accordingly; it is not expert-judged semantic relevance.
- Hard distractors must be high similarity and wrong label by construction.
- Save context IDs, ranks, labels, scores, ordering, prompt version, model identity,
  prediction, probabilities, latency, and errors.
- Do not tune condition construction using held-out model correctness.

## Phase 2 questions

1. Does Gold-only retrieval reduce utilization-associated failures for either model?
2. Do hard distractors cause more harm than random distractors?
3. Can 9B use Gold evidence when it is not ranked first?
4. Does 2B remain unstable even when all retrieved examples are label-consistent?
5. Which measurable pre-inference signals could support a selective-RAG gate in A5?
