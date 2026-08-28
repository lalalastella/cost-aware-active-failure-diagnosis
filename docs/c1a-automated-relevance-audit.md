# C1-A Automated Retrieval-Relevance Audit Protocol

## Objective

Test whether the frozen same-root-cause-label Gold proxy corresponds to judged
diagnostic usefulness, and relate judged Natural Top-3 quality to saved RAG
Help/Harm outcomes.

## Boundary

C1-A is a blinded dual-LLM audit, not a human relevance study. Two isolated judges
use different rubrics and sample order. They cannot inspect true query labels,
retrieval-selection reasons, similarities, model predictions, or Help/Harm outcomes.
A third isolated pass adjudicates only disagreements.

## Frozen labels

- `relevant`: directly matches the likely failure mechanism and provides actionable
  diagnostic evidence.
- `partially_relevant`: shares a useful mechanism, symptom, or diagnostic action but
  does not closely match the whole incident.
- `irrelevant`: provides no meaningful diagnostic help but is unlikely to push the
  diagnosis toward a specific wrong cause.
- `potentially_misleading`: contains a plausible competing mechanism or strong cue
  that could push diagnosis toward an unsupported cause.

Confidence is an integer from 1 (low) through 5 (high). Every judgment requires a
one-sentence rationale grounded only in the displayed pair.

## Coverage

All unique query-demonstration pairs from Natural Top-3, Gold-only, and hard-only
are included for all 32 clean held-out scenarios. Duplicate pairs across conditions
are judged once and mapped back to every source condition during analysis.

## Independence controls

1. Judges receive only `blind-packet.json`; private metadata is not included.
2. Judge B receives the reverse sample order and a different decision emphasis.
3. Judges do not see each other's outputs.
4. The adjudicator receives only disagreement pairs plus both rationales.
5. All raw judgments, resolved labels, agreement metrics, and validation receipts
   are retained.

## Commands

```bash
python3 scripts/run_c1a_relevance_audit.py prepare
python3 scripts/run_c1a_relevance_audit.py disagreements
python3 scripts/run_c1a_relevance_audit.py analyze
```

## Interpretation

Agreement and relevance rates describe the consistency of automated diagnostic
judgments. They do not establish human semantic relevance. A later human calibration
subset can validate or challenge these automated findings without rerunning LLM
diagnosis experiments.
