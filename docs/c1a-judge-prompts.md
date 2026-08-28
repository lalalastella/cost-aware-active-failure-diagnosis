# C1-A Judge Prompt Record

This file records the independent judge configurations used for the saved C1-A
annotations. Both judges received only the frozen protocol and blind packet. The
runtime did not expose a stable model build identifier, so the raw outputs and
packet hash are retained as the reproducibility boundary.

## Judge A - mechanism first

- Read only \`docs/c1a-automated-relevance-audit.md\` and
  \`output/research/phase-5-relevance-audit/blind-packet.json\`.
- Process pairs in forward \`pair_id\` order.
- Treat a demonstration as relevant only when it directly matches the likely
  failure mechanism and offers actionable diagnostic evidence.
- Use partially relevant for a useful shared mechanism, symptom, or action;
  irrelevant for no meaningful help; and potentially misleading for a plausible
  competing cause or strong wrong cue.
- Return one label, integer confidence from 1 through 5, and one concise rationale
  for every pair.

## Judge B - decision value first

- Read only the same frozen protocol and blind packet.
- Process pairs in reverse \`pair_id\` order.
- Ask whether the demonstration would materially narrow the query diagnosis.
- Use relevant for strong direct narrowing; partially relevant for a transferable
  symptom, test, or action with limited specificity; irrelevant for no decision
  value; and potentially misleading when the demonstration could confidently
  redirect diagnosis to an unsupported mechanism.
- Return the same structured fields without reading Judge A's output.

## Adjudicator

- Read only the protocol and the 29-pair disagreement packet.
- Resolve potentially misleading only when a retrieved example supplies a plausible
  competing mechanism or strong cue that could actively redirect diagnosis;
  otherwise resolve no-decision-value examples as irrelevant.
- Return one resolved label and rationale for every disagreement.

## Prohibited information

No judge could inspect the private query label, same-label flag, similarity,
selection reason, source condition, fold, model prediction, Help/Harm outcome,
Selective RAG decision, or another judge's full annotation file.
