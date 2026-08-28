# Phase 1 Qualitative Case Review

## Review scope

- Review date: 2026-08-29
- Reviewer: Codex AI-assisted artifact review at Stella Jiang's request
- Reviewed cases: 12
- Models: Qwen 2B and Qwen 9B
- Outcomes represented: helped, harmed, and persistent failure
- Additional focus: scenarios where TF-IDF beats Qwen 9B + RAG
- Evidence inspected: public incident fields, paired predictions, reported
  probabilities, and reconstructed training-only top-three retrievals

This review categorizes observable failure patterns. Terms such as *distraction
candidate* and *utilization-associated failure* do not establish the model's internal
causal mechanism. Same-label retrieval is a reproducible proxy, not human-judged
semantic relevance. This document is not a substitute for the two-reviewer human
relevance annotation planned in C1.

## Reviewed cases

| Model | Incident | Variant | Outcome | Retrieval judgment | Behavioral category | Keep |
| --- | --- | --- | --- | --- | --- | --- |
| 2B | `incident_029_v11` | combined stress | Helped | Ranks 1 and 3 are strongly relevant state-conflict cases | Successful correction; overconfident RAG output | Yes |
| 2B | `incident_031_v04` | missing configuration | Helped | Ranks 1 and 2 are relevant inconsistent-state cases | Successful correction under missing evidence | Yes |
| 2B | `incident_002_v01` | paraphrase | Harmed | Correct authentication case is rank 1; schema/configuration distractors follow | Utilization-associated failure and distraction candidate | Yes |
| 2B | `incident_013_v04` | missing configuration | Harmed | Correct network case is rank 2 between two dependency cases | Mixed-context distraction candidate | Yes |
| 2B | `incident_006_v00` | clean | Harmed | Correct configuration label is absent; ranks 1-2 are performance cases | Retrieval failure with a strong lexical hard distractor | Yes |
| 9B | `incident_026_v00` | clean | Helped | Ranks 1-2 are strongly relevant schema-mismatch cases | Successful correction despite an overconfident wrong instruction prediction | Yes |
| 9B | `incident_028_v07` | irrelevant noise | Helped | Ranks 1-2 are relevant schema-mismatch cases | Robust successful correction under input noise | Yes |
| 9B | `incident_008_v04` | missing configuration | Harmed | Resource-exhaustion rank 1 closely matches pool language; correct configuration is rank 2 | Strong hard-distractor candidate | Yes |
| 9B | `incident_010_v06` | missing service health | Harmed | Correct dependency case is rank 2; network cases occupy ranks 1 and 3 | Mixed-context utilization failure; missing field increases ambiguity | Yes |
| 9B | `incident_011_v00` | clean | Harmed | Resource case is rank 1 and correct dependency case rank 2 | Hard-distractor and utilization-associated failure candidate | Yes |
| 9B | `incident_005_v06` | missing service health | Harmed | Correct configuration is rank 1; dependency appears at rank 3 | Utilization-associated failure with missing-health ambiguity | Yes |
| 9B | `incident_032_v00` | clean | Both wrong | Two correct inconsistent-state cases occupy ranks 1-2, yet RAG stays configuration at 0.95 | Strong utilization failure and persistent lexical/configuration bias candidate | Yes |

## Case observations

### 1. Relevant retrieval is not sufficient for the 2B model

Of 45 full-evaluation 2B harmed cases, 34 contain the correct label in the retrieved
top three and 27 contain it at rank 1. `incident_002_v01` is a clear example: an
authentication case is retrieved first, but the model changes a correct authentication
prediction into configuration error. This supports testing Gold-only context rather
than treating retrieval coverage as the end metric.

### 2. Retrieval rank and competing evidence matter more visibly for 9B

Of 14 9B harmed cases, 12 contain the correct label in the top three, but only two put
it at rank 1. By contrast, 51 of 58 helped cases place the correct label at rank 1.
`incident_008_v04` and `incident_011_v00` contain highly similar incorrect cases above
the correct case. This is strong motivation for controlled hard-distractor and ordering
experiments. It does not by itself prove that ranking caused the prediction change.

### 3. Some failures persist even under apparently favorable retrieval

`incident_032_v00` retrieves two inconsistent-state cases at ranks 1 and 2 but remains
an overconfident configuration prediction. `incident_005_v06` retrieves the correct
configuration label first but changes to dependency failure. These cases are useful
for separating evidence availability from evidence utilization.

### 4. Model capacity is associated with different robustness patterns

Across the twelve variant types, Qwen 9B has positive RAG net benefit in every group.
Qwen 2B has negative net counts for clean, irrelevant-noise, missing-stack-trace,
multiple-missing, and numeric-jitter groups. The largest negative 2B count occurs for
irrelevant noise: two helped versus seven harmed. These are descriptive counts on 32
synthetic scenarios, not proof that capacity alone causes robustness.

### 5. RAG can correct highly confident instruction errors but may reduce confidence

In `incident_026_v00`, the 9B instruction condition predicts configuration error with
reported confidence 1.0. RAG retrieves two schema-mismatch examples and corrects the
diagnosis, but the reported confidence becomes 0.571. Accuracy improvement and
confidence calibration must therefore be evaluated separately.

### 6. TF-IDF-favored scenarios expose both retrieval and generator limitations

The seven TF-IDF-favored scenarios are `scenario_005`, `scenario_007`,
`scenario_017`, `scenario_020`, `scenario_026`, `scenario_028`, and `scenario_032`.
The largest gaps occur in `scenario_005`, `scenario_032`, `scenario_026`, and
`scenario_028`. The reviewed cases show that some of these gaps persist even when the
retrieved top cases have the correct label, so retriever improvement alone is unlikely
to close every gap.

## Representative cases for future communication

Recommended set:

1. `incident_026_v00`, 9B helped: clear schema examples correct an overconfident error.
2. `incident_008_v04`, 9B harmed: a highly similar wrong pool case outranks the correct
   configuration case.
3. `incident_032_v00`, 9B persistent failure: two correct-label examples are retrieved
   but the prediction remains wrong and overconfident.
4. `incident_002_v01`, 2B harmed: correct-label evidence is rank 1 but RAG damages an
   initially correct diagnosis.
5. `incident_029_v11`, 2B helped: RAG corrects a combined-stress state-conflict case.
6. `incident_006_v00`, 2B harmed: no correct-label retrieval and two strong
   performance distractors redirect the prediction.

These cases cover success, retrieval failure, utilization-associated failure,
hard-distractor competition, model-size differences, and input perturbation.

## Review conclusion

Proceed to controlled retrieval. Phase 1 provides enough observable evidence to test
whether retrieval correctness, retrieval rank, and distractor composition explain
help/harm behavior. The controlled experiment must avoid claiming causal distraction
until the contexts are deliberately manipulated while holding the query and model
fixed.
