# Presentation Outline - Cost-Aware Active Failure Diagnosis

Use this as an 8-10 minute presentation plan. The recommended storyline is:
**problem -> leakage-safe evaluation -> offline results -> honest limitations -> next
experiment**.

## Slide 1 - Problem and research questions

**Title:** Diagnosing failures when evidence and test budgets are limited

- Software incidents begin with incomplete, noisy, and sometimes misleading evidence.
- The system must identify one of eight root causes and decide which diagnostic test
  to run next.
- Research question 1: does retrieval improve diagnosis?
- Research question 2: can cost-aware action selection preserve accuracy while
  reducing diagnostic cost?

**Say:** We are evaluating both a prediction problem and a sequential decision
problem. The second problem matters because tests differ in cost.

## Slide 2 - System loop

**Visual:** Reuse the pipeline figure from the updated PDF.

```text
incident evidence -> root-cause probabilities -> action policy
        ^                                      |
        |------ simulator observation + cost <-|
```

- Evidence includes logs, HTTP status, configuration, resource measurements, and
  service health.
- Every incident exposes the same ten actions so action availability cannot leak the
  label.
- The simulator reveals an action outcome only after execution.

**Say:** The policy and classifier share one state representation, which makes cost
and accuracy comparisons fair.

## Slide 3 - Dataset and leakage control

**Title:** 384 rows, but only 32 independent causal scenarios

- 8 root-cause labels
- 4 manually authored scenarios per label
- 12 paired variants per scenario
- 4 scenario-group folds; each fold holds out one scenario per label
- Public evidence, labels, and future action outcomes are stored separately

**Visual:** A four-fold diagram or a compact `32 scenarios x 12 variants = 384 rows`
calculation.

**Say:** The causal scenario is the experimental unit. Variants never cross folds,
so paraphrases of one template cannot appear in both training and test data.

## Slide 4 - Classification baselines

**Title:** Rules narrowly lead; TF-IDF is much more stable

| Model | Macro F1 | Fold std. | Top-3 recall |
| --- | ---: | ---: | ---: |
| Manual rules | 0.590 | 0.160 | 0.812 |
| TF-IDF + logistic regression | 0.583 | 0.052 | 0.893 |
| TF-IDF nearest neighbor | 0.531 | 0.101 | 0.891 |
| Majority | 0.028 | 0.000 | 0.375 |

**Visual:** Use the `Offline classifier macro F1` chart in
`output/reports/offline-validation/report.html`.

**Say:** The 0.007 mean gap between rules and TF-IDF is small. Rules vary far more
across folds, so TF-IDF is the more stable probabilistic baseline for active
diagnosis.

## Slide 5 - Retrieval and active diagnosis

**Title:** Retrieval is promising, but cheapest-first wins the current policy test

**Retrieval:** Precision@3 = 0.423, Recall@3 = 0.634, MRR = 0.689.

| Policy | Final accuracy | Average cost |
| --- | ---: | ---: |
| Cheapest first | 0.750 | 4.38 |
| Fixed order | 0.719 | 4.41 |
| Cost-adjusted EIG | 0.719 | 5.72 |
| Random | 0.719 | 6.62 |
| EIG | 0.719 | 6.84 |
| Rule based | 0.688 | 4.78 |

**Visual:** Use `Average diagnostic cost by policy` from the HTML report. If space
allows, annotate each bar with final accuracy.

**Say:** Cost adjustment reduces EIG cost by 16.4% at the same accuracy, which
supports a narrow within-pair result. It is not an overall win because
cheapest-first is cheaper and more accurate.

## Slide 6 - Robustness and ablations

**Title:** Missing and reworded evidence hurts more than numeric jitter

- Clean TF-IDF macro F1: 0.604
- Numeric jitter: 0.620
- Paraphrase: 0.552
- Combined stress: 0.521
- Multiple missing fields: 0.505
- Text-only ablation: 0.548; structured-only: 0.454
- Truncating to 500 characters is effectively tied with the full model
  (0.590 vs. 0.583 macro F1)

**Visual:** Use `TF-IDF macro F1 by robustness condition` from the HTML report.

**Say:** The model mainly relies on text, but structured evidence still contributes.
The main reliability risk is evidence removal and unfamiliar wording.

## Slide 7 - What the results do and do not establish

**Title:** Ready to share with caveats

- 32/32 automated tests pass.
- 8/8 dataset-quality checks pass.
- 1,040 independent experiment checks were recomputed with 0 failures.
- Results remain synthetic and use deterministic observations.
- Only 32 independent scenarios produce wide fold uncertainty.
- Retrieval relevance uses same label, not expert similarity judgments.
- Average entropy reduction is negative for every policy, so the probability updater
  needs calibration work.
- No measured LLM/RAG or sentence-transformer result is claimed yet.

**Say:** Validation proves that the saved metrics are internally reproducible. It
does not prove production generalization.

## Slide 8 - Conclusion and next experiment

**Title:** Offline baselines are complete; the RAG hypothesis is the next decision

1. Freeze one local instruction model.
2. Run instruction-only and RAG prompts on identical folds at temperature zero.
3. Report parse failures, retrieved-label copying, latency, and model version.
4. Add more independent scenarios and human-authored paraphrases if time permits.

**Final takeaway:** The project now has a validated end-to-end offline benchmark.
Cost normalization helps the EIG pair, but a simple cheapest-first policy is the
current active baseline to beat.

## Optional demo slide

Show one saved trace from:

`output/experiments/20260814T170401Z_fd72c8094b/fold_0/active/cheapest_first/example_trace.svg`

Walk through initial evidence, chosen action, returned observation, accumulated
cost, and final diagnosis. Keep the demo focused on the state update rather than on
the synthetic incident wording.

## Presentation assets

- Updated course report: `docs/project-status-report.md`
- Updated PDF: `output/pdf/Project_Progress_Report_Group8.pdf`
- Canonical interactive results report:
  `output/reports/offline-validation/report.html`
- Validated numerical summary:
  `output/experiments/20260814T170401Z_fd72c8094b/summary.md`
- Independent validation receipt:
  `output/experiments/20260814T170401Z_fd72c8094b/validation-report.json`
