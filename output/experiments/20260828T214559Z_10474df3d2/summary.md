# Offline Experiment Summary

Run: `20260828T214559Z_10474df3d2`

## Classification (four-fold scenario-group CV)

| Model | Macro F1 | Accuracy | Scenario accuracy | Top-3 recall |
| --- | ---: | ---: | ---: | ---: |
| majority | 0.028 ± 0.000 | 0.125 | 0.125 | 0.375 |
| rules | 0.590 ± 0.160 | 0.654 | 0.688 | 0.812 |
| tfidf_logistic_regression | 0.583 ± 0.052 | 0.630 | 0.625 | 0.893 |
| tfidf_nearest_neighbor | 0.531 ± 0.101 | 0.576 | 0.594 | 0.891 |

## Retrieval

- Precision@3: 0.423
- Recall@3: 0.634
- MRR: 0.689

## Active diagnosis

| Policy | Final accuracy | Actions | Cost | Corrected after evidence |
| --- | ---: | ---: | ---: | ---: |
| cheapest_first | 0.906 | 3.19 | 3.81 | 0.708 |
| cost_adjusted_expected_information_gain | 0.844 | 2.25 | 3.31 | 0.542 |
| expected_information_gain | 0.812 | 2.16 | 4.19 | 0.417 |
| fixed_order | 0.906 | 3.25 | 3.88 | 0.708 |
| random | 0.781 | 3.22 | 6.22 | 0.375 |
| rule_based | 0.906 | 1.97 | 3.25 | 0.667 |

## TF-IDF feature ablations

| Ablation | Macro F1 | Accuracy |
| --- | ---: | ---: |
| tfidf_structured_only | 0.454 ± 0.081 | 0.497 |
| tfidf_text_only | 0.548 ± 0.023 | 0.594 |
| tfidf_truncated_500_chars | 0.590 ± 0.027 | 0.628 |
