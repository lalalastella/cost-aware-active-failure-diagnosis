# Offline Experiment Summary

Run: `20260814T170119Z_d022d9b111`

## Classification (four-fold scenario-group CV)

| Model | Macro F1 | Accuracy | Scenario accuracy | Top-3 recall |
| --- | ---: | ---: | ---: | ---: |
| embedding_nearest_neighbor | 0.531 ± 0.101 | 0.576 | 0.594 | 0.891 |
| majority | 0.028 ± 0.000 | 0.125 | 0.125 | 0.375 |
| rules | 0.590 ± 0.160 | 0.654 | 0.688 | 0.812 |
| tfidf_logistic_regression | 0.583 ± 0.052 | 0.630 | 0.625 | 0.893 |

## Retrieval

- Precision@3: 0.423
- Recall@3: 0.634
- MRR: 0.689

## Active diagnosis

| Policy | Final accuracy | Actions | Cost | Corrected after evidence |
| --- | ---: | ---: | ---: | ---: |
| cheapest_first | 0.750 | 3.53 | 4.38 | 0.167 |
| cost_adjusted_expected_information_gain | 0.719 | 3.72 | 5.72 | 0.083 |
| expected_information_gain | 0.719 | 3.38 | 6.84 | 0.083 |
| fixed_order | 0.719 | 3.56 | 4.41 | 0.208 |
| random | 0.719 | 3.47 | 6.62 | 0.125 |
| rule_based | 0.688 | 3.56 | 4.78 | 0.083 |
