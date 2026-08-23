# Full LLM Model Comparison

## Technical summary

**Qwen 9B + RAG is the strongest tested diagnostic method.** It reaches 0.792 four-fold mean accuracy and 0.780 macro F1, exceeding TF-IDF by 0.161 accuracy and 0.197 macro F1. The fallback-model trigger was not met, so no second model was downloaded.

All methods use the same four scenario-group folds and 384 held-out incidents. The 2B and 9B LLM sessions each contain 768 predictions across instruction-only and RAG conditions. No LLM training or fine-tuning was performed.

## Aggregate comparison

| Method | Accuracy mean +/- std | Macro F1 mean +/- std | Top-3 | Brier | Log loss | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 0.630 +/- 0.071 | 0.583 +/- 0.052 | 0.893 | 0.594 | 1.327 | 0 |
| Qwen 2B instruction only | 0.401 +/- 0.056 | 0.341 +/- 0.059 | 0.771 | 0.743 | 5.567 | 0 |
| Qwen 2B + RAG | 0.411 +/- 0.106 | 0.375 +/- 0.088 | 0.857 | 0.738 | 4.426 | 0 |
| Qwen 9B instruction only | 0.677 +/- 0.110 | 0.638 +/- 0.124 | 0.872 | 0.528 | 4.700 | 0 |
| Qwen 9B + RAG | 0.792 +/- 0.134 | 0.780 +/- 0.145 | 0.945 | 0.347 | 1.394 | 0 |

## Per-fold accuracy

| Fold | TF-IDF | Qwen 2B + RAG | Qwen 9B + RAG | 9B macro F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.688 | 0.385 | 0.698 | 0.666 |
| 1 | 0.542 | 0.552 | 0.635 | 0.619 |
| 2 | 0.688 | 0.448 | 0.979 | 0.979 |
| 3 | 0.604 | 0.260 | 0.854 | 0.855 |

## Paired validation

At incident level, both methods are correct on 205 cases; Qwen 9B + RAG alone is correct on 99, TF-IDF alone on 37, and neither on 43.

Across the 32 causal scenarios, Qwen 9B + RAG wins 16, ties 9, and loses 7 versus TF-IDF.

## Interpretation and limitations

The 9B gain is consistent at fold level: its RAG accuracy exceeds TF-IDF on all four folds. However, generated variants within a scenario are correlated, fold variation remains material, and seven scenarios still favor TF-IDF. Qwen 9B + RAG also has slightly worse log loss than TF-IDF, indicating that some remaining errors are overconfident.

The 9B model is recommended for the final measured result on the development machine. TF-IDF remains the efficient traditional baseline and a safer live demo on an 8 GB Mac; 2B remains a low-memory LLM feasibility baseline.

## Reproducibility

- Frozen model weights; no fine-tuning.
- RAG uses training-only retrieval within each fold.
- Four folds, 32 scenarios, twelve variants, and 384 test cases per method.
- Prediction and provider errors: zero for both full LLM sessions.
