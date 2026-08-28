# B0 Active-Updater Audit

## Root cause

The legacy updater appends observation text and re-runs a normalized TF-IDF classifier. As observations accumulate, vector normalization dilutes the original incident features. The model was trained mainly on initial variants and single-observation states, but evaluated on multi-observation states; this distribution shift makes probabilities flatter even when the diagnosis remains correct.

B0 replaces only the belief update with a train-only Bayesian outcome-code update. Smoothing and likelihood strength are selected on the validation fold by transition log loss. Test labels are never used for fitting or calibration.

## Paired policy results

| Policy | Updater | Final acc. | Cost | Entropy reduction | True-label probability delta | Log-loss change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| random | legacy_text | 0.719 | 6.625 | -0.163 | -0.059 | +0.137 |
| random | bayesian_outcome | 0.781 | 6.219 | +0.664 | +0.242 | -0.487 |
| fixed_order | legacy_text | 0.719 | 4.406 | -0.132 | -0.040 | +0.075 |
| fixed_order | bayesian_outcome | 0.906 | 3.875 | +0.628 | +0.300 | -0.747 |
| cheapest_first | legacy_text | 0.750 | 4.375 | -0.142 | -0.046 | +0.091 |
| cheapest_first | bayesian_outcome | 0.906 | 3.812 | +0.641 | +0.294 | -0.722 |
| rule_based | legacy_text | 0.688 | 4.781 | -0.140 | -0.043 | +0.083 |
| rule_based | bayesian_outcome | 0.906 | 3.250 | +0.983 | +0.437 | -0.810 |
| expected_information_gain | legacy_text | 0.719 | 6.844 | -0.165 | -0.055 | +0.128 |
| expected_information_gain | bayesian_outcome | 0.812 | 4.188 | +0.950 | +0.393 | -0.734 |
| cost_adjusted_expected_information_gain | legacy_text | 0.719 | 5.719 | -0.179 | -0.060 | +0.131 |
| cost_adjusted_expected_information_gain | bayesian_outcome | 0.844 | 3.312 | +0.913 | +0.384 | -0.675 |

Negative log-loss change is better. Positive entropy reduction means the final belief is more concentrated than the initial belief.

## Paired scenario uncertainty

| Policy | Accuracy difference | Scenario 95% CI | Entropy-reduction difference | Cost difference | McNemar p |
| --- | ---: | --- | ---: | ---: | ---: |
| random | +0.062 | [-0.062, +0.188] | +0.827 | -0.406 | 0.6250 |
| fixed_order | +0.188 | [+0.062, +0.344] | +0.761 | -0.531 | 0.0312 |
| cheapest_first | +0.156 | [+0.000, +0.312] | +0.782 | -0.562 | 0.1250 |
| rule_based | +0.219 | [+0.094, +0.375] | +1.123 | -1.531 | 0.0156 |
| expected_information_gain | +0.094 | [-0.031, +0.250] | +1.114 | -2.656 | 0.3750 |
| cost_adjusted_expected_information_gain | +0.125 | [+0.000, +0.281] | +1.092 | -2.406 | 0.2188 |

Intervals resample the 32 independent scenarios. Accuracy improvements remain uncertain for some policies; the updater's probability-quality and entropy corrections are the more consistent B0 result.

## Interpretation boundary

The Bayesian updater consumes the simulator's revealed outcome category only after an action executes. It does not access the hidden root-cause label. Outcome likelihoods use training scenarios only; calibration uses validation scenarios only; the reported policy comparison uses held-out test scenarios.
