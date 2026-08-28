# B0 Active-Updater Results

## Decision

B0 is complete. The original updater is retained as a reproducible legacy control,
and the formal offline pipeline now uses a validation-calibrated Bayesian
outcome-code updater.

## Root cause

The legacy loop appended each action observation to the incident text and re-ran a
normalized TF-IDF classifier. Additional text diluted the original incident
features. Training contained initial variants and single-observation states, while
test episodes accumulated as many as four observations. The resulting distribution
shift flattened probabilities:

- mean entropy reduction was negative for all six policies;
- mean true-label probability fell by 0.040-0.060;
- mean log loss increased after evidence.

## Replacement

For each fold:

1. Estimate \`P(outcome_code | action, root cause)\` using training scenarios only.
2. Select smoothing and likelihood strength on the validation fold using transition
   log loss.
3. Apply Bayes' rule only after an action reveals its outcome category.
4. Evaluate all policies on the untouched held-out scenario fold.

The updater never receives the hidden test label. All probabilities remain
normalized within \`1.7e-16\`.

## Main results

| Policy | Legacy accuracy / cost / entropy reduction | Bayesian accuracy / cost / entropy reduction |
| --- | --- | --- |
| Cheapest first | 0.750 / 4.375 / -0.142 | 0.906 / 3.812 / +0.641 |
| Fixed order | 0.719 / 4.406 / -0.132 | 0.906 / 3.875 / +0.628 |
| Rule based | 0.688 / 4.781 / -0.140 | 0.906 / 3.250 / +0.983 |
| EIG | 0.719 / 6.844 / -0.165 | 0.812 / 4.188 / +0.950 |
| Cost-adjusted EIG | 0.719 / 5.719 / -0.179 | 0.844 / 3.312 / +0.913 |
| Random | 0.719 / 6.625 / -0.163 | 0.781 / 6.219 / +0.664 |

The Bayesian updater improves true-label probability by 0.242-0.437 and reduces log
loss for every policy. Fixed-order and rule-based accuracy improvements have
scenario-bootstrap intervals above zero; several other policies' intervals include
zero. Therefore the broad claim is correction of belief quality, entropy behavior,
and cost, not universal statistically resolved accuracy improvement.

## Validation

- Four scenario-group folds and 32 independent test scenarios
- No train/validation/test scenario overlap
- Legacy metrics reproduce the frozen run within \`2.8e-17\`
- All six Bayesian policies have positive mean entropy reduction
- New canonical run: \`20260828T214559Z_10474df3d2\`
- Independent experiment checks: 1,040, with zero failures
- Automated tests: 64/64

Machine-readable results, paired intervals, calibration grids, validation receipt,
and traces are stored in \`output/research/phase-6-updater-audit/\`.
