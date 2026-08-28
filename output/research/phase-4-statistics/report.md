# A6 Statistical Analysis

## qwen3.5:2b

| Comparison | Accuracy difference | Scenario 95% CI | McNemar p |
| --- | ---: | --- | ---: |
| confidence_vs_never | +0.055 | [+0.016, +0.107] | 0.0000 |
| confidence_vs_always | +0.044 | [-0.042, +0.135] | 0.0498 |
| retrieval_quality_vs_never | -0.031 | [-0.096, +0.023] | 0.0428 |
| retrieval_quality_vs_always | -0.042 | [-0.135, +0.047] | 0.0599 |
| learned_vs_never | +0.057 | [-0.031, +0.151] | 0.0046 |
| learned_vs_always | +0.047 | [-0.010, +0.115] | 0.0051 |
| oracle_vs_never | +0.128 | [+0.065, +0.206] | 0.0000 |
| oracle_vs_always | +0.117 | [+0.055, +0.193] | 0.0000 |

## qwen3.5:9b

| Comparison | Accuracy difference | Scenario 95% CI | McNemar p |
| --- | ---: | --- | ---: |
| confidence_vs_never | +0.115 | [+0.023, +0.219] | 0.0000 |
| confidence_vs_always | +0.000 | [+0.000, +0.000] | 1.0000 |
| retrieval_quality_vs_never | +0.109 | [+0.029, +0.203] | 0.0000 |
| retrieval_quality_vs_always | -0.005 | [-0.036, +0.021] | 0.8145 |
| learned_vs_never | +0.117 | [+0.029, +0.219] | 0.0000 |
| learned_vs_always | +0.003 | [-0.021, +0.023] | 1.0000 |
| oracle_vs_never | +0.151 | [+0.070, +0.245] | 0.0000 |
| oracle_vs_always | +0.036 | [+0.013, +0.065] | 0.0001 |

Incident-level McNemar tests are supplementary because variants within a scenario are correlated.
