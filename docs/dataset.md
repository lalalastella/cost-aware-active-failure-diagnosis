# Dataset Card

## Scope and grain

The dataset contains 32 manually authored software-incident scenarios: four for
each of eight root-cause labels. Each scenario generates twelve paired variants,
for 384 public incident states. The causal scenario, not the generated variant, is
the independent experimental group.

Each label has 48 generated incidents and four distinct causal scenarios.

## Public and private artifacts

Public records contain logs, error text, optional stack traces, HTTP status,
configuration, resource usage, service health, request traces, prior observations,
and the uniform action catalog with costs. They do not contain ground truth or
future diagnostic outcomes.

Artifacts are separated as follows:

```text
data/generated/
  incidents.json
  train.json
  validation.json
  test.json
  metadata.json
  private/
    labels.json
    oracle.json
```

`labels.json` is used only by trusted training and evaluation code.
`oracle.json` contains action observations, structured outcome codes, original
authoring IDs, most-informative actions, and robustness annotations. It is used
only by the simulator and auditing code.

Generated public IDs use `scenario_NNN` and `incident_NNN_vNN`; authoring IDs
such as `auth_...` never enter public evidence or features.

## Paired robustness variants

Every scenario has one variant in each condition:

1. clean
2. paraphrase
3. missing stack trace
4. missing HTTP status
5. missing configuration
6. missing resource usage
7. missing service health
8. irrelevant log noise
9. numeric jitter
10. paraphrase plus noise
11. multiple missing fields
12. combined stress

Perturbation annotations are private so a model cannot use them as hints. This
paired design supports within-scenario robustness comparisons.

## Split and cross-validation

All variants of a base scenario stay together. Four stratified scenario-group
folds each contain exactly one scenario from every root-cause category. The
default active split uses two folds for training, one for validation, and one for
test:

| Split | Scenarios | Incidents | Scenarios per label |
| --- | ---: | ---: | ---: |
| Train | 16 | 192 | 2 |
| Validation | 8 | 96 | 1 |
| Test | 8 | 96 | 1 |

The experiment runner rotates the test fold so every scenario is evaluated once.
This replaces the earlier 22/5/5 split, whose validation and test partitions each
omitted three labels.

## Action design

Every generated incident exposes the same ten action names and costs. Future
observations are stored only in the simulator oracle. A curated scenario supplies
three to five authored outcomes; remaining actions receive deterministic normal
outcomes. Outcome codes are `diagnostic`, `supporting`, or `normal` and enable
training-only estimation of action outcome likelihoods.

## Known limitations

- The incidents and outcomes are synthetic.
- Only 32 causal scenarios are independent; variants are correlated.
- Generated paraphrases are controlled transformations, not a substitute for
  human-authored or production wording.
- Simulator outcomes are deterministic and less ambiguous than real diagnostics.
- Retrieval relevance is defined by root-cause label and may overstate practical
  similarity within broad categories.

## Reproduction

```bash
python3 scripts/generate_dataset.py --seed 175 --variants 12
```

The seed, fold assignments, label support, scenario support, and generation
parameters are saved in `metadata.json`.
