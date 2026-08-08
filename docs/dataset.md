# Week 2 Dataset Card

## Contents

- 32 manually designed base scenarios: 4 for each of 8 root-cause labels.
- 12 seeded variants per scenario, for 384 incidents total.
- Exactly 48 generated incidents per root-cause label.
- Variant changes include numeric jitter, log paraphrases, evidence reordering,
  missing optional fields, and irrelevant warnings.

## Split

The split unit is `base_scenario_id`; variants from one scenario never cross split
boundaries. With 32 indivisible groups, the nearest integer allocation to 70/15/15
is 22/5/5 scenarios, producing 264/60/60 incidents. The seeded splitter ensures
that the union of validation and test covers all eight labels.

Because five scenarios cannot individually cover eight labels, neither validation
nor test can contain every category while preserving both the requested split ratio
and group isolation. Macro metrics should therefore report which labels are present
in each split. A later expansion to at least three scenarios per label in held-out
data would be required for full per-split coverage without leakage.

## Reproduction

```bash
python3 scripts/generate_dataset.py --seed 175 --variants 12
```

Generation parameters and exact scenario assignments are recorded in
`data/generated/metadata.json`.
