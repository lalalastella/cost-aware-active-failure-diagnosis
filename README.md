# Cost-Aware Active Failure Diagnosis

CS 175 Group 8 project exploring root-cause classification, retrieval-augmented
diagnosis, and cost-aware diagnostic action selection for software incidents.

## Implemented contents

- Frozen taxonomy and dataset rules in `docs/spec.md`
- Dataclass-based schemas in `src/models.py`
- Thirty-two curated base scenarios in `data/base_scenarios.json`
- Dataset loading and validation in `src/scenarios.py`
- A deterministic diagnostic simulator in `src/simulator.py`
- A seeded variation generator in `src/generator.py`
- Leakage-safe splitting and export in `src/dataset.py`
- Generated train, validation, and test data in `data/generated/`
- Automated tests in `tests/`

## Run the checks

```bash
python3 -m unittest discover -s tests -v
```

Regenerate the Week 2 dataset with:

```bash
python3 scripts/generate_dataset.py --seed 175 --variants 12
```
