"""Generate and validate the Week 2 dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import split_incidents, write_dataset
from src.generator import generate_dataset
from src.scenarios import load_base_scenarios
from src.validation import validate_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=175)
    parser.add_argument("--variants", type=int, default=12)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "generated")
    args = parser.parse_args()

    scenarios = load_base_scenarios(ROOT / "data" / "base_scenarios.json")
    incidents = generate_dataset(scenarios, args.variants, args.seed)
    _, assignments = split_incidents(
        incidents,
        args.seed,
        fold_index=args.fold,
        n_splits=args.folds,
    )
    report = validate_dataset(incidents, assignments)
    metadata = write_dataset(
        args.output,
        incidents,
        args.seed,
        args.variants,
        fold_index=args.fold,
        n_splits=args.folds,
    )
    print(json.dumps({"validation": report.__dict__, "metadata": metadata}, indent=2))


if __name__ == "__main__":
    main()
