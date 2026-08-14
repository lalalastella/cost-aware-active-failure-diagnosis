"""Run all reproducible offline experiments over generated incident records."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.experiments import run_offline_experiments
from src.generator import generate_dataset
from src.scenarios import load_base_scenarios
from src.validation import validate_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=175)
    parser.add_argument("--variants", type=int, default=12)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--max-actions", type=int, default=4)
    parser.add_argument("--max-cost", type=int, default=8)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "experiments",
    )
    args = parser.parse_args()

    scenarios = load_base_scenarios(ROOT / "data" / "base_scenarios.json")
    records = generate_dataset(scenarios, args.variants, args.seed)
    validate_dataset(records)
    run_path = run_offline_experiments(
        records,
        output_root=args.output,
        seed=args.seed,
        n_folds=args.folds,
        logistic_epochs=args.epochs,
        active_max_actions=args.max_actions,
        active_max_cost=args.max_cost,
    )
    print(run_path)


if __name__ == "__main__":
    main()

