"""Independently recompute and validate a saved experiment run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.experiment_validation import validate_experiment_run
from src.generator import generate_dataset
from src.quality import write_quality_report
from src.scenarios import load_base_scenarios


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    scenarios = load_base_scenarios(ROOT / "data" / "base_scenarios.json")
    records = generate_dataset(scenarios, 12, 175)
    report = validate_experiment_run(args.run, records)
    output = args.output or args.run / "validation-report.json"
    write_quality_report(output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

