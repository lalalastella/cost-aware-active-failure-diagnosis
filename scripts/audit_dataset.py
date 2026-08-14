"""Profile the generated dataset at its intended grouped-evaluation grain."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.dataset import load_exported_records, split_incidents
from src.quality import audit_records, write_quality_report
from src.validation import validate_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "generated")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "audits" / "dataset-quality.json",
    )
    args = parser.parse_args()
    records = load_exported_records(args.data)
    _, assignments = split_incidents(records)
    validate_dataset(records, assignments)
    report = audit_records(records)
    write_quality_report(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

