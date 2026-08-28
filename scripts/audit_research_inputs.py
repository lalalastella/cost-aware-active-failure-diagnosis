"""Validate saved LLM fold artifacts without running a model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.research_artifacts import audit_inputs, discover_fold_artifacts, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-four-folds", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = discover_fold_artifacts(args.inputs)
    audit = audit_inputs(artifacts, require_four_folds=args.require_four_folds)
    write_json(args.output, audit)
    print(f"Validated {len(artifacts)} fold artifacts -> {args.output}")


if __name__ == "__main__":
    main()

