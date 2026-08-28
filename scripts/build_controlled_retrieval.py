"""Generate and strictly validate the 32-clean-scenario A3 pilot contexts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.controlled_retrieval import audit_pilot, build_pilot, render_audit_markdown
from src.dataset import split_incidents
from src.generator import generate_dataset
from src.research_artifacts import write_json
from src.scenarios import load_base_scenarios


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=175)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "research" / "phase-2-contexts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scenarios = load_base_scenarios(ROOT / "data" / "base_scenarios.json")
    records = generate_dataset(scenarios, 12, args.seed)
    folds = []
    for fold in range(4):
        splits, _ = split_incidents(records, seed=args.seed, fold_index=fold)
        folds.append((fold, splits["train"], splits["test"]))
    pilot = build_pilot(folds, seed=args.seed)
    audit = audit_pilot(pilot)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "contexts.json", pilot)
    write_json(args.output_dir / "audit.json", audit)
    (args.output_dir / "report.md").write_text(
        render_audit_markdown(pilot, audit), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
