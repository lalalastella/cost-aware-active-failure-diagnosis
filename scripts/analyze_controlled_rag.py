#!/usr/bin/env python3
"""Generate A4 controlled-retrieval metrics from validated model runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.controlled_analysis import analyze_model, render_markdown  # noqa: E402
from src.controlled_retrieval import CONDITIONS  # noqa: E402
from src.research_artifacts import write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "output/research/phase-2-runs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/research/phase-2-analysis")
    parser.add_argument("--models", nargs="+", default=["qwen3.5-2b", "qwen3.5-9b"])
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=175)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analysis = {"artifact_version": "controlled-analysis-v1", "models": {}}
    for model in args.models:
        model_dir = args.runs_dir / model
        conditions = {
            condition: json.loads((model_dir / f"{condition}.json").read_text(encoding="utf-8-sig"))
            for condition in CONDITIONS
        }
        analysis["models"][model.replace("-", ":", 1)] = analyze_model(
            conditions, samples=args.bootstrap_samples, seed=args.seed
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "metrics.json", analysis)
    (args.output_dir / "report.md").write_text(render_markdown(analysis), encoding="utf-8")
    print(render_markdown(analysis))


if __name__ == "__main__":
    main()

