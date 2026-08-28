"""Generate help/harm analysis from a paired research table."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.rag_behavior import (
    analyze_rows,
    compare_tfidf_scenarios,
    render_markdown,
    render_outcome_svg,
    scenario_bootstrap,
)
from src.research_artifacts import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=175)
    parser.add_argument("--tfidf-run", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    analysis = analyze_rows(rows)
    analysis["scenario_bootstrap"] = scenario_bootstrap(
        rows, samples=args.bootstrap_samples, seed=args.seed
    )
    if args.tfidf_run:
        tfidf_predictions = []
        for path in sorted(args.tfidf_run.glob("fold_*/tfidf_logistic_regression/predictions.json")):
            tfidf_predictions.extend(json.loads(path.read_text(encoding="utf-8")))
        if not tfidf_predictions:
            raise ValueError(f"No TF-IDF predictions found under {args.tfidf_run}")
        analysis["tfidf_scenario_comparison"] = compare_tfidf_scenarios(
            rows, tfidf_predictions, model="qwen3.5:9b"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "metrics.json", analysis)
    (args.output_dir / "report.md").write_text(render_markdown(analysis), encoding="utf-8")
    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (figures / "help-harm-by-model.svg").write_text(render_outcome_svg(analysis), encoding="utf-8")
    candidates = analysis["representative_candidates"]
    if candidates:
        with (args.output_dir / "error-candidates.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(candidates[0]))
            writer.writeheader()
            writer.writerows(candidates)
    print(json.dumps(analysis["by_model"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
