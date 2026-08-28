#!/usr/bin/env python3
"""Run grouped cross-fitted selective-RAG evaluation from the Phase 1 table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.research_artifacts import write_json  # noqa: E402
from src.selective_rag import cross_fitted_gates, validate_grouped_rows  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "output/research/phase-1/case-table.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/research/phase-3-selective-rag")
    parser.add_argument("--seed", type=int, default=175)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    by_model = {}
    validations = {}
    for model in sorted({row["model_name"] for row in rows}):
        model_rows = [row for row in rows if row["model_name"] == model]
        validations[model] = validate_grouped_rows(model_rows)
        by_model[model] = cross_fitted_gates(model_rows, seed=args.seed)
    result = {"artifact_version": "selective-rag-v1", "seed": args.seed,
              "evaluation": "four-fold grouped cross-fitting", "models": by_model}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "metrics.json", result)
    write_json(args.output_dir / "validation.json", {"status": "validated", "models": validations})
    lines = ["# A5 Selective RAG Results", ""]
    for model, analysis in by_model.items():
        lines += [f"## {model}", "", "| Gate | Accuracy | Macro F1 | RAG rate | Harmed | Mean calls | Sequential latency |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for gate, metric in analysis["gates"].items():
            lines.append(f"| {gate} | {metric['accuracy']:.3f} | {metric['macro_f1']:.3f} | "
                         f"{metric['rag_invocation_rate']:.3f} | {metric['harmed']} | "
                         f"{metric['mean_model_calls']:.3f} | {metric['mean_sequential_latency_seconds']:.3f}s |")
        lines.append("")
    lines += ["## Boundary", "", "All non-oracle gates are selected without held-out-fold labels. "
              "Oracle is an unattainable upper bound. Sequential latency assumes an instruction call precedes an invoked RAG call.", ""]
    report = "\n".join(lines)
    (args.output_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
