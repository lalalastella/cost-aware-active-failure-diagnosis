"""Build a deterministic paired instruction/RAG research table."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_llm_experiments import balanced_sample
from src.dataset import split_incidents
from src.generator import generate_dataset
from src.research_artifacts import (
    build_paired_rows,
    discover_fold_artifacts,
    validate_paired_rows,
    write_json,
    write_jsonl,
)
from src.retrieval import TfidfRetriever
from src.scenarios import load_base_scenarios


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reconstruct-retrieval", action="store_true")
    return parser.parse_args()


def dataset_context(artifacts: list[Any]) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, int, str], list[dict[str, Any]]]]:
    scenarios = load_base_scenarios(ROOT / "data" / "base_scenarios.json")
    metadata: dict[str, dict[str, Any]] = {}
    retrieval: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    cached: dict[tuple[int, int], tuple[list[Any], dict[str, Any]]] = {}
    for artifact in artifacts:
        config = artifact.manifest["config"]
        seed = int(config["seed"])
        fold = int(config["fold"])
        key = (seed, fold)
        if key not in cached:
            records = generate_dataset(scenarios, 12, seed)
            splits, _ = split_incidents(records, seed=seed, fold_index=fold)
            cached[key] = (splits["train"], {record.incident_id: record for record in splits["test"]})
        train, test_map = cached[key]
        for record in test_map.values():
            metadata[record.incident_id] = {
                "variant_type": record.variant_metadata.variant_type,
                "perturbations": list(record.variant_metadata.perturbations),
            }
        expected_ids = {
            row["incident_id"]
            for row in json.loads((artifact.path / "instruction_llm" / "predictions.json").read_text(encoding="utf-8"))
        }
        retriever = TfidfRetriever().fit(train)
        for incident_id in sorted(expected_ids):
            record = test_map.get(incident_id)
            if record is None:
                raise ValueError(f"Saved incident is not in reconstructed fold {fold}: {incident_id}")
            cases = retriever.retrieve(record.incident, k=int(config["rag_k"]))
            retrieval[(artifact.model, fold, incident_id)] = [
                {
                    "rank": rank,
                    "incident_id": case.incident_id,
                    "base_scenario_id": case.base_scenario_id,
                    "label": case.root_cause,
                    "similarity": case.similarity,
                }
                for rank, case in enumerate(cases, 1)
            ]
    return metadata, retrieval


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "model_name", "fold", "incident_id", "base_scenario_id", "variant_type",
        "true_label", "instruction_prediction", "rag_prediction", "paired_outcome",
        "instruction_confidence", "rag_confidence", "correct_label_retrieval_rank",
        "source_run_id",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field) for field in fields} for row in rows)


def main() -> None:
    args = parse_args()
    artifacts = discover_fold_artifacts(args.inputs)
    metadata, retrieval = dataset_context(artifacts)
    rows = build_paired_rows(
        artifacts,
        incident_metadata=metadata,
        retrieval_by_incident=retrieval if args.reconstruct_retrieval else None,
    )
    validation = validate_paired_rows(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "case-table.jsonl", rows)
    write_csv(args.output_dir / "case-table.csv", rows)
    write_json(args.output_dir / "validation.json", validation)
    print(json.dumps(validation, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

