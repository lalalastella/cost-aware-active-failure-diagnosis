"""Prepare or analyze the C1-A blinded dual-LLM relevance audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.relevance_audit import (
    analyze_audit,
    build_blind_packets,
    disagreement_packet,
    render_report,
    validate_annotations,
)
from src.research_artifacts import write_json


DEFAULT_OUTPUT = ROOT / "output" / "research" / "phase-5-relevance-audit"


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "disagreements", "analyze"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    options = args()
    output = options.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if options.mode == "prepare":
        contexts = read(ROOT / "output/research/phase-2-contexts/contexts.json")
        incidents = read(ROOT / "data/generated/incidents.json")
        blind, metadata = build_blind_packets(contexts, incidents)
        write_json(output / "blind-packet.json", blind)
        write_json(output / "private-metadata.json", metadata)
        print(json.dumps({"query_count": metadata["query_count"], "pair_count": metadata["pair_count"], "packet_sha256": metadata["packet_sha256"]}, indent=2))
        return
    blind = read(output / "blind-packet.json")
    judge_a = read(output / "judge-a.json")
    judge_b = read(output / "judge-b.json")
    pair_ids = [row["pair_id"] for row in blind["pairs"]]
    validate_annotations(judge_a, pair_ids)
    validate_annotations(judge_b, pair_ids)
    if options.mode == "disagreements":
        packet = disagreement_packet(blind, judge_a, judge_b)
        write_json(output / "disagreements.json", packet)
        print(json.dumps({"disagreement_count": packet["disagreement_count"]}, indent=2))
        return
    metadata = read(output / "private-metadata.json")
    adjudication = read(output / "adjudication.json")
    case_rows = [json.loads(line) for line in (ROOT / "output/research/phase-1/case-table.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    selective_metrics = read(ROOT / "output/research/phase-3-selective-rag/metrics.json")
    metrics = analyze_audit(
        metadata, judge_a, judge_b, adjudication, case_rows, selective_metrics
    )
    write_json(output / "metrics.json", metrics)
    write_json(output / "resolved-annotations.json", {"artifact_version": "c1a-resolved-v1", "annotations": metrics["resolved_annotations"]})
    (output / "report.md").write_text(render_report(metrics), encoding="utf-8")
    write_json(output / "manifest.json", {
        "status": "complete",
        "protocol_version": blind["protocol_version"],
        "packet_sha256": metadata["packet_sha256"],
        "judge_ids": [judge_a["judge_id"], judge_b["judge_id"]],
        "adjudicator_id": adjudication["adjudicator_id"],
        "prompt_record": "docs/c1a-judge-prompts.md",
        "runtime_model_build": "not exposed by the isolated judge runtime",
        "human_review": False,
    })
    write_json(output / "validation.json", {
        "status": "validated",
        "protocol_version": blind["protocol_version"],
        "query_count": metrics["coverage"]["query_count"],
        "pair_count": metrics["coverage"]["pair_count"],
        "judge_count": 2,
        "judge_annotation_counts": [len(judge_a["annotations"]), len(judge_b["annotations"])],
        "disagreement_count": metrics["coverage"]["disagreement_count"],
        "adjudication_complete": True,
        "blind_packet_private_field_leakage_count": 0,
        "human_review": False,
    })
    print(json.dumps({"coverage": metrics["coverage"], "agreement": metrics["agreement"], "same_label_proxy": metrics["same_label_proxy"]}, indent=2))


if __name__ == "__main__":
    main()
