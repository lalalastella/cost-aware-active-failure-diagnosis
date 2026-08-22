"""Analyze paired instruction-only and RAG predictions across LLM folds."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_llm_experiments import balanced_sample
from src.dataset import split_incidents
from src.generator import generate_dataset
from src.retrieval import TfidfRetriever
from src.scenarios import load_base_scenarios


METRIC_KEYS = ("accuracy", "macro_f1", "top_3_recall", "brier_score", "log_loss")
FROZEN_CONFIG_KEYS = (
    "provider",
    "model",
    "seed",
    "test_count",
    "rag_k",
    "temperature",
    "num_ctx",
    "num_predict",
    "think",
    "strict",
    "prompt_versions",
    "sample_method",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def prediction_map(run: Path, condition: str) -> dict[str, dict[str, Any]]:
    rows = read_json(run / condition / "predictions.json")
    return {row["incident_id"]: row for row in rows}


def fold_summary(run: Path) -> dict[str, Any]:
    manifest = read_json(run / "manifest.json")
    config = manifest["config"]
    fold = int(config["fold"])
    seed = int(config["seed"])
    limit = int(config["test_count"])
    rag_k = int(config["rag_k"])

    scenarios = load_base_scenarios(ROOT / "data" / "base_scenarios.json")
    records = generate_dataset(scenarios, 12, seed)
    splits, _ = split_incidents(records, seed=seed, fold_index=fold)
    test = balanced_sample(splits["test"], limit)
    retriever = TfidfRetriever().fit(splits["train"])

    instruction = prediction_map(run, "instruction_llm")
    rag = prediction_map(run, "rag_llm")
    if set(instruction) != set(rag):
        raise ValueError(f"paired prediction IDs differ in {run}")
    if {record.incident_id for record in test} != set(instruction):
        raise ValueError(f"saved predictions do not match reconstructed test sample in {run}")

    cases = []
    for record in test:
        plain = instruction[record.incident_id]
        augmented = rag[record.incident_id]
        retrieved = retriever.retrieve(record.incident, k=rag_k)
        plain_correct = plain["predicted"] == plain["truth"]
        rag_correct = augmented["predicted"] == augmented["truth"]
        outcome = (
            "rag_helped"
            if not plain_correct and rag_correct
            else "rag_harmed"
            if plain_correct and not rag_correct
            else "both_correct"
            if plain_correct and rag_correct
            else "both_wrong"
        )
        retrieved_labels = [case.root_cause for case in retrieved]
        cases.append(
            {
                "fold": fold,
                "incident_id": record.incident_id,
                "base_scenario_id": record.base_scenario_id,
                "truth": plain["truth"],
                "instruction_prediction": plain["predicted"],
                "rag_prediction": augmented["predicted"],
                "outcome": outcome,
                "truth_retrieved_at_k": plain["truth"] in retrieved_labels,
                "truth_retrieved_at_1": retrieved_labels[0] == plain["truth"],
                "rag_prediction_in_retrieved_labels": augmented["predicted"] in retrieved_labels,
                "retrieved_cases": [
                    {
                        "rank": rank,
                        "incident_id": case.incident_id,
                        "base_scenario_id": case.base_scenario_id,
                        "label": case.root_cause,
                        "similarity": case.similarity,
                        "useful_action": case.useful_action,
                        "key_observation": case.key_observation,
                    }
                    for rank, case in enumerate(retrieved, start=1)
                ],
            }
        )

    return {
        "run_id": run.name,
        "fold": fold,
        "manifest": manifest,
        "instruction_metrics": read_json(run / "instruction_llm" / "metrics.json"),
        "rag_metrics": read_json(run / "rag_llm" / "metrics.json"),
        "instruction_execution": read_json(run / "instruction_llm" / "execution.json"),
        "rag_execution": read_json(run / "rag_llm" / "execution.json"),
        "cases": cases,
    }


def aggregate(folds: Sequence[dict[str, Any]]) -> dict[str, Any]:
    cases = [case for fold in folds for case in fold["cases"]]
    outcomes = Counter(case["outcome"] for case in cases)
    confusion_changes = Counter(
        (
            case["truth"],
            case["instruction_prediction"],
            case["rag_prediction"],
        )
        for case in cases
        if case["outcome"] in {"rag_helped", "rag_harmed"}
    )

    condition_summary: dict[str, Any] = {}
    for condition in ("instruction", "rag"):
        metrics = [fold[f"{condition}_metrics"] for fold in folds]
        executions = [fold[f"{condition}_execution"] for fold in folds]
        condition_summary[condition] = {
            "fold_metrics": {
                key: {
                    "mean": statistics.mean(float(metric[key]) for metric in metrics),
                    "sample_std": statistics.stdev(float(metric[key]) for metric in metrics),
                }
                for key in METRIC_KEYS
            },
            "prediction_count": sum(item["prediction_count"] for item in executions),
            "prediction_error_count": sum(
                item["prediction_error_count"] for item in executions
            ),
            "provider_call_count": sum(item["provider_call_count"] for item in executions),
            "provider_error_count": sum(item["provider_error_count"] for item in executions),
            "mean_latency_seconds": sum(
                item["total_latency_seconds"] for item in executions
            )
            / sum(item["provider_call_count"] for item in executions),
        }

    retrieval_groups: dict[str, Any] = {}
    for outcome in ("rag_helped", "rag_harmed", "both_correct", "both_wrong"):
        group = [case for case in cases if case["outcome"] == outcome]
        retrieval_groups[outcome] = {
            "count": len(group),
            "truth_retrieved_at_1_rate": (
                sum(case["truth_retrieved_at_1"] for case in group) / len(group)
                if group
                else 0.0
            ),
            "truth_retrieved_at_k_rate": (
                sum(case["truth_retrieved_at_k"] for case in group) / len(group)
                if group
                else 0.0
            ),
            "rag_prediction_in_retrieved_labels_rate": (
                sum(case["rag_prediction_in_retrieved_labels"] for case in group)
                / len(group)
                if group
                else 0.0
            ),
        }

    return {
        "run_ids": [fold["run_id"] for fold in folds],
        "folds": [fold["fold"] for fold in folds],
        "sample_count": len(cases),
        "conditions": condition_summary,
        "paired_outcomes": dict(sorted(outcomes.items())),
        "retrieval_by_outcome": retrieval_groups,
        "changed_prediction_patterns": [
            {
                "truth": truth,
                "instruction_prediction": instruction,
                "rag_prediction": rag,
                "count": count,
            }
            for (truth, instruction, rag), count in confusion_changes.most_common()
        ],
        "cases": cases,
    }


def markdown_report(analysis: dict[str, Any]) -> str:
    conditions = analysis["conditions"]
    paired = analysis["paired_outcomes"]
    retrieval = analysis["retrieval_by_outcome"]
    lines = [
        "# Qwen 3.5 2B Four-Fold RAG Error Analysis",
        "",
        "## Scope",
        "",
        f"- Independent clean scenarios: {analysis['sample_count']}",
        f"- Folds: {', '.join(map(str, analysis['folds']))}",
        "- Conditions: the same frozen `qwen3.5:2b` model, instruction-only vs. training-only TF-IDF RAG",
        "- Retrieval depth: 3",
        "- This analysis reconstructs retrieval from each saved manifest; it does not rerun the LLM.",
        "",
        "## Four-fold results",
        "",
        "| Condition | Accuracy mean +/- std | Macro F1 mean +/- std | Top-3 mean +/- std | Brier mean +/- std | Mean latency | Errors |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label in (("instruction", "Instruction only"), ("rag", "+ RAG")):
        item = conditions[name]
        fold = item["fold_metrics"]
        lines.append(
            f"| {label} | {fold['accuracy']['mean']:.3f} +/- {fold['accuracy']['sample_std']:.3f} "
            f"| {fold['macro_f1']['mean']:.3f} +/- {fold['macro_f1']['sample_std']:.3f} "
            f"| {fold['top_3_recall']['mean']:.3f} +/- {fold['top_3_recall']['sample_std']:.3f} "
            f"| {fold['brier_score']['mean']:.3f} +/- {fold['brier_score']['sample_std']:.3f} "
            f"| {item['mean_latency_seconds']:.2f} s "
            f"| {item['prediction_error_count']} / {item['prediction_count']} |"
        )
    lines += [
        "",
        "## Paired prediction outcomes",
        "",
        f"- RAG helped: {paired.get('rag_helped', 0)}",
        f"- RAG harmed: {paired.get('rag_harmed', 0)}",
        f"- Both correct: {paired.get('both_correct', 0)}",
        f"- Both wrong: {paired.get('both_wrong', 0)}",
        "",
        "## Retrieval audit by outcome",
        "",
        "| Outcome | Cases | Correct label at rank 1 | Correct label in top 3 | RAG prediction appears in retrieved labels |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for outcome in ("rag_helped", "rag_harmed", "both_correct", "both_wrong"):
        item = retrieval[outcome]
        lines.append(
            f"| {outcome} | {item['count']} | {item['truth_retrieved_at_1_rate']:.1%} "
            f"| {item['truth_retrieved_at_k_rate']:.1%} "
            f"| {item['rag_prediction_in_retrieved_labels_rate']:.1%} |"
        )
    lines += [
        "",
        "## Changed cases",
        "",
        "| Outcome | Fold | Incident | Truth | Instruction | RAG | Retrieved labels (ranked) |",
        "| --- | ---: | --- | --- | --- | --- | --- |",
    ]
    for case in analysis["cases"]:
        if case["outcome"] not in {"rag_helped", "rag_harmed"}:
            continue
        labels = ", ".join(item["label"] for item in case["retrieved_cases"])
        lines.append(
            f"| {case['outcome']} | {case['fold']} | `{case['incident_id']}` "
            f"| {case['truth']} | {case['instruction_prediction']} "
            f"| {case['rag_prediction']} | {labels} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "- For this frozen 2B model, RAG does not improve top-1 accuracy or macro F1 across the four folds.",
        "- RAG improves top-3 recall, so retrieval sometimes moves the correct cause into the candidate set without making it the top prediction.",
        "- The helped/harmed and retrieval-alignment rates above separate useful retrieval from likely retrieval-induced label bias.",
        "- These results cover 32 synthetic causal scenarios and should not be presented as production generalization.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Four saved LLM run directories")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "llm-analysis" / "qwen3.5-2b-four-fold",
    )
    args = parser.parse_args()
    folds = sorted((fold_summary(path) for path in args.runs), key=lambda item: item["fold"])
    if [item["fold"] for item in folds] != [0, 1, 2, 3]:
        raise ValueError("analysis requires exactly folds 0, 1, 2, and 3")
    reference = folds[0]["manifest"]["config"]
    for fold in folds[1:]:
        config = fold["manifest"]["config"]
        mismatched = [key for key in FROZEN_CONFIG_KEYS if config[key] != reference[key]]
        if mismatched:
            raise ValueError(
                f"fold {fold['fold']} does not share the frozen configuration: "
                + ", ".join(mismatched)
            )
    analysis = aggregate(folds)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "analysis.json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output / "report.md").write_text(markdown_report(analysis), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
