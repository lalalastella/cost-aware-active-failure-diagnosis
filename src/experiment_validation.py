"""Independent recomputation checks for saved experiment artifacts."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .dataset import split_incidents
from .metrics import classification_metrics
from .models import DiagnosisResult, IncidentRecord


def _close(left: float, right: float, tolerance: float = 1e-10) -> bool:
    return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)


def validate_experiment_run(
    run_path: str | Path,
    records: list[IncidentRecord],
) -> dict[str, Any]:
    root = Path(run_path)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    record_by_id = {record.incident_id: record for record in records}
    failures: list[str] = []
    checks = defaultdict(int)
    recomputed_by_model: dict[str, list[dict]] = defaultdict(list)

    for fold_index in range(config["n_folds"]):
        splits, assignments = split_incidents(
            records,
            seed=config["seed"],
            fold_index=fold_index,
            n_splits=config["n_folds"],
        )
        train_ids = assignments["train"]
        test_ids = assignments["test"]
        for model_name in config["classifiers"]:
            directory = root / f"fold_{fold_index}" / model_name
            saved_metrics = json.loads((directory / "metrics.json").read_text())
            rows = json.loads((directory / "predictions.json").read_text())
            selected_records = [record_by_id[row["incident_id"]] for row in rows]
            results = [
                DiagnosisResult(
                    probabilities=row["probabilities"],
                    supporting_evidence=tuple(row["supporting_evidence"]),
                    model_name=row["model_name"],
                    error=row["error"],
                )
                for row in rows
            ]
            if any(record.base_scenario_id not in test_ids for record in selected_records):
                failures.append(f"fold {fold_index} {model_name}: prediction outside test fold")
            recomputed = classification_metrics(selected_records, results)
            recomputed_by_model[model_name].append(recomputed)
            for key in (
                "accuracy",
                "scenario_accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "top_3_recall",
                "brier_score",
                "log_loss",
            ):
                checks["classification_metrics"] += 1
                if not _close(recomputed[key], saved_metrics[key]):
                    failures.append(
                        f"fold {fold_index} {model_name}: {key} does not recompute"
                    )
            if recomputed["confusion_matrix"] != saved_metrics["confusion_matrix"]:
                failures.append(f"fold {fold_index} {model_name}: confusion matrix mismatch")
            checks["confusion_matrices"] += 1
            saved_robustness = json.loads((directory / "robustness.json").read_text())
            grouped: dict[str, tuple[list[IncidentRecord], list[DiagnosisResult]]] = {}
            for variant in sorted({record.variant_metadata.variant_type for record in selected_records}):
                indexes = [
                    index
                    for index, record in enumerate(selected_records)
                    if record.variant_metadata.variant_type == variant
                ]
                grouped[variant] = (
                    [selected_records[index] for index in indexes],
                    [results[index] for index in indexes],
                )
            for variant, (variant_records, variant_results) in grouped.items():
                variant_metrics = classification_metrics(variant_records, variant_results)
                checks["robustness_metrics"] += 1
                for key in ("accuracy", "macro_f1", "top_3_recall"):
                    if not _close(variant_metrics[key], saved_robustness[variant][key]):
                        failures.append(
                            f"fold {fold_index} {model_name} {variant}: {key} mismatch"
                        )

        retrieval_rows = json.loads(
            (root / f"fold_{fold_index}" / "retrieval" / "results.json").read_text()
        )
        retrieval_hits = []
        retrieval_recalls = []
        retrieval_rr = []
        relevant_by_label: dict[str, set[str]] = defaultdict(set)
        for record in splits["train"]:
            relevant_by_label[record.root_cause.value].add(record.base_scenario_id)
        for row in retrieval_rows:
            query = record_by_id[row["query_incident_id"]]
            case_groups = [case["base_scenario_id"] for case in row["cases"]]
            checks["retrieval_queries"] += 1
            if query.base_scenario_id not in test_ids:
                failures.append(f"fold {fold_index}: retrieval query outside test fold")
            if len(case_groups) != len(set(case_groups)):
                failures.append(f"fold {fold_index}: duplicate retrieved scenario")
            if any(case_group not in train_ids for case_group in case_groups):
                failures.append(f"fold {fold_index}: retrieved non-training scenario")
            hits = [
                case["base_scenario_id"] in relevant_by_label[row["true_label"]]
                for case in row["cases"][:3]
            ]
            retrieval_hits.append(sum(hits) / 3)
            retrieval_recalls.append(
                sum(hits) / len(relevant_by_label[row["true_label"]])
            )
            rank = next((index for index, hit in enumerate(hits, 1) if hit), None)
            retrieval_rr.append(1 / rank if rank else 0.0)
        saved_retrieval = json.loads(
            (root / f"fold_{fold_index}" / "retrieval" / "metrics.json").read_text()
        )
        for key, expected in {
            "precision_at_k": mean(retrieval_hits),
            "recall_at_k": mean(retrieval_recalls),
            "mean_reciprocal_rank": mean(retrieval_rr),
        }.items():
            checks["retrieval_metrics"] += 1
            if not _close(expected, saved_retrieval[key]):
                failures.append(f"fold {fold_index}: retrieval {key} mismatch")

        ablation_root = root / f"fold_{fold_index}" / "ablations"
        for ablation_dir in sorted(path for path in ablation_root.iterdir() if path.is_dir()):
            rows = json.loads((ablation_dir / "predictions.json").read_text())
            selected_records = [record_by_id[row["incident_id"]] for row in rows]
            results = [
                DiagnosisResult(
                    probabilities=row["probabilities"],
                    supporting_evidence=tuple(row["supporting_evidence"]),
                    model_name=row["model_name"],
                    error=row["error"],
                )
                for row in rows
            ]
            recomputed = classification_metrics(selected_records, results)
            saved = json.loads((ablation_dir / "metrics.json").read_text())
            for key in ("accuracy", "macro_f1", "top_3_recall"):
                checks["ablation_metrics"] += 1
                if not _close(recomputed[key], saved[key]):
                    failures.append(
                        f"fold {fold_index} {ablation_dir.name}: {key} mismatch"
                    )

        active_root = root / f"fold_{fold_index}" / "active"
        for policy_dir in sorted(path for path in active_root.iterdir() if path.is_dir()):
            traces = json.loads((policy_dir / "traces.json").read_text())
            metrics = json.loads((policy_dir / "metrics.json").read_text())
            checks["active_policy_metrics"] += 1
            expected = {
                "initial_accuracy": mean(
                    trace["initial_diagnosis"]["predicted_label"] == trace["true_label"]
                    for trace in traces
                ),
                "final_accuracy": mean(trace["correct"] for trace in traces),
                "average_actions": mean(trace["action_count"] for trace in traces),
                "average_cost": mean(trace["accumulated_cost"] for trace in traces),
            }
            initially_wrong = [
                trace
                for trace in traces
                if trace["initial_diagnosis"]["predicted_label"] != trace["true_label"]
            ]
            expected["corrected_after_evidence_rate"] = (
                mean(trace["correct"] for trace in initially_wrong)
                if initially_wrong
                else 0.0
            )
            expected["average_entropy_reduction"] = mean(
                (
                    -sum(
                        probability * math.log(probability)
                        for probability in trace["initial_diagnosis"]["probabilities"].values()
                        if probability > 0
                    )
                )
                - (
                    -sum(
                        probability * math.log(probability)
                        for probability in trace["final_diagnosis"]["probabilities"].values()
                        if probability > 0
                    )
                )
                for trace in traces
            )
            for key, value in expected.items():
                if not _close(value, metrics[key]):
                    failures.append(
                        f"fold {fold_index} {policy_dir.name}: {key} does not recompute"
                    )
            for trace in traces:
                step_cost = sum(step["action_cost"] for step in trace["steps"])
                if step_cost != trace["accumulated_cost"]:
                    failures.append(
                        f"fold {fold_index} {policy_dir.name}: trace cost mismatch"
                    )
                if len(trace["steps"]) != trace["action_count"]:
                    failures.append(
                        f"fold {fold_index} {policy_dir.name}: trace action count mismatch"
                    )
            for budget, actual in metrics["solved_within_action_budget"].items():
                expected_budget = mean(
                    trace["correct"] and trace["action_count"] <= int(budget)
                    for trace in traces
                )
                checks["active_budget_metrics"] += 1
                if not _close(expected_budget, actual):
                    failures.append(
                        f"fold {fold_index} {policy_dir.name}: action budget {budget} mismatch"
                    )
            for budget, actual in metrics["solved_within_cost_budget"].items():
                expected_budget = mean(
                    trace["correct"] and trace["accumulated_cost"] <= int(budget)
                    for trace in traces
                )
                checks["active_budget_metrics"] += 1
                if not _close(expected_budget, actual):
                    failures.append(
                        f"fold {fold_index} {policy_dir.name}: cost budget {budget} mismatch"
                    )

    for model_name, fold_values in recomputed_by_model.items():
        for key in ("accuracy", "scenario_accuracy", "macro_f1", "top_3_recall"):
            checks["summary_means"] += 1
            expected = mean(item[key] for item in fold_values)
            actual = summary["classification"][model_name][key]["mean"]
            if not _close(expected, actual):
                failures.append(f"summary {model_name}: {key} mean mismatch")

    svg_paths = list(root.rglob("*.svg"))
    for path in svg_paths:
        checks["svg_files"] += 1
        try:
            document = ET.parse(path)
            if not document.getroot().tag.endswith("svg"):
                failures.append(f"not an SVG root: {path.relative_to(root)}")
        except ET.ParseError as exc:
            failures.append(f"invalid SVG {path.relative_to(root)}: {exc}")

    return {
        "run_id": manifest["run_id"],
        "validated_path": str(root),
        "checks_performed": dict(sorted(checks.items())),
        "failure_count": len(failures),
        "failures": failures,
        "status": "ready_to_share_with_caveats" if not failures else "needs_revision",
        "caveats": [
            "Results use synthetic data and deterministic simulator outcomes.",
            "There are 32 independent causal scenarios; generated variants are correlated.",
            "Sentence-transformer and LLM/RAG model runs require external local model selection.",
        ],
    }
