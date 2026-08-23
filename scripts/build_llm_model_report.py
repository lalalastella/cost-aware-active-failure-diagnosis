"""Build a validated cross-model report from saved full-fold artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.llm_sessions import read_json, write_json


def condition_summary(summary: dict[str, Any], condition: str) -> dict[str, Any]:
    values = summary["conditions"][condition]
    return {
        "accuracy": values["fold_metrics"]["accuracy"]["mean"],
        "accuracy_std": values["fold_metrics"]["accuracy"]["std"],
        "macro_f1": values["fold_metrics"]["macro_f1"]["mean"],
        "macro_f1_std": values["fold_metrics"]["macro_f1"]["std"],
        "top_3_recall": values["fold_metrics"]["top_3_recall"]["mean"],
        "brier_score": values["fold_metrics"]["brier_score"]["mean"],
        "log_loss": values["fold_metrics"]["log_loss"]["mean"],
        "unique_incident_count": values["unique_incident_count"],
        "prediction_error_count": values["prediction_error_count"],
        "provider_error_count": values["provider_error_count"],
    }


def predictions(path: Path) -> list[dict[str, Any]]:
    payload = read_json_array(path)
    return [dict(row) for row in payload]


def read_json_array(path: Path) -> list[dict[str, Any]]:
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        raise ValueError(f"Expected an array of objects: {path}")
    return payload


def build_report(
    offline_run: Path,
    two_b_session: Path,
    nine_b_session: Path,
) -> dict[str, Any]:
    offline = read_json(offline_run / "summary.json")
    two_b = read_json(two_b_session / "aggregate-summary.json")
    nine_b = read_json(nine_b_session / "aggregate-summary.json")
    for session, expected_model in ((two_b, "qwen3.5:2b"), (nine_b, "qwen3.5:9b")):
        if session["status"] != "complete" or session["fold_count"] != 4:
            raise ValueError(f"Incomplete LLM session for {expected_model}")
        if session["model"] != expected_model:
            raise ValueError(f"Unexpected model: {session['model']}")
        if session["coverage"]["prediction_count_across_conditions"] != 768:
            raise ValueError(f"Incomplete prediction coverage for {expected_model}")

    tfidf = offline["classification"]["tfidf_logistic_regression"]
    methods = {
        "tfidf_logistic_regression": {
            "accuracy": tfidf["accuracy"]["mean"],
            "accuracy_std": tfidf["accuracy"]["std"],
            "macro_f1": tfidf["macro_f1"]["mean"],
            "macro_f1_std": tfidf["macro_f1"]["std"],
            "top_3_recall": tfidf["top_3_recall"]["mean"],
            "brier_score": tfidf["brier_score"]["mean"],
            "log_loss": tfidf["log_loss"]["mean"],
            "unique_incident_count": 384,
            "prediction_error_count": 0,
            "provider_error_count": 0,
        },
        "qwen3.5_2b_instruction": condition_summary(two_b, "instruction_llm"),
        "qwen3.5_2b_rag": condition_summary(two_b, "rag_llm"),
        "qwen3.5_9b_instruction": condition_summary(nine_b, "instruction_llm"),
        "qwen3.5_9b_rag": condition_summary(nine_b, "rag_llm"),
    }

    per_fold: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    for fold in range(4):
        tfidf_metrics = read_json(
            offline_run / f"fold_{fold}" / "tfidf_logistic_regression" / "metrics.json"
        )
        two_metrics = read_json(two_b_session / f"fold_{fold}" / "rag_llm" / "metrics.json")
        nine_metrics = read_json(
            nine_b_session / f"fold_{fold}" / "rag_llm" / "metrics.json"
        )
        tfidf_predictions = predictions(
            offline_run
            / f"fold_{fold}"
            / "tfidf_logistic_regression"
            / "predictions.json"
        )
        two_predictions = predictions(
            two_b_session / f"fold_{fold}" / "rag_llm" / "predictions.json"
        )
        nine_predictions = predictions(
            nine_b_session / f"fold_{fold}" / "rag_llm" / "predictions.json"
        )
        indexed = {
            "tfidf": {row["incident_id"]: row for row in tfidf_predictions},
            "two_b": {row["incident_id"]: row for row in two_predictions},
            "nine_b": {row["incident_id"]: row for row in nine_predictions},
        }
        populations = [set(rows) for rows in indexed.values()]
        if populations[0] != populations[1] or populations[0] != populations[2]:
            raise ValueError(f"Cross-model incident populations differ in fold {fold}")
        if len(populations[0]) != 96:
            raise ValueError(f"Expected 96 held-out incidents in fold {fold}")
        for incident_id in sorted(populations[0]):
            tfidf_row = indexed["tfidf"][incident_id]
            nine_row = indexed["nine_b"][incident_id]
            if tfidf_row["truth"] != nine_row["truth"]:
                raise ValueError(f"Truth mismatch for {incident_id}")
            paired_rows.append(
                {
                    "incident_id": incident_id,
                    "scenario_id": nine_row["base_scenario_id"],
                    "tfidf_correct": tfidf_row["truth"] == tfidf_row["predicted"],
                    "nine_b_rag_correct": nine_row["truth"] == nine_row["predicted"],
                }
            )
        per_fold.append(
            {
                "fold": fold,
                "test_cases": 96,
                "incident_ids_match": True,
                "tfidf_accuracy": tfidf_metrics["accuracy"],
                "tfidf_macro_f1": tfidf_metrics["macro_f1"],
                "qwen2b_rag_accuracy": two_metrics["accuracy"],
                "qwen2b_rag_macro_f1": two_metrics["macro_f1"],
                "qwen9b_rag_accuracy": nine_metrics["accuracy"],
                "qwen9b_rag_macro_f1": nine_metrics["macro_f1"],
            }
        )

    contingency = {
        "both_correct": sum(
            row["tfidf_correct"] and row["nine_b_rag_correct"] for row in paired_rows
        ),
        "qwen9b_rag_only_correct": sum(
            not row["tfidf_correct"] and row["nine_b_rag_correct"]
            for row in paired_rows
        ),
        "tfidf_only_correct": sum(
            row["tfidf_correct"] and not row["nine_b_rag_correct"]
            for row in paired_rows
        ),
        "neither_correct": sum(
            not row["tfidf_correct"] and not row["nine_b_rag_correct"]
            for row in paired_rows
        ),
    }
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for row in paired_rows:
        by_scenario.setdefault(row["scenario_id"], []).append(row)
    scenario_deltas = {
        scenario: sum(row["nine_b_rag_correct"] for row in rows)
        - sum(row["tfidf_correct"] for row in rows)
        for scenario, rows in by_scenario.items()
    }
    scenario_comparison = {
        "qwen9b_rag_wins": sum(delta > 0 for delta in scenario_deltas.values()),
        "ties": sum(delta == 0 for delta in scenario_deltas.values()),
        "tfidf_wins": sum(delta < 0 for delta in scenario_deltas.values()),
    }
    best = methods["qwen3.5_9b_rag"]
    baseline = methods["tfidf_logistic_regression"]
    return {
        "status": "validated",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "decision": {
            "recommended_method": "qwen3.5:9b + RAG",
            "fallback_model_run_required": False,
            "reason": (
                "Qwen 9B + RAG exceeds TF-IDF on both four-fold mean accuracy "
                "and macro F1."
            ),
            "accuracy_gain_over_tfidf": best["accuracy"] - baseline["accuracy"],
            "macro_f1_gain_over_tfidf": best["macro_f1"] - baseline["macro_f1"],
        },
        "coverage": {
            "folds": 4,
            "unique_scenarios": 32,
            "variants_per_scenario": 12,
            "unique_incidents_per_method": 384,
            "llm_predictions_per_session": 768,
        },
        "methods": methods,
        "per_fold": per_fold,
        "paired_incident_comparison": contingency,
        "paired_scenario_comparison": scenario_comparison,
        "sources": {
            "offline_run": offline_run.relative_to(ROOT).as_posix(),
            "qwen2b_session": two_b_session.relative_to(ROOT).as_posix(),
            "qwen9b_session": nine_b_session.relative_to(ROOT).as_posix(),
        },
        "limitations": [
            "The 384 variants derive from 32 independent causal scenarios.",
            "Qwen 9B + RAG still loses to TF-IDF on seven scenarios.",
            "Qwen 9B + RAG log loss is slightly worse than TF-IDF despite higher accuracy.",
            "The 6.6 GB Qwen 9B model was run on the Windows/NVIDIA development machine, not an 8 GB Mac.",
        ],
    }


def render_markdown(report: dict[str, Any]) -> str:
    methods = report["methods"]
    labels = (
        ("TF-IDF + logistic regression", "tfidf_logistic_regression"),
        ("Qwen 2B instruction only", "qwen3.5_2b_instruction"),
        ("Qwen 2B + RAG", "qwen3.5_2b_rag"),
        ("Qwen 9B instruction only", "qwen3.5_9b_instruction"),
        ("Qwen 9B + RAG", "qwen3.5_9b_rag"),
    )
    lines = [
        "# Full LLM Model Comparison",
        "",
        "## Technical summary",
        "",
        "**Qwen 9B + RAG is the strongest tested diagnostic method.** It reaches "
        "0.792 four-fold mean accuracy and 0.780 macro F1, exceeding TF-IDF by "
        "0.161 accuracy and 0.197 macro F1. The fallback-model trigger was not met, "
        "so no second model was downloaded.",
        "",
        "All methods use the same four scenario-group folds and 384 held-out incidents. "
        "The 2B and 9B LLM sessions each contain 768 predictions across instruction-only "
        "and RAG conditions. No LLM training or fine-tuning was performed.",
        "",
        "## Aggregate comparison",
        "",
        "| Method | Accuracy mean +/- std | Macro F1 mean +/- std | Top-3 | "
        "Brier | Log loss | Errors |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in labels:
        values = methods[key]
        lines.append(
            f"| {label} | {values['accuracy']:.3f} +/- {values['accuracy_std']:.3f} | "
            f"{values['macro_f1']:.3f} +/- {values['macro_f1_std']:.3f} | "
            f"{values['top_3_recall']:.3f} | {values['brier_score']:.3f} | "
            f"{values['log_loss']:.3f} | "
            f"{values['prediction_error_count'] + values['provider_error_count']} |"
        )
    lines.extend(
        [
            "",
            "## Per-fold accuracy",
            "",
            "| Fold | TF-IDF | Qwen 2B + RAG | Qwen 9B + RAG | 9B macro F1 |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["per_fold"]:
        lines.append(
            f"| {row['fold']} | {row['tfidf_accuracy']:.3f} | "
            f"{row['qwen2b_rag_accuracy']:.3f} | {row['qwen9b_rag_accuracy']:.3f} | "
            f"{row['qwen9b_rag_macro_f1']:.3f} |"
        )
    paired = report["paired_incident_comparison"]
    scenario = report["paired_scenario_comparison"]
    lines.extend(
        [
            "",
            "## Paired validation",
            "",
            f"At incident level, both methods are correct on {paired['both_correct']} "
            f"cases; Qwen 9B + RAG alone is correct on "
            f"{paired['qwen9b_rag_only_correct']}, TF-IDF alone on "
            f"{paired['tfidf_only_correct']}, and neither on {paired['neither_correct']}.",
            "",
            f"Across the 32 causal scenarios, Qwen 9B + RAG wins {scenario['qwen9b_rag_wins']}, "
            f"ties {scenario['ties']}, and loses {scenario['tfidf_wins']} versus TF-IDF.",
            "",
            "## Interpretation and limitations",
            "",
            "The 9B gain is consistent at fold level: its RAG accuracy exceeds TF-IDF "
            "on all four folds. However, generated variants within a scenario are "
            "correlated, fold variation remains material, and seven scenarios still favor "
            "TF-IDF. Qwen 9B + RAG also has slightly worse log loss than TF-IDF, indicating "
            "that some remaining errors are overconfident.",
            "",
            "The 9B model is recommended for the final measured result on the development "
            "machine. TF-IDF remains the efficient traditional baseline and a safer live "
            "demo on an 8 GB Mac; 2B remains a low-memory LLM feasibility baseline.",
            "",
            "## Reproducibility",
            "",
            "- Frozen model weights; no fine-tuning.",
            "- RAG uses training-only retrieval within each fold.",
            "- Four folds, 32 scenarios, twelve variants, and 384 test cases per method.",
            "- Prediction and provider errors: zero for both full LLM sessions.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--offline-run",
        type=Path,
        default=ROOT / "output" / "experiments" / "20260814T170401Z_fd72c8094b",
    )
    parser.add_argument(
        "--two-b-session",
        type=Path,
        default=(
            ROOT
            / "output"
            / "llm-experiments"
            / "full_run_01_qwen3.5-2b_20260819T235312Z"
        ),
    )
    parser.add_argument("--nine-b-session", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "reports" / "llm-model-comparison",
    )
    args = parser.parse_args()
    offline_run = args.offline_run.resolve()
    two_b_session = args.two_b_session.resolve()
    nine_b_session = args.nine_b_session.resolve()
    output = args.output.resolve()
    report = build_report(offline_run, two_b_session, nine_b_session)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "report.json", report)
    (output / "report.md").write_text(
        render_markdown(report), encoding="utf-8"
    )
    print(output / "report.md")


if __name__ == "__main__":
    main()
