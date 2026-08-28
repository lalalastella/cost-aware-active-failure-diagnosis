"""Analysis for paired controlled-retrieval predictions."""

from __future__ import annotations

import random
from collections import Counter
from statistics import mean
from typing import Any, Sequence

from .classifiers import LABELS


def row_correct(row: dict[str, Any]) -> bool:
    return not row.get("error") and row.get("predicted") == row.get("truth")


def condition_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Condition metrics require predictions")
    truth = [str(row["truth"]) for row in rows]
    predicted = [None if row.get("error") else row.get("predicted") for row in rows]
    f1s = []
    per_label = {}
    for label in LABELS:
        tp = sum(a == label and b == label for a, b in zip(truth, predicted))
        fp = sum(a != label and b == label for a, b in zip(truth, predicted))
        fn = sum(a == label and b != label for a, b in zip(truth, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_label[label] = {"precision": precision, "recall": recall, "f1": f1}
    errors = sum(bool(row.get("error")) for row in rows)
    return {
        "sample_count": len(rows),
        "accuracy": mean(row_correct(row) for row in rows),
        "macro_f1": mean(f1s),
        "valid_output_rate": (len(rows) - errors) / len(rows),
        "prediction_error_count": errors,
        "per_label": per_label,
    }


def paired_vs_none(none_rows: Sequence[dict[str, Any]], rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    base = {row["incident_id"]: row for row in none_rows}
    current = {row["incident_id"]: row for row in rows}
    if set(base) != set(current):
        raise ValueError("Paired conditions have different incident populations")
    outcomes = Counter()
    for incident_id in sorted(base):
        before = row_correct(base[incident_id])
        after = row_correct(current[incident_id])
        outcomes[
            "helped" if not before and after else
            "harmed" if before and not after else
            "both_correct" if before and after else "both_wrong"
        ] += 1
    return {
        **{key: outcomes[key] for key in ("helped", "harmed", "both_correct", "both_wrong")},
        "net_benefit": (outcomes["helped"] - outcomes["harmed"]) / len(base),
    }


def bootstrap_accuracy_difference(
    none_rows: Sequence[dict[str, Any]],
    rows: Sequence[dict[str, Any]],
    *,
    samples: int = 10000,
    seed: int = 175,
) -> dict[str, float]:
    base = {row["incident_id"]: row for row in none_rows}
    current = {row["incident_id"]: row for row in rows}
    ids = sorted(base)
    deltas = [float(row_correct(current[i])) - float(row_correct(base[i])) for i in ids]
    rng = random.Random(seed)
    draws = sorted(mean(rng.choice(deltas) for _ in ids) for _ in range(samples))
    return {
        "point_estimate": mean(deltas),
        "ci_95_low": draws[int(samples * 0.025)],
        "ci_95_high": draws[min(samples - 1, int(samples * 0.975))],
    }


def analyze_model(
    conditions: dict[str, list[dict[str, Any]]], *, samples: int = 10000, seed: int = 175
) -> dict[str, Any]:
    none = conditions["none"]
    output = {}
    for index, (condition, rows) in enumerate(conditions.items()):
        output[condition] = {
            "metrics": condition_metrics(rows),
            "vs_none": paired_vs_none(none, rows),
            "accuracy_difference_bootstrap": bootstrap_accuracy_difference(
                none, rows, samples=samples, seed=seed + index
            ),
        }
    return output


def render_markdown(analysis: dict[str, Any]) -> str:
    lines = ["# A4 Controlled-Retrieval Results", "", "## Condition metrics", ""]
    for model, conditions in analysis["models"].items():
        lines.extend([
            f"### {model}", "",
            "| Condition | Accuracy | Macro F1 | Valid output | Helped | Harmed | Net vs none | 95% CI |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ])
        for condition, result in conditions.items():
            metrics = result["metrics"]; paired = result["vs_none"]
            interval = result["accuracy_difference_bootstrap"]
            lines.append(
                f"| {condition} | {metrics['accuracy']:.3f} | {metrics['macro_f1']:.3f} | "
                f"{metrics['valid_output_rate']:.3f} | {paired['helped']} | {paired['harmed']} | "
                f"{paired['net_benefit']:+.3f} | "
                f"[{interval['ci_95_low']:+.3f}, {interval['ci_95_high']:+.3f}] |"
            )
        lines.append("")
    lines.extend([
        "## Interpretation boundary", "",
        "Invalid model outputs count as incorrect and are reported separately through valid-output rate. "
        "Intervals resample the 32 held-out scenarios. Same-label Gold remains a retrieval-relevance proxy, "
        "not a human relevance judgment.", "",
    ])
    return "\n".join(lines)

