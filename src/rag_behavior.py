"""Aggregate paired instruction/RAG outcomes for reliability analysis."""

from __future__ import annotations

from collections import Counter, defaultdict
import random
from typing import Any, Iterable, Sequence


OUTCOMES = ("helped", "harmed", "both_correct", "both_wrong")


def outcome_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(row["paired_outcome"]) for row in rows)
    total = len(rows)
    if not total:
        raise ValueError("Cannot summarize an empty case collection")
    helped = counts["helped"]
    harmed = counts["harmed"]
    return {
        "case_count": total,
        "counts": {outcome: counts[outcome] for outcome in OUTCOMES},
        "help_rate": helped / total,
        "harm_rate": harmed / total,
        "net_benefit": (helped - harmed) / total,
        "instruction_accuracy": (counts["harmed"] + counts["both_correct"]) / total,
        "rag_accuracy": (counts["helped"] + counts["both_correct"]) / total,
    }


def grouped_summaries(
    rows: Sequence[dict[str, Any]], keys: Iterable[str]
) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for key in keys:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            value = row.get(key, "unknown")
            groups[str(value)].append(row)
        result[key] = [
            {key: value, **outcome_summary(selected)}
            for value, selected in sorted(groups.items())
        ]
    return result


def retrieval_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    available = [row for row in rows if row.get("retrieved_cases")]
    if not available:
        return {
            "status": "unavailable",
            "case_count": 0,
            "reason": "No reconstructed or saved retrieval cases were supplied.",
        }
    categories = Counter()
    by_outcome: dict[str, Counter[str]] = defaultdict(Counter)
    for row in available:
        present = row.get("correct_label_retrieval_rank") is not None
        rag_correct = row["rag_prediction"] == row["true_label"]
        category = (
            "retrieval_failure"
            if not present
            else "successful_use"
            if rag_correct
            else "utilization_failure"
        )
        categories[category] += 1
        by_outcome[str(row["paired_outcome"])][category] += 1
    return {
        "status": "available",
        "case_count": len(available),
        "counts": dict(sorted(categories.items())),
        "by_outcome": {
            outcome: dict(sorted(by_outcome[outcome].items())) for outcome in OUTCOMES
        },
    }


def analyze_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    models = sorted({str(row["model_name"]) for row in rows})
    return {
        "status": "validated",
        "scope": {
            "paired_case_count": len(rows),
            "model_count": len(models),
            "models": models,
            "scenario_count": len({str(row["base_scenario_id"]) for row in rows}),
        },
        "by_model": {
            model: outcome_summary([row for row in rows if row["model_name"] == model])
            for model in models
        },
        "breakdowns": grouped_summaries(
            rows, ("model_name", "fold", "true_label", "base_scenario_id", "variant_type")
        ),
        "retrieval": retrieval_summary(rows),
        "representative_candidates": representative_candidates(rows),
    }


def representative_candidates(
    rows: Sequence[dict[str, Any]], *, per_model_outcome: int = 5
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    models = sorted({str(row["model_name"]) for row in rows})
    for model in models:
        for outcome in ("helped", "harmed"):
            selected = [
                row
                for row in rows
                if row["model_name"] == model and row["paired_outcome"] == outcome
            ]
            selected.sort(
                key=lambda row: (
                    -abs(
                        float(row.get("rag_confidence", 0.0))
                        - float(row.get("instruction_confidence", 0.0))
                    ),
                    str(row.get("incident_id", "")),
                )
            )
            for row in selected[:per_model_outcome]:
                candidates.append(
                    {
                        "model_name": model,
                        "paired_outcome": outcome,
                        "incident_id": row.get("incident_id", "unknown"),
                        "base_scenario_id": row["base_scenario_id"],
                        "variant_type": row["variant_type"],
                        "true_label": row["true_label"],
                        "instruction_prediction": row["instruction_prediction"],
                        "rag_prediction": row["rag_prediction"],
                        "instruction_confidence": row.get("instruction_confidence"),
                        "rag_confidence": row.get("rag_confidence"),
                        "correct_label_retrieval_rank": row.get("correct_label_retrieval_rank"),
                    }
                )
    return candidates


def compare_tfidf_scenarios(
    rows: Sequence[dict[str, Any]], tfidf_predictions: Sequence[dict[str, Any]], *, model: str
) -> dict[str, Any]:
    rag_rows = [row for row in rows if row["model_name"] == model]
    rag_map = {str(row["incident_id"]): row for row in rag_rows}
    tfidf_map = {str(row["incident_id"]): row for row in tfidf_predictions}
    if set(rag_map) != set(tfidf_map):
        missing_rag = sorted(set(tfidf_map) - set(rag_map))
        missing_tfidf = sorted(set(rag_map) - set(tfidf_map))
        raise ValueError(
            f"TF-IDF/RAG populations differ; missing_rag={missing_rag[:3]}, "
            f"missing_tfidf={missing_tfidf[:3]}"
        )
    by_scenario: dict[str, list[str]] = defaultdict(list)
    for incident_id, row in rag_map.items():
        by_scenario[str(row["base_scenario_id"])].append(incident_id)
    scenarios = []
    counts = Counter()
    for scenario, incident_ids in sorted(by_scenario.items()):
        rag_accuracy = sum(
            rag_map[incident_id]["rag_prediction"] == rag_map[incident_id]["true_label"]
            for incident_id in incident_ids
        ) / len(incident_ids)
        tfidf_accuracy = sum(
            tfidf_map[incident_id]["predicted"] == tfidf_map[incident_id]["truth"]
            for incident_id in incident_ids
        ) / len(incident_ids)
        outcome = "rag_wins" if rag_accuracy > tfidf_accuracy else "tfidf_wins" if tfidf_accuracy > rag_accuracy else "tie"
        counts[outcome] += 1
        scenarios.append(
            {
                "base_scenario_id": scenario,
                "case_count": len(incident_ids),
                "rag_accuracy": rag_accuracy,
                "tfidf_accuracy": tfidf_accuracy,
                "difference": rag_accuracy - tfidf_accuracy,
                "outcome": outcome,
            }
        )
    return {
        "model": model,
        "counts": {name: counts[name] for name in ("rag_wins", "tie", "tfidf_wins")},
        "tfidf_favored_scenarios": [row for row in scenarios if row["outcome"] == "tfidf_wins"],
        "scenarios": scenarios,
    }


def scenario_bootstrap(
    rows: Sequence[dict[str, Any]], *, samples: int = 10000, seed: int = 175
) -> dict[str, Any]:
    if samples <= 0:
        raise ValueError("samples must be positive")
    scenarios = sorted({str(row["base_scenario_id"]) for row in rows})
    if not scenarios:
        raise ValueError("No scenarios are available for bootstrap")
    by_scenario: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scenario[str(row["base_scenario_id"])].append(row)
    models = sorted({str(row["model_name"]) for row in rows})
    distributions: dict[str, list[float]] = {model: [] for model in models}
    difference_key = None
    differences: list[float] = []
    if len(models) == 2:
        difference_key = f"{models[1]}_minus_{models[0]}"
    rng = random.Random(seed)
    for _ in range(samples):
        sampled_rows: list[dict[str, Any]] = []
        for scenario in rng.choices(scenarios, k=len(scenarios)):
            sampled_rows.extend(by_scenario[scenario])
        values = {}
        for model in models:
            selected = [row for row in sampled_rows if row["model_name"] == model]
            values[model] = outcome_summary(selected)["net_benefit"]
            distributions[model].append(values[model])
        if difference_key:
            differences.append(values[models[1]] - values[models[0]])

    def interval(values: list[float]) -> dict[str, float]:
        ordered = sorted(values)
        lower = ordered[int(0.025 * (len(ordered) - 1))]
        upper = ordered[int(0.975 * (len(ordered) - 1))]
        return {"lower": lower, "upper": upper}

    result: dict[str, Any] = {
        "unit": "base_scenario_id",
        "scenario_count": len(scenarios),
        "samples": samples,
        "seed": seed,
        "model_net_benefit_95_percentile_interval": {
            model: interval(values) for model, values in distributions.items()
        },
    }
    if difference_key:
        result["model_difference"] = {
            "contrast": difference_key,
            "point_estimate": outcome_summary(
                [row for row in rows if row["model_name"] == models[1]]
            )["net_benefit"]
            - outcome_summary(
                [row for row in rows if row["model_name"] == models[0]]
            )["net_benefit"],
            "interval": interval(differences),
        }
    return result


def render_markdown(analysis: dict[str, Any]) -> str:
    lines = [
        "# Phase 1 RAG Help/Harm Analysis",
        "",
        "## Scope",
        "",
        f"- Paired cases: {analysis['scope']['paired_case_count']}",
        f"- Independent scenarios represented: {analysis['scope']['scenario_count']}",
        f"- Models: {', '.join(analysis['scope']['models'])}",
        "- Paired conditions: instruction-only and training-only RAG",
        "- Generated variants are correlated within a base scenario.",
        "",
        "## Outcomes by model",
        "",
        "| Model | Cases | Helped | Harmed | Both correct | Both wrong | Help rate | Harm rate | Net benefit | Instruction acc. | RAG acc. |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, item in analysis["by_model"].items():
        counts = item["counts"]
        lines.append(
            f"| {model} | {item['case_count']} | {counts['helped']} | {counts['harmed']} "
            f"| {counts['both_correct']} | {counts['both_wrong']} | {item['help_rate']:.3f} "
            f"| {item['harm_rate']:.3f} | {item['net_benefit']:+.3f} "
            f"| {item['instruction_accuracy']:.3f} | {item['rag_accuracy']:.3f} |"
        )
    retrieval = analysis["retrieval"]
    bootstrap = analysis.get("scenario_bootstrap")
    if bootstrap:
        lines.extend(["", "## Scenario-level uncertainty", ""])
        for model, interval in bootstrap["model_net_benefit_95_percentile_interval"].items():
            lines.append(
                f"- {model} net-benefit 95% scenario-bootstrap interval: "
                f"[{interval['lower']:+.3f}, {interval['upper']:+.3f}]"
            )
        if bootstrap.get("model_difference"):
            difference = bootstrap["model_difference"]
            interval = difference["interval"]
            lines.append(
                f"- {difference['contrast']}: {difference['point_estimate']:+.3f}, "
                f"95% interval [{interval['lower']:+.3f}, {interval['upper']:+.3f}]"
            )
    lines.extend(["", "## Retrieval decomposition", ""])
    if retrieval["status"] == "unavailable":
        lines.append(f"Retrieval decomposition unavailable: {retrieval['reason']}")
    else:
        counts = retrieval["counts"]
        lines.extend(
            [
                f"- Cases with retrieval context: {retrieval['case_count']}",
                f"- Retrieval failures: {counts.get('retrieval_failure', 0)}",
                f"- Utilization failures: {counts.get('utilization_failure', 0)}",
                f"- Correct outcomes with correct-label retrieval: {counts.get('successful_use', 0)}",
                "",
                "Correct-label retrieval is a reproducible proxy, not human-judged semantic relevance.",
            ]
        )
    comparison = analysis.get("tfidf_scenario_comparison")
    if comparison:
        lines.extend(["", "## Qwen 9B + RAG versus TF-IDF by scenario", ""])
        counts = comparison["counts"]
        lines.append(
            f"Qwen 9B + RAG wins {counts['rag_wins']} scenarios, ties {counts['tie']}, "
            f"and loses {counts['tfidf_wins']} to TF-IDF."
        )
        lines.extend(["", "| TF-IDF-favored scenario | 9B + RAG acc. | TF-IDF acc. | Difference |", "| --- | ---: | ---: | ---: |"])
        for row in comparison["tfidf_favored_scenarios"]:
            lines.append(
                f"| {row['base_scenario_id']} | {row['rag_accuracy']:.3f} | "
                f"{row['tfidf_accuracy']:.3f} | {row['difference']:+.3f} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "This report is generated from saved predictions and does not rerun an LLM. "
            "The complete canonical 2B and 9B full-session predictions are included. "
            "Model-size contrasts remain associations on 32 synthetic causal scenarios; "
            "they do not establish that scale alone caused the observed RAG difference.",
            "",
        ]
    )
    return "\n".join(lines)


def render_outcome_svg(analysis: dict[str, Any]) -> str:
    models = list(analysis["by_model"])
    width = 900
    row_height = 72
    height = 100 + row_height * len(models)
    colors = {
        "helped": "#2e8b57",
        "harmed": "#c94c4c",
        "both_correct": "#4c78a8",
        "both_wrong": "#9b9b9b",
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="24" y="34" font-family="Arial" font-size="22" font-weight="bold">RAG paired outcomes by model</text>',
    ]
    for index, model in enumerate(models):
        y = 65 + index * row_height
        item = analysis["by_model"][model]
        x = 200.0
        parts.append(f'<text x="24" y="{y + 22}" font-family="Arial" font-size="16">{model}</text>')
        for outcome in OUTCOMES:
            value = item["counts"][outcome]
            segment = 620 * value / item["case_count"]
            parts.append(
                f'<rect x="{x:.1f}" y="{y}" width="{segment:.1f}" height="28" fill="{colors[outcome]}"><title>{outcome}: {value}</title></rect>'
            )
            x += segment
    legend_x = 200
    for outcome in OUTCOMES:
        parts.append(f'<rect x="{legend_x}" y="{height - 32}" width="14" height="14" fill="{colors[outcome]}"/>')
        parts.append(f'<text x="{legend_x + 20}" y="{height - 20}" font-family="Arial" font-size="13">{outcome}</text>')
        legend_x += 155
    parts.append("</svg>\n")
    return "".join(parts)
