"""Blinded dual-LLM relevance audit utilities for saved retrieval contexts."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence


PROTOCOL_VERSION = "c1a-dual-llm-v1"
CONDITIONS = ("natural_top3", "gold_only", "hard_only")
LABELS = ("relevant", "partially_relevant", "irrelevant", "potentially_misleading")
LABEL_SCORES = {
    "potentially_misleading": 0,
    "irrelevant": 1,
    "partially_relevant": 2,
    "relevant": 3,
}


def _public_summary(incident: dict[str, Any]) -> dict[str, Any]:
    return {
        key: incident.get(key)
        for key in (
            "logs",
            "error_message",
            "stack_trace",
            "http_status",
            "configuration",
            "resource_usage",
            "service_health",
            "request_trace",
        )
        if incident.get(key) not in (None, {}, [])
    }


def build_blind_packets(
    contexts: dict[str, Any], incidents: Sequence[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build exhaustive unique pairs while separating blinded and private metadata."""
    incident_map = {str(row["incident_id"]): row for row in incidents}
    pairs: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
    for query in contexts["queries"]:
        seen: dict[str, dict[str, Any]] = {}
        sources: dict[str, set[str]] = defaultdict(set)
        for condition in CONDITIONS:
            for case in query["conditions"][condition]:
                case_id = str(case["incident_id"])
                seen[case_id] = case
                sources[case_id].add(condition)
        for case_id in sorted(seen):
            case = dict(seen[case_id])
            case["source_conditions"] = sorted(sources[case_id])
            pairs.append((str(query["incident_id"]), case_id, query, case))
    pairs.sort(key=lambda row: (row[0], row[1]))

    blind_rows = []
    metadata_rows = []
    for index, (query_id, case_id, query, case) in enumerate(pairs, 1):
        if query_id not in incident_map or case_id not in incident_map:
            raise ValueError(f"Incident text missing for pair {query_id} / {case_id}")
        pair_id = f"c1a_{index:03d}"
        blind_rows.append(
            {
                "pair_id": pair_id,
                "query": _public_summary(incident_map[query_id]),
                "retrieved_demonstration": {
                    "incident": _public_summary(incident_map[case_id]),
                    "diagnosis": case["label"],
                    "useful_action": case["useful_action"],
                    "action_result": case["key_observation"],
                },
            }
        )
        metadata_rows.append(
            {
                "pair_id": pair_id,
                "query_incident_id": query_id,
                "query_base_scenario_id": query["base_scenario_id"],
                "query_true_label": query["true_label"],
                "fold": query["fold"],
                "retrieved_incident_id": case_id,
                "retrieved_base_scenario_id": case["base_scenario_id"],
                "retrieved_label": case["label"],
                "same_label_proxy": case["label"] == query["true_label"],
                "similarity": case["similarity"],
                "selection_reason": case["selection_reason"],
                "source_conditions": case["source_conditions"],
            }
        )
    blind = {
        "protocol_version": PROTOCOL_VERSION,
        "task": "independently judge whether each retrieved demonstration helps diagnose the query",
        "labels": list(LABELS),
        "pair_count": len(blind_rows),
        "pairs": blind_rows,
    }
    metadata = {
        "protocol_version": PROTOCOL_VERSION,
        "query_count": len({row["query_incident_id"] for row in metadata_rows}),
        "pair_count": len(metadata_rows),
        "conditions": list(CONDITIONS),
        "packet_sha256": hashlib.sha256(
            json.dumps(blind, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "pairs": metadata_rows,
    }
    validate_packets(blind, metadata)
    return blind, metadata


def validate_packets(blind: dict[str, Any], metadata: dict[str, Any]) -> None:
    if blind.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Blind packet protocol mismatch")
    if metadata.get("query_count") != 32:
        raise ValueError("C1-A must cover all 32 clean query scenarios")
    blind_ids = [row["pair_id"] for row in blind.get("pairs", [])]
    meta_ids = [row["pair_id"] for row in metadata.get("pairs", [])]
    if not blind_ids or blind_ids != meta_ids or len(blind_ids) != len(set(blind_ids)):
        raise ValueError("Blind/private pair alignment failed")
    forbidden = {
        "query_true_label",
        "same_label_proxy",
        "similarity",
        "selection_reason",
        "source_conditions",
        "fold",
    }
    if any(forbidden & set(row) for row in blind["pairs"]):
        raise ValueError("Blind packet leaks audit metadata")
    if not all({"natural_top3", "gold_only", "hard_only"} & set(row["source_conditions"])
               for row in metadata["pairs"]):
        raise ValueError("Unexpected condition coverage")


def validate_annotations(payload: dict[str, Any], pair_ids: Sequence[str]) -> None:
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Annotation protocol mismatch")
    rows = payload.get("annotations")
    if not isinstance(rows, list) or len(rows) != len(pair_ids):
        raise ValueError("Annotation coverage mismatch")
    ids = [str(row.get("pair_id")) for row in rows]
    if set(ids) != set(pair_ids) or len(ids) != len(set(ids)):
        raise ValueError("Annotation IDs are incomplete or duplicated")
    for row in rows:
        if row.get("label") not in LABELS:
            raise ValueError(f"Invalid relevance label for {row.get('pair_id')}")
        confidence = row.get("confidence")
        if not isinstance(confidence, int) or confidence not in {1, 2, 3, 4, 5}:
            raise ValueError(f"Invalid confidence for {row.get('pair_id')}")
        if not str(row.get("rationale", "")).strip():
            raise ValueError(f"Missing rationale for {row.get('pair_id')}")


def _weighted_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    n = len(labels_a)
    scores_a = [LABEL_SCORES[label] for label in labels_a]
    scores_b = [LABEL_SCORES[label] for label in labels_b]
    counts_a = Counter(scores_a)
    counts_b = Counter(scores_b)
    observed = sum(((a - b) / 3) ** 2 for a, b in zip(scores_a, scores_b)) / n
    expected = sum(
        counts_a[a] * counts_b[b] / (n * n) * ((a - b) / 3) ** 2
        for a in range(4)
        for b in range(4)
    )
    return 1.0 - observed / expected if expected else 1.0


def disagreement_packet(
    blind: dict[str, Any], judge_a: dict[str, Any], judge_b: dict[str, Any]
) -> dict[str, Any]:
    pair_map = {row["pair_id"]: row for row in blind["pairs"]}
    a_map = {row["pair_id"]: row for row in judge_a["annotations"]}
    b_map = {row["pair_id"]: row for row in judge_b["annotations"]}
    disagreements = []
    for pair_id in pair_map:
        if a_map[pair_id]["label"] != b_map[pair_id]["label"]:
            disagreements.append(
                {
                    **pair_map[pair_id],
                    "judge_a": a_map[pair_id],
                    "judge_b": b_map[pair_id],
                }
            )
    return {
        "protocol_version": PROTOCOL_VERSION,
        "task": "resolve only the listed disagreements using the frozen rubric",
        "labels": list(LABELS),
        "disagreement_count": len(disagreements),
        "pairs": disagreements,
    }


def validate_adjudication(payload: dict[str, Any], expected_ids: Iterable[str]) -> None:
    expected = set(expected_ids)
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Adjudication protocol mismatch")
    rows = payload.get("adjudications")
    if not isinstance(rows, list) or {row.get("pair_id") for row in rows} != expected:
        raise ValueError("Adjudication coverage mismatch")
    for row in rows:
        if row.get("resolved_label") not in LABELS or not str(row.get("rationale", "")).strip():
            raise ValueError(f"Invalid adjudication for {row.get('pair_id')}")


def analyze_audit(
    metadata: dict[str, Any],
    judge_a: dict[str, Any],
    judge_b: dict[str, Any],
    adjudication: dict[str, Any],
    case_rows: Sequence[dict[str, Any]],
    selective_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pair_ids = [row["pair_id"] for row in metadata["pairs"]]
    validate_annotations(judge_a, pair_ids)
    validate_annotations(judge_b, pair_ids)
    a_map = {row["pair_id"]: row for row in judge_a["annotations"]}
    b_map = {row["pair_id"]: row for row in judge_b["annotations"]}
    disagreements = {pair_id for pair_id in pair_ids if a_map[pair_id]["label"] != b_map[pair_id]["label"]}
    validate_adjudication(adjudication, disagreements)
    resolved = {row["pair_id"]: row["resolved_label"] for row in adjudication["adjudications"]}
    for pair_id in pair_ids:
        if pair_id not in resolved:
            resolved[pair_id] = a_map[pair_id]["label"]

    labels_a = [a_map[pair_id]["label"] for pair_id in pair_ids]
    labels_b = [b_map[pair_id]["label"] for pair_id in pair_ids]
    agreement = sum(a == b for a, b in zip(labels_a, labels_b)) / len(pair_ids)
    meta_map = {row["pair_id"]: row for row in metadata["pairs"]}

    def useful(label: str) -> bool:
        return label in {"relevant", "partially_relevant"}

    label_counts = Counter(resolved.values())
    proxy_rows = [meta_map[pair_id] for pair_id in pair_ids if meta_map[pair_id]["same_label_proxy"]]
    proxy_useful = sum(useful(resolved[row["pair_id"]]) for row in proxy_rows)
    condition_metrics = {}
    for condition in CONDITIONS:
        ids = [pair_id for pair_id in pair_ids if condition in meta_map[pair_id]["source_conditions"]]
        condition_metrics[condition] = {
            "pair_count": len(ids),
            "useful_rate": sum(useful(resolved[pair_id]) for pair_id in ids) / len(ids),
            "misleading_rate": sum(resolved[pair_id] == "potentially_misleading" for pair_id in ids) / len(ids),
        }

    natural_by_query: dict[str, list[str]] = defaultdict(list)
    for pair_id in pair_ids:
        row = meta_map[pair_id]
        if "natural_top3" in row["source_conditions"]:
            natural_by_query[row["query_incident_id"]].append(resolved[pair_id])
    case_index = {(row["model_name"], row["incident_id"]): row for row in case_rows}
    by_model_outcome: dict[str, dict[str, Any]] = {}
    for model in sorted({row["model_name"] for row in case_rows}):
        groups: dict[str, list[float]] = defaultdict(list)
        misleading: dict[str, list[float]] = defaultdict(list)
        for query_id, judgments in natural_by_query.items():
            case = case_index.get((model, query_id))
            if not case:
                continue
            outcome = str(case["paired_outcome"])
            groups[outcome].append(sum(useful(label) for label in judgments) / len(judgments))
            misleading[outcome].append(sum(label == "potentially_misleading" for label in judgments) / len(judgments))
        by_model_outcome[model] = {
            outcome: {
                "query_count": len(values),
                "mean_useful_context_rate": sum(values) / len(values),
                "mean_misleading_context_rate": sum(misleading[outcome]) / len(misleading[outcome]),
            }
            for outcome, values in sorted(groups.items())
        }

    gate_relevance = {}
    if selective_metrics:
        preferred = {"qwen3.5:2b": "confidence", "qwen3.5:9b": "learned"}
        query_has_misleading = {
            query_id: any(label == "potentially_misleading" for label in labels)
            for query_id, labels in natural_by_query.items()
        }
        for model, gate in preferred.items():
            rows = [
                row
                for row in selective_metrics["models"][model]["decision_rows"]
                if row["gate"] == gate and row["incident_id"] in query_has_misleading
            ]
            groups = {}
            for has_misleading in (False, True):
                selected = [
                    bool(row["use_rag"])
                    for row in rows
                    if query_has_misleading[row["incident_id"]] == has_misleading
                ]
                groups["contains_misleading" if has_misleading else "no_misleading"] = {
                    "query_count": len(selected),
                    "rag_invocation_rate": sum(selected) / len(selected),
                }
            gate_relevance[model] = {"gate": gate, "groups": groups}

    return {
        "artifact_version": "c1a-analysis-v1",
        "audit_type": "blinded dual-LLM relevance audit with independent prompts and adjudication",
        "interpretation_boundary": "automated diagnostic audit; not a human relevance study",
        "coverage": {"query_count": 32, "pair_count": len(pair_ids), "disagreement_count": len(disagreements)},
        "agreement": {"raw_agreement": agreement, "quadratic_weighted_kappa": _weighted_kappa(labels_a, labels_b)},
        "resolved_label_counts": dict(sorted(label_counts.items())),
        "same_label_proxy": {
            "pair_count": len(proxy_rows),
            "useful_count": proxy_useful,
            "useful_precision": proxy_useful / len(proxy_rows),
        },
        "by_condition": condition_metrics,
        "natural_relevance_by_model_outcome": by_model_outcome,
        "selective_gate_by_natural_relevance": gate_relevance,
        "resolved_annotations": [
            {**meta_map[pair_id], "resolved_label": resolved[pair_id]} for pair_id in pair_ids
        ],
    }


def render_report(metrics: dict[str, Any]) -> str:
    lines = [
        "# C1-A Automated Retrieval-Relevance Audit",
        "",
        "## Scope and boundary",
        "",
        f"- Clean query scenarios: {metrics['coverage']['query_count']}",
        f"- Unique query-demonstration pairs: {metrics['coverage']['pair_count']}",
        "- Conditions audited: Natural Top-3, Gold-only, and hard-only",
        "- Two isolated LLM judges used different frozen rubrics and sample order; a third pass resolved disagreements.",
        "- This is an automated diagnostic audit, not a human relevance study.",
        "",
        "## Agreement",
        "",
        f"- Raw agreement: {metrics['agreement']['raw_agreement']:.3f}",
        f"- Quadratic weighted Cohen's kappa: {metrics['agreement']['quadratic_weighted_kappa']:.3f}",
        f"- Adjudicated disagreements: {metrics['coverage']['disagreement_count']}",
        "",
        "## Resolved relevance",
        "",
        "| Label | Count |",
        "| --- | ---: |",
    ]
    for label, count in metrics["resolved_label_counts"].items():
        lines.append(f"| {label} | {count} |")
    proxy = metrics["same_label_proxy"]
    lines.extend([
        "",
        "## Same-label proxy",
        "",
        f"Of {proxy['pair_count']} same-label Gold-proxy pairs, {proxy['useful_count']} were resolved as relevant or partially relevant "
        f"(useful precision {proxy['useful_precision']:.3f}).",
        "",
        "## By retrieval condition",
        "",
        "| Condition | Pairs | Useful rate | Misleading rate |",
        "| --- | ---: | ---: | ---: |",
    ])
    for condition, row in metrics["by_condition"].items():
        lines.append(f"| {condition} | {row['pair_count']} | {row['useful_rate']:.3f} | {row['misleading_rate']:.3f} |")
    lines.extend([
        "",
        "## Natural retrieval and saved Help/Harm outcomes",
        "",
        "| Model | Outcome | Queries | Useful context rate | Misleading context rate |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for model, outcomes in metrics["natural_relevance_by_model_outcome"].items():
        for outcome, row in outcomes.items():
            lines.append(f"| {model} | {outcome} | {row['query_count']} | {row['mean_useful_context_rate']:.3f} | {row['mean_misleading_context_rate']:.3f} |")
    lines.extend([
        "",
        "These 32-scenario outcome groups are descriptive. Several Help/Harm cells contain only one to five queries, so they do not support a causal or significance claim.",
        "",
        "## Selective gate behavior on clean queries",
        "",
        "| Model | Gate | Natural Top-3 group | Queries | RAG invocation rate |",
        "| --- | --- | --- | ---: | ---: |",
    ])
    for model, item in metrics["selective_gate_by_natural_relevance"].items():
        for group, row in item["groups"].items():
            lines.append(f"| {model} | {item['gate']} | {group} | {row['query_count']} | {row['rag_invocation_rate']:.3f} |")
    lines.extend([
        "",
        "Neither gate was trained on C1-A labels. Lower invocation on queries whose Natural Top-3 contains a judged misleading case is therefore a post-hoc descriptive alignment, not evidence that the gate learned semantic relevance.",
        "",
        "## Interpretation",
        "",
        "The audit tests whether the benchmark's deterministic same-label proxy corresponds to judged diagnostic usefulness and whether natural retrieval quality differs across saved RAG Help/Harm outcomes. Because all judgments are model-generated, the results support automated error analysis only; a small human calibration subset remains the strongest follow-up.",
        "",
    ])
    return "\n".join(lines)
