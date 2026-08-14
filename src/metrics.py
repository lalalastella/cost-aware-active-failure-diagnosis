"""Dependency-free classification, retrieval, and active-diagnosis metrics."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import mean
from typing import Iterable, Sequence

from .models import DiagnosisResult, IncidentRecord, ROOT_CAUSES, RetrievedCase
from .simulator import EpisodeResult


LABELS: tuple[str, ...] = tuple(cause.value for cause in ROOT_CAUSES)


def confusion_matrix(
    truth: Sequence[str],
    predicted: Sequence[str],
    labels: Sequence[str] = LABELS,
) -> list[list[int]]:
    if len(truth) != len(predicted):
        raise ValueError("truth and predicted lengths differ")
    positions = {label: index for index, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for expected, actual in zip(truth, predicted):
        matrix[positions[expected]][positions[actual]] += 1
    return matrix


def classification_metrics(
    records: Sequence[IncidentRecord],
    results: Sequence[DiagnosisResult],
) -> dict:
    if len(records) != len(results):
        raise ValueError("records and results lengths differ")
    if not records:
        raise ValueError("classification metrics need at least one record")
    truth = [record.root_cause.value for record in records]
    predicted = [result.predicted_label for result in results]
    per_label: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    precision_values: list[float] = []
    recall_values: list[float] = []
    for label in LABELS:
        tp = sum(a == label and b == label for a, b in zip(truth, predicted))
        fp = sum(a != label and b == label for a, b in zip(truth, predicted))
        fn = sum(a == label and b != label for a, b in zip(truth, predicted))
        support = sum(a == label for a in truth)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    top_three = mean(
        record.root_cause.value in {label for label, _ in result.ranked_causes[:3]}
        for record, result in zip(records, results)
    )
    brier = mean(
        sum(
            (result.probabilities[label] - float(record.root_cause.value == label)) ** 2
            for label in LABELS
        )
        for record, result in zip(records, results)
    )
    log_loss = -mean(
        math.log(max(result.probabilities[record.root_cause.value], 1e-15))
        for record, result in zip(records, results)
    )

    grouped_probabilities: dict[str, list[dict[str, float]]] = defaultdict(list)
    grouped_truth: dict[str, str] = {}
    for record, result in zip(records, results):
        grouped_probabilities[record.base_scenario_id].append(result.probabilities)
        grouped_truth[record.base_scenario_id] = record.root_cause.value
    scenario_correct = []
    for scenario_id, values in grouped_probabilities.items():
        averaged = {
            label: mean(probabilities[label] for probabilities in values)
            for label in LABELS
        }
        scenario_correct.append(max(averaged, key=averaged.get) == grouped_truth[scenario_id])

    return {
        "sample_count": len(records),
        "scenario_count": len(grouped_probabilities),
        "accuracy": mean(a == b for a, b in zip(truth, predicted)),
        "scenario_accuracy": mean(scenario_correct),
        "macro_precision": mean(precision_values),
        "macro_recall": mean(recall_values),
        "macro_f1": mean(f1_values),
        "top_3_recall": top_three,
        "brier_score": brier,
        "log_loss": log_loss,
        "per_label": per_label,
        "labels": list(LABELS),
        "confusion_matrix": confusion_matrix(truth, predicted),
    }


def retrieval_metrics(
    query_records: Sequence[IncidentRecord],
    retrieved: Sequence[Sequence[RetrievedCase]],
    relevant_scenarios_by_label: dict[str, set[str]],
    k: int,
) -> dict[str, float | int]:
    if len(query_records) != len(retrieved):
        raise ValueError("query and retrieval result lengths differ")
    if k < 1:
        raise ValueError("k must be positive")
    precisions: list[float] = []
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    for record, cases in zip(query_records, retrieved):
        relevant = relevant_scenarios_by_label[record.root_cause.value]
        top = list(cases[:k])
        hits = [case.base_scenario_id in relevant for case in top]
        precisions.append(sum(hits) / k)
        recalls.append(sum(hits) / len(relevant) if relevant else 0.0)
        rank = next((index for index, hit in enumerate(hits, start=1) if hit), None)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
    return {
        "query_count": len(query_records),
        "k": k,
        "precision_at_k": mean(precisions),
        "recall_at_k": mean(recalls),
        "mean_reciprocal_rank": mean(reciprocal_ranks),
    }


def aggregate_fold_metrics(fold_metrics: Iterable[dict]) -> dict[str, dict[str, float]]:
    values = list(fold_metrics)
    keys = ("accuracy", "scenario_accuracy", "macro_f1", "top_3_recall", "brier_score", "log_loss")
    output: dict[str, dict[str, float]] = {}
    for key in keys:
        observations = [float(item[key]) for item in values]
        average = mean(observations)
        variance = (
            sum((value - average) ** 2 for value in observations) / (len(observations) - 1)
            if len(observations) > 1
            else 0.0
        )
        output[key] = {"mean": average, "std": math.sqrt(variance)}
    return output


def label_support(records: Sequence[IncidentRecord]) -> dict[str, int]:
    return dict(sorted(Counter(record.root_cause.value for record in records).items()))


def active_diagnosis_metrics(
    episodes: Sequence[EpisodeResult],
    action_budgets: Sequence[int] = (1, 2, 3, 4),
    cost_budgets: Sequence[int] = (2, 4, 6, 8),
) -> dict:
    if not episodes:
        raise ValueError("active diagnosis metrics need at least one episode")
    initial_correct = [episode.initial_diagnosis.predicted_label == episode.true_label for episode in episodes]
    final_correct = [episode.correct for episode in episodes]
    initially_wrong = [index for index, correct in enumerate(initial_correct) if not correct]
    corrected = sum(final_correct[index] for index in initially_wrong)
    return {
        "episode_count": len(episodes),
        "initial_accuracy": mean(initial_correct),
        "final_accuracy": mean(final_correct),
        "average_actions": mean(episode.action_count for episode in episodes),
        "average_cost": mean(episode.accumulated_cost for episode in episodes),
        "corrected_after_evidence_rate": (
            corrected / len(initially_wrong) if initially_wrong else 0.0
        ),
        "average_entropy_reduction": mean(
            (
                -sum(
                    value * math.log(value)
                    for value in episode.initial_diagnosis.probabilities.values()
                    if value > 0
                )
            )
            - (
                -sum(
                    value * math.log(value)
                    for value in episode.final_diagnosis.probabilities.values()
                    if value > 0
                )
            )
            for episode in episodes
        ),
        "solved_within_action_budget": {
            str(budget): mean(
                episode.correct and episode.action_count <= budget for episode in episodes
            )
            for budget in action_budgets
        },
        "solved_within_cost_budget": {
            str(budget): mean(
                episode.correct and episode.accumulated_cost <= budget for episode in episodes
            )
            for budget in cost_budgets
        },
    }
