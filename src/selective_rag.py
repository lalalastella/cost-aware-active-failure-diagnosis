"""Leakage-controlled selective-RAG gates over saved paired predictions."""

from __future__ import annotations

import hashlib
import math
from statistics import mean
from typing import Any, Callable, Sequence

from .classifiers import LABELS


FEATURE_NAMES = (
    "instruction_confidence",
    "instruction_entropy",
    "top1_similarity",
    "similarity_margin",
    "retrieved_label_agreement",
    "top1_matches_instruction",
)


def validate_grouped_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if len(rows) != 384:
        raise ValueError(f"Expected 384 paired rows, found {len(rows)}")
    incident_ids = [str(row["incident_id"]) for row in rows]
    if len(incident_ids) != len(set(incident_ids)):
        raise ValueError("Duplicate incident IDs in selective-RAG input")
    scenario_folds: dict[str, set[int]] = {}
    for row in rows:
        scenario_folds.setdefault(str(row["base_scenario_id"]), set()).add(int(row["fold"]))
        if len(row.get("retrieved_cases", [])) != 3:
            raise ValueError(f"Missing retrieval features for {row['incident_id']}")
    leaked = [scenario for scenario, folds in scenario_folds.items() if len(folds) != 1]
    if leaked:
        raise ValueError(f"Scenarios cross folds: {leaked}")
    if len(scenario_folds) != 32 or {int(row["fold"]) for row in rows} != {0, 1, 2, 3}:
        raise ValueError("Expected 32 scenarios across four folds")
    return {"status": "validated", "row_count": len(rows), "scenario_count": 32,
            "fold_count": 4, "cross_fold_scenario_leakage_count": 0,
            "feature_names": list(FEATURE_NAMES)}


def gate_features(row: dict[str, Any]) -> list[float]:
    cases = row["retrieved_cases"]
    similarities = [float(case["similarity"]) for case in cases]
    labels = [str(case["label"]) for case in cases]
    agreement = max(labels.count(label) for label in set(labels)) / len(labels)
    return [
        float(row["instruction_confidence"]),
        float(row["instruction_entropy"]),
        similarities[0],
        similarities[0] - similarities[1],
        agreement,
        float(labels[0] == row["instruction_prediction"]),
    ]


def _correct(row: dict[str, Any], use_rag: bool) -> bool:
    prediction = row["rag_prediction"] if use_rag else row["instruction_prediction"]
    return prediction == row["true_label"]


def _select_threshold(
    rows: Sequence[dict[str, Any]], scores: Sequence[float], *, call_when_high: bool
) -> float:
    candidates = sorted(set(scores))
    candidates = [candidates[0] - 1e-12, *candidates, candidates[-1] + 1e-12]
    best = None
    for threshold in candidates:
        decisions = [score >= threshold if call_when_high else score <= threshold for score in scores]
        accuracy = mean(_correct(row, decision) for row, decision in zip(rows, decisions))
        invocation = mean(decisions)
        candidate = (accuracy, -invocation, threshold)
        if best is None or candidate > best:
            best = candidate
    assert best is not None
    return best[2]


def _standardize(values: Sequence[Sequence[float]]) -> tuple[list[list[float]], list[float], list[float]]:
    means = [mean(row[index] for row in values) for index in range(len(FEATURE_NAMES))]
    scales = []
    for index, center in enumerate(means):
        variance = mean((row[index] - center) ** 2 for row in values)
        scales.append(math.sqrt(variance) or 1.0)
    return [
        [(value - means[index]) / scales[index] for index, value in enumerate(row)]
        for row in values
    ], means, scales


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1 / (1 + z)
    z = math.exp(value)
    return z / (1 + z)


def fit_logistic_gate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    raw = [gate_features(row) for row in rows]
    values, means, scales = _standardize(raw)
    targets = [float(_correct(row, True) and not _correct(row, False)) for row in rows]
    positive = sum(targets)
    positive_weight = (len(targets) - positive) / positive if positive else 1.0
    weights = [0.0] * (len(FEATURE_NAMES) + 1)
    for step in range(800):
        gradients = [0.0] * len(weights)
        for features, target in zip(values, targets):
            vector = [1.0, *features]
            prediction = _sigmoid(sum(w * x for w, x in zip(weights, vector)))
            weight = positive_weight if target else 1.0
            for index, value in enumerate(vector):
                gradients[index] += weight * (prediction - target) * value
        rate = 0.08 / math.sqrt(1 + step / 50)
        for index in range(len(weights)):
            penalty = 0.002 * weights[index] if index else 0.0
            weights[index] -= rate * (gradients[index] / len(rows) + penalty)

    def score(row: dict[str, Any]) -> float:
        standardized = [
            (value - means[index]) / scales[index]
            for index, value in enumerate(gate_features(row))
        ]
        return _sigmoid(weights[0] + sum(w * x for w, x in zip(weights[1:], standardized)))

    scores = [score(row) for row in rows]
    threshold = _select_threshold(rows, scores, call_when_high=True)
    return {"weights": weights, "means": means, "scales": scales, "threshold": threshold}


def logistic_score(row: dict[str, Any], model: dict[str, Any]) -> float:
    values = [
        (value - model["means"][index]) / model["scales"][index]
        for index, value in enumerate(gate_features(row))
    ]
    return _sigmoid(model["weights"][0] + sum(w * x for w, x in zip(model["weights"][1:], values)))


def _random_decision(row: dict[str, Any], seed: int) -> bool:
    digest = hashlib.sha256(f"{seed}:{row['model_name']}:{row['incident_id']}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < 0.5


def evaluate_decisions(rows: Sequence[dict[str, Any]], decisions: Sequence[bool]) -> dict[str, Any]:
    predictions = [row["rag_prediction"] if use else row["instruction_prediction"] for row, use in zip(rows, decisions)]
    truth = [row["true_label"] for row in rows]
    f1s = []
    for label in LABELS:
        tp = sum(a == label and b == label for a, b in zip(truth, predictions))
        fp = sum(a != label and b == label for a, b in zip(truth, predictions))
        fn = sum(a == label and b != label for a, b in zip(truth, predictions))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    never_correct = [_correct(row, False) for row in rows]
    selected_correct = [prediction == expected for prediction, expected in zip(predictions, truth)]
    helped = sum(not before and after for before, after in zip(never_correct, selected_correct))
    harmed = sum(before and not after for before, after in zip(never_correct, selected_correct))
    invocation = mean(decisions)
    latency = mean(
        row["instruction_latency_seconds"] + (row["rag_latency_seconds"] if use else 0.0)
        for row, use in zip(rows, decisions)
    )
    return {
        "sample_count": len(rows), "scenario_count": len({row["base_scenario_id"] for row in rows}),
        "accuracy": mean(selected_correct), "macro_f1": mean(f1s),
        "rag_invocation_rate": invocation, "helped": helped, "harmed": harmed,
        "net_benefit": (helped - harmed) / len(rows),
        "mean_sequential_latency_seconds": latency, "mean_model_calls": 1.0 + invocation,
    }


def cross_fitted_gates(rows: Sequence[dict[str, Any]], *, seed: int = 175) -> dict[str, Any]:
    decisions = {name: {} for name in (
        "never", "always", "random", "confidence", "retrieval_quality", "learned", "oracle"
    )}
    fold_parameters = []
    for held_fold in range(4):
        train = [row for row in rows if int(row["fold"]) != held_fold]
        test = [row for row in rows if int(row["fold"]) == held_fold]
        confidence_scores = [float(row["instruction_confidence"]) for row in train]
        confidence_threshold = _select_threshold(train, confidence_scores, call_when_high=False)
        retrieval_scores = [float(row["retrieved_cases"][0]["similarity"]) for row in train]
        retrieval_threshold = _select_threshold(train, retrieval_scores, call_when_high=True)
        learned = fit_logistic_gate(train)
        fold_parameters.append({"fold": held_fold, "confidence_threshold": confidence_threshold,
                                "retrieval_threshold": retrieval_threshold, "learned": learned})
        for row in test:
            key = row["incident_id"]
            decisions["never"][key] = False
            decisions["always"][key] = True
            decisions["random"][key] = _random_decision(row, seed)
            decisions["confidence"][key] = float(row["instruction_confidence"]) <= confidence_threshold
            decisions["retrieval_quality"][key] = float(row["retrieved_cases"][0]["similarity"]) >= retrieval_threshold
            decisions["learned"][key] = logistic_score(row, learned) >= learned["threshold"]
            decisions["oracle"][key] = _correct(row, True) and not _correct(row, False)
    ordered = sorted(rows, key=lambda row: row["incident_id"])
    decision_rows = []
    for row in ordered:
        for name, mapping in decisions.items():
            use_rag = mapping[row["incident_id"]]
            prediction = row["rag_prediction"] if use_rag else row["instruction_prediction"]
            decision_rows.append({"gate": name, "incident_id": row["incident_id"],
                                  "base_scenario_id": row["base_scenario_id"], "fold": row["fold"],
                                  "true_label": row["true_label"], "prediction": prediction,
                                  "correct": prediction == row["true_label"], "use_rag": use_rag})
    return {
        "feature_names": list(FEATURE_NAMES), "fold_parameters": fold_parameters,
        "gates": {
            name: evaluate_decisions(ordered, [mapping[row["incident_id"]] for row in ordered])
            for name, mapping in decisions.items()
        },
        "decision_rows": decision_rows,
    }
