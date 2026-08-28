"""Belief updaters for active diagnosis."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

from .classifiers import LABELS
from .models import DiagnosisResult, IncidentRecord


def _normalize(values: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, value) for value in values.values())
    if total <= 0:
        return {label: 1.0 / len(LABELS) for label in LABELS}
    return {label: max(0.0, values.get(label, 0.0)) / total for label in LABELS}


@dataclass
class BayesianOutcomeUpdater:
    """Update a diagnosis with train-only P(outcome code | action, cause)."""

    smoothing: float = 0.5
    likelihood_strength: float = 1.0

    def __post_init__(self) -> None:
        self.likelihoods: dict[str, dict[str, dict[str, float]]] = {}

    def fit(self, records: Sequence[IncidentRecord]) -> "BayesianOutcomeUpdater":
        unique: dict[str, IncidentRecord] = {}
        for record in records:
            current = unique.get(record.base_scenario_id)
            if current is None or record.variant_metadata.variant_type == "clean":
                unique[record.base_scenario_id] = record
        action_codes: dict[str, set[str]] = defaultdict(set)
        counts: dict[str, dict[str, Counter[str]]] = defaultdict(
            lambda: defaultdict(Counter)
        )
        for record in unique.values():
            label = record.root_cause.value
            for action, outcome in record.oracle.action_outcomes.items():
                action_codes[action].add(outcome.outcome_code)
                counts[action][label][outcome.outcome_code] += 1
        self.likelihoods = {}
        for action, codes in action_codes.items():
            ordered_codes = sorted(codes)
            self.likelihoods[action] = {}
            for label in LABELS:
                observed = counts[action][label]
                denominator = sum(observed.values()) + self.smoothing * len(ordered_codes)
                self.likelihoods[action][label] = {
                    code: (observed[code] + self.smoothing) / denominator
                    for code in ordered_codes
                }
        return self

    def update(
        self,
        prior: DiagnosisResult,
        action_name: str,
        outcome_code: str,
    ) -> DiagnosisResult:
        if action_name not in self.likelihoods:
            raise ValueError(f"Unknown fitted action: {action_name}")
        raw = {}
        for label in LABELS:
            likelihood = self.likelihoods[action_name][label].get(outcome_code)
            if likelihood is None:
                raise ValueError(f"Unknown outcome code for {action_name}: {outcome_code}")
            raw[label] = prior.probabilities[label] * likelihood ** self.likelihood_strength
        probabilities = _normalize(raw)
        return DiagnosisResult(
            probabilities=probabilities,
            supporting_evidence=prior.supporting_evidence,
            model_name="bayesian_outcome_updater",
        )


def calibration_loss(
    updater: BayesianOutcomeUpdater,
    classifier,
    records: Sequence[IncidentRecord],
) -> dict[str, float]:
    """Score every validation scenario/action transition without policy selection."""
    clean = [record for record in records if record.variant_metadata.variant_type == "clean"]
    log_losses = []
    briers = []
    entropy_reductions = []
    true_probability_deltas = []
    for record in clean:
        prior = classifier.predict_one(record.incident)
        truth = record.root_cause.value
        prior_entropy = -sum(p * math.log(p) for p in prior.probabilities.values() if p > 0)
        for action, outcome in record.oracle.action_outcomes.items():
            posterior = updater.update(prior, action, outcome.outcome_code)
            probability = max(posterior.probabilities[truth], 1e-12)
            log_losses.append(-math.log(probability))
            briers.append(
                sum(
                    (posterior.probabilities[label] - float(label == truth)) ** 2
                    for label in LABELS
                )
            )
            entropy = -sum(p * math.log(p) for p in posterior.probabilities.values() if p > 0)
            entropy_reductions.append(prior_entropy - entropy)
            true_probability_deltas.append(
                posterior.probabilities[truth] - prior.probabilities[truth]
            )
    count = len(log_losses)
    return {
        "transition_count": count,
        "log_loss": sum(log_losses) / count,
        "brier_score": sum(briers) / count,
        "mean_entropy_reduction": sum(entropy_reductions) / count,
        "mean_true_label_probability_delta": sum(true_probability_deltas) / count,
    }


def select_calibrated_updater(
    train: Sequence[IncidentRecord],
    validation: Sequence[IncidentRecord],
    classifier,
    smoothing_grid: Sequence[float] = (0.25, 0.5, 1.0),
    strength_grid: Sequence[float] = (0.25, 0.5, 0.75, 1.0, 1.5),
) -> tuple[BayesianOutcomeUpdater, dict]:
    candidates = []
    best = None
    for smoothing in smoothing_grid:
        for strength in strength_grid:
            updater = BayesianOutcomeUpdater(smoothing, strength).fit(train)
            metrics = calibration_loss(updater, classifier, validation)
            row = {
                "smoothing": smoothing,
                "likelihood_strength": strength,
                **metrics,
            }
            candidates.append(row)
            key = (metrics["log_loss"], metrics["brier_score"], smoothing, strength)
            if best is None or key < best[0]:
                best = (key, updater, row)
    assert best is not None
    return best[1], {"selection_metric": "validation transition log loss", "selected": best[2], "candidates": candidates}
