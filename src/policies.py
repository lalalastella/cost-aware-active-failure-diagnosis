"""Action-selection baselines and estimated cost-adjusted information gain."""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter, defaultdict
from typing import Sequence

from .actions import PRIMARY_ACTION_BY_CAUSE
from .models import DiagnosisResult, DiagnosticState, IncidentRecord, ROOT_CAUSES


LABELS = tuple(cause.value for cause in ROOT_CAUSES)


def _entropy(values: dict[str, float]) -> float:
    return -sum(value * math.log(value) for value in values.values() if value > 0)


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 175) -> None:
        self.seed = seed

    def choose_action(self, state: DiagnosticState, diagnosis: DiagnosisResult) -> str | None:
        if not state.affordable_actions:
            return None
        payload = f"{self.seed}:{state.incident.incident_id}:{state.action_count}".encode()
        rng = random.Random(int.from_bytes(hashlib.sha256(payload).digest()[:8], "big"))
        return rng.choice(state.affordable_actions).action_name


class FixedOrderPolicy:
    name = "fixed_order"

    def __init__(self, order: Sequence[str] | None = None) -> None:
        self.order = tuple(
            order
            or (
                "inspect_recent_logs",
                "check_service_health",
                "inspect_resource_usage",
                "validate_credentials",
                "validate_configuration",
                "test_connectivity",
                "inspect_application_state",
                "validate_payload_schema",
                "profile_request",
                "replay_request",
            )
        )

    def choose_action(self, state: DiagnosticState, diagnosis: DiagnosisResult) -> str | None:
        remaining = {action.action_name for action in state.affordable_actions}
        return next((action for action in self.order if action in remaining), None)


class CheapestFirstPolicy:
    name = "cheapest_first"

    def choose_action(self, state: DiagnosticState, diagnosis: DiagnosisResult) -> str | None:
        if not state.affordable_actions:
            return None
        return min(
            state.affordable_actions,
            key=lambda action: (action.cost, action.action_name),
        ).action_name


class RuleBasedPolicy:
    name = "rule_based"

    def choose_action(self, state: DiagnosticState, diagnosis: DiagnosisResult) -> str | None:
        remaining = {action.action_name for action in state.affordable_actions}
        preferred = PRIMARY_ACTION_BY_CAUSE[
            next(cause for cause in ROOT_CAUSES if cause.value == diagnosis.predicted_label)
        ]
        if preferred in remaining:
            return preferred
        return min(
            state.affordable_actions,
            key=lambda action: (action.cost, action.action_name),
        ).action_name if state.affordable_actions else None


class ExpectedInformationGainPolicy:
    """Estimate P(outcome_code | action, cause) from training scenarios only."""

    name = "cost_adjusted_expected_information_gain"

    def __init__(self, cost_aware: bool = True, smoothing: float = 0.5) -> None:
        self.cost_aware = cost_aware
        self.smoothing = smoothing
        self.likelihoods: dict[str, dict[str, dict[str, float]]] = {}

    def fit(self, records: Sequence[IncidentRecord]) -> "ExpectedInformationGainPolicy":
        # One clean record per scenario avoids multiplying evidence by variant count.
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
            self.likelihoods[action] = {}
            for label in LABELS:
                label_counts = counts[action][label]
                denominator = sum(label_counts.values()) + self.smoothing * len(codes)
                self.likelihoods[action][label] = {
                    code: (label_counts[code] + self.smoothing) / denominator
                    for code in sorted(codes)
                }
        return self

    def action_scores(
        self,
        state: DiagnosticState,
        diagnosis: DiagnosisResult,
    ) -> dict[str, float]:
        if not self.likelihoods:
            raise RuntimeError("fit the information-gain policy before using it")
        prior = diagnosis.probabilities
        prior_entropy = _entropy(prior)
        scores: dict[str, float] = {}
        for action in state.affordable_actions:
            likelihood = self.likelihoods[action.action_name]
            codes = next(iter(likelihood.values())).keys()
            expected_posterior_entropy = 0.0
            for code in codes:
                evidence_probability = sum(
                    prior[label] * likelihood[label][code] for label in LABELS
                )
                posterior = {
                    label: prior[label] * likelihood[label][code] / evidence_probability
                    for label in LABELS
                }
                expected_posterior_entropy += evidence_probability * _entropy(posterior)
            gain = max(0.0, prior_entropy - expected_posterior_entropy)
            scores[action.action_name] = gain / action.cost if self.cost_aware else gain
        return scores

    def choose_action(self, state: DiagnosticState, diagnosis: DiagnosisResult) -> str | None:
        if not state.affordable_actions:
            return None
        scores = self.action_scores(state, diagnosis)
        return max(
            state.affordable_actions,
            key=lambda action: (
                scores[action.action_name],
                -action.cost,
                action.action_name,
            ),
        ).action_name


class InformationGainPolicy(ExpectedInformationGainPolicy):
    name = "expected_information_gain"

    def __init__(self, smoothing: float = 0.5) -> None:
        super().__init__(cost_aware=False, smoothing=smoothing)
