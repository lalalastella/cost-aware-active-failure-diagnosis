"""Budget-aware deterministic diagnostic simulator and auditable episodes."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Protocol, Sequence

from .models import DiagnosisResult, DiagnosticState, IncidentRecord


class InvalidDiagnosticAction(ValueError):
    """Raised when an action is unknown, repeated, or outside the budget."""


class DiagnosticClassifier(Protocol):
    def predict_one(self, incident) -> DiagnosisResult: ...


class DiagnosticPolicy(Protocol):
    name: str

    def choose_action(
        self,
        state: DiagnosticState,
        diagnosis: DiagnosisResult,
    ) -> str | None: ...


class DiagnosticBeliefUpdater(Protocol):
    def update(
        self,
        prior: DiagnosisResult,
        action_name: str,
        outcome_code: str,
    ) -> DiagnosisResult: ...


@dataclass(frozen=True)
class DiagnosticStep:
    step_index: int
    diagnosis_before: DiagnosisResult
    selected_action: str
    action_cost: int
    observation: str
    outcome_code: str
    diagnosis_after: DiagnosisResult
    entropy_before: float
    entropy_after: float
    accumulated_cost: int


@dataclass(frozen=True)
class EpisodeResult:
    incident_id: str
    base_scenario_id: str
    true_label: str
    policy_name: str
    initial_diagnosis: DiagnosisResult
    final_diagnosis: DiagnosisResult
    steps: tuple[DiagnosticStep, ...]
    action_count: int
    accumulated_cost: int
    correct: bool
    termination_reason: str


def entropy(probabilities: dict[str, float]) -> float:
    return -sum(value * math.log(value) for value in probabilities.values() if value > 0)


def make_state(
    record: IncidentRecord,
    max_actions: int | None = None,
    max_cost: int | None = None,
) -> DiagnosticState:
    cloned = record.clone()
    return DiagnosticState(
        incident=cloned.incident,
        oracle=cloned.oracle,
        max_actions=max_actions,
        max_cost=max_cost,
    )


def execute_action(state: DiagnosticState, action_name: str) -> str:
    if state.done:
        raise InvalidDiagnosticAction("diagnostic episode has already terminated")
    actions = {action.action_name: action for action in state.remaining_actions}
    if action_name not in actions:
        if action_name in state.executed_actions:
            raise InvalidDiagnosticAction(f"action was already executed: {action_name}")
        raise InvalidDiagnosticAction(f"action is not available: {action_name}")

    action = actions[action_name]
    if state.max_actions is not None and state.action_count + 1 > state.max_actions:
        raise InvalidDiagnosticAction("action budget would be exceeded")
    if state.max_cost is not None and state.accumulated_cost + action.cost > state.max_cost:
        raise InvalidDiagnosticAction("cost budget would be exceeded")

    outcome = state.oracle.action_outcomes[action_name]
    state.incident.observations.append(outcome.observation)
    state.executed_actions.append(action_name)
    state.action_count += 1
    state.accumulated_cost += action.cost
    if not state.remaining_actions:
        state.done = True
        state.termination_reason = "actions_exhausted"
    return outcome.observation


def _affordable_actions(state: DiagnosticState) -> list[str]:
    return [action.action_name for action in state.affordable_actions]


def run_episode(
    record: IncidentRecord,
    classifier: DiagnosticClassifier,
    policy: DiagnosticPolicy,
    confidence_threshold: float = 0.8,
    max_actions: int = 4,
    max_cost: int = 8,
    min_actions: int = 0,
    belief_updater: DiagnosticBeliefUpdater | None = None,
) -> EpisodeResult:
    state = make_state(record, max_actions=max_actions, max_cost=max_cost)
    initial = classifier.predict_one(state.incident)
    current = initial
    steps: list[DiagnosticStep] = []
    termination = "unknown"
    while True:
        if state.action_count >= min_actions and current.confidence >= confidence_threshold:
            termination = "confidence_threshold"
            break
        affordable = _affordable_actions(state)
        if not affordable:
            termination = "budget_exhausted" if state.remaining_actions else "actions_exhausted"
            break
        selected = policy.choose_action(state, current)
        if selected is None:
            termination = "policy_stopped"
            break
        if selected not in affordable:
            raise InvalidDiagnosticAction(
                f"policy {policy.name} selected unaffordable action: {selected}"
            )
        action = next(item for item in state.remaining_actions if item.action_name == selected)
        before = current
        observation = execute_action(state, selected)
        outcome_code = state.oracle.action_outcomes[selected].outcome_code
        current = (
            belief_updater.update(before, selected, outcome_code)
            if belief_updater is not None
            else classifier.predict_one(state.incident)
        )
        steps.append(
            DiagnosticStep(
                step_index=len(steps) + 1,
                diagnosis_before=before,
                selected_action=selected,
                action_cost=action.cost,
                observation=observation,
                outcome_code=outcome_code,
                diagnosis_after=current,
                entropy_before=entropy(before.probabilities),
                entropy_after=entropy(current.probabilities),
                accumulated_cost=state.accumulated_cost,
            )
        )
    state.done = True
    state.termination_reason = termination
    return EpisodeResult(
        incident_id=record.incident_id,
        base_scenario_id=record.base_scenario_id,
        true_label=record.root_cause.value,
        policy_name=policy.name,
        initial_diagnosis=initial,
        final_diagnosis=current,
        steps=tuple(steps),
        action_count=state.action_count,
        accumulated_cost=state.accumulated_cost,
        correct=current.predicted_label == record.root_cause.value,
        termination_reason=termination,
    )


def augment_with_single_observations(
    records: Sequence[IncidentRecord],
) -> list[IncidentRecord]:
    """Add training-only post-action states so classifiers can learn to update."""

    augmented: list[IncidentRecord] = [record.clone() for record in records]
    for record in records:
        for action_name, outcome in record.oracle.action_outcomes.items():
            clone = record.clone()
            clone.incident.incident_id = f"{clone.incident.incident_id}__obs_{action_name}"
            clone.incident.observations.append(outcome.observation)
            augmented.append(clone)
    return augmented
