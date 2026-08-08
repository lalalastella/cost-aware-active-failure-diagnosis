"""Deterministic simulator for executing actions defined by an incident."""

from __future__ import annotations

from .models import DiagnosticState


class InvalidDiagnosticAction(ValueError):
    """Raised when an action is unknown or has already been executed."""


def execute_action(state: DiagnosticState, action_name: str) -> str:
    actions = {action.action_name: action for action in state.incident.available_actions}
    if action_name not in actions:
        raise InvalidDiagnosticAction(f"action is not available: {action_name}")
    if action_name in state.executed_actions:
        raise InvalidDiagnosticAction(f"action was already executed: {action_name}")

    action = actions[action_name]
    observation = state.incident.action_outcomes[action_name]
    state.incident.observations.append(observation)
    state.executed_actions.append(action_name)
    state.action_count += 1
    state.accumulated_cost += action.cost
    return observation

