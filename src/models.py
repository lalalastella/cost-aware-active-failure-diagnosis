"""Core data contracts for incidents, scenarios, and diagnostic execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RootCause(str, Enum):
    AUTHENTICATION_AUTHORIZATION = "authentication_authorization"
    CONFIGURATION_ERROR = "configuration_error"
    NETWORK_COMMUNICATION = "network_communication"
    EXTERNAL_DEPENDENCY_FAILURE = "external_dependency_failure"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    TIMEOUT_PERFORMANCE_DEGRADATION = "timeout_performance_degradation"
    INCONSISTENT_SYSTEM_STATE = "inconsistent_system_state"
    DATA_SCHEMA_MISMATCH = "data_schema_mismatch"


@dataclass(frozen=True)
class DiagnosticAction:
    action_name: str
    cost: int
    observation_if_executed: str

    def __post_init__(self) -> None:
        if not self.action_name:
            raise ValueError("action_name must not be empty")
        if not 1 <= self.cost <= 5:
            raise ValueError("cost must be an integer from 1 to 5")
        if not self.observation_if_executed:
            raise ValueError("observation_if_executed must not be empty")


@dataclass
class Incident:
    incident_id: str
    base_scenario_id: str
    root_cause: RootCause
    logs: list[str]
    error_message: str | None
    stack_trace: str | None
    http_status: int | None
    configuration: dict[str, Any]
    resource_usage: dict[str, Any]
    service_health: dict[str, Any]
    available_actions: list[DiagnosticAction]
    action_outcomes: dict[str, str]
    irrelevant_evidence: list[str]
    observations: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.incident_id or not self.base_scenario_id:
            raise ValueError("incident_id and base_scenario_id are required")
        if self.http_status is not None and not 100 <= self.http_status <= 599:
            raise ValueError("http_status must be between 100 and 599")
        action_names = [action.action_name for action in self.available_actions]
        if len(action_names) != len(set(action_names)):
            raise ValueError("available action names must be unique")
        missing = set(action_names) - set(self.action_outcomes)
        if missing:
            raise ValueError(f"missing action outcomes: {sorted(missing)}")


@dataclass(frozen=True)
class BaseScenario:
    base_scenario_id: str
    title: str
    root_cause: RootCause
    initial_evidence: dict[str, Any]
    irrelevant_evidence: tuple[str, ...]
    actions: tuple[DiagnosticAction, ...]
    most_informative_action: str

    def __post_init__(self) -> None:
        if not self.base_scenario_id or not self.title:
            raise ValueError("scenario id and title are required")
        if not 3 <= len(self.actions) <= 5:
            raise ValueError("each scenario must define 3 to 5 actions")
        names = [action.action_name for action in self.actions]
        if len(names) != len(set(names)):
            raise ValueError("scenario action names must be unique")
        if self.most_informative_action not in names:
            raise ValueError("most_informative_action must name a scenario action")


@dataclass
class DiagnosticState:
    incident: Incident
    action_count: int = 0
    accumulated_cost: int = 0
    executed_actions: list[str] = field(default_factory=list)


def action_to_dict(action: DiagnosticAction) -> dict[str, Any]:
    return {
        "action_name": action.action_name,
        "cost": action.cost,
        "observation_if_executed": action.observation_if_executed,
    }


def incident_to_dict(incident: Incident) -> dict[str, Any]:
    return {
        "incident_id": incident.incident_id,
        "base_scenario_id": incident.base_scenario_id,
        "root_cause": incident.root_cause.value,
        "logs": incident.logs,
        "error_message": incident.error_message,
        "stack_trace": incident.stack_trace,
        "http_status": incident.http_status,
        "configuration": incident.configuration,
        "resource_usage": incident.resource_usage,
        "service_health": incident.service_health,
        "available_actions": [action_to_dict(action) for action in incident.available_actions],
        "action_outcomes": incident.action_outcomes,
        "irrelevant_evidence": incident.irrelevant_evidence,
        "observations": incident.observations,
    }


def incident_from_dict(data: dict[str, Any]) -> Incident:
    return Incident(
        incident_id=data["incident_id"],
        base_scenario_id=data["base_scenario_id"],
        root_cause=RootCause(data["root_cause"]),
        logs=list(data.get("logs", [])),
        error_message=data.get("error_message"),
        stack_trace=data.get("stack_trace"),
        http_status=data.get("http_status"),
        configuration=dict(data.get("configuration", {})),
        resource_usage=dict(data.get("resource_usage", {})),
        service_health=dict(data.get("service_health", {})),
        available_actions=[
            DiagnosticAction(
                action_name=action["action_name"],
                cost=action["cost"],
                observation_if_executed=action["observation_if_executed"],
            )
            for action in data["available_actions"]
        ],
        action_outcomes=dict(data["action_outcomes"]),
        irrelevant_evidence=list(data.get("irrelevant_evidence", [])),
        observations=list(data.get("observations", [])),
    )
