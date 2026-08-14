"""Typed contracts for public incidents, private labels, and simulator state.

The most important boundary in this module is that :class:`Incident` contains only
information that a diagnostic model is allowed to observe. Ground-truth labels and
future action outcomes live in :class:`SimulatorOracle` and are joined with an
incident only through :class:`IncidentRecord` inside trusted experiment code.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from math import isclose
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


ROOT_CAUSES: tuple[RootCause, ...] = tuple(RootCause)


@dataclass(frozen=True)
class DiagnosticAction:
    """An action visible to a policy before it is executed."""

    action_name: str
    cost: int
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.action_name, str) or not self.action_name.strip():
            raise ValueError("action_name must not be empty")
        if isinstance(self.cost, bool) or not isinstance(self.cost, int) or not 1 <= self.cost <= 5:
            raise ValueError("cost must be an integer from 1 to 5")


@dataclass(frozen=True)
class ActionOutcome:
    """A private simulator result that is revealed only after an action is paid for."""

    outcome_code: str
    observation: str

    def __post_init__(self) -> None:
        if not self.outcome_code.strip():
            raise ValueError("outcome_code must not be empty")
        if not self.observation.strip():
            raise ValueError("observation must not be empty")


@dataclass(frozen=True)
class SimulatorOracle:
    """Hidden state used by evaluation and the deterministic simulator."""

    root_cause: RootCause
    action_outcomes: dict[str, ActionOutcome]
    most_informative_action: str
    source_scenario_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.root_cause, RootCause):
            raise TypeError("root_cause must be a RootCause")
        if self.most_informative_action not in self.action_outcomes:
            raise ValueError("most_informative_action must have an oracle outcome")


@dataclass(frozen=True)
class VariantMetadata:
    """Hidden perturbation annotations used only for robustness reporting."""

    variant_index: int
    variant_type: str
    perturbations: tuple[str, ...] = ()
    missing_fields: tuple[str, ...] = ()


@dataclass
class Incident:
    """Publicly observable incident state.

    Identifiers are retained for joins and grouped evaluation but feature builders
    intentionally omit them. They are opaque in generated datasets.
    """

    incident_id: str
    base_scenario_id: str
    logs: list[str]
    error_message: str | None
    stack_trace: str | None
    http_status: int | None
    configuration: dict[str, Any]
    resource_usage: dict[str, Any]
    service_health: dict[str, Any]
    request_trace: list[str]
    available_actions: list[DiagnosticAction]
    observations: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.incident_id or not self.base_scenario_id:
            raise ValueError("incident_id and base_scenario_id are required")
        if self.http_status is not None:
            if isinstance(self.http_status, bool) or not isinstance(self.http_status, int):
                raise TypeError("http_status must be an integer or None")
            if not 100 <= self.http_status <= 599:
                raise ValueError("http_status must be between 100 and 599")
        action_names = [action.action_name for action in self.available_actions]
        if len(action_names) != len(set(action_names)):
            raise ValueError("available action names must be unique")

    def clone(self) -> Incident:
        return copy.deepcopy(self)


@dataclass
class IncidentRecord:
    """Trusted experiment record joining public state to private truth."""

    incident: Incident
    oracle: SimulatorOracle
    variant_metadata: VariantMetadata

    def __post_init__(self) -> None:
        visible_actions = {action.action_name for action in self.incident.available_actions}
        oracle_actions = set(self.oracle.action_outcomes)
        if visible_actions != oracle_actions:
            missing = sorted(visible_actions - oracle_actions)
            extra = sorted(oracle_actions - visible_actions)
            raise ValueError(f"oracle/action mismatch; missing={missing}, extra={extra}")

    @property
    def root_cause(self) -> RootCause:
        return self.oracle.root_cause

    @property
    def incident_id(self) -> str:
        return self.incident.incident_id

    @property
    def base_scenario_id(self) -> str:
        return self.incident.base_scenario_id

    def clone(self) -> IncidentRecord:
        return copy.deepcopy(self)


@dataclass(frozen=True)
class BaseScenario:
    base_scenario_id: str
    title: str
    root_cause: RootCause
    initial_evidence: dict[str, Any]
    irrelevant_evidence: tuple[str, ...]
    actions: tuple[DiagnosticAction, ...]
    action_outcomes: dict[str, ActionOutcome]
    most_informative_action: str
    resolution_summary: str = ""

    def __post_init__(self) -> None:
        if not self.base_scenario_id or not self.title:
            raise ValueError("scenario id and title are required")
        if not 3 <= len(self.actions) <= 5:
            raise ValueError("each source scenario must define 3 to 5 actions")
        names = [action.action_name for action in self.actions]
        if len(names) != len(set(names)):
            raise ValueError("scenario action names must be unique")
        if set(names) != set(self.action_outcomes):
            raise ValueError("source actions and outcomes must match exactly")
        if self.most_informative_action not in names:
            raise ValueError("most_informative_action must name a scenario action")


@dataclass
class DiagnosticState:
    incident: Incident
    oracle: SimulatorOracle
    action_count: int = 0
    accumulated_cost: int = 0
    executed_actions: list[str] = field(default_factory=list)
    max_actions: int | None = None
    max_cost: int | None = None
    done: bool = False
    termination_reason: str | None = None

    @property
    def remaining_actions(self) -> list[DiagnosticAction]:
        executed = set(self.executed_actions)
        return [action for action in self.incident.available_actions if action.action_name not in executed]

    @property
    def affordable_actions(self) -> list[DiagnosticAction]:
        if self.max_actions is not None and self.action_count >= self.max_actions:
            return []
        return [
            action
            for action in self.remaining_actions
            if self.max_cost is None or self.accumulated_cost + action.cost <= self.max_cost
        ]


@dataclass(frozen=True)
class DiagnosisResult:
    """Common ranked classification output used by every model."""

    probabilities: dict[str, float]
    supporting_evidence: tuple[str, ...] = ()
    model_name: str = "unknown"
    error: str | None = None

    def __post_init__(self) -> None:
        expected = {cause.value for cause in ROOT_CAUSES}
        if set(self.probabilities) != expected:
            raise ValueError("probabilities must contain every root-cause label exactly once")
        if any(not 0.0 <= value <= 1.0 for value in self.probabilities.values()):
            raise ValueError("probabilities must be between zero and one")
        if not isclose(sum(self.probabilities.values()), 1.0, abs_tol=1e-6):
            raise ValueError("probabilities must sum to one")

    @property
    def ranked_causes(self) -> tuple[tuple[str, float], ...]:
        return tuple(sorted(self.probabilities.items(), key=lambda item: (-item[1], item[0])))

    @property
    def predicted_label(self) -> str:
        return self.ranked_causes[0][0]

    @property
    def confidence(self) -> float:
        return self.ranked_causes[0][1]


@dataclass(frozen=True)
class RetrievedCase:
    incident_id: str
    base_scenario_id: str
    root_cause: str
    similarity: float
    useful_action: str
    key_observation: str


def action_to_public_dict(action: DiagnosticAction) -> dict[str, Any]:
    return {
        "action_name": action.action_name,
        "cost": action.cost,
        "description": action.description,
    }


def incident_to_public_dict(incident: Incident) -> dict[str, Any]:
    """Serialize only fields that may be visible to a model or policy."""

    return {
        "incident_id": incident.incident_id,
        "base_scenario_id": incident.base_scenario_id,
        "logs": list(incident.logs),
        "error_message": incident.error_message,
        "stack_trace": incident.stack_trace,
        "http_status": incident.http_status,
        "configuration": copy.deepcopy(incident.configuration),
        "resource_usage": copy.deepcopy(incident.resource_usage),
        "service_health": copy.deepcopy(incident.service_health),
        "request_trace": list(incident.request_trace),
        "available_actions": [action_to_public_dict(action) for action in incident.available_actions],
        "observations": list(incident.observations),
    }


def incident_to_dict(incident: Incident) -> dict[str, Any]:
    """Backward-compatible alias for the safe public serializer."""

    return incident_to_public_dict(incident)


def label_to_dict(record: IncidentRecord) -> dict[str, str]:
    return {"incident_id": record.incident_id, "root_cause": record.root_cause.value}


def oracle_to_dict(record: IncidentRecord) -> dict[str, Any]:
    return {
        "incident_id": record.incident_id,
        "source_scenario_id": record.oracle.source_scenario_id,
        "most_informative_action": record.oracle.most_informative_action,
        "action_outcomes": {
            name: {
                "outcome_code": outcome.outcome_code,
                "observation": outcome.observation,
            }
            for name, outcome in record.oracle.action_outcomes.items()
        },
        "variant_metadata": {
            "variant_index": record.variant_metadata.variant_index,
            "variant_type": record.variant_metadata.variant_type,
            "perturbations": list(record.variant_metadata.perturbations),
            "missing_fields": list(record.variant_metadata.missing_fields),
        },
    }


def incident_from_public_dict(data: dict[str, Any]) -> Incident:
    forbidden = {"root_cause", "action_outcomes", "most_informative_action"} & set(data)
    if forbidden:
        raise ValueError(f"oracle fields found in public incident: {sorted(forbidden)}")
    return Incident(
        incident_id=data["incident_id"],
        base_scenario_id=data["base_scenario_id"],
        logs=list(data.get("logs", [])),
        error_message=data.get("error_message"),
        stack_trace=data.get("stack_trace"),
        http_status=data.get("http_status"),
        configuration=dict(data.get("configuration", {})),
        resource_usage=dict(data.get("resource_usage", {})),
        service_health=dict(data.get("service_health", {})),
        request_trace=list(data.get("request_trace", [])),
        available_actions=[
            DiagnosticAction(
                action_name=action["action_name"],
                cost=action["cost"],
                description=action.get("description", ""),
            )
            for action in data["available_actions"]
        ],
        observations=list(data.get("observations", [])),
    )


def record_from_dicts(
    public_data: dict[str, Any],
    oracle_data: dict[str, Any],
    label_data: dict[str, Any],
) -> IncidentRecord:
    incident = incident_from_public_dict(public_data)
    if (
        oracle_data["incident_id"] != incident.incident_id
        or label_data["incident_id"] != incident.incident_id
    ):
        raise ValueError("public/label/oracle incident IDs do not match")
    metadata = oracle_data.get("variant_metadata", {})
    oracle = SimulatorOracle(
        root_cause=RootCause(label_data["root_cause"]),
        action_outcomes={
            name: ActionOutcome(value["outcome_code"], value["observation"])
            for name, value in oracle_data["action_outcomes"].items()
        },
        most_informative_action=oracle_data["most_informative_action"],
        source_scenario_id=oracle_data.get("source_scenario_id", ""),
    )
    return IncidentRecord(
        incident=incident,
        oracle=oracle,
        variant_metadata=VariantMetadata(
            variant_index=metadata.get("variant_index", 0),
            variant_type=metadata.get("variant_type", "unknown"),
            perturbations=tuple(metadata.get("perturbations", [])),
            missing_fields=tuple(metadata.get("missing_fields", [])),
        ),
    )
