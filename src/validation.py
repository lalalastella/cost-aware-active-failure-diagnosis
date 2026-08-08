"""Dataset validation checks used by tests and the generation CLI."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .models import Incident, RootCause


@dataclass(frozen=True)
class ValidationReport:
    incident_count: int
    scenario_count: int
    label_counts: dict[str, int]


def validate_dataset(
    incidents: list[Incident],
    split_ids: dict[str, set[str]] | None = None,
) -> ValidationReport:
    if not incidents:
        raise ValueError("dataset must not be empty")
    ids = [item.incident_id for item in incidents]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate incident IDs detected")

    label_counts = Counter(item.root_cause.value for item in incidents)
    if set(label_counts) != {label.value for label in RootCause}:
        raise ValueError("dataset does not cover all root-cause labels")
    if max(label_counts.values()) - min(label_counts.values()) > 1:
        raise ValueError("root-cause labels are not reasonably balanced")

    for incident in incidents:
        action_names = {action.action_name for action in incident.available_actions}
        if action_names != set(incident.action_outcomes):
            raise ValueError(f"invalid outcomes for {incident.incident_id}")
        visible = " ".join(
            [*incident.logs, incident.error_message or "", incident.stack_trace or ""]
        ).lower()
        if incident.root_cause.value in visible:
            raise ValueError(f"label leakage in {incident.incident_id}")

    if split_ids is not None:
        names = list(split_ids)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                overlap = split_ids[left] & split_ids[right]
                if overlap:
                    raise ValueError(f"scenario leakage between {left} and {right}: {overlap}")
        assigned = set().union(*split_ids.values())
        observed = {item.base_scenario_id for item in incidents}
        if assigned != observed:
            raise ValueError("split assignments do not cover the dataset scenarios")

    return ValidationReport(
        incident_count=len(incidents),
        scenario_count=len({item.base_scenario_id for item in incidents}),
        label_counts=dict(sorted(label_counts.items())),
    )

