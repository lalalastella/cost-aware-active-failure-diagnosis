"""Dataset and experiment-boundary validation."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from .actions import ACTION_CATALOG
from .models import IncidentRecord, ROOT_CAUSES, incident_to_public_dict


@dataclass(frozen=True)
class ValidationReport:
    incident_count: int
    scenario_count: int
    label_counts: dict[str, int]
    variant_counts: dict[str, int]


def _walk_keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | set().union(*(_walk_keys(item) for item in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_walk_keys(item) for item in value), set())
    return set()


def validate_dataset(
    records: list[IncidentRecord],
    split_ids: dict[str, set[str]] | None = None,
) -> ValidationReport:
    if not records:
        raise ValueError("dataset must not be empty")
    ids = [item.incident_id for item in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate incident IDs detected")
    if any(not re.fullmatch(r"incident_\d{3}_v\d{2,}", incident_id) for incident_id in ids):
        raise ValueError("incident IDs must be opaque")

    label_counts = Counter(item.root_cause.value for item in records)
    if set(label_counts) != {label.value for label in ROOT_CAUSES}:
        raise ValueError("dataset does not cover all root-cause labels")
    if max(label_counts.values()) - min(label_counts.values()) > 1:
        raise ValueError("root-cause labels are not balanced")

    scenario_labels: dict[str, str] = {}
    action_catalog = set(ACTION_CATALOG)
    variant_by_scenario: dict[str, set[int]] = defaultdict(set)
    for record in records:
        incident = record.incident
        if not re.fullmatch(r"scenario_\d{3}", incident.base_scenario_id):
            raise ValueError("base scenario IDs must be opaque")
        previous = scenario_labels.setdefault(record.base_scenario_id, record.root_cause.value)
        if previous != record.root_cause.value:
            raise ValueError("one base scenario cannot have multiple labels")
        variant_by_scenario[record.base_scenario_id].add(record.variant_metadata.variant_index)

        action_names = {action.action_name for action in incident.available_actions}
        if action_names != action_catalog:
            raise ValueError(f"non-uniform action catalog in {record.incident_id}")
        if action_names != set(record.oracle.action_outcomes):
            raise ValueError(f"invalid outcomes for {record.incident_id}")

        public = incident_to_public_dict(incident)
        forbidden = {"root_cause", "action_outcomes", "outcome_code", "variant_metadata"}
        leaked_keys = forbidden & _walk_keys(public)
        if leaked_keys:
            raise ValueError(f"oracle keys in public data: {sorted(leaked_keys)}")
        public_text = json.dumps(public, sort_keys=True).lower()
        if record.root_cause.value in public_text:
            raise ValueError(f"verbatim label leakage in {record.incident_id}")
        if record.oracle.source_scenario_id.lower() in public_text:
            raise ValueError(f"source scenario ID leakage in {record.incident_id}")

    variant_support = {len(values) for values in variant_by_scenario.values()}
    if len(variant_support) != 1:
        raise ValueError("scenarios have unequal variant counts")

    if split_ids is not None:
        names = list(split_ids)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                overlap = split_ids[left] & split_ids[right]
                if overlap:
                    raise ValueError(f"scenario leakage between {left} and {right}: {overlap}")
        assigned = set().union(*split_ids.values())
        observed = {item.base_scenario_id for item in records}
        if assigned != observed:
            raise ValueError("split assignments do not cover the dataset scenarios")
        for split_name, scenario_ids in split_ids.items():
            present = {scenario_labels[scenario_id] for scenario_id in scenario_ids}
            expected = {cause.value for cause in ROOT_CAUSES}
            if present != expected:
                missing = sorted(expected - present)
                raise ValueError(f"{split_name} is missing labels: {missing}")

    return ValidationReport(
        incident_count=len(records),
        scenario_count=len({item.base_scenario_id for item in records}),
        label_counts=dict(sorted(label_counts.items())),
        variant_counts=dict(
            sorted(Counter(item.variant_metadata.variant_type for item in records).items())
        ),
    )

