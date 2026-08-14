"""Leakage-safe feature construction and evidence identifiers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from .models import Incident


FeatureMode = Literal["full", "text_only", "structured_only"]


@dataclass(frozen=True)
class EvidenceItem:
    evidence_id: str
    text: str


def _render_mapping(prefix: str, values: dict[str, Any]) -> list[EvidenceItem]:
    return [
        EvidenceItem(f"{prefix}.{key}", f"{prefix}.{key}={json.dumps(value, sort_keys=True)}")
        for key, value in sorted(values.items())
    ]


def evidence_items(incident: Incident, mode: FeatureMode = "full") -> list[EvidenceItem]:
    """Return public evidence only; identifiers and oracle state are never included."""

    items: list[EvidenceItem] = []
    if mode in {"full", "text_only"}:
        items.extend(
            EvidenceItem(f"logs.{index}", line)
            for index, line in enumerate(incident.logs)
            if line
        )
        if incident.error_message:
            items.append(EvidenceItem("error_message", incident.error_message))
        if incident.stack_trace:
            items.append(EvidenceItem("stack_trace", incident.stack_trace))
        items.extend(
            EvidenceItem(f"request_trace.{index}", line)
            for index, line in enumerate(incident.request_trace)
            if line
        )
        items.extend(
            EvidenceItem(f"observations.{index}", line)
            for index, line in enumerate(incident.observations)
            if line
        )
    if mode in {"full", "structured_only"}:
        if incident.http_status is not None:
            items.append(EvidenceItem("http_status", f"http_status={incident.http_status}"))
        items.extend(_render_mapping("configuration", incident.configuration))
        items.extend(_render_mapping("resource_usage", incident.resource_usage))
        items.extend(_render_mapping("service_health", incident.service_health))
    return items


def incident_to_text(
    incident: Incident,
    mode: FeatureMode = "full",
    max_chars: int | None = None,
) -> str:
    """Build a deterministic model input with no IDs, labels, or future outcomes."""

    sections = [f"[{item.evidence_id}] {item.text}" for item in evidence_items(incident, mode)]
    actions = sorted(incident.available_actions, key=lambda item: item.action_name)
    sections.extend(
        f"[available_action] {action.action_name} cost={action.cost}"
        for action in actions
    )
    rendered = "\n".join(sections)
    if max_chars is not None:
        if max_chars < 1:
            raise ValueError("max_chars must be positive")
        rendered = rendered[:max_chars]
    return rendered


def visible_evidence_lookup(incident: Incident) -> dict[str, str]:
    return {item.evidence_id: item.text for item in evidence_items(incident)}

