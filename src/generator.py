"""Seeded generation of realistic variations from curated base scenarios."""

from __future__ import annotations

import copy
import random
import re
from typing import Any

from .models import BaseScenario, DiagnosticAction, Incident


LOG_SUBSTITUTIONS = (
    ("failed", "did not succeed"),
    ("rejected", "declined"),
    ("request", "operation"),
    ("response", "reply"),
    ("timeout", "deadline"),
    ("healthy", "available"),
    ("error", "failure"),
    ("worker", "processor"),
)

EXTRA_WARNINGS = (
    "Telemetry export was delayed briefly.",
    "A routine health probe retried once.",
    "Log rotation completed during the previous hour.",
    "A non-critical metrics label was missing.",
    "The tracing sampler reduced its collection rate.",
)

MISSING_FIELDS = (
    "stack_trace",
    "http_status",
    "configuration",
    "resource_usage",
    "service_health",
)


def _jitter_numbers(value: Any, rng: random.Random) -> Any:
    if isinstance(value, dict):
        return {key: _jitter_numbers(item, rng) for key, item in value.items()}
    if isinstance(value, list):
        return [_jitter_numbers(item, rng) for item in value]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if value == 0:
        return value
    delta = rng.uniform(-0.08, 0.08)
    changed = value * (1 + delta)
    return max(1, int(round(changed))) if isinstance(value, int) else round(changed, 3)


def _paraphrase(text: str | None, rng: random.Random) -> str | None:
    if text is None:
        return None
    candidates = list(LOG_SUBSTITUTIONS)
    rng.shuffle(candidates)
    result = text
    for old, new in candidates[: 1 + rng.randrange(2)]:
        result = re.sub(rf"\b{re.escape(old)}\b", new, result, flags=re.IGNORECASE)
    return result


def generate_incident(
    scenario: BaseScenario,
    variant_index: int,
    rng: random.Random,
) -> Incident:
    evidence = copy.deepcopy(scenario.initial_evidence)
    evidence["configuration"] = _jitter_numbers(evidence.get("configuration", {}), rng)
    evidence["resource_usage"] = _jitter_numbers(evidence.get("resource_usage", {}), rng)
    logs = [_paraphrase(item, rng) or "" for item in evidence.get("logs", [])]
    if len(logs) > 1 and rng.random() < 0.5:
        rng.shuffle(logs)

    irrelevant = list(scenario.irrelevant_evidence)
    if rng.random() < 0.75:
        irrelevant.append(rng.choice(EXTRA_WARNINGS))

    missing_field = MISSING_FIELDS[(variant_index // 2) % len(MISSING_FIELDS)]
    if variant_index % 2 == 0:
        evidence[missing_field] = {} if missing_field in {
            "configuration", "resource_usage", "service_health"
        } else None

    actions = [
        DiagnosticAction(
            action_name=action.action_name,
            cost=action.cost,
            observation_if_executed=action.observation_if_executed,
        )
        for action in scenario.actions
    ]
    rng.shuffle(actions)
    outcomes = {
        action.action_name: _paraphrase(action.observation_if_executed, rng) or ""
        for action in actions
    }

    return Incident(
        incident_id=f"{scenario.base_scenario_id}__v{variant_index:02d}",
        base_scenario_id=scenario.base_scenario_id,
        root_cause=scenario.root_cause,
        logs=logs,
        error_message=_paraphrase(evidence.get("error_message"), rng),
        stack_trace=evidence.get("stack_trace"),
        http_status=evidence.get("http_status"),
        configuration=evidence.get("configuration", {}),
        resource_usage=evidence.get("resource_usage", {}),
        service_health=evidence.get("service_health", {}),
        available_actions=actions,
        action_outcomes=outcomes,
        irrelevant_evidence=irrelevant,
    )


def generate_dataset(
    scenarios: list[BaseScenario],
    variants_per_scenario: int = 12,
    seed: int = 175,
) -> list[Incident]:
    if variants_per_scenario < 1:
        raise ValueError("variants_per_scenario must be positive")
    rng = random.Random(seed)
    incidents = [
        generate_incident(scenario, index, rng)
        for scenario in sorted(scenarios, key=lambda item: item.base_scenario_id)
        for index in range(variants_per_scenario)
    ]
    rng.shuffle(incidents)
    return incidents
