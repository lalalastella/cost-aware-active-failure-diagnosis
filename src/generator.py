"""Seeded, paired generation of public incidents and private simulator records."""

from __future__ import annotations

import copy
import hashlib
import random
import re
from typing import Any

from .actions import neutral_observation, standard_actions
from .models import (
    ActionOutcome,
    BaseScenario,
    Incident,
    IncidentRecord,
    SimulatorOracle,
    VariantMetadata,
)


LOG_SUBSTITUTIONS = (
    ("failed", "did not complete successfully"),
    ("rejected", "was declined"),
    ("request", "operation"),
    ("response", "reply"),
    ("timeout", "deadline overrun"),
    ("healthy", "operating normally"),
    ("error", "failure"),
    ("worker", "background processor"),
    ("connection", "transport session"),
    ("unavailable", "not currently available"),
    ("exceeded", "went beyond"),
    ("mismatch", "disagreement"),
    ("invalid", "not accepted"),
    ("retry", "follow-up attempt"),
)

EXTRA_WARNINGS = (
    "Telemetry export was delayed briefly.",
    "A routine health probe retried once.",
    "Log rotation completed during the previous hour.",
    "A non-critical metrics label was missing.",
    "The tracing sampler reduced its collection rate.",
)

VARIANT_PLANS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("clean", (), ()),
    ("paraphrase", ("paraphrase",), ()),
    ("missing_stack_trace", ("missing_evidence",), ("stack_trace",)),
    ("missing_http_status", ("missing_evidence",), ("http_status",)),
    ("missing_configuration", ("missing_evidence",), ("configuration",)),
    ("missing_resource_usage", ("missing_evidence",), ("resource_usage",)),
    ("missing_service_health", ("missing_evidence",), ("service_health",)),
    ("irrelevant_noise", ("irrelevant_noise",), ()),
    ("numeric_jitter", ("numeric_jitter",), ()),
    ("paraphrase_noise", ("paraphrase", "irrelevant_noise"), ()),
    ("multiple_missing", ("missing_evidence",), ("stack_trace", "http_status")),
    (
        "combined_stress",
        ("paraphrase", "irrelevant_noise", "numeric_jitter", "missing_evidence"),
        ("configuration",),
    ),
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
    if isinstance(value, int):
        result = max(1, int(round(changed)))
        if result == value:
            result = value + 1 if delta >= 0 or value == 1 else value - 1
        return result
    result = round(changed, 3)
    return result if result != value else round(value + (0.001 if delta >= 0 else -0.001), 3)


def _paraphrase(text: str | None, rng: random.Random) -> str | None:
    if text is None:
        return None
    candidates = list(LOG_SUBSTITUTIONS)
    rng.shuffle(candidates)
    result = text
    replacements = 0
    for old, new in candidates:
        changed, count = re.subn(rf"\b{re.escape(old)}\b", new, result, flags=re.IGNORECASE)
        if count:
            result = changed
            replacements += count
        if replacements >= 2:
            break
    if result == text:
        result = f"Observed event: {text[0].lower() + text[1:] if text else text}"
    return result


def _record_rng(seed: int, source_scenario_id: str, variant_index: int) -> random.Random:
    payload = f"{seed}:{source_scenario_id}:{variant_index}".encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(payload).digest()[:8], "big"))


def _opaque_scenario_ids(scenarios: list[BaseScenario]) -> dict[str, str]:
    return {
        scenario.base_scenario_id: f"scenario_{index:03d}"
        for index, scenario in enumerate(
            sorted(scenarios, key=lambda item: item.base_scenario_id),
            start=1,
        )
    }


def _default_request_trace(evidence: dict[str, Any]) -> list[str]:
    existing = evidence.get("request_trace")
    if existing:
        return list(existing)
    status = evidence.get("http_status")
    if status is not None:
        return [f"caller -> service -> caller: HTTP {status}"]
    return ["caller -> service: operation did not complete"]


def generate_incident(
    scenario: BaseScenario,
    variant_index: int,
    rng: random.Random,
    opaque_scenario_id: str | None = None,
) -> IncidentRecord:
    if variant_index < 0:
        raise ValueError("variant_index must not be negative")
    variant_type, perturbations, planned_missing_fields = VARIANT_PLANS[
        variant_index % len(VARIANT_PLANS)
    ]
    evidence = copy.deepcopy(scenario.initial_evidence)

    if "numeric_jitter" in perturbations:
        for field in ("configuration", "resource_usage", "service_health"):
            evidence[field] = _jitter_numbers(evidence.get(field, {}), rng)

    logs = list(evidence.get("logs", []))
    error_message = evidence.get("error_message")
    stack_trace = evidence.get("stack_trace")
    request_trace = _default_request_trace(evidence)
    if "paraphrase" in perturbations:
        logs = [_paraphrase(item, rng) or "" for item in logs]
        error_message = _paraphrase(error_message, rng)
        stack_trace = _paraphrase(stack_trace, rng)
        request_trace = [_paraphrase(item, rng) or "" for item in request_trace]
        if len(logs) > 1:
            rng.shuffle(logs)

    if "irrelevant_noise" in perturbations:
        noise = list(scenario.irrelevant_evidence)
        noise.append(rng.choice(EXTRA_WARNINGS))
        rng.shuffle(noise)
        logs.extend(noise)

    missing_fields: list[str] = []
    for planned_field in planned_missing_fields:
        field = planned_field
        if field == "stack_trace" and stack_trace is None:
            field = "error_message"
        elif field == "http_status" and evidence.get("http_status") is None:
            field = "request_trace"
        missing_fields.append(field)
        if field == "stack_trace":
            stack_trace = None
        elif field == "error_message":
            error_message = None
        elif field == "http_status":
            evidence["http_status"] = None
        elif field == "request_trace":
            request_trace = []
        elif field in {"configuration", "resource_usage", "service_health"}:
            evidence[field] = {}

    opaque_id = opaque_scenario_id or scenario.base_scenario_id
    actions = standard_actions()
    rng.shuffle(actions)
    source_outcomes = scenario.action_outcomes
    outcomes: dict[str, ActionOutcome] = {}
    for action in actions:
        if action.action_name in source_outcomes:
            source = source_outcomes[action.action_name]
            observation = source.observation
            if "paraphrase" in perturbations:
                observation = _paraphrase(observation, rng) or observation
            outcomes[action.action_name] = ActionOutcome(source.outcome_code, observation)
        else:
            outcomes[action.action_name] = ActionOutcome(
                "normal",
                neutral_observation(action.action_name),
            )

    incident = Incident(
        incident_id=f"incident_{opaque_id.removeprefix('scenario_')}_v{variant_index:02d}",
        base_scenario_id=opaque_id,
        logs=logs,
        error_message=error_message,
        stack_trace=stack_trace,
        http_status=evidence.get("http_status"),
        configuration=evidence.get("configuration", {}),
        resource_usage=evidence.get("resource_usage", {}),
        service_health=evidence.get("service_health", {}),
        request_trace=request_trace,
        available_actions=actions,
    )
    oracle = SimulatorOracle(
        root_cause=scenario.root_cause,
        action_outcomes=outcomes,
        most_informative_action=scenario.most_informative_action,
        source_scenario_id=scenario.base_scenario_id,
    )
    metadata = VariantMetadata(
        variant_index=variant_index,
        variant_type=variant_type,
        perturbations=perturbations,
        missing_fields=tuple(missing_fields),
    )
    return IncidentRecord(incident=incident, oracle=oracle, variant_metadata=metadata)


def generate_dataset(
    scenarios: list[BaseScenario],
    variants_per_scenario: int = 12,
    seed: int = 175,
) -> list[IncidentRecord]:
    if variants_per_scenario < 1:
        raise ValueError("variants_per_scenario must be positive")
    opaque_ids = _opaque_scenario_ids(scenarios)
    records = [
        generate_incident(
            scenario,
            index,
            _record_rng(seed, scenario.base_scenario_id, index),
            opaque_scenario_id=opaque_ids[scenario.base_scenario_id],
        )
        for scenario in sorted(scenarios, key=lambda item: item.base_scenario_id)
        for index in range(variants_per_scenario)
    ]
    random.Random(seed).shuffle(records)
    return records
