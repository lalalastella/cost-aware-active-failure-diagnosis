"""Load and validate manually authored base scenarios."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .actions import ACTION_CATALOG
from .models import ActionOutcome, BaseScenario, DiagnosticAction, RootCause


def scenario_from_dict(data: dict[str, Any]) -> BaseScenario:
    most_informative = data["most_informative_action"]
    actions = tuple(
        DiagnosticAction(
            action_name=action["action_name"],
            cost=action["cost"],
            description=ACTION_CATALOG[action["action_name"]][1],
        )
        for action in data["actions"]
    )
    outcomes = {
        action["action_name"]: ActionOutcome(
            outcome_code=(
                "diagnostic"
                if action["action_name"] == most_informative
                else "supporting"
            ),
            observation=action["observation_if_executed"],
        )
        for action in data["actions"]
    }
    return BaseScenario(
        base_scenario_id=data["base_scenario_id"],
        title=data["title"],
        root_cause=RootCause(data["root_cause"]),
        initial_evidence=data["initial_evidence"],
        irrelevant_evidence=tuple(data["irrelevant_evidence"]),
        actions=actions,
        action_outcomes=outcomes,
        most_informative_action=most_informative,
        resolution_summary=data.get("resolution_summary", ""),
    )


def load_base_scenarios(path: str | Path) -> list[BaseScenario]:
    with Path(path).open(encoding="utf-8") as source:
        raw = json.load(source)
    scenarios = [scenario_from_dict(item) for item in raw]
    ids = [scenario.base_scenario_id for scenario in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("base_scenario_id values must be unique")
    return scenarios
