"""Load and validate manually authored base scenarios."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import BaseScenario, DiagnosticAction, RootCause


def scenario_from_dict(data: dict[str, Any]) -> BaseScenario:
    actions = tuple(
        DiagnosticAction(
            action_name=action["action_name"],
            cost=action["cost"],
            observation_if_executed=action["observation_if_executed"],
        )
        for action in data["actions"]
    )
    return BaseScenario(
        base_scenario_id=data["base_scenario_id"],
        title=data["title"],
        root_cause=RootCause(data["root_cause"]),
        initial_evidence=data["initial_evidence"],
        irrelevant_evidence=tuple(data["irrelevant_evidence"]),
        actions=actions,
        most_informative_action=data["most_informative_action"],
    )


def load_base_scenarios(path: str | Path) -> list[BaseScenario]:
    with Path(path).open(encoding="utf-8") as source:
        raw = json.load(source)
    scenarios = [scenario_from_dict(item) for item in raw]
    ids = [scenario.base_scenario_id for scenario in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("base_scenario_id values must be unique")
    return scenarios

