"""Leakage-safe scenario splitting and JSON dataset export."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from .models import Incident, incident_to_dict


SPLIT_NAMES = ("train", "validation", "test")


def split_scenario_ids(
    scenario_ids: list[str],
    seed: int = 175,
    labels_by_scenario: dict[str, str] | None = None,
) -> dict[str, set[str]]:
    unique = sorted(set(scenario_ids))
    if len(unique) < 3:
        raise ValueError("at least three base scenarios are required")
    rng = random.Random(seed)
    validation_count = max(1, round(len(unique) * 0.15))
    test_count = max(1, round(len(unique) * 0.15))
    train_count = len(unique) - validation_count - test_count

    if labels_by_scenario is not None:
        groups: dict[str, list[str]] = defaultdict(list)
        for scenario_id in unique:
            groups[labels_by_scenario[scenario_id]].append(scenario_id)
        labels = sorted(groups)
        rng.shuffle(labels)
        for values in groups.values():
            rng.shuffle(values)

        validation: list[str] = []
        test: list[str] = []
        for index, label in enumerate(labels):
            target = validation if index % 2 == 0 else test
            target.append(groups[label].pop())
        for target, count in ((validation, validation_count), (test, test_count)):
            candidates = [label for label in labels if groups[label]]
            rng.shuffle(candidates)
            while len(target) < count:
                target.append(groups[candidates.pop()].pop())
        held_out = set(validation) | set(test)
        train = [scenario_id for scenario_id in unique if scenario_id not in held_out]
        if len(train) != train_count:
            raise RuntimeError("stratified split produced an unexpected train size")
        return {
            "train": set(train),
            "validation": set(validation),
            "test": set(test),
        }

    rng.shuffle(unique)
    return {
        "train": set(unique[:train_count]),
        "validation": set(unique[train_count : train_count + validation_count]),
        "test": set(unique[train_count + validation_count :]),
    }


def split_incidents(
    incidents: list[Incident], seed: int = 175
) -> tuple[dict[str, list[Incident]], dict[str, set[str]]]:
    labels_by_scenario = {
        incident.base_scenario_id: incident.root_cause.value for incident in incidents
    }
    assignments = split_scenario_ids(
        [incident.base_scenario_id for incident in incidents],
        seed=seed,
        labels_by_scenario=labels_by_scenario,
    )
    scenario_to_split = {
        scenario_id: split_name
        for split_name, scenario_ids in assignments.items()
        for scenario_id in scenario_ids
    }
    splits: dict[str, list[Incident]] = defaultdict(list)
    for incident in incidents:
        splits[scenario_to_split[incident.base_scenario_id]].append(incident)
    return {name: splits[name] for name in SPLIT_NAMES}, assignments


def write_dataset(
    output_dir: str | Path,
    incidents: list[Incident],
    seed: int = 175,
    variants_per_scenario: int = 12,
) -> dict:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    splits, assignments = split_incidents(incidents, seed=seed)

    def write_json(path: Path, value: object) -> None:
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")

    write_json(destination / "incidents.json", [incident_to_dict(x) for x in incidents])
    for name, values in splits.items():
        write_json(destination / f"{name}.json", [incident_to_dict(x) for x in values])

    metadata = {
        "seed": seed,
        "variants_per_scenario": variants_per_scenario,
        "incident_count": len(incidents),
        "scenario_count": len({x.base_scenario_id for x in incidents}),
        "split_rule": "base_scenario_id",
        "splits": {
            name: {
                "scenario_count": len(assignments[name]),
                "incident_count": len(splits[name]),
                "base_scenario_ids": sorted(assignments[name]),
            }
            for name in SPLIT_NAMES
        },
    }
    write_json(destination / "metadata.json", metadata)
    return metadata
