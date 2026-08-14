"""Stratified scenario-group folds and leakage-safe artifact export."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .models import (
    IncidentRecord,
    incident_to_public_dict,
    label_to_dict,
    oracle_to_dict,
    record_from_dicts,
)


SPLIT_NAMES = ("train", "validation", "test")


def _scenario_labels(records: list[IncidentRecord]) -> dict[str, str]:
    labels: dict[str, str] = {}
    for record in records:
        label = record.root_cause.value
        previous = labels.setdefault(record.base_scenario_id, label)
        if previous != label:
            raise ValueError(f"scenario {record.base_scenario_id} has multiple labels")
    return labels


def make_stratified_group_folds(
    records: list[IncidentRecord],
    n_splits: int = 4,
    seed: int = 175,
) -> list[set[str]]:
    """Assign whole scenarios to folds with every label represented per fold."""

    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    scenario_labels = _scenario_labels(records)
    by_label: dict[str, list[str]] = defaultdict(list)
    for scenario_id, label in scenario_labels.items():
        by_label[label].append(scenario_id)
    if any(len(values) < n_splits for values in by_label.values()):
        support = {label: len(values) for label, values in by_label.items()}
        raise ValueError(f"each label needs at least n_splits scenarios: {support}")

    folds = [set() for _ in range(n_splits)]
    for label in sorted(by_label):
        values = sorted(by_label[label])
        random.Random(f"{seed}:{label}").shuffle(values)
        for index, scenario_id in enumerate(values):
            folds[index % n_splits].add(scenario_id)
    return folds


def split_incidents(
    records: list[IncidentRecord],
    seed: int = 175,
    fold_index: int = 0,
    n_splits: int = 4,
) -> tuple[dict[str, list[IncidentRecord]], dict[str, set[str]]]:
    """Create nested-CV-style train/validation/test splits.

    One fold is test, the next fold is validation, and all remaining folds train.
    With the current four scenarios per label this produces 16/8/8 scenarios and
    guarantees all eight labels in every split.
    """

    folds = make_stratified_group_folds(records, n_splits=n_splits, seed=seed)
    if not 0 <= fold_index < len(folds):
        raise ValueError("fold_index is out of range")
    test = set(folds[fold_index])
    validation = set(folds[(fold_index + 1) % len(folds)])
    train = set().union(
        *(fold for index, fold in enumerate(folds) if index not in {fold_index, (fold_index + 1) % len(folds)})
    )
    assignments = {"train": train, "validation": validation, "test": test}
    scenario_to_split = {
        scenario_id: split_name
        for split_name, scenario_ids in assignments.items()
        for scenario_id in scenario_ids
    }
    splits: dict[str, list[IncidentRecord]] = defaultdict(list)
    for record in records:
        splits[scenario_to_split[record.base_scenario_id]].append(record)
    return {name: splits[name] for name in SPLIT_NAMES}, assignments


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_dataset(
    output_dir: str | Path,
    records: list[IncidentRecord],
    seed: int = 175,
    variants_per_scenario: int = 12,
    fold_index: int = 0,
    n_splits: int = 4,
) -> dict[str, Any]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    splits, assignments = split_incidents(
        records,
        seed=seed,
        fold_index=fold_index,
        n_splits=n_splits,
    )
    folds = make_stratified_group_folds(records, n_splits=n_splits, seed=seed)

    _write_json(
        destination / "incidents.json",
        [incident_to_public_dict(record.incident) for record in records],
    )
    for name, values in splits.items():
        _write_json(
            destination / f"{name}.json",
            [incident_to_public_dict(record.incident) for record in values],
        )

    # Labels and simulator state are deliberately separate from public evidence.
    _write_json(destination / "private" / "labels.json", [label_to_dict(record) for record in records])
    _write_json(destination / "private" / "oracle.json", [oracle_to_dict(record) for record in records])

    labels_by_scenario = _scenario_labels(records)
    metadata: dict[str, Any] = {
        "seed": seed,
        "variants_per_scenario": variants_per_scenario,
        "incident_count": len(records),
        "scenario_count": len(labels_by_scenario),
        "split_rule": "stratified_base_scenario_group",
        "active_fold": fold_index,
        "n_folds": n_splits,
        "folds": [
            {
                "fold_index": index,
                "scenario_count": len(scenario_ids),
                "base_scenario_ids": sorted(scenario_ids),
                "label_counts": dict(
                    sorted(Counter(labels_by_scenario[item] for item in scenario_ids).items())
                ),
            }
            for index, scenario_ids in enumerate(folds)
        ],
        "splits": {
            name: {
                "scenario_count": len(assignments[name]),
                "incident_count": len(splits[name]),
                "base_scenario_ids": sorted(assignments[name]),
                "label_counts": dict(
                    sorted(
                        Counter(
                            labels_by_scenario[scenario_id]
                            for scenario_id in assignments[name]
                        ).items()
                    )
                ),
            }
            for name in SPLIT_NAMES
        },
    }
    _write_json(destination / "metadata.json", metadata)
    return metadata


def load_exported_records(
    output_dir: str | Path,
    split_name: str | None = None,
) -> list[IncidentRecord]:
    source = Path(output_dir)
    public_name = f"{split_name}.json" if split_name else "incidents.json"
    public_rows = json.loads((source / public_name).read_text(encoding="utf-8"))
    label_rows = json.loads((source / "private" / "labels.json").read_text(encoding="utf-8"))
    oracle_rows = json.loads((source / "private" / "oracle.json").read_text(encoding="utf-8"))
    labels = {row["incident_id"]: row for row in label_rows}
    oracles = {row["incident_id"]: row for row in oracle_rows}
    return [
        record_from_dicts(row, oracles[row["incident_id"]], labels[row["incident_id"]])
        for row in public_rows
    ]
