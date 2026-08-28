from __future__ import annotations

import copy

import pytest

from src.controlled_retrieval import CONDITIONS, audit_pilot, build_pilot
from src.dataset import split_incidents
from src.generator import generate_dataset
from src.scenarios import load_base_scenarios


def _pilot() -> dict[str, object]:
    scenarios = load_base_scenarios("data/base_scenarios.json")
    records = generate_dataset(scenarios, 12, 175)
    folds = []
    for fold in range(4):
        splits, _ = split_incidents(records, seed=175, fold_index=fold)
        folds.append((fold, splits["train"], splits["test"]))
    return build_pilot(folds, seed=175)


def test_controlled_pilot_is_deterministic_and_valid() -> None:
    first = _pilot()
    second = _pilot()
    assert first == second
    audit = audit_pilot(first)
    assert audit["status"] == "validated"
    assert audit["query_count"] == 32
    assert audit["condition_count"] == len(CONDITIONS)
    assert audit["gold_position_counts"] == {1: 16, 2: 16}
    assert audit["mean_hard_similarity"] >= audit["mean_random_similarity"]


def test_each_query_has_gold_and_wrong_label_contracts() -> None:
    pilot = _pilot()
    for query in pilot["queries"]:
        truth = query["true_label"]
        assert all(case["label"] == truth for case in query["conditions"]["gold_only"])
        assert all(case["label"] != truth for case in query["conditions"]["hard_only"])
        assert sum(case["label"] == truth for case in query["conditions"]["gold_plus_hard"]) == 1


def test_audit_rejects_held_out_scenario_leakage() -> None:
    pilot = _pilot()
    broken = copy.deepcopy(pilot)
    query = broken["queries"][0]
    query["training_scenario_ids"].append(query["base_scenario_id"])
    with pytest.raises(ValueError, match="leaked into train"):
        audit_pilot(broken)


def test_audit_rejects_gold_label_violation() -> None:
    pilot = _pilot()
    broken = copy.deepcopy(pilot)
    query = broken["queries"][0]
    query["conditions"]["gold_only"][0]["label"] = "wrong"
    with pytest.raises(ValueError, match="Gold-only label violation"):
        audit_pilot(broken)
