"""Deterministic context construction for controlled RAG experiments."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import asdict
from typing import Any, Sequence

from .models import IncidentRecord, RetrievedCase
from .retrieval import TfidfRetriever


CONDITIONS = (
    "none",
    "natural_top3",
    "natural_top2",
    "gold_only",
    "hard_only",
    "gold_plus_hard",
    "random_distractors",
)


def _case_payload(case: RetrievedCase, *, reason: str) -> dict[str, Any]:
    payload = asdict(case)
    payload["label"] = payload.pop("root_cause")
    payload["selection_reason"] = reason
    return payload


def _random_seed(seed: int, fold: int, incident_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{fold}:{incident_id}:random-distractors".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def build_controlled_contexts(
    train: Sequence[IncidentRecord],
    query: IncidentRecord,
    *,
    fold: int,
    seed: int,
    gold_position: int,
    k: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    if k != 2:
        raise ValueError("Phase 2 controlled conditions currently require k=2")
    if gold_position not in {0, 1}:
        raise ValueError("gold_position must be 0 or 1")
    scenario_count = len({record.base_scenario_id for record in train})
    ranked = TfidfRetriever().fit(train).retrieve(
        query.incident, k=scenario_count, exclude_scenario_id=query.base_scenario_id
    )
    truth = query.root_cause.value
    gold = [case for case in ranked if case.root_cause == truth]
    hard = [case for case in ranked if case.root_cause != truth]
    if len(gold) < k or len(hard) < k:
        raise ValueError(
            f"Insufficient controlled candidates for {query.incident_id}: "
            f"gold={len(gold)}, hard={len(hard)}"
        )
    random_pool = list(hard)
    random.Random(_random_seed(seed, fold, query.incident_id)).shuffle(random_pool)
    mixed = [_case_payload(hard[0], reason="hard_distractor")]
    mixed.insert(gold_position, _case_payload(gold[0], reason="gold_proxy"))
    return {
        "none": [],
        "natural_top3": [
            _case_payload(case, reason="natural_rank") for case in ranked[:3]
        ],
        "natural_top2": [
            _case_payload(case, reason="natural_rank") for case in ranked[:2]
        ],
        "gold_only": [
            _case_payload(case, reason="gold_proxy") for case in gold[:k]
        ],
        "hard_only": [
            _case_payload(case, reason="hard_distractor") for case in hard[:k]
        ],
        "gold_plus_hard": mixed,
        "random_distractors": [
            _case_payload(case, reason="random_wrong_label") for case in random_pool[:k]
        ],
    }


def build_pilot(
    folds: Sequence[tuple[int, Sequence[IncidentRecord], Sequence[IncidentRecord]]],
    *,
    seed: int = 175,
) -> dict[str, Any]:
    queries = []
    ordered = []
    for fold, train, test in folds:
        for query in test:
            if query.variant_metadata.variant_type == "clean":
                ordered.append((fold, train, query))
    ordered.sort(key=lambda item: (item[0], item[2].incident_id))
    for index, (fold, train, query) in enumerate(ordered):
        gold_position = index % 2
        contexts = build_controlled_contexts(
            train,
            query,
            fold=fold,
            seed=seed,
            gold_position=gold_position,
        )
        queries.append(
            {
                "fold": fold,
                "incident_id": query.incident_id,
                "base_scenario_id": query.base_scenario_id,
                "variant_type": query.variant_metadata.variant_type,
                "true_label": query.root_cause.value,
                "gold_position": gold_position + 1,
                "training_scenario_ids": sorted(
                    {record.base_scenario_id for record in train}
                ),
                "conditions": contexts,
            }
        )
    return {
        "artifact_version": "controlled-retrieval-v1",
        "seed": seed,
        "controlled_k": 2,
        "canonical_natural_k": 3,
        "conditions": list(CONDITIONS),
        "query_count": len(queries),
        "queries": queries,
    }


def audit_pilot(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("conditions") != list(CONDITIONS):
        raise ValueError("Controlled condition list does not match the frozen schema")
    queries = payload.get("queries")
    if not isinstance(queries, list) or not queries:
        raise ValueError("Pilot queries are missing")
    incident_ids = [str(query["incident_id"]) for query in queries]
    if len(incident_ids) != len(set(incident_ids)):
        raise ValueError("Pilot contains duplicate query incidents")
    positions = Counter()
    hard_similarity = []
    random_similarity = []
    for query in queries:
        truth = query["true_label"]
        train_scenarios = set(query["training_scenario_ids"])
        if query["base_scenario_id"] in train_scenarios:
            raise ValueError(f"Held-out query scenario leaked into train: {query['incident_id']}")
        contexts = query["conditions"]
        if set(contexts) != set(CONDITIONS):
            raise ValueError(f"Condition coverage mismatch: {query['incident_id']}")
        if contexts["none"]:
            raise ValueError("No-retrieval condition must be empty")
        for condition in CONDITIONS[1:]:
            cases = contexts[condition]
            expected_count = 3 if condition == "natural_top3" else 2
            if len(cases) != expected_count:
                raise ValueError(
                    f"{condition} must contain exactly {expected_count} cases"
                )
            scenario_ids = [case["base_scenario_id"] for case in cases]
            if len(scenario_ids) != len(set(scenario_ids)):
                raise ValueError(f"Duplicate scenario in {condition}: {query['incident_id']}")
            if not set(scenario_ids) <= train_scenarios:
                raise ValueError(f"Non-training context in {condition}: {query['incident_id']}")
        if any(case["label"] != truth for case in contexts["gold_only"]):
            raise ValueError(f"Gold-only label violation: {query['incident_id']}")
        for condition in ("hard_only", "random_distractors"):
            if any(case["label"] == truth for case in contexts[condition]):
                raise ValueError(f"Wrong-label condition contains gold: {query['incident_id']}")
        mixed = contexts["gold_plus_hard"]
        gold_indices = [index for index, case in enumerate(mixed) if case["label"] == truth]
        if len(gold_indices) != 1:
            raise ValueError(f"Mixed condition must contain one gold: {query['incident_id']}")
        positions[gold_indices[0] + 1] += 1
        hard_similarity.extend(case["similarity"] for case in contexts["hard_only"])
        random_similarity.extend(case["similarity"] for case in contexts["random_distractors"])
    if set(positions) != {1, 2} or max(positions.values()) - min(positions.values()) > 1:
        raise ValueError(f"Gold positions are imbalanced: {dict(positions)}")
    mean_hard = sum(hard_similarity) / len(hard_similarity)
    mean_random = sum(random_similarity) / len(random_similarity)
    if mean_hard < mean_random:
        raise ValueError("Hard distractors are less similar than random distractors")
    return {
        "status": "validated",
        "query_count": len(queries),
        "condition_count": len(CONDITIONS),
        "context_set_count": len(queries) * len(CONDITIONS),
        "gold_position_counts": dict(sorted(positions.items())),
        "mean_hard_similarity": mean_hard,
        "mean_random_similarity": mean_random,
        "held_out_scenario_leakage_count": 0,
    }


def render_audit_markdown(payload: dict[str, Any], audit: dict[str, Any]) -> str:
    first = payload["queries"][0]
    lines = [
        "# A3 Controlled Retrieval Context Audit",
        "",
        "## Scope",
        "",
        f"- Clean held-out queries: {audit['query_count']}",
        f"- Conditions: {audit['condition_count']}",
        f"- Query-condition sets: {audit['context_set_count']}",
        "- Controlled context length: 2",
        "- Canonical natural reference length: 3",
        f"- Held-out scenario leakage: {audit['held_out_scenario_leakage_count']}",
        f"- Gold positions: {audit['gold_position_counts']}",
        f"- Mean hard-distractor similarity: {audit['mean_hard_similarity']:.3f}",
        f"- Mean random-distractor similarity: {audit['mean_random_similarity']:.3f}",
        "",
        "## Conditions",
        "",
        "| Condition | Cases | Contract |",
        "| --- | ---: | --- |",
        "| none | 0 | Instruction-only control |",
        "| natural_top3 | 3 | Canonical TF-IDF ranking |",
        "| natural_top2 | 2 | Context-length-matched natural control |",
        "| gold_only | 2 | Both cases share the query label under the frozen proxy |",
        "| hard_only | 2 | Highest-similarity wrong-label cases |",
        "| gold_plus_hard | 2 | One gold proxy plus one hard distractor; order balanced |",
        "| random_distractors | 2 | Deterministically sampled wrong-label cases |",
        "",
        "## Example query",
        "",
        f"- Incident: `{first['incident_id']}`",
        f"- Fold: {first['fold']}",
        f"- Evaluation label: `{first['true_label']}`",
        "",
        "| Condition | Ordered context labels | Ordered scenario IDs |",
        "| --- | --- | --- |",
    ]
    for condition in CONDITIONS:
        cases = first["conditions"][condition]
        labels = ", ".join(case["label"] for case in cases) or "(none)"
        scenarios = ", ".join(case["base_scenario_id"] for case in cases) or "(none)"
        lines.append(f"| {condition} | {labels} | {scenarios} |")
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "Gold is defined by the existing same-root-cause-label proxy. It is not "
            "human-judged semantic relevance. The context artifact contains hidden labels "
            "for offline construction and auditing; only the selected demonstration content "
            "is passed to the model. No LLM call was made during A3.",
            "",
        ]
    )
    return "\n".join(lines)
