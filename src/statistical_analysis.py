"""Scenario-aware uncertainty and paired tests for selective RAG."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from statistics import mean
from typing import Any, Sequence


def scenario_bootstrap_difference(rows: Sequence[dict[str, Any]], gate: str, baseline: str,
                                  *, samples: int = 10000, seed: int = 175) -> dict[str, float]:
    by_gate = {(r["gate"], r["incident_id"]): r for r in rows}
    scenarios = sorted({r["base_scenario_id"] for r in rows})
    scenario_delta = {}
    for scenario in scenarios:
        ids = sorted({r["incident_id"] for r in rows if r["base_scenario_id"] == scenario})
        scenario_delta[scenario] = mean(
            float(by_gate[(gate, i)]["correct"]) - float(by_gate[(baseline, i)]["correct"])
            for i in ids
        )
    rng = random.Random(seed)
    draws = sorted(mean(scenario_delta[rng.choice(scenarios)] for _ in scenarios) for _ in range(samples))
    return {"point_estimate": mean(scenario_delta.values()),
            "ci_95_low": draws[int(samples * .025)],
            "ci_95_high": draws[min(samples - 1, int(samples * .975))]}


def mcnemar_exact(rows: Sequence[dict[str, Any]], gate: str, baseline: str) -> dict[str, Any]:
    lookup = {(r["gate"], r["incident_id"]): bool(r["correct"]) for r in rows}
    ids = sorted({r["incident_id"] for r in rows})
    improved = sum(not lookup[(baseline, i)] and lookup[(gate, i)] for i in ids)
    worsened = sum(lookup[(baseline, i)] and not lookup[(gate, i)] for i in ids)
    n = improved + worsened
    if not n:
        p = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(0, min(improved, worsened) + 1)) / 2**n
        p = min(1.0, 2 * tail)
    return {"improved": improved, "worsened": worsened, "discordant": n, "exact_p": p}


def fold_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["gate"], int(row["fold"]))].append(bool(row["correct"]))
    return {gate: {str(fold): mean(values) for (name, fold), values in sorted(grouped.items()) if name == gate}
            for gate in sorted({r["gate"] for r in rows})}


def fold_descriptives(summary: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    output = {}
    for gate, folds in summary.items():
        values = list(folds.values()); center = mean(values)
        variance = sum((value - center) ** 2 for value in values) / (len(values) - 1)
        output[gate] = {"mean": center, "std": math.sqrt(variance)}
    return output
