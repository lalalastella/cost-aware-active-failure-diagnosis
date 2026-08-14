"""Inspectable data-quality profiling for generated public/private artifacts."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .actions import ACTION_CATALOG
from .features import incident_to_text
from .models import IncidentRecord, ROOT_CAUSES


def audit_records(records: Sequence[IncidentRecord]) -> dict[str, Any]:
    if not records:
        raise ValueError("records must not be empty")
    ids = [record.incident_id for record in records]
    feature_hashes = [
        hashlib.sha256(incident_to_text(record.incident).encode("utf-8")).hexdigest()
        for record in records
    ]
    duplicate_features = {
        digest: count for digest, count in Counter(feature_hashes).items() if count > 1
    }
    scenario_variants: dict[str, set[int]] = defaultdict(set)
    scenario_labels: dict[str, set[str]] = defaultdict(set)
    variant_counts = Counter()
    effective_missing = Counter()
    action_sets = Counter()
    for record in records:
        scenario_variants[record.base_scenario_id].add(record.variant_metadata.variant_index)
        scenario_labels[record.base_scenario_id].add(record.root_cause.value)
        variant_counts[record.variant_metadata.variant_type] += 1
        effective_missing.update(record.variant_metadata.missing_fields)
        action_sets[tuple(sorted(action.action_name for action in record.incident.available_actions))] += 1

    scenario_support = Counter(
        next(iter(labels)) for labels in scenario_labels.values() if len(labels) == 1
    )
    expected_labels = {cause.value for cause in ROOT_CAUSES}
    checks = {
        "incident_id_unique": len(ids) == len(set(ids)),
        "feature_rows_unique": not duplicate_features,
        "all_labels_present": set(scenario_support) == expected_labels,
        "balanced_scenario_support": set(scenario_support.values()) == {4},
        "balanced_variant_conditions": set(variant_counts.values()) == {32},
        "one_label_per_scenario": all(len(labels) == 1 for labels in scenario_labels.values()),
        "equal_variants_per_scenario": set(map(len, scenario_variants.values())) == {12},
        "uniform_action_catalog": (
            len(action_sets) == 1
            and set(next(iter(action_sets))) == set(ACTION_CATALOG)
        ),
    }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "grain": "one generated variant of one base scenario",
        "incident_count": len(records),
        "scenario_count": len(scenario_variants),
        "label_count": len(scenario_support),
        "label_scenario_support": dict(sorted(scenario_support.items())),
        "label_incident_support": dict(
            sorted(Counter(record.root_cause.value for record in records).items())
        ),
        "variant_counts": dict(sorted(variant_counts.items())),
        "effective_missing_field_counts": dict(sorted(effective_missing.items())),
        "duplicate_incident_id_count": len(ids) - len(set(ids)),
        "duplicate_feature_group_count": len(duplicate_features),
        "duplicate_feature_row_count": sum(duplicate_features.values()),
        "checks": checks,
        "ready_for_grouped_evaluation": all(checks.values()),
        "limitations": [
            "Generated variants within a scenario are correlated.",
            "The effective independent sample contains 32 causal scenarios.",
            "Synthetic deterministic outcomes underrepresent production ambiguity.",
        ],
    }


def write_quality_report(path: str | Path, report: dict[str, Any]) -> Path:
    import json

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination

