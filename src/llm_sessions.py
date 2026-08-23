"""Organization and aggregation helpers for multi-fold LLM experiment sessions."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Sequence


CONDITIONS = ("instruction_llm", "rag_llm")
AGGREGATE_METRICS = (
    "accuracy",
    "scenario_accuracy",
    "macro_f1",
    "top_3_recall",
    "brier_score",
    "log_loss",
)


def safe_name(value: str) -> str:
    """Convert a model or user label into a cross-platform folder-name component."""

    rendered = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-._")
    return rendered or "unnamed"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def unique_run_name(root: Path, prefix: str) -> str:
    """Return a readable timestamped name that does not collide under ``root``."""

    base = f"{safe_name(prefix)}_{utc_stamp()}"
    candidate = base
    suffix = 2
    while (root / candidate).exists():
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_session_state(
    session_dir: Path,
    *,
    mode: str,
    model: str,
    status: str,
    folds: Sequence[int],
    completed_folds: Sequence[int] = (),
    failed_fold: int | None = None,
) -> Path:
    payload = {
        "session_id": session_dir.name,
        "mode": mode,
        "model": model,
        "status": status,
        "folds": list(folds),
        "completed_folds": list(completed_folds),
        "failed_fold": failed_fold,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    path = session_dir / "session-manifest.json"
    write_json(path, payload)
    return path


def _metric_summary(values: Sequence[float]) -> dict[str, Any]:
    return {
        "mean": mean(values),
        "std": pstdev(values),
        "fold_values": list(values),
    }


def aggregate_session(
    session_dir: Path,
    fold_dirs: Sequence[Path],
    *,
    mode: str,
    model: str,
) -> dict[str, Any]:
    """Validate and aggregate a logical smoke or four-fold LLM session."""

    if not fold_dirs:
        raise ValueError("At least one fold directory is required")

    folds: list[dict[str, Any]] = []
    condition_rows: dict[str, list[dict[str, Any]]] = {
        condition: [] for condition in CONDITIONS
    }
    all_incident_ids: dict[str, list[str]] = {
        condition: [] for condition in CONDITIONS
    }
    all_scenario_ids: dict[str, set[str]] = {
        condition: set() for condition in CONDITIONS
    }
    label_counts: Counter[str] = Counter()
    variant_counts: Counter[str] = Counter()
    seen_folds: set[int] = set()

    for fold_dir in fold_dirs:
        manifest = read_json(fold_dir / "manifest.json")
        config = manifest.get("config")
        if not isinstance(config, dict):
            raise ValueError(f"Manifest config is missing in {fold_dir}")
        if config.get("model") != model:
            raise ValueError(
                f"Model mismatch in {fold_dir}: {config.get('model')!r} != {model!r}"
            )
        fold = int(config["fold"])
        if fold in seen_folds:
            raise ValueError(f"Duplicate fold {fold}")
        seen_folds.add(fold)
        test_count = int(config["test_count"])
        label_counts.update(config.get("test_label_counts", {}))
        variant_counts.update(config.get("test_variant_counts", {}))
        fold_entry: dict[str, Any] = {
            "fold": fold,
            "directory": fold_dir.relative_to(session_dir).as_posix(),
            "source_run_id": manifest.get("run_id"),
            "test_count": test_count,
            "conditions": {},
        }
        fold_ids: dict[str, set[str]] = {}

        for condition in CONDITIONS:
            metrics = read_json(fold_dir / condition / "metrics.json")
            execution = read_json(fold_dir / condition / "execution.json")
            predictions_payload = json.loads(
                (fold_dir / condition / "predictions.json").read_text(encoding="utf-8")
            )
            audits_payload = json.loads(
                (fold_dir / condition / "audits.json").read_text(encoding="utf-8")
            )
            if not isinstance(predictions_payload, list) or not isinstance(
                audits_payload, list
            ):
                raise ValueError(f"Predictions/audits must be arrays in {fold_dir}")
            if len(predictions_payload) != test_count:
                raise ValueError(
                    f"{condition} prediction count mismatch in fold {fold}: "
                    f"{len(predictions_payload)} != {test_count}"
                )
            if len(audits_payload) != test_count:
                raise ValueError(
                    f"{condition} audit count mismatch in fold {fold}: "
                    f"{len(audits_payload)} != {test_count}"
                )
            incident_ids = [str(row["incident_id"]) for row in predictions_payload]
            if len(set(incident_ids)) != len(incident_ids):
                raise ValueError(f"Duplicate incident IDs within fold {fold}/{condition}")
            fold_ids[condition] = set(incident_ids)
            all_incident_ids[condition].extend(incident_ids)
            all_scenario_ids[condition].update(
                str(row["base_scenario_id"]) for row in predictions_payload
            )
            correct_count = sum(
                row["truth"] == row["predicted"] for row in predictions_payload
            )
            condition_row = {
                "fold": fold,
                "metrics": {name: float(metrics[name]) for name in AGGREGATE_METRICS},
                "prediction_count": len(predictions_payload),
                "correct_count": correct_count,
                "prediction_error_count": int(execution["prediction_error_count"]),
                "provider_error_count": int(execution["provider_error_count"]),
                "mean_latency_seconds": float(execution["mean_latency_seconds"]),
                "total_latency_seconds": float(execution["total_latency_seconds"]),
            }
            condition_rows[condition].append(condition_row)
            fold_entry["conditions"][condition] = condition_row

        if fold_ids["instruction_llm"] != fold_ids["rag_llm"]:
            raise ValueError(f"Instruction and RAG test populations differ in fold {fold}")
        folds.append(fold_entry)

    expected_folds = {0, 1, 2, 3} if mode == "full" else seen_folds
    if seen_folds != expected_folds:
        raise ValueError(
            f"Session fold coverage is incomplete: {sorted(seen_folds)}; "
            f"expected {sorted(expected_folds)}"
        )

    conditions: dict[str, Any] = {}
    for condition in CONDITIONS:
        incident_ids = all_incident_ids[condition]
        duplicate_count = len(incident_ids) - len(set(incident_ids))
        if mode == "full" and duplicate_count:
            raise ValueError(
                f"{condition} has {duplicate_count} duplicate incidents across folds"
            )
        rows = sorted(condition_rows[condition], key=lambda row: row["fold"])
        prediction_count = sum(row["prediction_count"] for row in rows)
        correct_count = sum(row["correct_count"] for row in rows)
        conditions[condition] = {
            "prediction_count": prediction_count,
            "correct_count": correct_count,
            "pooled_accuracy": correct_count / prediction_count,
            "unique_incident_count": len(set(incident_ids)),
            "unique_scenario_count": len(all_scenario_ids[condition]),
            "duplicate_incident_count": duplicate_count,
            "prediction_error_count": sum(
                row["prediction_error_count"] for row in rows
            ),
            "provider_error_count": sum(row["provider_error_count"] for row in rows),
            "total_latency_seconds": sum(row["total_latency_seconds"] for row in rows),
            "fold_metrics": {
                name: _metric_summary([row["metrics"][name] for row in rows])
                for name in AGGREGATE_METRICS
            },
        }

    prediction_errors = sum(
        conditions[condition]["prediction_error_count"] for condition in CONDITIONS
    )
    provider_errors = sum(
        conditions[condition]["provider_error_count"] for condition in CONDITIONS
    )
    status = (
        "complete"
        if prediction_errors == 0 and provider_errors == 0
        else "complete_with_errors"
    )
    summary: dict[str, Any] = {
        "session_id": session_dir.name,
        "mode": mode,
        "model": model,
        "status": status,
        "fold_count": len(folds),
        "folds": sorted(folds, key=lambda row: row["fold"]),
        "coverage": {
            "labels": dict(sorted(label_counts.items())),
            "variants": dict(sorted(variant_counts.items())),
            "prediction_count_across_conditions": sum(
                conditions[condition]["prediction_count"] for condition in CONDITIONS
            ),
            "prediction_error_count": prediction_errors,
            "provider_error_count": provider_errors,
        },
        "conditions": conditions,
        "rag_minus_instruction": {
            name: conditions["rag_llm"]["fold_metrics"][name]["mean"]
            - conditions["instruction_llm"]["fold_metrics"][name]["mean"]
            for name in AGGREGATE_METRICS
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(session_dir / "aggregate-summary.json", summary)
    (session_dir / "aggregate-summary.md").write_text(
        render_summary_markdown(summary), encoding="utf-8"
    )
    write_session_state(
        session_dir,
        mode=mode,
        model=model,
        status=status,
        folds=sorted(seen_folds),
        completed_folds=sorted(seen_folds),
    )
    return summary


def render_summary_markdown(summary: dict[str, Any]) -> str:
    def metric(condition: str, name: str) -> tuple[float, float]:
        values = summary["conditions"][condition]["fold_metrics"][name]
        return values["mean"], values["std"]

    instruction_accuracy = metric("instruction_llm", "accuracy")
    rag_accuracy = metric("rag_llm", "accuracy")
    instruction_f1 = metric("instruction_llm", "macro_f1")
    rag_f1 = metric("rag_llm", "macro_f1")
    lines = [
        f"# LLM Experiment Session: {summary['session_id']}",
        "",
        f"- Status: **{summary['status']}**",
        f"- Mode: `{summary['mode']}`",
        f"- Frozen model: `{summary['model']}`",
        f"- Fold coverage: {summary['fold_count']}",
        "- Total predictions across both conditions: "
        f"{summary['coverage']['prediction_count_across_conditions']}",
        "- No LLM training or fine-tuning was performed.",
        "",
        "## Aggregate results",
        "",
        "| Condition | Accuracy mean +/- std | Macro F1 mean +/- std | "
        "Unique incidents | Prediction errors | Provider errors |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Instruction only | {instruction_accuracy[0]:.3f} +/- "
            f"{instruction_accuracy[1]:.3f} | {instruction_f1[0]:.3f} +/- "
            f"{instruction_f1[1]:.3f} | "
            f"{summary['conditions']['instruction_llm']['unique_incident_count']} | "
            f"{summary['conditions']['instruction_llm']['prediction_error_count']} | "
            f"{summary['conditions']['instruction_llm']['provider_error_count']} |"
        ),
        (
            f"| + RAG | {rag_accuracy[0]:.3f} +/- {rag_accuracy[1]:.3f} | "
            f"{rag_f1[0]:.3f} +/- {rag_f1[1]:.3f} | "
            f"{summary['conditions']['rag_llm']['unique_incident_count']} | "
            f"{summary['conditions']['rag_llm']['prediction_error_count']} | "
            f"{summary['conditions']['rag_llm']['provider_error_count']} |"
        ),
        "",
        "## Per-fold comparison",
        "",
        "| Fold | Instruction accuracy | RAG accuracy | RAG delta | "
        "Instruction macro F1 | RAG macro F1 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fold in summary["folds"]:
        instruction = fold["conditions"]["instruction_llm"]["metrics"]
        rag = fold["conditions"]["rag_llm"]["metrics"]
        lines.append(
            f"| {fold['fold']} | {instruction['accuracy']:.3f} | "
            f"{rag['accuracy']:.3f} | "
            f"{rag['accuracy'] - instruction['accuracy']:+.3f} | "
            f"{instruction['macro_f1']:.3f} | {rag['macro_f1']:.3f} |"
        )
    lines.extend(
        [
        "",
        "## Fold directories",
        "",
        "| Fold | Directory | Test cases per condition | Source run ID |",
        "| ---: | --- | ---: | --- |",
        ]
    )
    for fold in summary["folds"]:
        lines.append(
            f"| {fold['fold']} | `{fold['directory']}` | {fold['test_count']} | "
            f"`{fold['source_run_id']}` |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "Fold means treat each held-out scenario group equally. Review the per-fold "
            "rows before claiming a consistent RAG improvement; an aggregate mean can "
            "hide a negative fold.",
            "",
        ]
    )
    return "\n".join(lines)
