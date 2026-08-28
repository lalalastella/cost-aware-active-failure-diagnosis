"""Strict readers and paired records for RAG reliability research artifacts."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


CONDITIONS = ("instruction_llm", "rag_llm")
REQUIRED_CONDITION_FILES = ("predictions.json", "audits.json", "execution.json")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paired_outcome(instruction_correct: bool, rag_correct: bool) -> str:
    if not instruction_correct and rag_correct:
        return "helped"
    if instruction_correct and not rag_correct:
        return "harmed"
    if instruction_correct and rag_correct:
        return "both_correct"
    return "both_wrong"


def probability_entropy(probabilities: dict[str, float]) -> float:
    return -sum(value * math.log(value) for value in probabilities.values() if value > 0)


def validate_probabilities(probabilities: Any, *, context: str) -> dict[str, float]:
    if not isinstance(probabilities, dict) or not probabilities:
        raise ValueError(f"Missing probability object: {context}")
    normalized = {str(key): float(value) for key, value in probabilities.items()}
    if any(not math.isfinite(value) or value < 0 for value in normalized.values()):
        raise ValueError(f"Invalid probability value: {context}")
    if not math.isclose(sum(normalized.values()), 1.0, abs_tol=1e-6):
        raise ValueError(f"Probabilities do not sum to one: {context}")
    return normalized


@dataclass(frozen=True)
class FoldArtifact:
    path: Path
    fold: int
    model: str
    manifest: dict[str, Any]


def discover_fold_artifacts(paths: Sequence[Path]) -> list[FoldArtifact]:
    """Discover direct run folders or organized sessions containing ``fold_*``."""

    discovered: list[FoldArtifact] = []
    for supplied in paths:
        if not supplied.exists():
            raise FileNotFoundError(f"Research input does not exist: {supplied}")
        candidates = (
            sorted(path for path in supplied.glob("fold_*") if path.is_dir())
            if not (supplied / "manifest.json").exists()
            else [supplied]
        )
        if not candidates:
            raise ValueError(f"No fold artifacts found under {supplied}")
        for candidate in candidates:
            manifest_path = candidate / "manifest.json"
            if not manifest_path.exists():
                raise ValueError(f"Missing manifest: {manifest_path}")
            manifest = read_json(manifest_path)
            config = manifest.get("config")
            if not isinstance(config, dict):
                raise ValueError(f"Missing manifest config: {manifest_path}")
            discovered.append(
                FoldArtifact(
                    path=candidate,
                    fold=int(config["fold"]),
                    model=str(config["model"]),
                    manifest=manifest,
                )
            )
    keys = [(artifact.model, artifact.fold) for artifact in discovered]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate model/fold inputs")
    return sorted(discovered, key=lambda item: (item.model, item.fold))


def _condition_rows(artifact: FoldArtifact, condition: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    condition_dir = artifact.path / condition
    for name in REQUIRED_CONDITION_FILES:
        if not (condition_dir / name).exists():
            raise ValueError(f"Missing {condition}/{name} in {artifact.path}")
    predictions = read_json(condition_dir / "predictions.json")
    audits = read_json(condition_dir / "audits.json")
    if not isinstance(predictions, list) or not isinstance(audits, list):
        raise ValueError(f"Predictions and audits must be arrays: {condition_dir}")
    if len(predictions) != len(audits):
        raise ValueError(f"Prediction/audit count mismatch: {condition_dir}")
    expected = int(artifact.manifest["config"]["test_count"])
    if len(predictions) != expected:
        raise ValueError(
            f"Prediction count mismatch in {condition_dir}: {len(predictions)} != {expected}"
        )
    return predictions, audits


def audit_fold_artifact(artifact: FoldArtifact) -> dict[str, Any]:
    condition_ids: dict[str, set[str]] = {}
    hashes: dict[str, str] = {
        "manifest.json": sha256_file(artifact.path / "manifest.json")
    }
    condition_summary: dict[str, Any] = {}
    for condition in CONDITIONS:
        predictions, audits = _condition_rows(artifact, condition)
        ids = [str(row["incident_id"]) for row in predictions]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate incident IDs: {artifact.path}/{condition}")
        condition_ids[condition] = set(ids)
        errors = sum(row.get("error") is not None for row in predictions)
        for name in REQUIRED_CONDITION_FILES:
            relative = f"{condition}/{name}"
            hashes[relative] = sha256_file(artifact.path / relative)
        condition_summary[condition] = {
            "prediction_count": len(predictions),
            "prediction_error_count": errors,
            "audit_count": len(audits),
        }
    if condition_ids["instruction_llm"] != condition_ids["rag_llm"]:
        raise ValueError(f"Instruction/RAG incident populations differ: {artifact.path}")
    return {
        "path": artifact.path.as_posix(),
        "run_id": artifact.manifest.get("run_id", artifact.path.name),
        "model": artifact.model,
        "fold": artifact.fold,
        "test_count": len(condition_ids["instruction_llm"]),
        "conditions": condition_summary,
        "hashes": dict(sorted(hashes.items())),
    }


def audit_inputs(artifacts: Sequence[FoldArtifact], *, require_four_folds: bool) -> dict[str, Any]:
    if not artifacts:
        raise ValueError("At least one fold artifact is required")
    audits = [audit_fold_artifact(artifact) for artifact in artifacts]
    by_model: dict[str, list[int]] = {}
    for artifact in artifacts:
        by_model.setdefault(artifact.model, []).append(artifact.fold)
    if require_four_folds:
        for model, folds in by_model.items():
            if set(folds) != {0, 1, 2, 3}:
                raise ValueError(f"Incomplete folds for {model}: {sorted(folds)}")
    return {
        "status": "validated",
        "require_four_folds": require_four_folds,
        "models": {model: sorted(folds) for model, folds in sorted(by_model.items())},
        "fold_artifacts": audits,
    }


def build_paired_rows(
    artifacts: Sequence[FoldArtifact],
    *,
    incident_metadata: dict[str, dict[str, Any]],
    retrieval_by_incident: dict[tuple[str, int, str], list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    retrieval_by_incident = retrieval_by_incident or {}
    for artifact in artifacts:
        condition_data: dict[str, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = {}
        for condition in CONDITIONS:
            predictions, audits = _condition_rows(artifact, condition)
            condition_data[condition] = {
                str(prediction["incident_id"]): (prediction, audit)
                for prediction, audit in zip(predictions, audits)
            }
        if set(condition_data["instruction_llm"]) != set(condition_data["rag_llm"]):
            raise ValueError(f"Unpaired prediction IDs in {artifact.path}")
        for incident_id in sorted(condition_data["instruction_llm"]):
            instruction, instruction_audit = condition_data["instruction_llm"][incident_id]
            rag, rag_audit = condition_data["rag_llm"][incident_id]
            if instruction["truth"] != rag["truth"]:
                raise ValueError(f"Truth mismatch for {incident_id}")
            if instruction["base_scenario_id"] != rag["base_scenario_id"]:
                raise ValueError(f"Scenario mismatch for {incident_id}")
            instruction_probabilities = validate_probabilities(
                instruction.get("probabilities"), context=f"{artifact.path}/instruction/{incident_id}"
            )
            rag_probabilities = validate_probabilities(
                rag.get("probabilities"), context=f"{artifact.path}/rag/{incident_id}"
            )
            instruction_correct = instruction["predicted"] == instruction["truth"]
            rag_correct = rag["predicted"] == rag["truth"]
            metadata = incident_metadata.get(incident_id, {})
            retrieved = retrieval_by_incident.get((artifact.model, artifact.fold, incident_id), [])
            truth = str(instruction["truth"])
            truth_rank = next(
                (rank for rank, item in enumerate(retrieved, 1) if item.get("label") == truth),
                None,
            )
            rows.append(
                {
                    "record_version": "phase1-v1",
                    "model_name": artifact.model,
                    "fold": artifact.fold,
                    "incident_id": incident_id,
                    "base_scenario_id": str(instruction["base_scenario_id"]),
                    "variant_type": metadata.get("variant_type", "unknown"),
                    "perturbations": metadata.get("perturbations", []),
                    "true_label": truth,
                    "instruction_prediction": str(instruction["predicted"]),
                    "instruction_probabilities": instruction_probabilities,
                    "instruction_confidence": max(instruction_probabilities.values()),
                    "instruction_entropy": probability_entropy(instruction_probabilities),
                    "instruction_latency_seconds": instruction_audit.get("latency_seconds"),
                    "rag_prediction": str(rag["predicted"]),
                    "rag_probabilities": rag_probabilities,
                    "rag_confidence": max(rag_probabilities.values()),
                    "rag_entropy": probability_entropy(rag_probabilities),
                    "rag_latency_seconds": rag_audit.get("latency_seconds"),
                    "retrieved_cases": retrieved,
                    "correct_label_retrieval_rank": truth_rank,
                    "paired_outcome": paired_outcome(instruction_correct, rag_correct),
                    "source_run_id": artifact.manifest.get("run_id", artifact.path.name),
                }
            )
    return rows


def validate_paired_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("Paired case table is empty")
    keys = [(row["model_name"], row["incident_id"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate model/incident paired rows")
    models: dict[str, dict[str, Any]] = {}
    for model in sorted({str(row["model_name"]) for row in rows}):
        selected = [row for row in rows if row["model_name"] == model]
        models[model] = {
            "paired_case_count": len(selected),
            "scenario_count": len({row["base_scenario_id"] for row in selected}),
            "folds": sorted({int(row["fold"]) for row in selected}),
            "variant_types": sorted({str(row["variant_type"]) for row in selected}),
        }
    return {"status": "validated", "paired_case_count": len(rows), "models": models}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )

