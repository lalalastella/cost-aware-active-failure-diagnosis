from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.research_artifacts import (
    audit_inputs,
    build_paired_rows,
    discover_fold_artifacts,
    paired_outcome,
    validate_paired_rows,
)


LABELS = ("configuration_error", "network_communication")


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fold(root: Path, fold: int = 0, *, model: str = "test:2b") -> Path:
    run = root / f"fold_{fold}"
    _write(
        run / "manifest.json",
        {"run_id": f"run_{fold}", "config": {"fold": fold, "model": model, "test_count": 1}},
    )
    for condition, predicted in (
        ("instruction_llm", "network_communication"),
        ("rag_llm", "configuration_error"),
    ):
        _write(
            run / condition / "predictions.json",
            [
                {
                    "incident_id": f"incident_{fold}",
                    "base_scenario_id": f"scenario_{fold}",
                    "truth": "configuration_error",
                    "predicted": predicted,
                    "probabilities": {
                        "configuration_error": 0.8 if predicted == "configuration_error" else 0.2,
                        "network_communication": 0.2 if predicted == "configuration_error" else 0.8,
                    },
                }
            ],
        )
        _write(run / condition / "audits.json", [{"latency_seconds": 0.1}])
        _write(run / condition / "execution.json", {"prediction_error_count": 0})
    return run


def test_paired_outcome_covers_all_cases() -> None:
    assert paired_outcome(False, True) == "helped"
    assert paired_outcome(True, False) == "harmed"
    assert paired_outcome(True, True) == "both_correct"
    assert paired_outcome(False, False) == "both_wrong"


def test_audit_and_build_paired_rows(tmp_path: Path) -> None:
    run = _fold(tmp_path)
    artifacts = discover_fold_artifacts([run])
    audit = audit_inputs(artifacts, require_four_folds=False)
    assert audit["status"] == "validated"
    rows = build_paired_rows(
        artifacts,
        incident_metadata={"incident_0": {"variant_type": "clean", "perturbations": []}},
    )
    assert rows[0]["paired_outcome"] == "helped"
    assert rows[0]["instruction_confidence"] == 0.8
    assert validate_paired_rows(rows)["paired_case_count"] == 1


def test_audit_rejects_mismatched_populations(tmp_path: Path) -> None:
    run = _fold(tmp_path)
    predictions = run / "rag_llm" / "predictions.json"
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    payload[0]["incident_id"] = "different"
    _write(predictions, payload)
    artifacts = discover_fold_artifacts([run])
    with pytest.raises(ValueError, match="populations differ"):
        audit_inputs(artifacts, require_four_folds=False)


def test_audit_requires_all_four_folds(tmp_path: Path) -> None:
    run = _fold(tmp_path)
    artifacts = discover_fold_artifacts([run])
    with pytest.raises(ValueError, match="Incomplete folds"):
        audit_inputs(artifacts, require_four_folds=True)

