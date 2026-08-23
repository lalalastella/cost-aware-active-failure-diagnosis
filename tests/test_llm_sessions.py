from __future__ import annotations

from pathlib import Path

from src.llm_sessions import AGGREGATE_METRICS, aggregate_session, write_json


def _make_fold(session: Path, fold: int) -> Path:
    fold_dir = session / f"fold_{fold}"
    write_json(
        fold_dir / "manifest.json",
        {
            "run_id": f"legacy_{fold}",
            "config": {
                "model": "test:2b",
                "fold": fold,
                "test_count": 1,
                "test_label_counts": {"configuration_error": 1},
                "test_variant_counts": {"clean": 1},
            },
        },
    )
    for condition in ("instruction_llm", "rag_llm"):
        accuracy = 0.0 if condition == "instruction_llm" else 1.0
        write_json(
            fold_dir / condition / "metrics.json",
            {name: accuracy for name in AGGREGATE_METRICS},
        )
        write_json(
            fold_dir / condition / "execution.json",
            {
                "prediction_error_count": 0,
                "provider_error_count": 0,
                "mean_latency_seconds": 0.1,
                "total_latency_seconds": 0.1,
            },
        )
        write_json(
            fold_dir / condition / "predictions.json",
            [
                {
                    "incident_id": f"incident_{fold}",
                    "base_scenario_id": f"scenario_{fold}",
                    "truth": "configuration_error",
                    "predicted": (
                        "configuration_error"
                        if condition == "rag_llm"
                        else "network_communication"
                    ),
                }
            ],
        )
        write_json(fold_dir / condition / "audits.json", [{}])
    return fold_dir


def test_aggregate_full_session_writes_clear_summary(tmp_path: Path) -> None:
    session = tmp_path / "full_run_test-2b_20260820T000000Z"
    fold_dirs = [_make_fold(session, fold) for fold in range(4)]

    summary = aggregate_session(
        session,
        fold_dirs,
        mode="full",
        model="test:2b",
    )

    assert summary["status"] == "complete"
    assert summary["fold_count"] == 4
    assert summary["coverage"]["prediction_count_across_conditions"] == 8
    assert summary["conditions"]["instruction_llm"]["pooled_accuracy"] == 0.0
    assert summary["conditions"]["rag_llm"]["pooled_accuracy"] == 1.0
    markdown = (session / "aggregate-summary.md").read_text(encoding="utf-8")
    assert "## Per-fold comparison" in markdown
    assert "| 3 | 0.000 | 1.000 | +1.000 |" in markdown
    assert (session / "session-manifest.json").exists()
