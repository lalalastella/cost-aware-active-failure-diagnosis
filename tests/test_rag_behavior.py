from __future__ import annotations

from src.rag_behavior import (
    analyze_rows,
    compare_tfidf_scenarios,
    outcome_summary,
    scenario_bootstrap,
)


def _row(model: str, scenario: str, outcome: str) -> dict[str, object]:
    truth = "configuration_error"
    predictions = {
        "helped": ("network_communication", truth),
        "harmed": (truth, "network_communication"),
        "both_correct": (truth, truth),
        "both_wrong": ("network_communication", "network_communication"),
    }
    instruction, rag = predictions[outcome]
    return {
        "model_name": model,
        "fold": 0,
        "base_scenario_id": scenario,
        "variant_type": "clean",
        "true_label": truth,
        "instruction_prediction": instruction,
        "rag_prediction": rag,
        "paired_outcome": outcome,
        "retrieved_cases": [],
    }


def test_outcome_summary_computes_net_benefit() -> None:
    rows = [_row("2b", "s1", "helped"), _row("2b", "s2", "harmed"), _row("2b", "s3", "both_correct")]
    result = outcome_summary(rows)
    assert result["instruction_accuracy"] == 2 / 3
    assert result["rag_accuracy"] == 2 / 3
    assert result["net_benefit"] == 0.0


def test_analysis_and_bootstrap_are_deterministic() -> None:
    rows = [
        _row("2b", "s1", "harmed"),
        _row("2b", "s2", "both_wrong"),
        _row("9b", "s1", "helped"),
        _row("9b", "s2", "both_correct"),
    ]
    analysis = analyze_rows(rows)
    assert analysis["by_model"]["2b"]["net_benefit"] == -0.5
    assert analysis["by_model"]["9b"]["net_benefit"] == 0.5
    first = scenario_bootstrap(rows, samples=100, seed=175)
    second = scenario_bootstrap(rows, samples=100, seed=175)
    assert first == second
    assert first["model_difference"]["point_estimate"] == 1.0


def test_compare_tfidf_scenarios_identifies_losses() -> None:
    rows = [
        {**_row("9b", "s1", "both_wrong"), "incident_id": "i1", "rag_confidence": 0.7, "instruction_confidence": 0.6},
        {**_row("9b", "s2", "both_correct"), "incident_id": "i2", "rag_confidence": 0.8, "instruction_confidence": 0.7},
    ]
    tfidf = [
        {"incident_id": "i1", "truth": "configuration_error", "predicted": "configuration_error"},
        {"incident_id": "i2", "truth": "configuration_error", "predicted": "configuration_error"},
    ]
    result = compare_tfidf_scenarios(rows, tfidf, model="9b")
    assert result["counts"] == {"rag_wins": 0, "tie": 1, "tfidf_wins": 1}
    assert result["tfidf_favored_scenarios"][0]["base_scenario_id"] == "s1"
