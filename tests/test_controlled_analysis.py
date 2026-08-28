import pytest

from src.controlled_analysis import condition_metrics, paired_vs_none


def row(incident_id, truth, predicted, error=None):
    return {"incident_id": incident_id, "truth": truth, "predicted": predicted, "error": error}


def test_invalid_output_counts_as_incorrect():
    rows = [row("a", "configuration_error", "configuration_error"),
            row("b", "configuration_error", "configuration_error", "invalid")]
    metrics = condition_metrics(rows)
    assert metrics["accuracy"] == 0.5
    assert metrics["valid_output_rate"] == 0.5
    assert metrics["prediction_error_count"] == 1


def test_paired_help_harm_counts():
    base = [row("a", "configuration_error", "network_communication"),
            row("b", "configuration_error", "configuration_error")]
    current = [row("a", "configuration_error", "configuration_error"),
               row("b", "configuration_error", "network_communication")]
    result = paired_vs_none(base, current)
    assert result["helped"] == 1
    assert result["harmed"] == 1
    assert result["net_benefit"] == 0
