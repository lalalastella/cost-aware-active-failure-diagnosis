import pytest

from src.selective_rag import FEATURE_NAMES, evaluate_decisions, gate_features, validate_grouped_rows


def sample():
    return {"incident_id":"i", "base_scenario_id":"s", "true_label":"configuration_error",
            "instruction_prediction":"network_communication", "rag_prediction":"configuration_error",
            "instruction_confidence":0.4, "instruction_entropy":1.0,
            "instruction_latency_seconds":1.0, "rag_latency_seconds":2.0,
            "model_name":"m", "retrieved_cases":[
                {"label":"configuration_error","similarity":0.5},
                {"label":"configuration_error","similarity":0.4},
                {"label":"network_communication","similarity":0.3}]}


def test_gate_features_are_deployable_shape():
    values = gate_features(sample())
    assert len(values) == len(FEATURE_NAMES)
    assert values[3] == pytest.approx(0.1)
    assert values[4] == pytest.approx(2 / 3)


def test_selected_rag_tracks_help_and_cost():
    result = evaluate_decisions([sample()], [True])
    assert result["accuracy"] == 1
    assert result["helped"] == 1
    assert result["rag_invocation_rate"] == 1
    assert result["mean_sequential_latency_seconds"] == 3


def test_group_validator_rejects_incomplete_input():
    with pytest.raises(ValueError, match="Expected 384"):
        validate_grouped_rows([sample()])
