import json
from pathlib import Path

import pytest

from src.controlled_llm import context_hash, predict_with_context, render_controlled_context
from src.controlled_retrieval import CONDITIONS
from scripts.run_controlled_rag_experiments import validate_results
from tests.helpers import records


class FakeClient:
    model_name = "fake"

    def complete_json(self, prompt, schema):
        self.prompt = prompt
        labels = schema["properties"]["probabilities"]["required"]
        evidence = schema["properties"]["supporting_evidence"]["items"]["enum"]
        return {"probabilities": {label: 1 for label in labels}, "supporting_evidence": evidence[:1]}


def test_exact_context_rendering_and_prediction():
    cases = [{"label": "configuration_error", "useful_action": "check", "key_observation": "bad value"}]
    assert render_controlled_context(cases) == "Case 1: label=configuration_error; useful_action=check; result=bad value"
    client = FakeClient()
    result = predict_with_context(client, records(1)[0].incident, cases)
    assert not result.error
    assert "Historical training incidents" in client.prompt
    assert "bad value" in client.prompt


def test_context_hash_is_order_sensitive():
    a = {"label": "a", "useful_action": "x", "key_observation": "1"}
    b = {"label": "b", "useful_action": "y", "key_observation": "2"}
    assert context_hash([a, b]) != context_hash([b, a])


def test_strict_result_validation():
    rows = {condition: [{"incident_id": "i", "error": None}] for condition in CONDITIONS}
    assert validate_results(rows, 1, strict=True)["result_count"] == len(CONDITIONS)
    rows["none"][0]["error"] = "failed"
    with pytest.raises(ValueError, match="Strict validation"):
        validate_results(rows, 1, strict=True)
