import json
import tempfile
import unittest
from unittest.mock import patch

from src.classifiers import LABELS
from src.llm import (
    CachedJsonClient,
    DIAGNOSIS_SCHEMA,
    InstructionLLMClassifier,
    OllamaJsonClient,
    RagLLMClassifier,
    diagnosis_schema,
)
from tests.helpers import records


class FakeClient:
    model_name = "fake-json-model"

    def __init__(self) -> None:
        self.prompts = []
        self.calls = 0

    def complete_json(self, prompt, schema):
        self.calls += 1
        self.prompts.append(prompt)
        probability = 1 / len(LABELS)
        return {
            "probabilities": {label: probability for label in LABELS},
            "supporting_evidence": [],
        }


class FailingClient:
    model_name = "failing-model"

    def complete_json(self, prompt, schema):
        raise RuntimeError("provider unavailable")


class BracketedEvidenceClient(FakeClient):
    def complete_json(self, prompt, schema):
        payload = super().complete_json(prompt, schema)
        payload["supporting_evidence"] = ["[logs.0]"]
        return payload


class FakeHttpResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        probability = 1 / len(LABELS)
        content = json.dumps(
            {
                "probabilities": {label: probability for label in LABELS},
                "supporting_evidence": [],
            }
        )
        return json.dumps({"message": {"content": content}, "done_reason": "stop"}).encode()


class LlmTests(unittest.TestCase):
    def test_diagnosis_schema_declares_all_required_probability_fields(self) -> None:
        probabilities = DIAGNOSIS_SCHEMA["properties"]["probabilities"]
        self.assertEqual(set(probabilities["required"]), set(LABELS))
        self.assertEqual(set(probabilities["properties"]), set(LABELS))
        for label in LABELS:
            self.assertEqual(probabilities["properties"][label]["type"], "number")

    def test_incident_schema_enumerates_only_visible_evidence_ids(self) -> None:
        incident = records(1)[0].incident
        allowed = diagnosis_schema(incident)["properties"]["supporting_evidence"][
            "items"
        ]["enum"]
        self.assertIn("logs.0", allowed)
        self.assertNotIn("[logs.0]", allowed)
        self.assertNotIn("incident_id", allowed)
        self.assertEqual(
            diagnosis_schema(incident)["properties"]["supporting_evidence"]["maxItems"],
            3,
        )

    @patch("src.llm.urllib.request.urlopen", return_value=FakeHttpResponse())
    def test_ollama_request_disables_thinking_and_sets_context(self, mocked_urlopen) -> None:
        client = OllamaJsonClient("small-model", num_ctx=2048, seed=19)
        response = client.complete_json("diagnose", DIAGNOSIS_SCHEMA)
        request = mocked_urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(set(response["probabilities"]), set(LABELS))
        self.assertFalse(payload["think"])
        self.assertEqual(payload["options"]["num_ctx"], 2048)
        self.assertEqual(payload["options"]["num_predict"], 512)
        self.assertEqual(payload["options"]["seed"], 19)

    def test_instruction_prompt_contains_public_evidence_only(self) -> None:
        record = records(1)[0]
        client = FakeClient()
        result = InstructionLLMClassifier(client).predict_one(record.incident)
        prompt = client.prompts[0]
        self.assertIsNone(result.error)
        self.assertNotIn(record.incident_id, prompt)
        self.assertNotIn(record.oracle.source_scenario_id, prompt)
        self.assertNotIn(
            record.oracle.action_outcomes[record.oracle.most_informative_action].observation,
            prompt,
        )

    def test_bracketed_evidence_ids_are_normalized(self) -> None:
        record = records(1)[0]
        self.assertTrue(record.incident.logs)
        result = InstructionLLMClassifier(BracketedEvidenceClient()).predict_one(
            record.incident
        )
        self.assertIsNone(result.error)
        self.assertEqual(result.supporting_evidence, ("logs.0",))

    def test_rag_prompt_contains_only_training_case_truth(self) -> None:
        values = records(1)
        client = FakeClient()
        classifier = RagLLMClassifier(client, k=2).fit(values[:24])
        result = classifier.predict_one(values[24].incident)
        self.assertIsNone(result.error)
        self.assertIn("Historical training incidents", client.prompts[0])

    def test_cache_avoids_duplicate_provider_calls(self) -> None:
        client = FakeClient()
        with tempfile.TemporaryDirectory() as directory:
            cached = CachedJsonClient(client, directory, "test-v1")
            schema = {"type": "object"}
            first = cached.complete_json("same prompt", schema)
            second = cached.complete_json("same prompt", schema)
            self.assertEqual(first, second)
            self.assertEqual(client.calls, 1)
            self.assertFalse(cached.audits[0].cache_hit)
            self.assertTrue(cached.audits[1].cache_hit)

    def test_cache_audits_failed_provider_calls(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cached = CachedJsonClient(FailingClient(), directory, "test-v1")
            with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
                cached.complete_json("prompt", {"type": "object"})
            self.assertEqual(len(cached.audits), 1)
            self.assertIn("provider unavailable", cached.audits[0].error)
            self.assertFalse(cached.audits[0].cache_hit)


if __name__ == "__main__":
    unittest.main()

