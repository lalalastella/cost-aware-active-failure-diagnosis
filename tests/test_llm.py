import tempfile
import unittest

from src.classifiers import LABELS
from src.llm import (
    CachedJsonClient,
    InstructionLLMClassifier,
    RagLLMClassifier,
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


class LlmTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()

