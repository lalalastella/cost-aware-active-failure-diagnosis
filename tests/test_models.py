import unittest

from src.models import (
    DiagnosisResult,
    DiagnosticAction,
    ROOT_CAUSES,
    incident_from_public_dict,
    incident_to_public_dict,
)
from tests.helpers import records


class ModelTests(unittest.TestCase):
    def test_action_cost_must_be_integer_on_normalized_scale(self) -> None:
        for invalid in (0, 6, True, 1.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                DiagnosticAction("unsafe_cost", invalid)

    def test_public_action_has_no_future_observation(self) -> None:
        action = DiagnosticAction("check_service_health", 1, "Health check description")
        self.assertFalse(hasattr(action, "observation_if_executed"))

    def test_public_round_trip_excludes_oracle_fields(self) -> None:
        record = records(1)[0]
        payload = incident_to_public_dict(record.incident)
        rendered = str(payload)
        self.assertNotIn("root_cause", payload)
        self.assertNotIn("action_outcomes", payload)
        self.assertNotIn(record.oracle.source_scenario_id, rendered)
        restored = incident_from_public_dict(payload)
        self.assertEqual(restored.incident_id, record.incident_id)

    def test_diagnosis_requires_all_labels_and_normalized_probabilities(self) -> None:
        uniform = {cause.value: 1 / len(ROOT_CAUSES) for cause in ROOT_CAUSES}
        result = DiagnosisResult(uniform)
        self.assertIn(result.predicted_label, uniform)
        with self.assertRaises(ValueError):
            DiagnosisResult({"configuration_error": 1.0})


if __name__ == "__main__":
    unittest.main()

