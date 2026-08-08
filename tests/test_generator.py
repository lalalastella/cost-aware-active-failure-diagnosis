import unittest
from pathlib import Path

from src.generator import generate_dataset
from src.models import incident_to_dict
from src.scenarios import load_base_scenarios


SCENARIO_PATH = Path(__file__).parents[1] / "data" / "base_scenarios.json"


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenarios = load_base_scenarios(SCENARIO_PATH)

    def test_same_seed_produces_same_dataset(self) -> None:
        first = [incident_to_dict(x) for x in generate_dataset(self.scenarios, 3, 175)]
        second = [incident_to_dict(x) for x in generate_dataset(self.scenarios, 3, 175)]
        self.assertEqual(first, second)

    def test_expected_number_of_unique_incidents(self) -> None:
        incidents = generate_dataset(self.scenarios, 12, 175)
        self.assertEqual(len(incidents), 384)
        self.assertEqual(len({x.incident_id for x in incidents}), 384)

    def test_missing_field_variants_still_satisfy_schema(self) -> None:
        incidents = generate_dataset(self.scenarios, 12, 175)
        self.assertTrue(any(item.stack_trace is None for item in incidents))
        self.assertTrue(any(item.http_status is None for item in incidents))
        self.assertTrue(any(not item.configuration for item in incidents))
        self.assertTrue(any(not item.resource_usage for item in incidents))
        self.assertTrue(any(not item.service_health for item in incidents))

    def test_http_status_is_not_numerically_jittered(self) -> None:
        incidents = generate_dataset(self.scenarios, 12, 175)
        expected = {
            scenario.base_scenario_id: scenario.initial_evidence.get("http_status")
            for scenario in self.scenarios
        }
        for incident in incidents:
            if incident.http_status is not None:
                self.assertEqual(
                    incident.http_status,
                    expected[incident.base_scenario_id],
                )


if __name__ == "__main__":
    unittest.main()
