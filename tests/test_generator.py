import unittest

from src.actions import ACTION_CATALOG
from src.generator import VARIANT_PLANS, generate_dataset
from src.models import incident_to_public_dict, oracle_to_dict
from tests.helpers import scenarios


class GeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenarios = scenarios()

    def test_same_seed_produces_same_public_and_private_records(self) -> None:
        first = generate_dataset(self.scenarios, 3, 175)
        second = generate_dataset(self.scenarios, 3, 175)
        self.assertEqual(
            [incident_to_public_dict(x.incident) for x in first],
            [incident_to_public_dict(x.incident) for x in second],
        )
        self.assertEqual([oracle_to_dict(x) for x in first], [oracle_to_dict(x) for x in second])

    def test_expected_number_balance_and_opaque_ids(self) -> None:
        values = generate_dataset(self.scenarios, 12, 175)
        self.assertEqual(len(values), 384)
        self.assertEqual(len({x.incident_id for x in values}), 384)
        self.assertTrue(all(x.base_scenario_id.startswith("scenario_") for x in values))
        self.assertTrue(all(not x.base_scenario_id.startswith("auth") for x in values))

    def test_uniform_action_catalog_and_private_outcomes(self) -> None:
        for record in generate_dataset(self.scenarios, 1, 175):
            self.assertEqual(
                {item.action_name for item in record.incident.available_actions},
                set(ACTION_CATALOG),
            )
            self.assertEqual(set(record.oracle.action_outcomes), set(ACTION_CATALOG))
            payload = incident_to_public_dict(record.incident)
            self.assertTrue(
                all("observation" not in action for action in payload["available_actions"])
            )

    def test_paired_robustness_variants_are_tagged(self) -> None:
        values = generate_dataset(self.scenarios, len(VARIANT_PLANS), 175)
        first_scenario = values[0].base_scenario_id
        observed = {
            record.variant_metadata.variant_type
            for record in values
            if record.base_scenario_id == first_scenario
        }
        self.assertEqual(observed, {plan[0] for plan in VARIANT_PLANS})


if __name__ == "__main__":
    unittest.main()
