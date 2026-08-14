import unittest

from src.models import RootCause
from tests.helpers import scenarios


class ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenarios = scenarios()

    def test_has_four_scenarios_for_every_root_cause(self) -> None:
        self.assertEqual(len(self.scenarios), 32)
        self.assertEqual({item.root_cause for item in self.scenarios}, set(RootCause))
        for label in RootCause:
            self.assertEqual(sum(item.root_cause == label for item in self.scenarios), 4)

    def test_source_actions_and_outcomes_are_complete(self) -> None:
        for scenario in self.scenarios:
            names = {action.action_name for action in scenario.actions}
            self.assertEqual(names, set(scenario.action_outcomes))
            self.assertIn(scenario.most_informative_action, names)
            self.assertEqual(
                scenario.action_outcomes[scenario.most_informative_action].outcome_code,
                "diagnostic",
            )

    def test_source_ids_are_unique(self) -> None:
        ids = [scenario.base_scenario_id for scenario in self.scenarios]
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()
