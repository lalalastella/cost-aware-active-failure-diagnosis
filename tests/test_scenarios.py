import unittest
from pathlib import Path

from src.models import RootCause
from src.scenarios import load_base_scenarios


SCENARIO_PATH = Path(__file__).parents[1] / "data" / "base_scenarios.json"


class ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scenarios = load_base_scenarios(SCENARIO_PATH)

    def test_has_four_scenarios_for_every_root_cause(self) -> None:
        self.assertEqual(len(self.scenarios), 32)
        self.assertEqual({item.root_cause for item in self.scenarios}, set(RootCause))
        for label in RootCause:
            self.assertEqual(
                sum(item.root_cause == label for item in self.scenarios),
                4,
            )

    def test_scenario_ids_are_unique(self) -> None:
        ids = [item.base_scenario_id for item in self.scenarios]
        self.assertEqual(len(ids), len(set(ids)))

    def test_actions_and_outcomes_are_complete(self) -> None:
        for scenario in self.scenarios:
            self.assertGreaterEqual(len(scenario.actions), 3)
            self.assertLessEqual(len(scenario.actions), 5)
            self.assertIn(
                scenario.most_informative_action,
                {action.action_name for action in scenario.actions},
            )

    def test_labels_do_not_appear_verbatim_in_visible_text(self) -> None:
        for scenario in self.scenarios:
            evidence = scenario.initial_evidence
            visible = " ".join(
                [*evidence.get("logs", []), evidence.get("error_message") or ""]
            ).lower()
            self.assertNotIn(scenario.root_cause.value, visible)


if __name__ == "__main__":
    unittest.main()
