import unittest

from src.classifiers import RuleBasedClassifier
from src.policies import CheapestFirstPolicy
from src.simulator import (
    InvalidDiagnosticAction,
    execute_action,
    make_state,
    run_episode,
)
from tests.helpers import records


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.values = records(1)

    def test_execution_reveals_private_observation_and_tracks_cost(self) -> None:
        record = self.values[0]
        state = make_state(record)
        action = state.remaining_actions[0]
        expected = state.oracle.action_outcomes[action.action_name].observation
        observation = execute_action(state, action.action_name)
        self.assertEqual(observation, expected)
        self.assertEqual(state.action_count, 1)
        self.assertEqual(state.accumulated_cost, action.cost)
        self.assertNotIn(action.action_name, {item.action_name for item in state.remaining_actions})

    def test_repeated_or_over_budget_action_is_rejected(self) -> None:
        state = make_state(self.values[0], max_actions=1)
        action = state.affordable_actions[0].action_name
        execute_action(state, action)
        with self.assertRaises(InvalidDiagnosticAction):
            execute_action(state, action)

    def test_states_are_isolated_between_policies(self) -> None:
        record = self.values[0]
        first = make_state(record)
        execute_action(first, first.remaining_actions[0].action_name)
        second = make_state(record)
        self.assertEqual(second.incident.observations, [])

    def test_episode_produces_auditable_trace(self) -> None:
        classifier = RuleBasedClassifier().fit(self.values)
        episode = run_episode(
            self.values[0],
            classifier,
            CheapestFirstPolicy(),
            confidence_threshold=1.0,
            max_actions=2,
            max_cost=3,
            min_actions=1,
        )
        self.assertGreaterEqual(episode.action_count, 1)
        self.assertEqual(len(episode.steps), episode.action_count)
        self.assertEqual(episode.steps[-1].accumulated_cost, episode.accumulated_cost)


if __name__ == "__main__":
    unittest.main()

