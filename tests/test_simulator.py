import unittest

from src.models import DiagnosticAction, DiagnosticState, Incident, RootCause
from src.simulator import InvalidDiagnosticAction, execute_action


def make_state() -> DiagnosticState:
    action = DiagnosticAction("check_service_health", 2, "dependency is unavailable")
    incident = Incident(
        incident_id="incident-1",
        base_scenario_id="dependency-1",
        root_cause=RootCause.EXTERNAL_DEPENDENCY_FAILURE,
        logs=[],
        error_message=None,
        stack_trace=None,
        http_status=502,
        configuration={},
        resource_usage={},
        service_health={},
        available_actions=[action],
        action_outcomes={action.action_name: action.observation_if_executed},
        irrelevant_evidence=[],
    )
    return DiagnosticState(incident=incident)


class SimulatorTests(unittest.TestCase):
    def test_execute_returns_observation_and_tracks_cost(self) -> None:
        state = make_state()
        observation = execute_action(state, "check_service_health")
        self.assertEqual(observation, "dependency is unavailable")
        self.assertEqual(state.incident.observations, [observation])
        self.assertEqual(state.action_count, 1)
        self.assertEqual(state.accumulated_cost, 2)

    def test_action_cannot_be_executed_twice(self) -> None:
        state = make_state()
        execute_action(state, "check_service_health")
        with self.assertRaises(InvalidDiagnosticAction):
            execute_action(state, "check_service_health")


if __name__ == "__main__":
    unittest.main()

