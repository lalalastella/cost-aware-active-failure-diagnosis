import unittest

from src.models import DiagnosticAction, Incident, RootCause


class ModelTests(unittest.TestCase):
    def test_action_cost_must_use_normalized_scale(self) -> None:
        with self.assertRaises(ValueError):
            DiagnosticAction("unsafe_cost", 0, "result")

    def test_incident_requires_outcome_for_every_action(self) -> None:
        action = DiagnosticAction("check_service_health", 1, "healthy")
        with self.assertRaisesRegex(ValueError, "missing action outcomes"):
            Incident(
                incident_id="incident-1",
                base_scenario_id="scenario-1",
                root_cause=RootCause.EXTERNAL_DEPENDENCY_FAILURE,
                logs=[],
                error_message=None,
                stack_trace=None,
                http_status=None,
                configuration={},
                resource_usage={},
                service_health={},
                available_actions=[action],
                action_outcomes={},
                irrelevant_evidence=[],
            )


if __name__ == "__main__":
    unittest.main()

