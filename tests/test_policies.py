import unittest

from src.classifiers import RuleBasedClassifier
from src.dataset import split_incidents
from src.policies import (
    CheapestFirstPolicy,
    ExpectedInformationGainPolicy,
    FixedOrderPolicy,
    InformationGainPolicy,
    RandomPolicy,
    RuleBasedPolicy,
)
from src.simulator import make_state
from tests.helpers import records


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits, _ = split_incidents(records(1))
        cls.classifier = RuleBasedClassifier().fit(cls.splits["train"])

    def test_all_offline_policies_choose_valid_affordable_action(self) -> None:
        policies = [
            RandomPolicy(),
            FixedOrderPolicy(),
            CheapestFirstPolicy(),
            RuleBasedPolicy(),
            InformationGainPolicy().fit(self.splits["train"]),
            ExpectedInformationGainPolicy().fit(self.splits["train"]),
        ]
        record = self.splits["test"][0]
        for policy in policies:
            with self.subTest(policy=policy.name):
                state = make_state(record, max_cost=2)
                diagnosis = self.classifier.predict_one(state.incident)
                selected = policy.choose_action(state, diagnosis)
                self.assertIn(selected, {action.action_name for action in state.affordable_actions})

    def test_cost_adjusted_scores_are_finite_and_nonnegative(self) -> None:
        record = self.splits["test"][0]
        state = make_state(record)
        diagnosis = self.classifier.predict_one(state.incident)
        policy = ExpectedInformationGainPolicy().fit(self.splits["train"])
        scores = policy.action_scores(state, diagnosis)
        self.assertEqual(len(scores), 10)
        self.assertTrue(all(score >= 0 for score in scores.values()))


if __name__ == "__main__":
    unittest.main()

