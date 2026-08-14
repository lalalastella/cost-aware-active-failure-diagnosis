import unittest
from collections import defaultdict

from src.dataset import split_incidents
from src.metrics import retrieval_metrics
from src.retrieval import TfidfRetriever
from tests.helpers import records


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits, _ = split_incidents(records(2))
        cls.retriever = TfidfRetriever().fit(cls.splits["train"])

    def test_index_has_one_case_per_training_scenario(self) -> None:
        self.assertEqual(
            len(self.retriever.records),
            len({record.base_scenario_id for record in self.splits["train"]}),
        )

    def test_results_are_scenario_unique_and_auditable(self) -> None:
        query = self.splits["test"][0]
        cases = self.retriever.retrieve(query.incident, 5)
        self.assertEqual(len(cases), 5)
        self.assertEqual(len({case.base_scenario_id for case in cases}), 5)
        self.assertTrue(all(case.key_observation for case in cases))

    def test_retrieval_metrics_are_bounded(self) -> None:
        retrieved = [self.retriever.retrieve(record.incident, 3) for record in self.splits["test"]]
        relevant = defaultdict(set)
        for record in self.splits["train"]:
            relevant[record.root_cause.value].add(record.base_scenario_id)
        metrics = retrieval_metrics(self.splits["test"], retrieved, relevant, 3)
        for key in ("precision_at_k", "recall_at_k", "mean_reciprocal_rank"):
            self.assertGreaterEqual(metrics[key], 0)
            self.assertLessEqual(metrics[key], 1)


if __name__ == "__main__":
    unittest.main()

