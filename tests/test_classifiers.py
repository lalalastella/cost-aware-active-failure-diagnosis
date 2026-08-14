import unittest

from src.classifiers import (
    MajorityClassifier,
    RuleBasedClassifier,
    TfidfLogisticRegressionClassifier,
)
from src.dataset import split_incidents
from src.metrics import classification_metrics
from src.models import DiagnosisResult, ROOT_CAUSES
from src.retrieval import EmbeddingNearestNeighborClassifier
from tests.helpers import records


class ClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.values = records(2)
        cls.splits, _ = split_incidents(cls.values)

    def test_every_offline_classifier_returns_common_result(self) -> None:
        classifiers = [
            MajorityClassifier(),
            RuleBasedClassifier(),
            TfidfLogisticRegressionClassifier(epochs=2),
            EmbeddingNearestNeighborClassifier(k=3),
        ]
        for classifier in classifiers:
            with self.subTest(classifier=classifier.name):
                classifier.fit(self.splits["train"])
                result = classifier.predict_one(self.splits["test"][0].incident)
                self.assertAlmostEqual(sum(result.probabilities.values()), 1.0)
                self.assertEqual(len(result.ranked_causes), 8)

    def test_metric_pipeline_includes_required_metrics(self) -> None:
        classifier = RuleBasedClassifier().fit(self.splits["train"])
        results = classifier.predict([record.incident for record in self.splits["test"]])
        metrics = classification_metrics(self.splits["test"], results)
        self.assertEqual(
            {
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "top_3_recall",
                "confusion_matrix",
            }
            - set(metrics),
            set(),
        )
        self.assertEqual(metrics["sample_count"], 16)
        self.assertTrue(all(item["support"] == 2 for item in metrics["per_label"].values()))

    def test_perfect_predictions_recompute_to_one(self) -> None:
        results = []
        for record in self.splits["test"]:
            probabilities = {cause.value: 0.0 for cause in ROOT_CAUSES}
            probabilities[record.root_cause.value] = 1.0
            results.append(DiagnosisResult(probabilities))
        metrics = classification_metrics(self.splits["test"], results)
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["top_3_recall"], 1.0)
        self.assertEqual(
            sum(sum(row) for row in metrics["confusion_matrix"]),
            len(self.splits["test"]),
        )


if __name__ == "__main__":
    unittest.main()
