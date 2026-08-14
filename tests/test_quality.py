import unittest

from src.quality import audit_records
from tests.helpers import records


class QualityTests(unittest.TestCase):
    def test_full_variant_set_passes_grouped_evaluation_checks(self) -> None:
        report = audit_records(records(12))
        self.assertTrue(report["ready_for_grouped_evaluation"])
        self.assertEqual(report["duplicate_feature_row_count"], 0)
        self.assertEqual(set(report["label_scenario_support"].values()), {4})


if __name__ == "__main__":
    unittest.main()

