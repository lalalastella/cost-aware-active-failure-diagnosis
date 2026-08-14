import unittest

from src.features import evidence_items, incident_to_text
from tests.helpers import records


class FeatureTests(unittest.TestCase):
    def test_features_exclude_ids_labels_and_oracle_observations(self) -> None:
        record = records(1)[0]
        rendered = incident_to_text(record.incident)
        self.assertNotIn(record.incident_id, rendered)
        self.assertNotIn(record.base_scenario_id, rendered)
        self.assertNotIn(record.root_cause.value, rendered)
        future = record.oracle.action_outcomes[record.oracle.most_informative_action].observation
        self.assertNotIn(future, rendered)

    def test_evidence_ids_are_stable_and_unique(self) -> None:
        items = evidence_items(records(1)[0].incident)
        ids = [item.evidence_id for item in items]
        self.assertEqual(len(ids), len(set(ids)))


if __name__ == "__main__":
    unittest.main()

