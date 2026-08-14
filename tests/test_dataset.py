import json
import tempfile
import unittest
from pathlib import Path

from src.dataset import (
    load_exported_records,
    make_stratified_group_folds,
    split_incidents,
    write_dataset,
)
from src.models import ROOT_CAUSES
from src.validation import validate_dataset
from tests.helpers import records


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = records(2)

    def test_four_group_folds_each_cover_all_labels(self) -> None:
        folds = make_stratified_group_folds(self.records, 4, 175)
        self.assertEqual([len(fold) for fold in folds], [8, 8, 8, 8])
        self.assertFalse(any(folds[i] & folds[j] for i in range(4) for j in range(i + 1, 4)))
        labels = {record.base_scenario_id: record.root_cause for record in self.records}
        for fold in folds:
            self.assertEqual({labels[scenario_id] for scenario_id in fold}, set(ROOT_CAUSES))

    def test_default_split_is_16_8_8_with_every_label(self) -> None:
        splits, assignments = split_incidents(self.records, 175)
        self.assertEqual([len(assignments[name]) for name in ("train", "validation", "test")], [16, 8, 8])
        validate_dataset(self.records, assignments)
        self.assertEqual([len(splits[name]) for name in ("train", "validation", "test")], [32, 16, 16])

    def test_export_separates_public_labels_and_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            metadata = write_dataset(directory, self.records, 175, 2)
            public = json.loads((Path(directory) / "test.json").read_text())
            labels = json.loads((Path(directory) / "private" / "labels.json").read_text())
            oracle = json.loads((Path(directory) / "private" / "oracle.json").read_text())
            self.assertNotIn("root_cause", public[0])
            self.assertNotIn("action_outcomes", public[0])
            self.assertIn("root_cause", labels[0])
            self.assertNotIn("root_cause", oracle[0])
            self.assertIn("action_outcomes", oracle[0])
            self.assertEqual(metadata["splits"]["test"]["scenario_count"], 8)
            loaded = load_exported_records(directory, "test")
            self.assertEqual(len(loaded), 16)


if __name__ == "__main__":
    unittest.main()
