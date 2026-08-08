import tempfile
import unittest
from pathlib import Path

from src.dataset import split_incidents, write_dataset
from src.generator import generate_dataset
from src.scenarios import load_base_scenarios
from src.validation import validate_dataset


SCENARIO_PATH = Path(__file__).parents[1] / "data" / "base_scenarios.json"


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        scenarios = load_base_scenarios(SCENARIO_PATH)
        cls.incidents = generate_dataset(scenarios, 12, 175)

    def test_scenario_splits_have_no_overlap(self) -> None:
        splits, assignments = split_incidents(self.incidents, 175)
        self.assertEqual([len(assignments[name]) for name in ("train", "validation", "test")], [22, 5, 5])
        self.assertFalse(assignments["train"] & assignments["validation"])
        self.assertFalse(assignments["train"] & assignments["test"])
        self.assertFalse(assignments["validation"] & assignments["test"])
        for name, values in splits.items():
            self.assertTrue({item.base_scenario_id for item in values} <= assignments[name])
        held_out_labels = {
            item.root_cause for name in ("validation", "test") for item in splits[name]
        }
        self.assertEqual(len(held_out_labels), 8)

    def test_dataset_passes_validation(self) -> None:
        _, assignments = split_incidents(self.incidents, 175)
        report = validate_dataset(self.incidents, assignments)
        self.assertEqual(report.incident_count, 384)
        self.assertEqual(report.scenario_count, 32)
        self.assertEqual(set(report.label_counts.values()), {48})

    def test_export_writes_all_split_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            metadata = write_dataset(directory, self.incidents, 175, 12)
            for filename in ("incidents.json", "train.json", "validation.json", "test.json", "metadata.json"):
                self.assertTrue((Path(directory) / filename).is_file())
            self.assertEqual(metadata["incident_count"], 384)


if __name__ == "__main__":
    unittest.main()
