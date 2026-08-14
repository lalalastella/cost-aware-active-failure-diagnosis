"""Run the optional sentence-transformer nearest-neighbor baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.artifacts import ExperimentRun
from src.dataset import split_incidents
from src.generator import generate_dataset
from src.metrics import classification_metrics
from src.retrieval import SentenceTransformerNearestNeighborClassifier
from src.scenarios import load_base_scenarios


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=175)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "embedding-experiments",
    )
    args = parser.parse_args()
    scenarios = load_base_scenarios(ROOT / "data" / "base_scenarios.json")
    records = generate_dataset(scenarios, 12, args.seed)
    splits, _ = split_incidents(records, seed=args.seed, fold_index=args.fold)
    config = {
        "model": args.model,
        "k": args.k,
        "seed": args.seed,
        "fold": args.fold,
    }
    run = ExperimentRun(args.output, config)
    classifier = SentenceTransformerNearestNeighborClassifier(args.model, args.k).fit(
        splits["train"]
    )
    results = classifier.predict([record.incident for record in splits["test"]])
    metrics = classification_metrics(splits["test"], results)
    run.write_json("metrics.json", metrics)
    run.write_predictions("predictions.json", splits["test"], results)
    print(json.dumps(metrics, indent=2))
    print(run.path)


if __name__ == "__main__":
    main()

