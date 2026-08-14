"""Run instruction-only and RAG classification against a local Ollama model."""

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
from src.llm import (
    CachedJsonClient,
    InstructionLLMClassifier,
    OllamaJsonClient,
    RagLLMClassifier,
)
from src.metrics import classification_metrics
from src.scenarios import load_base_scenarios


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Installed Ollama model name")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--seed", type=int, default=175)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rag-k", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "llm-experiments")
    args = parser.parse_args()

    scenarios = load_base_scenarios(ROOT / "data" / "base_scenarios.json")
    records = generate_dataset(scenarios, 12, args.seed)
    splits, _ = split_incidents(records, seed=args.seed, fold_index=args.fold)
    train = splits["train"]
    test = splits["test"][: args.limit] if args.limit else splits["test"]
    config = {
        "provider": "ollama",
        "model": args.model,
        "base_url": args.base_url,
        "seed": args.seed,
        "fold": args.fold,
        "test_count": len(test),
        "rag_k": args.rag_k,
        "temperature": 0,
    }
    run = ExperimentRun(args.output, config)

    base_client = OllamaJsonClient(args.model, args.base_url)
    for name, classifier in (
        (
            "instruction_llm",
            InstructionLLMClassifier(
                CachedJsonClient(base_client, run.path / "cache", "diagnosis-v1")
            ),
        ),
        (
            "rag_llm",
            RagLLMClassifier(
                CachedJsonClient(base_client, run.path / "cache", "rag-diagnosis-v1"),
                k=args.rag_k,
            ).fit(train),
        ),
    ):
        results = classifier.predict([record.incident for record in test])
        metrics = classification_metrics(test, results)
        run.write_json(f"{name}/metrics.json", metrics)
        run.write_predictions(f"{name}/predictions.json", test, results)
        print(json.dumps({"model": name, "metrics": metrics}, indent=2))
    print(run.path)


if __name__ == "__main__":
    main()

