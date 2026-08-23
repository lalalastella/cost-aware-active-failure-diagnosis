"""Run instruction-only and RAG classification against a local Ollama model."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.artifacts import ExperimentRun
from src.dataset import split_incidents
from src.generator import generate_dataset
from src.llm import (
    CachedJsonClient,
    InstructionLLMClassifier,
    OllamaJsonClient,
    PROMPT_VERSION,
    RAG_PROMPT_VERSION,
    RagLLMClassifier,
)
from src.llm_sessions import safe_name, unique_run_name
from src.metrics import classification_metrics
from src.models import DiagnosisResult, IncidentRecord
from src.scenarios import load_base_scenarios


def balanced_sample(
    records: Sequence[IncidentRecord], limit: int | None
) -> list[IncidentRecord]:
    """Select a deterministic, label-balanced smoke sample.

    The clean variant is selected first within each label. Ground truth is used
    only to construct the evaluation sample and is never included in prompts.
    """

    if limit is None:
        return list(records)
    if limit < 1:
        raise ValueError("limit must be positive")
    by_label: defaultdict[str, list[IncidentRecord]] = defaultdict(list)
    for record in records:
        by_label[record.root_cause.value].append(record)
    for values in by_label.values():
        values.sort(
            key=lambda record: (
                record.variant_metadata.variant_type != "clean",
                record.variant_metadata.variant_index,
                record.incident_id,
            )
        )
    selected: list[IncidentRecord] = []
    labels = sorted(by_label)
    offset = 0
    while len(selected) < min(limit, len(records)):
        added = False
        for label in labels:
            values = by_label[label]
            if offset < len(values):
                selected.append(values[offset])
                added = True
                if len(selected) == min(limit, len(records)):
                    break
        if not added:
            break
        offset += 1
    return selected


def execution_summary(
    results: Sequence[DiagnosisResult], client: CachedJsonClient
) -> dict[str, Any]:
    errors = [result.error for result in results if result.error]
    latencies = [audit.latency_seconds for audit in client.audits]
    return {
        "prediction_count": len(results),
        "prediction_error_count": len(errors),
        "prediction_error_rate": len(errors) / len(results) if results else 0.0,
        "provider_call_count": sum(not audit.cache_hit for audit in client.audits),
        "provider_error_count": sum(audit.error is not None for audit in client.audits),
        "cache_hit_count": sum(audit.cache_hit for audit in client.audits),
        "total_latency_seconds": sum(latencies),
        "mean_latency_seconds": sum(latencies) / len(latencies) if latencies else 0.0,
        "approximate_input_tokens": sum(
            audit.approximate_input_tokens for audit in client.audits
        ),
        "errors": dict(sorted(Counter(errors).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare one frozen Ollama model with and without training-only RAG."
    )
    parser.add_argument("--model", required=True, help="Installed Ollama model name")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--seed", type=int, default=175)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument(
        "--limit",
        type=int,
        help="Smoke-test size; samples labels round-robin and prefers clean variants",
    )
    parser.add_argument("--rag-k", type=int, default=3)
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=4096,
        help="Ollama context window; 4096 is the low-memory default",
    )
    parser.add_argument(
        "--num-predict",
        type=int,
        default=512,
        help="Maximum generated tokens; guards small models against runaway JSON",
    )
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable model thinking (off by default for reliable structured output)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Return a non-zero exit code if any prediction falls back after an error",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "llm-experiments")
    parser.add_argument(
        "--run-id",
        help="Exact output folder name (used by the grouped multi-fold launcher)",
    )
    parser.add_argument(
        "--session-id",
        help="Optional logical parent-session ID recorded in the run manifest",
    )
    args = parser.parse_args()

    scenarios = load_base_scenarios(ROOT / "data" / "base_scenarios.json")
    records = generate_dataset(scenarios, 12, args.seed)
    splits, _ = split_incidents(records, seed=args.seed, fold_index=args.fold)
    train = splits["train"]
    test = balanced_sample(splits["test"], args.limit)
    config = {
        "provider": "ollama",
        "model": args.model,
        "base_url": args.base_url,
        "seed": args.seed,
        "fold": args.fold,
        "test_count": len(test),
        "rag_k": args.rag_k,
        "temperature": 0,
        "num_ctx": args.num_ctx,
        "num_predict": args.num_predict,
        "think": args.think,
        "strict": args.strict,
        "run_scope": (
            "smoke"
            if args.limit
            else ("full_fold" if args.session_id else "independent_fold")
        ),
        "session_id": args.session_id,
        "prompt_versions": {
            "instruction_llm": PROMPT_VERSION,
            "rag_llm": RAG_PROMPT_VERSION,
        },
        "sample_method": "label_round_robin_clean_first" if args.limit else "full_test_fold",
        "test_label_counts": dict(
            sorted(Counter(record.root_cause.value for record in test).items())
        ),
        "test_variant_counts": dict(
            sorted(Counter(record.variant_metadata.variant_type for record in test).items())
        ),
    }
    run_id = args.run_id or unique_run_name(
        args.output,
        f"{'smoke' if args.limit else 'independent'}_fold_{args.fold}_{safe_name(args.model)}",
    )
    destination = args.output / run_id
    if destination.exists():
        raise FileExistsError(f"Output run already exists: {destination}")
    run = ExperimentRun(args.output, config, run_id=run_id)

    base_client = OllamaJsonClient(
        args.model,
        args.base_url,
        timeout_seconds=args.timeout_seconds,
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        seed=args.seed,
        think=args.think,
    )
    instruction_client = CachedJsonClient(
        base_client, run.path / "cache", PROMPT_VERSION
    )
    rag_client = CachedJsonClient(base_client, run.path / "cache", RAG_PROMPT_VERSION)
    summaries: dict[str, dict[str, Any]] = {}
    failed_models: list[str] = []
    for name, classifier, client in (
        (
            "instruction_llm",
            InstructionLLMClassifier(instruction_client),
            instruction_client,
        ),
        (
            "rag_llm",
            RagLLMClassifier(rag_client, k=args.rag_k).fit(train),
            rag_client,
        ),
    ):
        results = classifier.predict([record.incident for record in test])
        metrics = classification_metrics(test, results)
        summary = execution_summary(results, client)
        summaries[name] = summary
        run.write_json(f"{name}/metrics.json", metrics)
        run.write_predictions(f"{name}/predictions.json", test, results)
        run.write_json(f"{name}/execution.json", summary)
        run.write_json(f"{name}/audits.json", [asdict(audit) for audit in client.audits])
        print(json.dumps({"model": name, "execution": summary, "metrics": metrics}, indent=2))
        if results and all(result.error for result in results):
            failed_models.append(name)
    run.write_json("summary.json", summaries)
    print(run.path)
    error_count = sum(summary["prediction_error_count"] for summary in summaries.values())
    if failed_models:
        raise SystemExit(
            "LLM smoke test failed: every prediction fell back for "
            + ", ".join(failed_models)
        )
    if args.strict and error_count:
        raise SystemExit(f"strict LLM run failed with {error_count} prediction errors")


if __name__ == "__main__":
    main()

