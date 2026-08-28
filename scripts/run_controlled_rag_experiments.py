#!/usr/bin/env python3
"""Run the A4 exact-context experiment with canonical-result reuse and resume."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.controlled_llm import (  # noqa: E402
    CONTROLLED_PROMPT_VERSION,
    context_hash,
    predict_with_context,
    prediction_payload,
)
from src.controlled_retrieval import CONDITIONS  # noqa: E402
from src.generator import generate_dataset  # noqa: E402
from src.llm import CachedJsonClient, OllamaJsonClient, PROMPT_VERSION, RAG_PROMPT_VERSION  # noqa: E402
from src.research_artifacts import write_json  # noqa: E402
from src.scenarios import load_base_scenarios  # noqa: E402

REUSED = {"none": "instruction_llm", "natural_top3": "rag_llm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--source-session", type=Path, required=True)
    parser.add_argument("--contexts", type=Path, default=ROOT / "output/research/phase-2-contexts/contexts.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output/research/phase-2-runs")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=512)
    parser.add_argument("--seed", type=int, default=175)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Additional identical attempts after an invalid model response",
    )
    return parser.parse_args()


def load_reused(
    session: Path, queries: list[dict], model: str, seed: int
) -> dict[tuple[str, str], dict]:
    wanted = {q["incident_id"]: q for q in queries}
    reused: dict[tuple[str, str], dict] = {}
    for fold in range(4):
        manifest = json.loads((session / f"fold_{fold}" / "manifest.json").read_text())
        config = manifest["config"]
        if config["model"] != model or config["seed"] != seed or config["rag_k"] != 3:
            raise ValueError(f"Incompatible canonical session manifest in fold {fold}")
        versions = config["prompt_versions"]
        if versions != {"instruction_llm": PROMPT_VERSION, "rag_llm": RAG_PROMPT_VERSION}:
            raise ValueError(f"Prompt version mismatch in fold {fold}")
        for condition, adapter in REUSED.items():
            rows = json.loads((session / f"fold_{fold}" / adapter / "predictions.json").read_text())
            for row in rows:
                incident_id = row["incident_id"]
                if incident_id in wanted and wanted[incident_id]["fold"] == fold:
                    item = dict(row)
                    item["provenance"] = {
                        "mode": "canonical_reuse",
                        "source_session": session.name,
                        "source_fold": fold,
                        "source_adapter": adapter,
                    }
                    reused[(condition, incident_id)] = item
    expected = len(queries) * len(REUSED)
    if len(reused) != expected:
        raise ValueError(f"Canonical reuse coverage is {len(reused)}, expected {expected}")
    return reused


def validate_results(results: dict[str, list[dict]], query_count: int, *, strict: bool) -> dict:
    errors = 0
    for condition in CONDITIONS:
        rows = results.get(condition, [])
        if len(rows) != query_count:
            raise ValueError(f"{condition} has {len(rows)} results; expected {query_count}")
        ids = [row["incident_id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate results in {condition}")
        errors += sum(bool(row.get("error")) for row in rows)
    if strict and errors:
        raise ValueError(f"Strict validation failed with {errors} prediction errors")
    return {"status": "validated" if not errors else "validated_with_model_errors", "condition_count": len(CONDITIONS), "query_count": query_count,
            "result_count": query_count * len(CONDITIONS), "prediction_error_count": errors}


def main() -> None:
    args = parse_args()
    payload = json.loads(args.contexts.read_text())
    queries = payload["queries"]
    reused = load_reused(args.source_session, queries, args.model, args.seed)
    new_conditions = [name for name in CONDITIONS if name not in REUSED]
    plan = {
        "model": args.model,
        "query_count": len(queries),
        "conditions": list(CONDITIONS),
        "reused_prediction_count": len(reused),
        "new_inference_count": len(queries) * len(new_conditions),
        "new_conditions": new_conditions,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    run_dir = args.output_dir / args.model.replace(":", "-")
    run_dir.mkdir(parents=True, exist_ok=True)
    records = generate_dataset(load_base_scenarios(ROOT / "data/base_scenarios.json"), 12, args.seed)
    by_id = {record.incident_id: record for record in records}
    base = OllamaJsonClient(args.model, args.base_url, args.timeout_seconds,
                            num_ctx=args.num_ctx, num_predict=args.num_predict, seed=args.seed)
    client = CachedJsonClient(base, run_dir / "cache", CONTROLLED_PROMPT_VERSION)
    retry_path = run_dir / "retry-attempts.json"
    retry_attempts = json.loads(retry_path.read_text()) if retry_path.exists() else []
    retry_audits = []
    results: dict[str, list[dict]] = {name: [] for name in CONDITIONS}
    for condition in REUSED:
        results[condition] = [reused[(condition, q["incident_id"])] for q in queries]

    for condition in new_conditions:
        path = run_dir / f"{condition}.json"
        completed = json.loads(path.read_text()) if path.exists() else []
        completed_by_id = {row["incident_id"]: row for row in completed}
        for query in queries:
            incident_id = query["incident_id"]
            current = completed_by_id.get(incident_id)
            if current is not None and not current.get("error"):
                continue
            record = by_id[incident_id]
            cases = query["conditions"][condition]
            prior = [
                item for item in retry_attempts
                if item["condition"] == condition and item["incident_id"] == incident_id
            ]
            if current is not None and not prior:
                retry_attempts.append({"attempt_number": 1, **current})
                write_json(retry_path, retry_attempts)
                prior = [retry_attempts[-1]]
            attempts_used = max((item["attempt_number"] for item in prior), default=0)
            while current is None or current.get("error"):
                if attempts_used > args.max_retries:
                    break
                prompt_version = (
                    CONTROLLED_PROMPT_VERSION
                    if attempts_used == 0
                    else f"{CONTROLLED_PROMPT_VERSION}-retry-{attempts_used}"
                )
                call_client = (
                    client if attempts_used == 0
                    else CachedJsonClient(base, run_dir / "cache", prompt_version)
                )
                result = predict_with_context(call_client, record.incident, cases)
                row = prediction_payload(
                    incident_id, record.base_scenario_id, record.root_cause.value, result
                )
                row["condition"] = condition
                row["context_hash"] = context_hash(cases)
                row["provenance"] = {
                    "mode": "new_inference",
                    "prompt_version": CONTROLLED_PROMPT_VERSION,
                    "attempt_number": attempts_used + 1,
                }
                current = row
                completed_by_id[incident_id] = row
                completed = [
                    completed_by_id[item["incident_id"]]
                    for item in queries
                    if item["incident_id"] in completed_by_id
                ]
                write_json(path, completed)
                if call_client is not client:
                    retry_audits.extend(asdict(item) for item in call_client.audits)
                if row.get("error") or attempts_used > 0:
                    retry_attempts.append({"attempt_number": attempts_used + 1, **row})
                    write_json(retry_path, retry_attempts)
                attempts_used += 1
        results[condition] = completed

    for condition in REUSED:
        write_json(run_dir / f"{condition}.json", results[condition])
    audit = validate_results(results, len(queries), strict=args.strict)
    manifest = {
        "artifact_version": "controlled-rag-run-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "plan": plan,
        "contexts_artifact": str(args.contexts),
        "source_session": str(args.source_session),
        "prompt_versions": {"none": PROMPT_VERSION, "natural_top3": RAG_PROMPT_VERSION,
                            "controlled": CONTROLLED_PROMPT_VERSION},
        "execution": {"num_ctx": args.num_ctx, "num_predict": args.num_predict, "seed": args.seed},
    }
    write_json(run_dir / "manifest.json", manifest)
    write_json(
        run_dir / "audits.json",
        [asdict(item) for item in client.audits] + retry_audits,
    )
    write_json(run_dir / "validation.json", audit)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
