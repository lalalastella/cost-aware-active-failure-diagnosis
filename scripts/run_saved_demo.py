#!/usr/bin/env python3
"""Replay one validated baseline/best/active-diagnosis case for screen recording."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).parents[1]
INCIDENT_ID = "incident_021_v00"
FOLD = 3
CANONICAL_RUN = ROOT / "output" / "experiments" / "20260828T214559Z_10474df3d2"
NINE_B_RUN = (
    ROOT
    / "output"
    / "llm-experiments"
    / "full_run_qwen3.5-9b_20260823T022136Z"
)
ACTIVE_TRACE = (
    ROOT
    / "output"
    / "research"
    / "phase-6-updater-audit"
    / "traces"
    / "bayesian_outcome"
    / "fold-3-rule_based.json"
)
SELECTIVE_RAG_METRICS = (
    ROOT / "output" / "research" / "phase-3-selective-rag" / "metrics.json"
)


def indexed(path: Path):
    return {row["incident_id"]: row for row in json.loads(path.read_text())}


def load_case():
    incident = indexed(ROOT / "data" / "generated" / "incidents.json")[INCIDENT_ID]
    baseline = indexed(
        CANONICAL_RUN / "fold_3" / "tfidf_logistic_regression" / "predictions.json"
    )[INCIDENT_ID]
    best = indexed(NINE_B_RUN / "fold_3" / "rag_llm" / "predictions.json")[INCIDENT_ID]
    retrieval = next(
        row
        for row in json.loads(
            (CANONICAL_RUN / "fold_3" / "retrieval" / "results.json").read_text()
        )
        if row["query_incident_id"] == INCIDENT_ID
    )
    active = next(
        row for row in json.loads(ACTIVE_TRACE.read_text()) if row["incident_id"] == INCIDENT_ID
    )
    selective = next(
        row
        for row in json.loads(SELECTIVE_RAG_METRICS.read_text())["models"]["qwen3.5:9b"]["decision_rows"]
        if row["incident_id"] == INCIDENT_ID and row["gate"] == "learned"
    )
    assert baseline["truth"] == "resource_exhaustion"
    assert baseline["predicted"] == "configuration_error"
    assert best["predicted"] == best["truth"] == "resource_exhaustion"
    assert abs(best["probabilities"]["resource_exhaustion"] - 0.85) < 1e-12
    assert selective["use_rag"] is True
    assert selective["correct"] is True
    assert selective["prediction"] == "resource_exhaustion"
    assert active["correct"] and active["action_count"] == 2 and active["accumulated_cost"] == 3
    return incident, baseline, best, retrieval, active, selective


class Presenter:
    def __init__(self, no_pause: bool, delay: float):
        self.no_pause = no_pause
        self.delay = delay
        self.use_color = sys.stdout.isatty()

    def style(self, text: str, code: str) -> str:
        if not self.use_color:
            return text
        return f"\033[{code}m{text}\033[0m"

    def title(self, text: str):
        print("\n" + self.style(text, "1;36"))
        print("=" * len(text))

    def success(self, text: str) -> str:
        return self.style(text, "1;32")

    def failure(self, text: str) -> str:
        return self.style(text, "1;31")

    def pause(self, next_scene: str):
        if self.delay > 0:
            time.sleep(self.delay)
        elif not self.no_pause and sys.stdin.isatty():
            input(self.style(f"\nPress Enter for {next_scene}...", "2"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay a committed held-out incident without requiring Ollama."
    )
    parser.add_argument("--no-pause", action="store_true", help="Print all scenes without waiting")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds between scenes")
    args = parser.parse_args()
    incident, baseline, best, retrieval, active, selective = load_case()
    presenter = Presenter(args.no_pause, args.delay)

    presenter.title("CS 175 Saved Artifact Demo")
    print("This is a deterministic replay of committed held-out predictions and action traces.")
    print(f"Incident: {INCIDENT_ID} | Fold: {FOLD} | Hidden truth remains evaluation-only")
    presenter.pause("the incident evidence")

    presenter.title("1. Incident evidence")
    print(f"HTTP status : {incident['http_status']}")
    print(f"Error       : {incident['error_message']}")
    print(f"Logs        : {'; '.join(incident['logs'])}")
    print(
        "Resources   : "
        f"memory={incident['resource_usage']['memory_percent']}%, "
        f"cpu={incident['resource_usage']['cpu_percent']}%"
    )
    print(
        "Config      : "
        f"batch_size={incident['configuration']['batch_size']}, "
        f"worker_memory_limit={incident['configuration']['worker_memory_limit_mb']} MB"
    )
    presenter.pause("the simple baseline")

    presenter.title("2. Simple baseline: TF-IDF logistic regression")
    print(f"Prediction  : {presenter.failure(baseline['predicted'] + '  [INCORRECT]')}")
    print(f"Confidence  : {baseline['probabilities'][baseline['predicted']]:.3f}")
    print("Interpretation: lexical configuration signals dominate the baseline decision.")
    presenter.pause("the best deployable path")

    presenter.title("3. Best deployable path: Learned gate -> Qwen 9B + RAG")
    print(f"Gate decision: {'invoke RAG' if selective['use_rag'] else 'keep instruction prediction'}")
    print(f"Prediction  : {presenter.success(best['predicted'] + '  [CORRECT]')}")
    print(f"Probability : {best['probabilities'][best['predicted']]:.3f}")
    print(f"Evidence IDs: {', '.join(best['supporting_evidence'])}")
    top_case = retrieval["cases"][0]
    print(
        "Top retrieval: "
        f"{top_case['root_cause']} (similarity={top_case['similarity']:.3f})"
    )
    print(f"Observation : {top_case['key_observation']}")
    print("Interpretation: the model remains correct despite a distracting top retrieval.")
    presenter.pause("sequential active diagnosis")

    presenter.title("4. Cost-aware active diagnosis")
    print(f"Initial prediction: {presenter.failure(active['initial_diagnosis']['predicted_label'])}")
    for step in active["steps"]:
        print(
            f"Step {step['step_index']}: {step['selected_action']} "
            f"(cost {step['action_cost']}, accumulated {step['accumulated_cost']})"
        )
        print(f"  -> {step['observation']}")
    print(
        f"Final prediction  : {presenter.success(active['final_diagnosis']['predicted_label'] + '  [CORRECT]')}"
    )
    print(f"Total actions/cost: {active['action_count']} actions / cost {active['accumulated_cost']}")
    presenter.pause("the result summary")

    presenter.title("5. What this case demonstrates")
    print("- A simple baseline can confuse configuration symptoms with resource exhaustion.")
    print("- The learned gate invokes 9B + RAG and diagnoses the held-out incident correctly.")
    print("- Two targeted actions correct the baseline at a measured total cost of 3.")
    print("- This is one qualitative case; aggregate claims come from grouped four-fold results.")


if __name__ == "__main__":
    main()
