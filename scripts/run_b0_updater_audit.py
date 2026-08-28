"""Audit and replace the active-diagnosis text-reclassification updater."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from src.classifiers import TfidfLogisticRegressionClassifier
from src.dataset import split_incidents
from src.experiments import _episode_to_dict
from src.generator import generate_dataset
from src.metrics import active_diagnosis_metrics
from src.policies import (
    CheapestFirstPolicy,
    ExpectedInformationGainPolicy,
    FixedOrderPolicy,
    InformationGainPolicy,
    RandomPolicy,
    RuleBasedPolicy,
)
from src.research_artifacts import write_json
from src.scenarios import load_base_scenarios
from src.simulator import entropy, run_episode
from src.updaters import select_calibrated_updater


POLICY_FACTORIES = {
    "random": lambda seed: RandomPolicy(seed),
    "fixed_order": lambda seed: FixedOrderPolicy(),
    "cheapest_first": lambda seed: CheapestFirstPolicy(),
    "rule_based": lambda seed: RuleBasedPolicy(),
    "expected_information_gain": lambda seed: InformationGainPolicy(),
    "cost_adjusted_expected_information_gain": lambda seed: ExpectedInformationGainPolicy(),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=175)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--max-actions", type=int, default=4)
    parser.add_argument("--max-cost", type=int, default=8)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output" / "research" / "phase-6-updater-audit",
    )
    return parser.parse_args()


def extra_metrics(episodes) -> dict[str, float]:
    nll_before = []
    nll_after = []
    true_deltas = []
    step_reductions = []
    normalization_error = 0.0
    for episode in episodes:
        truth = episode.true_label
        before = max(episode.initial_diagnosis.probabilities[truth], 1e-12)
        after = max(episode.final_diagnosis.probabilities[truth], 1e-12)
        nll_before.append(-math.log(before))
        nll_after.append(-math.log(after))
        true_deltas.append(after - before)
        diagnoses = [episode.initial_diagnosis, *(step.diagnosis_after for step in episode.steps)]
        normalization_error = max(
            normalization_error,
            *(abs(sum(item.probabilities.values()) - 1.0) for item in diagnoses),
        )
        step_reductions.extend(step.entropy_before - step.entropy_after for step in episode.steps)
    return {
        "mean_true_label_probability_delta": mean(true_deltas),
        "mean_log_loss_change": mean(nll_after) - mean(nll_before),
        "mean_step_entropy_reduction": mean(step_reductions),
        "entropy_decreasing_step_rate": mean(value > 0 for value in step_reductions),
        "maximum_probability_normalization_error": normalization_error,
    }


def aggregate(rows: list[dict]) -> dict:
    keys = [
        "initial_accuracy",
        "final_accuracy",
        "average_actions",
        "average_cost",
        "corrected_after_evidence_rate",
        "average_entropy_reduction",
        "mean_true_label_probability_delta",
        "mean_log_loss_change",
        "mean_step_entropy_reduction",
        "entropy_decreasing_step_rate",
        "maximum_probability_normalization_error",
    ]
    return {key: mean(float(row[key]) for row in rows) for key in keys}


def _exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if not n:
        return 1.0
    tail = sum(math.comb(n, index) for index in range(0, min(b, c) + 1)) / (2**n)
    return min(1.0, 2 * tail)


def paired_statistics(legacy, bayesian, *, seed: int, samples: int = 10000) -> dict:
    legacy_map = {episode.incident_id: episode for episode in legacy}
    bayesian_map = {episode.incident_id: episode for episode in bayesian}
    if set(legacy_map) != set(bayesian_map) or len(legacy_map) != 32:
        raise ValueError("B0 paired statistics require the same 32 test scenarios")
    ids = sorted(legacy_map)

    def values(incident_id: str) -> tuple[float, float, float]:
        old, new = legacy_map[incident_id], bayesian_map[incident_id]
        accuracy = float(new.correct) - float(old.correct)
        entropy_delta = (
            entropy(new.initial_diagnosis.probabilities)
            - entropy(new.final_diagnosis.probabilities)
        ) - (
            entropy(old.initial_diagnosis.probabilities)
            - entropy(old.final_diagnosis.probabilities)
        )
        cost_delta = new.accumulated_cost - old.accumulated_cost
        return accuracy, entropy_delta, cost_delta

    observed = [values(incident_id) for incident_id in ids]
    rng = random.Random(seed)
    boot = [[], [], []]
    for _ in range(samples):
        draw = [observed[rng.randrange(len(observed))] for _ in observed]
        for index in range(3):
            boot[index].append(mean(row[index] for row in draw))

    def interval(items):
        ordered = sorted(items)
        return [ordered[int(0.025 * samples)], ordered[int(0.975 * samples)]]

    legacy_only = sum(legacy_map[item].correct and not bayesian_map[item].correct for item in ids)
    bayesian_only = sum(bayesian_map[item].correct and not legacy_map[item].correct for item in ids)
    return {
        "scenario_count": 32,
        "bootstrap_samples": samples,
        "accuracy_difference": mean(row[0] for row in observed),
        "accuracy_difference_95_ci": interval(boot[0]),
        "entropy_reduction_difference": mean(row[1] for row in observed),
        "entropy_reduction_difference_95_ci": interval(boot[1]),
        "cost_difference": mean(row[2] for row in observed),
        "cost_difference_95_ci": interval(boot[2]),
        "bayesian_only_correct": bayesian_only,
        "legacy_only_correct": legacy_only,
        "mcnemar_exact_p": _exact_mcnemar_p(legacy_only, bayesian_only),
    }


def render_report(metrics: dict) -> str:
    lines = [
        "# B0 Active-Updater Audit",
        "",
        "## Root cause",
        "",
        "The legacy updater appends observation text and re-runs a normalized TF-IDF classifier. As observations accumulate, vector normalization dilutes the original incident features. The model was trained mainly on initial variants and single-observation states, but evaluated on multi-observation states; this distribution shift makes probabilities flatter even when the diagnosis remains correct.",
        "",
        "B0 replaces only the belief update with a train-only Bayesian outcome-code update. Smoothing and likelihood strength are selected on the validation fold by transition log loss. Test labels are never used for fitting or calibration.",
        "",
        "## Paired policy results",
        "",
        "| Policy | Updater | Final acc. | Cost | Entropy reduction | True-label probability delta | Log-loss change |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for policy in POLICY_FACTORIES:
        for updater in ("legacy_text", "bayesian_outcome"):
            row = metrics["results"][updater][policy]
            lines.append(
                f"| {policy} | {updater} | {row['final_accuracy']:.3f} | {row['average_cost']:.3f} | "
                f"{row['average_entropy_reduction']:+.3f} | {row['mean_true_label_probability_delta']:+.3f} | "
                f"{row['mean_log_loss_change']:+.3f} |"
            )
    lines.extend([
        "",
        "Negative log-loss change is better. Positive entropy reduction means the final belief is more concentrated than the initial belief.",
        "",
        "## Paired scenario uncertainty",
        "",
        "| Policy | Accuracy difference | Scenario 95% CI | Entropy-reduction difference | Cost difference | McNemar p |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ])
    for policy, row in metrics["paired_statistics"].items():
        ci = row["accuracy_difference_95_ci"]
        lines.append(
            f"| {policy} | {row['accuracy_difference']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
            f"{row['entropy_reduction_difference']:+.3f} | {row['cost_difference']:+.3f} | {row['mcnemar_exact_p']:.4f} |"
        )
    lines.extend([
        "",
        "Intervals resample the 32 independent scenarios. Accuracy improvements remain uncertain for some policies; the updater's probability-quality and entropy corrections are the more consistent B0 result.",
        "",
        "## Interpretation boundary",
        "",
        "The Bayesian updater consumes the simulator's revealed outcome category only after an action executes. It does not access the hidden root-cause label. Outcome likelihoods use training scenarios only; calibration uses validation scenarios only; the reported policy comparison uses held-out test scenarios.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    records = generate_dataset(
        load_base_scenarios(ROOT / "data/base_scenarios.json"), 12, args.seed
    )
    fold_rows: dict[str, dict[str, list[dict]]] = {
        "legacy_text": defaultdict(list),
        "bayesian_outcome": defaultdict(list),
    }
    all_episodes: dict[str, dict[str, list]] = {
        "legacy_text": defaultdict(list),
        "bayesian_outcome": defaultdict(list),
    }
    calibration = []
    scenario_leakage = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(4):
        splits, _ = split_incidents(records, seed=args.seed, fold_index=fold, n_splits=4)
        train, validation, test = splits["train"], splits["validation"], splits["test"]
        train_scenarios = {row.base_scenario_id for row in train}
        validation_scenarios = {row.base_scenario_id for row in validation}
        test_scenarios = {row.base_scenario_id for row in test}
        overlap = (train_scenarios & validation_scenarios) | (train_scenarios & test_scenarios) | (validation_scenarios & test_scenarios)
        scenario_leakage.extend(sorted(overlap))

        clean_train = [row for row in train if row.variant_metadata.variant_type == "clean"]
        from src.simulator import augment_with_single_observations

        observed_training = [
            row
            for row in augment_with_single_observations(clean_train)
            if "__obs_" in row.incident_id
        ]
        classifier = TfidfLogisticRegressionClassifier(
            epochs=max(35, args.epochs // 2), seed=args.seed + fold
        ).fit(list(train) + observed_training)
        updater, calibration_row = select_calibrated_updater(train, validation, classifier)
        calibration.append({"fold": fold, **calibration_row})
        clean_test = [row for row in test if row.variant_metadata.variant_type == "clean"]

        for policy_name, factory in POLICY_FACTORIES.items():
            for mode, belief_updater in (("legacy_text", None), ("bayesian_outcome", updater)):
                policy = factory(args.seed + fold)
                if hasattr(policy, "fit"):
                    policy.fit(train)
                episodes = [
                    run_episode(
                        row,
                        classifier,
                        policy,
                        confidence_threshold=0.8,
                        max_actions=args.max_actions,
                        max_cost=args.max_cost,
                        min_actions=1,
                        belief_updater=belief_updater,
                    )
                    for row in clean_test
                ]
                row_metrics = {**active_diagnosis_metrics(episodes), **extra_metrics(episodes)}
                fold_rows[mode][policy_name].append(row_metrics)
                all_episodes[mode][policy_name].extend(episodes)
                trace_dir = args.output_dir / "traces" / mode
                trace_dir.mkdir(parents=True, exist_ok=True)
                write_json(
                    trace_dir / f"fold-{fold}-{policy_name}.json",
                    [_episode_to_dict(episode) for episode in episodes],
                )

    results = {
        mode: {policy: aggregate(rows) for policy, rows in policies.items()}
        for mode, policies in fold_rows.items()
    }
    paired = {
        policy: paired_statistics(
            all_episodes["legacy_text"][policy],
            all_episodes["bayesian_outcome"][policy],
            seed=args.seed + index,
        )
        for index, policy in enumerate(POLICY_FACTORIES)
    }
    canonical = json.loads(
        (ROOT / "output/experiments/20260814T170401Z_fd72c8094b/summary.json").read_text()
    )["active_diagnosis"]
    maximum_legacy_difference = max(
        abs(results["legacy_text"][policy][key] - float(canonical[policy][key]))
        for policy in canonical
        for key in (
            "initial_accuracy",
            "final_accuracy",
            "average_actions",
            "average_cost",
            "corrected_after_evidence_rate",
            "average_entropy_reduction",
        )
    )
    metrics = {
        "artifact_version": "b0-updater-audit-v1",
        "seed": args.seed,
        "evaluation": "four-fold train/validation/test scenario groups",
        "calibration": calibration,
        "results": results,
        "paired_statistics": paired,
    }
    validation = {
        "status": "validated",
        "fold_count": 4,
        "test_scenario_count": 32,
        "scenario_leakage_count": len(set(scenario_leakage)),
        "maximum_legacy_metric_difference": maximum_legacy_difference,
        "maximum_bayesian_probability_normalization_error": max(
            row["maximum_probability_normalization_error"]
            for row in results["bayesian_outcome"].values()
        ),
        "all_bayesian_policies_positive_entropy_reduction": all(
            row["average_entropy_reduction"] > 0
            for row in results["bayesian_outcome"].values()
        ),
        "test_labels_used_for_calibration": False,
    }
    if validation["scenario_leakage_count"] or maximum_legacy_difference > 1e-10:
        raise RuntimeError(f"B0 strict validation failed: {validation}")
    write_json(args.output_dir / "metrics.json", metrics)
    write_json(args.output_dir / "validation.json", validation)
    (args.output_dir / "report.md").write_text(render_report(metrics), encoding="utf-8")
    print(json.dumps(validation, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
