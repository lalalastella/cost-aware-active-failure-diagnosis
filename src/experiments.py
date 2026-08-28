"""End-to-end offline classification, retrieval, robustness, and policy experiments."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from .artifacts import ExperimentRun
from .classifiers import (
    MajorityClassifier,
    RuleBasedClassifier,
    TfidfLogisticRegressionClassifier,
)
from .dataset import split_incidents
from .metrics import (
    active_diagnosis_metrics,
    aggregate_fold_metrics,
    classification_metrics,
    retrieval_metrics,
)
from .models import DiagnosisResult, IncidentRecord
from .policies import (
    CheapestFirstPolicy,
    ExpectedInformationGainPolicy,
    FixedOrderPolicy,
    InformationGainPolicy,
    RandomPolicy,
    RuleBasedPolicy,
)
from .retrieval import TfidfNearestNeighborClassifier, TfidfRetriever
from .simulator import EpisodeResult, augment_with_single_observations, run_episode
from .updaters import select_calibrated_updater
from .visualization import confusion_matrix_svg, diagnostic_trace_svg


def _episode_to_dict(episode: EpisodeResult) -> dict[str, Any]:
    def diagnosis(value: DiagnosisResult) -> dict[str, Any]:
        return {
            "predicted_label": value.predicted_label,
            "probabilities": value.probabilities,
            "supporting_evidence": list(value.supporting_evidence),
            "model_name": value.model_name,
            "error": value.error,
        }

    return {
        "incident_id": episode.incident_id,
        "base_scenario_id": episode.base_scenario_id,
        "true_label": episode.true_label,
        "policy_name": episode.policy_name,
        "initial_diagnosis": diagnosis(episode.initial_diagnosis),
        "final_diagnosis": diagnosis(episode.final_diagnosis),
        "action_count": episode.action_count,
        "accumulated_cost": episode.accumulated_cost,
        "correct": episode.correct,
        "termination_reason": episode.termination_reason,
        "steps": [
            {
                "step_index": step.step_index,
                "diagnosis_before": diagnosis(step.diagnosis_before),
                "selected_action": step.selected_action,
                "action_cost": step.action_cost,
                "observation": step.observation,
                "outcome_code": step.outcome_code,
                "diagnosis_after": diagnosis(step.diagnosis_after),
                "entropy_before": step.entropy_before,
                "entropy_after": step.entropy_after,
                "accumulated_cost": step.accumulated_cost,
            }
            for step in episode.steps
        ],
    }


def _classifier_factories(seed: int, epochs: int):
    return {
        "majority": lambda: MajorityClassifier(),
        "rules": lambda: RuleBasedClassifier(),
        "tfidf_logistic_regression": lambda: TfidfLogisticRegressionClassifier(
            epochs=epochs,
            seed=seed,
        ),
        "tfidf_nearest_neighbor": lambda: TfidfNearestNeighborClassifier(k=5),
    }


def _ablation_factories(seed: int, epochs: int):
    return {
        "tfidf_text_only": lambda: TfidfLogisticRegressionClassifier(
            feature_mode="text_only", epochs=epochs, seed=seed
        ),
        "tfidf_structured_only": lambda: TfidfLogisticRegressionClassifier(
            feature_mode="structured_only", epochs=epochs, seed=seed
        ),
        "tfidf_truncated_500_chars": lambda: TfidfLogisticRegressionClassifier(
            feature_mode="full", max_chars=500, epochs=epochs, seed=seed
        ),
    }


def _robustness_metrics(
    records: Sequence[IncidentRecord],
    results: Sequence[DiagnosisResult],
) -> dict[str, dict]:
    grouped_records: dict[str, list[IncidentRecord]] = defaultdict(list)
    grouped_results: dict[str, list[DiagnosisResult]] = defaultdict(list)
    for record, result in zip(records, results):
        variant = record.variant_metadata.variant_type
        grouped_records[variant].append(record)
        grouped_results[variant].append(result)
    return {
        variant: classification_metrics(grouped_records[variant], grouped_results[variant])
        for variant in sorted(grouped_records)
    }


def run_offline_experiments(
    records: list[IncidentRecord],
    output_root: str | Path = "output/experiments",
    seed: int = 175,
    n_folds: int = 4,
    logistic_epochs: int = 60,
    active_max_actions: int = 4,
    active_max_cost: int = 8,
) -> Path:
    """Run all local experiments and return the durable run directory."""

    config = {
        "seed": seed,
        "n_folds": n_folds,
        "logistic_epochs": logistic_epochs,
        "active_max_actions": active_max_actions,
        "active_max_cost": active_max_cost,
        "active_updater": "validation_calibrated_bayesian_outcome",
        "classifiers": list(_classifier_factories(seed, logistic_epochs)),
        "retriever": "tfidf_scenario_retriever",
        "policies": [
            "random",
            "fixed_order",
            "cheapest_first",
            "rule_based",
            "expected_information_gain",
            "cost_adjusted_expected_information_gain",
        ],
    }
    run = ExperimentRun(Path(output_root), config)
    all_classification: dict[str, list[dict]] = defaultdict(list)
    all_retrieval: list[dict] = []
    all_active: dict[str, list[dict]] = defaultdict(list)
    all_ablations: dict[str, list[dict]] = defaultdict(list)
    all_robustness: dict[str, dict[str, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )
    classification_errors: list[dict[str, Any]] = []
    low_value_actions: list[dict[str, Any]] = []

    for fold_index in range(n_folds):
        splits, _ = split_incidents(
            records,
            seed=seed,
            fold_index=fold_index,
            n_splits=n_folds,
        )
        train, validation, test = splits["train"], splits["validation"], splits["test"]
        fold_dir = f"fold_{fold_index}"
        for model_name, factory in _classifier_factories(seed + fold_index, logistic_epochs).items():
            classifier = factory().fit(train)
            results = classifier.predict([record.incident for record in test])
            metrics = classification_metrics(test, results)
            all_classification[model_name].append(metrics)
            run.write_json(f"{fold_dir}/{model_name}/metrics.json", metrics)
            robustness = _robustness_metrics(test, results)
            run.write_json(
                f"{fold_dir}/{model_name}/robustness.json",
                robustness,
            )
            for variant, variant_metrics in robustness.items():
                all_robustness[model_name][variant].append(variant_metrics)
            run.write_predictions(
                f"{fold_dir}/{model_name}/predictions.json",
                test,
                results,
            )
            confusion_matrix_svg(
                metrics["confusion_matrix"],
                metrics["labels"],
                run.path / fold_dir / model_name / "confusion_matrix.svg",
                f"{model_name} — fold {fold_index}",
            )
            classification_errors.extend(
                {
                    "fold": fold_index,
                    "model": model_name,
                    "incident_id": record.incident_id,
                    "base_scenario_id": record.base_scenario_id,
                    "variant_type": record.variant_metadata.variant_type,
                    "truth": record.root_cause.value,
                    "predicted": result.predicted_label,
                    "confidence": result.confidence,
                }
                for record, result in zip(test, results)
                if result.predicted_label != record.root_cause.value
            )

        for ablation_name, factory in _ablation_factories(
            seed + fold_index,
            logistic_epochs,
        ).items():
            classifier = factory().fit(train)
            results = classifier.predict([record.incident for record in test])
            metrics = classification_metrics(test, results)
            all_ablations[ablation_name].append(metrics)
            run.write_json(f"{fold_dir}/ablations/{ablation_name}/metrics.json", metrics)
            run.write_predictions(
                f"{fold_dir}/ablations/{ablation_name}/predictions.json",
                test,
                results,
            )

        retriever = TfidfRetriever().fit(train)
        retrieved = [retriever.retrieve(record.incident, k=3) for record in test]
        relevant: dict[str, set[str]] = defaultdict(set)
        for record in train:
            relevant[record.root_cause.value].add(record.base_scenario_id)
        retrieval_result = retrieval_metrics(test, retrieved, relevant, k=3)
        all_retrieval.append(retrieval_result)
        run.write_json(f"{fold_dir}/retrieval/metrics.json", retrieval_result)
        run.write_json(
            f"{fold_dir}/retrieval/results.json",
            [
                {
                    "query_incident_id": record.incident_id,
                    "true_label": record.root_cause.value,
                    "cases": [case.__dict__ for case in cases],
                }
                for record, cases in zip(test, retrieved)
            ],
        )

        # Train update behavior from initial variants plus one post-action state per
        # training scenario. No held-out observation enters this model.
        clean_train = [
            record for record in train if record.variant_metadata.variant_type == "clean"
        ]
        observed_training = [
            record
            for record in augment_with_single_observations(clean_train)
            if "__obs_" in record.incident_id
        ]
        active_training = list(train) + observed_training
        active_classifier = TfidfLogisticRegressionClassifier(
            epochs=max(35, logistic_epochs // 2),
            seed=seed + fold_index,
        ).fit(active_training)
        active_updater, updater_calibration = select_calibrated_updater(
            train, validation, active_classifier
        )
        run.write_json(
            f"{fold_dir}/active/updater-calibration.json", updater_calibration
        )
        policies = [
            RandomPolicy(seed + fold_index),
            FixedOrderPolicy(),
            CheapestFirstPolicy(),
            RuleBasedPolicy(),
            InformationGainPolicy().fit(train),
            ExpectedInformationGainPolicy().fit(train),
        ]
        clean_test = [
            record for record in test if record.variant_metadata.variant_type == "clean"
        ]
        for policy in policies:
            episodes = [
                run_episode(
                    record,
                    active_classifier,
                    policy,
                    confidence_threshold=0.8,
                    max_actions=active_max_actions,
                    max_cost=active_max_cost,
                    min_actions=1,
                    belief_updater=active_updater,
                )
                for record in clean_test
            ]
            metrics = active_diagnosis_metrics(episodes)
            all_active[policy.name].append(metrics)
            run.write_json(f"{fold_dir}/active/{policy.name}/metrics.json", metrics)
            run.write_json(
                f"{fold_dir}/active/{policy.name}/traces.json",
                [_episode_to_dict(episode) for episode in episodes],
            )
            if episodes:
                diagnostic_trace_svg(
                    episodes[0],
                    run.path / fold_dir / "active" / policy.name / "example_trace.svg",
                )
            low_value_actions.extend(
                {
                    "fold": fold_index,
                    "policy": policy.name,
                    "incident_id": episode.incident_id,
                    "action": step.selected_action,
                    "cost": step.action_cost,
                    "entropy_before": step.entropy_before,
                    "entropy_after": step.entropy_after,
                }
                for episode in episodes
                for step in episode.steps
                if step.entropy_after >= step.entropy_before
            )

    summary = {
        "classification": {
            model: aggregate_fold_metrics(metrics)
            for model, metrics in sorted(all_classification.items())
        },
        "retrieval": {
            key: sum(float(item[key]) for item in all_retrieval) / len(all_retrieval)
            for key in ("precision_at_k", "recall_at_k", "mean_reciprocal_rank")
        },
        "active_diagnosis": {
            policy: {
                key: sum(float(item[key]) for item in metrics) / len(metrics)
                for key in (
                    "initial_accuracy",
                    "final_accuracy",
                    "average_actions",
                    "average_cost",
                    "corrected_after_evidence_rate",
                    "average_entropy_reduction",
                )
            }
            for policy, metrics in sorted(all_active.items())
        },
        "ablations": {
            name: aggregate_fold_metrics(metrics)
            for name, metrics in sorted(all_ablations.items())
        },
        "robustness": {
            model: {
                variant: aggregate_fold_metrics(metrics)
                for variant, metrics in sorted(variants.items())
            }
            for model, variants in sorted(all_robustness.items())
        },
    }
    run.write_json("summary.json", summary)
    run.write_json(
        "error_analysis.json",
        {
            "classification_error_count": len(classification_errors),
            "classification_errors": classification_errors,
            "non_reducing_action_count": len(low_value_actions),
            "non_reducing_actions": low_value_actions,
        },
    )
    run.write_text("summary.md", render_summary_markdown(summary, run.run_id or ""))
    return run.path


def render_summary_markdown(summary: dict[str, Any], run_id: str) -> str:
    lines = [
        "# Offline Experiment Summary",
        "",
        f"Run: `{run_id}`",
        "",
        "## Classification (four-fold scenario-group CV)",
        "",
        "| Model | Macro F1 | Accuracy | Scenario accuracy | Top-3 recall |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for model, values in summary["classification"].items():
        lines.append(
            f"| {model} | {values['macro_f1']['mean']:.3f} ± {values['macro_f1']['std']:.3f} "
            f"| {values['accuracy']['mean']:.3f} | {values['scenario_accuracy']['mean']:.3f} "
            f"| {values['top_3_recall']['mean']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Retrieval",
            "",
            f"- Precision@3: {summary['retrieval']['precision_at_k']:.3f}",
            f"- Recall@3: {summary['retrieval']['recall_at_k']:.3f}",
            f"- MRR: {summary['retrieval']['mean_reciprocal_rank']:.3f}",
            "",
            "## Active diagnosis",
            "",
            "| Policy | Final accuracy | Actions | Cost | Corrected after evidence |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for policy, values in summary["active_diagnosis"].items():
        lines.append(
            f"| {policy} | {values['final_accuracy']:.3f} | "
            f"{values['average_actions']:.2f} | {values['average_cost']:.2f} | "
            f"{values['corrected_after_evidence_rate']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## TF-IDF feature ablations",
            "",
            "| Ablation | Macro F1 | Accuracy |",
            "| --- | ---: | ---: |",
        ]
    )
    for name, values in summary["ablations"].items():
        lines.append(
            f"| {name} | {values['macro_f1']['mean']:.3f} ± "
            f"{values['macro_f1']['std']:.3f} | {values['accuracy']['mean']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)
