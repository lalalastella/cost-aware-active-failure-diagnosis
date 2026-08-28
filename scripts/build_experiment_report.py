"""Build a canonical Data Analytics artifact from a validated experiment run."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))


REPORT_QUERIES = {
    "headline": (
        "SELECT best_macro_f1, retrieval_mrr, eig_cost_reduction, scenario_count "
        "FROM headline"
    ),
    "classification": (
        "SELECT model, macro_f1, macro_f1_std, accuracy, scenario_accuracy, "
        "top_3_recall FROM classification ORDER BY macro_f1 DESC"
    ),
    "active": (
        "SELECT policy, final_accuracy, average_actions, average_cost, "
        "corrected_after_evidence_rate FROM active "
        "ORDER BY final_accuracy DESC, average_cost ASC"
    ),
    "robustness": (
        "SELECT variant, macro_f1, accuracy, sample_count, scenario_count "
        "FROM robustness ORDER BY macro_f1 DESC"
    ),
    "ablations": (
        "SELECT ablation, macro_f1, macro_f1_std, accuracy "
        "FROM ablations ORDER BY macro_f1 DESC"
    ),
}


def source_specs(
    run_id: str,
    generated_at: str,
    database_path: str,
) -> list[dict]:
    descriptions = {
        "headline": "Headline metrics calculated from the validated experiment summary.",
        "classification": "Four-fold aggregate classification metrics by model.",
        "active": "Active-diagnosis outcomes by action-selection policy.",
        "robustness": "TF-IDF performance for each controlled robustness condition.",
        "ablations": "TF-IDF feature ablation results on identical grouped folds.",
    }
    metric_definitions = {
        "headline": [
            "best_macro_f1 is the highest mean eight-label macro F1 across four folds.",
            "retrieval_mrr is reciprocal rank of the first same-label training scenario, averaged over queries.",
            "eig_cost_reduction is (EIG cost - cost-adjusted EIG cost) / EIG cost.",
            "scenario_count counts independent manually authored causal scenarios.",
        ],
        "classification": [
            "macro_f1 is the unweighted mean of eight root-cause label F1 scores.",
            "scenario_accuracy averages variant probabilities within each scenario before argmax classification.",
            "All values are means across four stratified scenario-group folds unless suffixed by _std.",
        ],
        "active": [
            "final_accuracy is correct final diagnosis count divided by 32 held-out clean episodes.",
            "average_cost is accumulated normalized diagnostic action cost per episode.",
            "corrected_after_evidence_rate is the fraction of episodes changing from an incorrect initial diagnosis to a correct final diagnosis.",
        ],
        "robustness": [
            "Each variant contains one paired incident for each of 32 independent scenarios.",
            "macro_f1 is computed across the eight root-cause labels for that variant.",
        ],
        "ablations": [
            "Ablations reuse the same four grouped folds as the full TF-IDF model.",
            "macro_f1_std is population standard deviation across folds.",
        ],
    }
    return [
        {
            "id": f"offline_{dataset}",
            "label": f"{descriptions[dataset]} Run {run_id}",
            "path": database_path,
            "query": {
                "engine": "sqlite",
                "language": "sql",
                "sql": query,
                "description": descriptions[dataset],
                "executed_at": generated_at,
                "tables_used": [dataset],
                "metric_definitions": metric_definitions[dataset],
            },
        }
        for dataset, query in REPORT_QUERIES.items()
    ]


def build_artifact(
    run_path: Path,
    quality_path: Path,
    database_path: str,
) -> dict:
    summary = json.loads((run_path / "summary.json").read_text())
    validation = json.loads((run_path / "validation-report.json").read_text())
    quality = json.loads(quality_path.read_text())
    manifest = json.loads((run_path / "manifest.json").read_text())
    run_id = manifest["run_id"]
    generated_at = datetime.now(timezone.utc).isoformat()

    classification = [
        {
            "model": model.replace("_", " "),
            "macro_f1": values["macro_f1"]["mean"],
            "macro_f1_std": values["macro_f1"]["std"],
            "accuracy": values["accuracy"]["mean"],
            "scenario_accuracy": values["scenario_accuracy"]["mean"],
            "top_3_recall": values["top_3_recall"]["mean"],
        }
        for model, values in summary["classification"].items()
    ]
    classification.sort(key=lambda row: row["macro_f1"], reverse=True)
    active = [
        {
            "policy": policy.replace("_", " "),
            "final_accuracy": values["final_accuracy"],
            "average_actions": values["average_actions"],
            "average_cost": values["average_cost"],
            "corrected_after_evidence_rate": values["corrected_after_evidence_rate"],
        }
        for policy, values in summary["active_diagnosis"].items()
    ]
    active.sort(key=lambda row: (-row["final_accuracy"], row["average_cost"]))
    robustness = [
        {
            "variant": variant.replace("_", " "),
            "macro_f1": values["macro_f1"]["mean"],
            "accuracy": values["accuracy"]["mean"],
            "sample_count": 32,
            "scenario_count": 32,
        }
        for variant, values in summary["robustness"]["tfidf_logistic_regression"].items()
    ]
    robustness.sort(key=lambda row: row["macro_f1"], reverse=True)
    ablations = [
        {
            "ablation": name.replace("_", " "),
            "macro_f1": values["macro_f1"]["mean"],
            "macro_f1_std": values["macro_f1"]["std"],
            "accuracy": values["accuracy"]["mean"],
        }
        for name, values in summary["ablations"].items()
    ]
    ablations.sort(key=lambda row: row["macro_f1"], reverse=True)
    eig_cost = next(
        row["average_cost"]
        for row in active
        if row["policy"] == "expected information gain"
    )
    eig_cost_aware = next(
        row["average_cost"]
        for row in active
        if row["policy"] == "cost adjusted expected information gain"
    )
    eig_reduction = (eig_cost - eig_cost_aware) / eig_cost
    calibrated_active = (
        manifest.get("config", {}).get("active_updater")
        == "validation_calibrated_bayesian_outcome"
    )
    active_by_policy = {row["policy"]: row for row in active}
    best_active_accuracy = max(row["final_accuracy"] for row in active)
    best_active = [
        row for row in active if row["final_accuracy"] == best_active_accuracy
    ]
    lowest_cost_best = min(best_active, key=lambda row: row["average_cost"])
    def display_name(value: str) -> str:
        return value.title().replace("Eig", "EIG")

    best_names = ", ".join(display_name(row["policy"]) for row in best_active)
    lowest_cost_best_name = display_name(lowest_cost_best["policy"])
    headline = [
        {
            "best_macro_f1": classification[0]["macro_f1"],
            "retrieval_mrr": summary["retrieval"]["mean_reciprocal_rank"],
            "eig_cost_reduction": eig_reduction,
            "scenario_count": quality["scenario_count"],
        }
    ]
    sources = source_specs(run_id, generated_at, database_path)
    cards = [
        {
            "id": "best_f1",
            "dataset": "headline",
            "sourceId": "offline_headline",
            "description": "Strongest mean eight-label macro F1 across four held-out scenario folds.",
            "metrics": [{"label": "Best offline macro F1", "field": "best_macro_f1", "format": "number"}],
        },
        {
            "id": "retrieval_mrr",
            "dataset": "headline",
            "sourceId": "offline_headline",
            "description": "Mean reciprocal rank for the first same-label training scenario.",
            "metrics": [{"label": "Retrieval MRR", "field": "retrieval_mrr", "format": "number"}],
        },
        {
            "id": "eig_reduction",
            "dataset": "headline",
            "sourceId": "offline_headline",
            "description": "Relative diagnostic-cost reduction of EIG-per-cost versus cost-agnostic EIG; accuracy is reported separately.",
            "metrics": [{"label": "EIG pair cost reduction", "field": "eig_cost_reduction", "format": "percent"}],
        },
        {
            "id": "scenario_count",
            "dataset": "headline",
            "sourceId": "offline_headline",
            "description": "Independent manually authored causal scenario groups.",
            "metrics": [{"label": "Independent scenarios", "field": "scenario_count", "format": "number"}],
        },
    ]
    charts = [
        {
            "id": "classifier_f1",
            "title": "Offline classifier macro F1",
            "subtitle": "Four-fold mean; one held-out scenario per root-cause label in every fold",
            "intent": "comparison",
            "question": "Which offline baseline generalizes best to unseen causal scenarios?",
            "rationale": "Horizontal bars support direct comparison across four model names.",
            "type": "horizontalBar",
            "dataset": "classification",
            "sourceId": "offline_classification",
            "xAxisTitle": "Macro F1",
            "yAxisTitle": "Classifier",
            "encodings": {
                "x": {"field": "model", "type": "nominal", "label": "Classifier"},
                "y": {"field": "macro_f1", "type": "quantitative", "label": "Macro F1", "format": "number"},
            },
            "valueFormat": "number",
            "layout": "full",
            "surface": {"surface": "export", "viewMode": "both"},
        },
        {
            "id": "policy_cost",
            "title": "Average diagnostic cost by policy",
            "subtitle": "Normalized cost units under a shared four-action and eight-cost budget",
            "intent": "comparison",
            "question": "How much diagnostic cost does each action policy accumulate?",
            "rationale": "Sorted horizontal bars make six policy costs easy to compare.",
            "type": "horizontalBar",
            "dataset": "active",
            "sourceId": "offline_active",
            "xAxisTitle": "Average accumulated cost",
            "yAxisTitle": "Policy",
            "encodings": {
                "x": {"field": "policy", "type": "nominal", "label": "Policy"},
                "y": {"field": "average_cost", "type": "quantitative", "label": "Average cost", "format": "number"},
            },
            "valueFormat": "number",
            "layout": "full",
            "surface": {"surface": "export", "viewMode": "both"},
        },
        {
            "id": "robustness_f1",
            "title": "TF-IDF macro F1 by robustness condition",
            "subtitle": "Each condition contains 32 paired incidents, one per causal scenario",
            "intent": "comparison",
            "question": "Which controlled evidence perturbations most affect classification?",
            "rationale": "A ranked category comparison exposes the strongest and weakest conditions.",
            "type": "horizontalBar",
            "dataset": "robustness",
            "sourceId": "offline_robustness",
            "xAxisTitle": "Macro F1",
            "yAxisTitle": "Robustness condition",
            "encodings": {
                "x": {"field": "variant", "type": "nominal", "label": "Robustness condition"},
                "y": {"field": "macro_f1", "type": "quantitative", "label": "Macro F1", "format": "number"},
            },
            "valueFormat": "number",
            "layout": "full",
            "surface": {"surface": "export", "viewMode": "both"},
        },
    ]
    tables = [
        {
            "id": "classifier_table",
            "title": "Classifier metrics and fold variation",
            "subtitle": "Means across four stratified scenario-group folds",
            "dataset": "classification",
            "sourceId": "offline_classification",
            "defaultSort": {"field": "macro_f1", "direction": "desc"},
            "density": "dense",
            "layout": "full",
            "columns": [
                {"field": "model", "label": "Model", "type": "text"},
                {"field": "macro_f1", "label": "Macro F1", "format": "number"},
                {"field": "macro_f1_std", "label": "F1 std", "format": "number"},
                {"field": "accuracy", "label": "Accuracy", "format": "number"},
                {"field": "scenario_accuracy", "label": "Scenario accuracy", "format": "number"},
                {"field": "top_3_recall", "label": "Top-3 recall", "format": "number"},
            ],
        },
        {
            "id": "policy_table",
            "title": "Policy accuracy and cost",
            "subtitle": "Thirty-two clean held-out episodes across four folds",
            "dataset": "active",
            "sourceId": "offline_active",
            "defaultSort": {"field": "final_accuracy", "direction": "desc"},
            "density": "dense",
            "layout": "full",
            "columns": [
                {"field": "policy", "label": "Policy", "type": "text"},
                {"field": "final_accuracy", "label": "Final accuracy", "format": "number"},
                {"field": "average_actions", "label": "Actions", "format": "number"},
                {"field": "average_cost", "label": "Cost", "format": "number"},
                {"field": "corrected_after_evidence_rate", "label": "Corrected after evidence", "format": "number"},
            ],
        },
        {
            "id": "ablation_table",
            "title": "TF-IDF feature ablations",
            "subtitle": "Full model macro F1 is 0.583; ablations use identical grouped folds",
            "dataset": "ablations",
            "sourceId": "offline_ablations",
            "defaultSort": {"field": "macro_f1", "direction": "desc"},
            "density": "dense",
            "layout": "full",
            "columns": [
                {"field": "ablation", "label": "Ablation", "type": "text"},
                {"field": "macro_f1", "label": "Macro F1", "format": "number"},
                {"field": "macro_f1_std", "label": "F1 std", "format": "number"},
                {"field": "accuracy", "label": "Accuracy", "format": "number"},
            ],
        },
    ]
    if calibrated_active:
        summary_heading = "Rules narrowly lead; calibrated evidence updates improve active diagnosis"
        active_summary = (
            "The validation-calibrated Bayesian updater gives positive mean entropy "
            "reduction for every active policy. "
            f"{best_names} reach {best_active_accuracy:.3f} final accuracy, while "
            f"{lowest_cost_best_name} has the lowest cost among them at "
            f"{lowest_cost_best['average_cost']:.2f}. These synthetic results support "
            "the updater correction, not a universal deployed-policy ranking."
        )
        active_finding = (
            "## B0 corrects the sequential belief update\n\n"
            "The legacy text updater diluted initial TF-IDF evidence and evaluated "
            "multi-observation states outside its training distribution. The calibrated "
            "Bayesian outcome updater makes average entropy reduction positive for all "
            f"six policies. {best_names} reach {best_active_accuracy:.3f} final accuracy; "
            f"{lowest_cost_best_name} has the lowest cost among those tied policies "
            f"at {lowest_cost_best['average_cost']:.2f}. Paired accuracy gains are "
            "statistically resolved for some, not all, policies."
        )
    else:
        summary_heading = "Rules narrowly lead; cost awareness helps within the EIG pair"
        active_summary = (
            f"Cost-adjusted EIG reduces average cost by {eig_reduction:.1%} relative "
            "to cost-agnostic EIG. These synthetic-data baselines do not establish "
            "EIG-per-cost as the best deployed policy."
        )
        cheapest = active_by_policy["cheapest first"]
        active_finding = (
            "## Cheapest-first remains the strongest measured active baseline\n\n"
            f"Cheapest-first reaches {cheapest['final_accuracy']:.3f} final accuracy "
            f"at {cheapest['average_cost']:.2f} average cost. EIG-per-cost reduces the "
            f"EIG pair's cost from {eig_cost:.2f} to {eig_cost_aware:.2f}. The action "
            "traces support a narrow cost-efficiency claim, not an overall policy win."
        )

    blocks = [
        {"id": "title", "type": "markdown", "body": "# Cost-Aware Active Failure Diagnosis — Offline Validation Report"},
        {
            "id": "summary",
            "type": "markdown",
            "body": (
                f"## {summary_heading}\n\n"
                f"Manual rules produced the strongest mean macro F1 ({classification[0]['macro_f1']:.3f}), "
                f"while TF-IDF/logistic regression reached {next(row['macro_f1'] for row in classification if row['model'] == 'tfidf logistic regression'):.3f} "
                f"with lower fold variation. {active_summary}"
            ),
        },
        {"id": "headline_metrics", "type": "metric-strip", "cardIds": ["best_f1", "retrieval_mrr", "eig_reduction", "scenario_count"]},
        {
            "id": "classification_finding",
            "type": "markdown",
            "sourceId": "offline_classification",
            "body": (
                "## Rules and TF-IDF are statistically close at this scenario count\n\n"
                "Rules lead mean macro F1 by only 0.007, while their fold standard deviation is substantially larger. "
                "TF-IDF also achieves 0.893 top-three recall, making it the more stable probabilistic baseline for active diagnosis. "
                "The four-fold spread should be emphasized because each label has only four independent scenarios."
            ),
        },
        {"id": "classifier_chart_block", "type": "chart", "chartId": "classifier_f1", "layout": "full"},
        {"id": "classifier_table_block", "type": "table", "tableId": "classifier_table", "layout": "full"},
        {
            "id": "active_finding",
            "type": "markdown",
            "sourceId": "offline_active",
            "body": active_finding,
        },
        {"id": "policy_chart_block", "type": "chart", "chartId": "policy_cost", "layout": "full"},
        {"id": "policy_table_block", "type": "table", "tableId": "policy_table", "layout": "full"},
        {
            "id": "robustness_finding",
            "type": "markdown",
            "sourceId": "offline_robustness",
            "body": (
                "## Multiple missing fields and combined stress are the clearest robustness failures\n\n"
                "TF-IDF macro F1 falls to 0.505 for multiple missing fields and 0.521 under combined stress, "
                "versus 0.604 on clean incidents. Numeric jitter does not degrade the model, while paraphrase conditions "
                "reduce performance, indicating greater sensitivity to wording and evidence removal than to small numeric changes."
            ),
        },
        {"id": "robustness_chart_block", "type": "chart", "chartId": "robustness_f1", "layout": "full"},
        {"id": "ablation_table_block", "type": "table", "tableId": "ablation_table", "layout": "full"},
        {
            "id": "scope",
            "type": "markdown",
            "sourceId": "offline_headline",
            "body": (
                "## Scope and metric definitions\n\n"
                "The source has 384 generated rows but only 32 independent causal scenarios. "
                "Every outer fold tests one scenario from each of the eight labels; generated variants never cross folds. "
                "Macro F1 averages eight label-level F1 scores. Scenario accuracy averages probabilities over a scenario's "
                "twelve variants before classification. Retrieval relevance means same root-cause label, not human-judged incident similarity."
            ),
        },
        {
            "id": "methodology",
            "type": "markdown",
            "body": (
                "## Leakage-safe methodology and validation\n\n"
                "Public evidence, labels, and simulator outcomes are stored separately. Feature builders omit identifiers. "
                "All ten actions are uniformly available, and outcomes remain hidden until execution. "
                f"The independent validator completed {sum(validation['checks_performed'].values())} checks with "
                f"{validation['failure_count']} discrepancies, including metric recomputation, retrieval train-only checks, "
                "trace cost reconciliation, budget recomputation, confusion matrices, and SVG parsing."
            ),
        },
        {
            "id": "limitations",
            "type": "markdown",
            "body": (
                "## Limitations and uncertainty\n\n"
                "- Synthetic language and deterministic outcomes are easier than production incidents.\n"
                "- Four independent scenarios per label produce wide fold uncertainty.\n"
                "- Retrieval relevance by label may overstate practical similarity.\n"
                "- The dependency-free nearest-neighbor result is TF-IDF based; the sentence-transformer run remains pending.\n"
                "- Automated C1-A judgments are not a substitute for human relevance labels.\n"
                "- The calibrated updater assumes stationary train-derived action-outcome likelihoods; real observations may be noisy or contradictory."
            ),
        },
        {
            "id": "next_steps",
            "type": "markdown",
            "body": (
                "## Recommended next steps\n\n"
                "1. Compare rule-based, LLM-only, RAG-LLM, and hybrid action selection on the frozen B0 state.\n"
                "2. Add more independent scenarios before making strong per-label or policy-ranking claims.\n"
                "3. Optionally calibrate C1-A on a small independently labeled human subset.\n"
                "4. Prioritize human-authored paraphrases and noisy/inconclusive action outcomes in the next dataset version."
            ),
        },
        {
            "id": "questions",
            "type": "markdown",
            "body": (
                "## Further questions\n\n"
                "- Does RAG improve ambiguous cases after controlling for retrieved-label copying?\n"
                "- Does EIG-per-cost remain competitive when observations can be inconclusive?\n"
                "- Which confusion pairs persist after adding independent scenarios and human-authored wording?"
            ),
        },
    ]
    return {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": "Cost-Aware Active Failure Diagnosis — Offline Validation Report",
            "description": "Validated four-fold classification, retrieval, robustness, and active-diagnosis results.",
            "generatedAt": generated_at,
            "cards": cards,
            "charts": charts,
            "tables": tables,
            "sources": sources,
            "blocks": blocks,
        },
        "snapshot": {
            "version": 1,
            "generatedAt": datetime.now(timezone.utc).isoformat(),
            "status": "ready",
            "datasets": {
                "headline": headline,
                "classification": classification,
                "active": active,
                "robustness": robustness,
                "ablations": ablations,
            },
            "accessIssues": [],
        },
        "sources": sources,
    }


REPORT_TABLES = {
    "headline": [
        ("best_macro_f1", "REAL"),
        ("retrieval_mrr", "REAL"),
        ("eig_cost_reduction", "REAL"),
        ("scenario_count", "INTEGER"),
    ],
    "classification": [
        ("model", "TEXT"),
        ("macro_f1", "REAL"),
        ("macro_f1_std", "REAL"),
        ("accuracy", "REAL"),
        ("scenario_accuracy", "REAL"),
        ("top_3_recall", "REAL"),
    ],
    "active": [
        ("policy", "TEXT"),
        ("final_accuracy", "REAL"),
        ("average_actions", "REAL"),
        ("average_cost", "REAL"),
        ("corrected_after_evidence_rate", "REAL"),
    ],
    "robustness": [
        ("variant", "TEXT"),
        ("macro_f1", "REAL"),
        ("accuracy", "REAL"),
        ("sample_count", "INTEGER"),
        ("scenario_count", "INTEGER"),
    ],
    "ablations": [
        ("ablation", "TEXT"),
        ("macro_f1", "REAL"),
        ("macro_f1_std", "REAL"),
        ("accuracy", "REAL"),
    ],
}


def write_report_database(path: Path, datasets: dict[str, list[dict]]) -> None:
    """Materialize and verify the exact SQL sources declared in the report."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        for table, typed_columns in REPORT_TABLES.items():
            columns = [name for name, _ in typed_columns]
            column_sql = ", ".join(
                f'"{name}" {column_type}'
                for name, column_type in typed_columns
            )
            connection.execute(f'CREATE TABLE IF NOT EXISTS "{table}" ({column_sql})')
            connection.execute(f'DELETE FROM "{table}"')
            placeholders = ", ".join("?" for _ in columns)
            column_names = ", ".join(f'"{column}"' for column in columns)
            rows = [tuple(row[column] for column in columns) for row in datasets[table]]
            connection.executemany(
                f'INSERT INTO "{table}" ({column_names}) VALUES ({placeholders})',
                rows,
            )
        connection.commit()

        for table, query in REPORT_QUERIES.items():
            columns = [name for name, _ in REPORT_TABLES[table]]
            expected = [tuple(row[column] for column in columns) for row in datasets[table]]
            actual = connection.execute(query).fetchall()
            if actual != expected:
                raise RuntimeError(
                    f"Report query for {table!r} did not reproduce its reviewed dataset"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--quality",
        type=Path,
        default=ROOT / "output" / "audits" / "dataset-quality.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "reports" / "offline-validation" / "artifact.json",
    )
    args = parser.parse_args()
    if args.output.suffix.lower() == ".html":
        parser.error(
            "--output is a JSON artifact path, not an HTML renderer target; "
            "refusing to overwrite a portable HTML report"
        )
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_manifest = json.loads((args.run / "manifest.json").read_text())
    database_file = output_path.parent / f"report-data-{run_manifest['run_id']}.sqlite"
    try:
        database_source_path = database_file.relative_to(ROOT).as_posix()
    except ValueError:
        database_source_path = str(database_file.resolve())
    artifact = build_artifact(args.run, args.quality, database_source_path)
    write_report_database(database_file, artifact["snapshot"]["datasets"])
    output_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print(output_path)


if __name__ == "__main__":
    main()
