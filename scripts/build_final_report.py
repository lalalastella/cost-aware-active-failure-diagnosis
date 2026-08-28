"""Build the CS 175 Final Report without overwriting the Progress Report."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

import build_status_report as base


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "output" / "pdf" / "Project_Final_Report_Group8.pdf"
CANONICAL_RUN = ROOT / "output" / "experiments" / "20260828T214559Z_10474df3d2"
NINE_B_RUN = (
    ROOT
    / "output"
    / "llm-experiments"
    / "full_run_qwen3.5-9b_20260823T022136Z"
)
DEMO_INCIDENT_ID = "incident_021_v00"
DEMO_FOLD = 3


HEADING_RENAMES = {
    "2.5 LLM and RAG implementation status": "2.5 LLM and RAG implementation",
    "4.1 Retrieval": "3.2.1 Retrieval",
    "4.2 Qwen 9B + RAG leads the full model comparison": (
        "3.2.2 Qwen 9B + RAG leads the full model comparison"
    ),
    "6.1 Robustness": "3.5.1 Robustness",
    "6.2 Feature ablations": "3.5.2 Feature ablations",
    "6.3 Controlled retrieval and Selective RAG": (
        "3.5.3 Controlled retrieval and Selective RAG"
    ),
    "6.4 Automated retrieval-relevance audit": (
        "3.5.4 Automated retrieval-relevance audit"
    ),
    "6.5 Limitations and uncertainty": "3.5.5 Limitations and uncertainty",
    "8.1 Implementation and experiment infrastructure": (
        "4.1 Implementation and experiment infrastructure"
    ),
    "8.2 Research background": "4.2 Research background",
    "8.3 Development assistance and evidence provenance": (
        "4.3 Development assistance and evidence provenance"
    ),
}


def header_footer(canvas, doc):
    canvas.saveState()
    width, height = letter
    canvas.setStrokeColor(base.RULE_GRAY)
    canvas.setLineWidth(0.5)
    canvas.line(
        doc.leftMargin,
        height - 0.48 * inch,
        width - doc.rightMargin,
        height - 0.48 * inch,
    )
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(base.MID_GRAY)
    canvas.drawString(
        doc.leftMargin,
        height - 0.37 * inch,
        "CS 175 Project Final Report - Group 8",
    )
    canvas.drawRightString(width - doc.rightMargin, 0.43 * inch, f"Page {doc.page}")
    canvas.restoreState()


def title_page(canvas, doc):
    """Leave the title page free of running headers and page numbers."""


def paragraph_text(flowable) -> str | None:
    if isinstance(flowable, Paragraph):
        return flowable.getPlainText()
    return None


def index_of(story, text: str) -> int:
    for index, flowable in enumerate(story):
        if paragraph_text(flowable) == text:
            return index
    raise ValueError(f"Could not find report section: {text}")


def trim_breaks(flowables):
    items = list(flowables)
    while items and isinstance(items[-1], PageBreak):
        items.pop()
    return items


def rewrite(flowables):
    rewritten = []
    for flowable in flowables:
        text = paragraph_text(flowable)
        if text in HEADING_RENAMES:
            rewritten.append(base.P(HEADING_RENAMES[text], "h2"))
        else:
            rewritten.append(flowable)
    return rewritten


def load_demo_case():
    incidents = {
        row["incident_id"]: row
        for row in json.loads((ROOT / "data" / "generated" / "incidents.json").read_text())
    }

    def indexed(path: Path):
        return {row["incident_id"]: row for row in json.loads(path.read_text())}

    tfidf = indexed(
        CANONICAL_RUN
        / f"fold_{DEMO_FOLD}"
        / "tfidf_logistic_regression"
        / "predictions.json"
    )[DEMO_INCIDENT_ID]
    rag = indexed(
        NINE_B_RUN / f"fold_{DEMO_FOLD}" / "rag_llm" / "predictions.json"
    )[DEMO_INCIDENT_ID]
    retrieval_rows = json.loads(
        (CANONICAL_RUN / f"fold_{DEMO_FOLD}" / "retrieval" / "results.json").read_text()
    )
    retrieval = next(
        row for row in retrieval_rows if row["query_incident_id"] == DEMO_INCIDENT_ID
    )
    active_rows = json.loads(
        (
            ROOT
            / "output"
            / "research"
            / "phase-6-updater-audit"
            / "traces"
            / "bayesian_outcome"
            / f"fold-{DEMO_FOLD}-rule_based.json"
        ).read_text()
    )
    active = next(row for row in active_rows if row["incident_id"] == DEMO_INCIDENT_ID)
    incident = incidents[DEMO_INCIDENT_ID]

    assert tfidf["truth"] == "resource_exhaustion"
    assert tfidf["predicted"] == "configuration_error"
    assert rag["truth"] == "resource_exhaustion"
    assert rag["predicted"] == "resource_exhaustion"
    assert abs(rag["probabilities"]["resource_exhaustion"] - 0.85) < 1e-12
    assert active["initial_diagnosis"]["predicted_label"] == "configuration_error"
    assert active["final_diagnosis"]["predicted_label"] == "resource_exhaustion"
    assert active["correct"] is True
    assert active["accumulated_cost"] == 3
    assert active["action_count"] == 2
    return incident, tfidf, rag, retrieval, active


def project_summary_tail(old_story, summary_index, approach_index):
    # Skip the old status-report summary paragraph but retain its validated headline
    # table, interpretation boundary, and architecture figure.
    return trim_breaks(old_story[summary_index + 2 : approach_index])


def build_story():
    old = base.build_story()
    indices = {
        "summary": index_of(old, "1. Technical Summary"),
        "approach": index_of(old, "2. Approach and Evaluation Design"),
        "milestones": index_of(old, "3. Milestones and Validation"),
        "readiness": index_of(old, "3.1 Reproducibility and readiness"),
        "remaining": index_of(old, "3.2 Remaining research targets"),
        "offline": index_of(old, "4. Offline Classification and Retrieval Results"),
        "active": index_of(old, "5. Active-Diagnosis Results"),
        "robustness": index_of(old, "6. Robustness, Ablations, and Limitations"),
        "next": index_of(old, "7. Recommended Next Steps and Further Questions"),
        "resources": index_of(old, "8. Resources Used and Research Background"),
    }
    run, _, _, _, _ = base.load_results()
    incident, tfidf, rag, retrieval, active = load_demo_case()

    story = [Spacer(1, 0.95 * inch)]
    story += [
        base.P("University of California, Irvine", "subtitle"),
        base.P("CS 175: Project in AI, Summer 10w 2026", "subtitle"),
        Spacer(1, 0.35 * inch),
        base.P("Project Final Report", "title"),
        base.P(
            "<i>Cost-Aware Active Failure Diagnosis with<br/>"
            "Retrieval-Augmented Language Models</i>",
            "subtitle",
        ),
        Spacer(1, 0.55 * inch),
        base.P(
            "<b>Group 8</b><br/><br/>Bingxi Jiang<br/>UCI NetID: bingxij"
            "<br/><br/>Stella Jiang<br/>UCI NetID: yuxuj10",
            "meta",
        ),
        Spacer(1, 0.55 * inch),
        base.P("August 29, 2026", "meta"),
        Spacer(1, 0.18 * inch),
        base.P(f"Validated offline run: {run.name}", "meta"),
        base.P("Full four-fold LLM runs: qwen3.5:2b and qwen3.5:9b", "meta"),
        PageBreak(),
        base.P("1. Project Summary", "h1"),
        base.P(
            "Production incidents rarely reveal their root cause directly. Similar symptoms "
            "such as HTTP 503 errors, timeouts, or degraded services can arise from "
            "authentication, configuration, schema, dependency, state, network, resource, "
            "or performance failures. Engineers must therefore combine incomplete evidence "
            "with a sequence of diagnostic actions, while each additional check consumes "
            "time or operational cost. The project asks two linked questions: how accurately "
            "can a system infer the hidden root cause, and which diagnostic action should it "
            "take next when the current evidence is insufficient?"
        ),
        base.P(
            "We implement the task as a partially observed, cost-aware decision process. "
            "The system compares transparent rules and TF-IDF baselines with frozen local "
            "Qwen language models, training-only retrieval-augmented generation (RAG), "
            "Selective RAG, and six sequential action policies. AI methods are useful here "
            "because the evidence is mixed structured and free-form text, lexical symptoms "
            "overlap across causes, and the value of a diagnostic action depends on the "
            "current probability distribution rather than on a fixed checklist alone."
        ),
        base.P(
            "The final system is an end-to-end offline working prototype with leakage-safe "
            "grouped evaluation, saved predictions and traces, controlled retrieval tests, "
            "robustness and ablation experiments, and independent artifact validation. "
            "Qwen 9B + RAG is the strongest Always-RAG classifier, while grouped Selective "
            "RAG preserves its measured accuracy with substantially fewer retrieval calls. "
            "The calibrated active updater demonstrates that additional evidence can improve "
            "diagnosis at measurable cost. No LLM training or fine-tuning is performed."
        ),
    ]
    story += project_summary_tail(old, indices["summary"], indices["approach"])
    story += [
        PageBreak(),
        base.P("2. System Basic Setup, Architecture, and Approaches", "h1"),
    ]
    story += rewrite(trim_breaks(old[indices["approach"] + 1 : indices["milestones"]]))
    story += [
        base.P("2.6 Method trade-offs and reproducibility", "h2"),
        base.table(
            [
                ["Approach", "Advantages", "Disadvantages"],
                ["Manual rules", "Fast, transparent, no training", "Brittle to wording and uncovered patterns"],
                ["TF-IDF logistic", "Stable, inexpensive probabilistic baseline", "Lexical sensitivity; limited causal reasoning"],
                ["9B + RAG", "Best measured Always-RAG accuracy and macro F1", "Higher latency; irrelevant context can harm"],
                ["Selective RAG", "Reduces calls, latency, and harmful switches", "Gate is estimated from only 32 scenario groups"],
                ["Calibrated active updater", "Cost-aware and traceable sequential decisions", "Assumes train-derived outcome likelihoods transfer"],
            ],
            [1.25 * inch, 2.45 * inch, 2.45 * inch],
            compact=True,
        ),
        Spacer(1, 7),
        base.P(
            "Reproduction uses one frozen sequence: generate 32 scenarios and 384 variants; "
            "keep every scenario within one grouped fold; fit classifiers, retrieval, gates, "
            "and outcome likelihoods on training groups only; evaluate each held-out group "
            "once; then independently recompute metrics, traces, costs, budgets, and figures. "
            "Model tags, prompts, seeds, errors, and latency remain with the artifacts."
        ),
        base.P(
            "for each grouped fold:<br/>"
            "&nbsp;&nbsp;fit baselines and retrieval on training scenarios only<br/>"
            "&nbsp;&nbsp;predict held-out incidents with baseline, LLM, and RAG conditions<br/>"
            "&nbsp;&nbsp;fit Selective RAG and active-update parameters without test labels<br/>"
            "&nbsp;&nbsp;save predictions, retrieval records, action traces, costs, and errors<br/>"
            "aggregate folds and independently recompute every reported metric",
            "code",
        ),
        base.P("3. Evaluation", "h1"),
        base.P("3.1 Evaluation protocol and validation", "h2"),
        base.P(
            "Quantitative evaluation uses four scenario-group folds. Each fold holds out "
            "eight independent causal scenarios and their 96 correlated variants, so no "
            "variant of a causal template appears in both training and test data. Macro F1 "
            "is primary because the task has eight root-cause labels; accuracy, top-three "
            "recall, Brier score, log loss, cost, action count, retrieval use, latency, and "
            "scenario bootstrap intervals provide complementary views. Qualitative "
            "evaluation inspects a saved end-to-end case below."
        ),
    ]
    # Reuse the validation table and its interpretation from the status report, but not
    # the milestone table or unfinished-work list.
    story += trim_breaks(old[indices["readiness"] + 1 : indices["remaining"]])
    story += [base.P("3.2 Offline Classification and Retrieval", "h2")]
    story += rewrite(trim_breaks(old[indices["offline"] + 1 : indices["active"]]))
    story += [base.P("3.3 Active-Diagnosis Results", "h2")]
    story += rewrite(trim_breaks(old[indices["active"] + 1 : indices["robustness"]]))

    top_retrieved = retrieval["cases"][0]
    story += [
        base.P("3.4 Qualitative end-to-end demonstration", "h2"),
        base.P(
            f"The following is a saved held-out example, not a constructed illustration. "
            f"Incident <b>{DEMO_INCIDENT_ID}</b> belongs to fold {DEMO_FOLD}; all model "
            "predictions, retrieved cases, and simulator observations were read directly "
            "from the committed experiment artifacts."
        ),
        base.table(
            [
                ["Observed incident evidence", "Value"],
                ["Error and status", f"{incident['error_message']} (HTTP {incident['http_status']})"],
                ["Logs", "; ".join(incident["logs"])],
                ["Resources", f"memory={incident['resource_usage']['memory_percent']}%, cpu={incident['resource_usage']['cpu_percent']}%"],
                ["Configuration", f"batch_size={incident['configuration']['batch_size']}; worker_memory_limit={incident['configuration']['worker_memory_limit_mb']} MB"],
                ["True hidden root cause", "resource_exhaustion"],
            ],
            [2.0 * inch, 4.2 * inch],
            compact=True,
        ),
        Spacer(1, 7),
        base.table(
            [
                ["System output", "Prediction", "Result / evidence"],
                ["TF-IDF logistic baseline", tfidf["predicted"], "Incorrect"],
                ["Qwen 9B + RAG", rag["predicted"], "Correct; probability 0.85"],
                [
                    "Top retrieved case",
                    top_retrieved["root_cause"],
                    f"similarity={top_retrieved['similarity']:.3f}; {top_retrieved['key_observation']}",
                ],
            ],
            [1.65 * inch, 1.55 * inch, 3.0 * inch],
            compact=True,
        ),
        Spacer(1, 7),
        base.P(
            "The lexical baseline overweights configuration language and predicts "
            "configuration_error. The 9B RAG model instead cites the 99% memory usage, "
            "512 MB worker limit, and degraded worker health to identify resource "
            "exhaustion, even though the highest-similarity retrieved example is itself a "
            "configuration case. This is a useful success case, but it also shows why "
            "retrieval quality alone does not guarantee useful context."
        ),
        base.table(
            [
                ["Active step", "Cost", "Simulator observation"],
                [
                    active["steps"][0]["selected_action"],
                    str(active["steps"][0]["action_cost"]),
                    active["steps"][0]["observation"],
                ],
                [
                    active["steps"][1]["selected_action"],
                    str(active["steps"][1]["action_cost"]),
                    active["steps"][1]["observation"],
                ],
                ["Final diagnosis", str(active["accumulated_cost"]), active["final_diagnosis"]["predicted_label"]],
            ],
            [1.55 * inch, 0.55 * inch, 4.1 * inch],
            compact=True,
        ),
        Spacer(1, 7),
        base.P(
            "The rule-based active policy begins from the same incorrect TF-IDF diagnosis, "
            "then selects two checks. The first reveals that 512 MB is below the deployment "
            "standard for the batch size; the second observes memory reaching the container "
            "limit immediately before termination. The calibrated updater ends at the "
            "correct resource_exhaustion label after two actions and total cost 3. This case "
            "demonstrates the intended sequential correction behavior rather than only a "
            "static classification result."
        ),
        base.P("3.5 Robustness, Ablations, and Limitations", "h2"),
    ]
    robust_body = rewrite(trim_breaks(old[indices["robustness"] + 1 : indices["next"]]))
    for flowable in robust_body:
        story.append(flowable)
        if paragraph_text(flowable) == "3.5.3 Controlled retrieval and Selective RAG":
            story.append(
                base.P(
                    "Aggregation note: the full-model comparison reports the mean of the "
                    "four fold-level macro F1 values (0.780 for 9B + RAG), whereas the "
                    "Selective RAG table reports macro F1 pooled over all out-of-fold "
                    "predictions (0.792 for Always RAG). Accuracy is identical under the "
                    "two aggregations because every fold has the same number of examples."
                )
            )
    story += [
        base.P("3.6 Conclusions from the evaluation", "h2"),
        base.P(
            "The evidence supports three bounded conclusions. First, the 9B local model "
            "benefits from training-only RAG and outperforms TF-IDF on every fold, although "
            "its remaining errors can be overconfident. Second, retrieval is not uniformly "
            "helpful: controlled distractors harm the 2B model, while the learned 9B gate "
            "preserves measured accuracy with fewer calls and lower latency. Third, "
            "cost-aware sequential diagnosis can correct many initial errors, but policy "
            "differences and the small number of independent scenarios limit broad claims. "
            "These are validated results on a synthetic benchmark, not evidence of "
            "production generalization."
        ),
        PageBreak(),
        base.P("4. References and Resources Used", "h1"),
    ]
    story += rewrite(old[indices["resources"] + 1 :])
    return story


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title="CS 175 Project Final Report - Group 8",
        author="Bingxi Jiang and Stella Jiang",
        subject="Cost-Aware Active Failure Diagnosis with Retrieval-Augmented Language Models",
    )
    doc.build(build_story(), onFirstPage=title_page, onLaterPages=header_footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
