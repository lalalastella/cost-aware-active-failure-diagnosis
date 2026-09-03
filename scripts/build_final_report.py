"""Build the CS 175 Final Report without overwriting the Progress Report."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.graphics import renderSVG
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
)

import build_status_report as base


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "output" / "pdf" / "Project_Final_Report_Group8.pdf"
FIGURE_DIR = ROOT / "output" / "presentation" / "figures"
CANONICAL_RUN = ROOT / "output" / "experiments" / "20260828T214559Z_10474df3d2"
NINE_B_RUN = (
    ROOT
    / "output"
    / "llm-experiments"
    / "full_run_qwen3.5-9b_20260823T022136Z"
)
DEMO_INCIDENT_ID = "incident_021_v00"
DEMO_FOLD = 3
CONTROLLED_METRICS = ROOT / "output" / "research" / "phase-2-analysis" / "metrics.json"
SELECTIVE_METRICS = ROOT / "output" / "research" / "phase-3-selective-rag" / "metrics.json"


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
        elif text == "Figure 3. Average accumulated cost; final accuracy appears in Table 4.":
            rewritten.append(
                base.P(
                    "Figure 3. Average accumulated cost; final accuracy appears in the table below.",
                    "caption",
                )
            )
        else:
            rewritten.append(flowable)
    return rewritten


def load_controlled_metrics():
    payload = json.loads(CONTROLLED_METRICS.read_text())
    conditions = ["none", "natural_top3", "gold_only", "hard_only", "gold_plus_hard"]
    result = {
        model: {
            condition: payload["models"][model][condition]["metrics"]["accuracy"]
            for condition in conditions
        }
        for model in ("qwen3.5:2b", "qwen3.5:9b")
    }
    assert result["qwen3.5:2b"]["none"] == 0.4375
    assert result["qwen3.5:2b"]["gold_only"] == 0.6875
    assert result["qwen3.5:2b"]["gold_plus_hard"] == 0.28125
    assert result["qwen3.5:9b"]["none"] == 0.71875
    assert result["qwen3.5:9b"]["gold_only"] == 0.90625
    return result


def load_selective_metrics():
    payload = json.loads(SELECTIVE_METRICS.read_text())
    gates = payload["models"]["qwen3.5:9b"]["gates"]
    result = {gate: gates[gate] for gate in ("always", "learned")}
    assert round(result["always"]["accuracy"], 3) == 0.792
    assert round(result["learned"]["accuracy"], 3) == 0.794
    assert result["always"]["harmed"] == 14
    assert result["learned"]["harmed"] == 6
    return result


def _arrow(drawing, x1, y1, x2, y2, color=base.DARK_GRAY):
    drawing.add(base.Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=1.0))
    drawing.add(base.Line(x2 - 5, y2 + 4, x2, y2, strokeColor=color, strokeWidth=1.0))
    drawing.add(base.Line(x2 - 5, y2 - 4, x2, y2, strokeColor=color, strokeWidth=1.0))


def _box(drawing, x, y, width, height, lines, fill, stroke=base.DARK_GRAY):
    drawing.add(
        base.Rect(x, y, width, height, fillColor=fill, strokeColor=stroke, strokeWidth=0.8)
    )
    line_height = 11
    start_y = y + height / 2 + (len(lines) - 1) * line_height / 2 - 3
    for index, (text, font, size, color) in enumerate(lines):
        drawing.add(
            base.String(
                x + width / 2,
                start_y - index * line_height,
                text,
                textAnchor="middle",
                fontName=font,
                fontSize=size,
                fillColor=color,
            )
        )


def controlled_retrieval_figure():
    metrics = load_controlled_metrics()
    labels = [
        ("No retrieval", "none"),
        ("Natural Top-3", "natural_top3"),
        ("Gold-only", "gold_only"),
        ("Hard-only", "hard_only"),
        ("Gold + hard", "gold_plus_hard"),
    ]
    drawing = base.Drawing(455, 206)
    drawing.add(
        base.String(4, 191, "Controlled retrieval: relevant context helps, distractors can hurt",
                    fontName="Times-Bold", fontSize=10, fillColor=base.BLACK)
    )
    drawing.add(
        base.String(4, 178, "Accuracy on 32 clean held-out scenarios; higher is better",
                    fontName="Times-Roman", fontSize=7.8, fillColor=base.MID_GRAY)
    )
    drawing.add(base.Rect(278, 177, 9, 6, fillColor=base.BLUE, strokeColor=None))
    drawing.add(base.String(291, 176, "Qwen 2B", fontName="Times-Roman", fontSize=7.4, fillColor=base.BLACK))
    drawing.add(base.Rect(356, 177, 9, 6, fillColor=base.GOLD, strokeColor=None))
    drawing.add(base.String(369, 176, "Qwen 9B", fontName="Times-Roman", fontSize=7.4, fillColor=base.BLACK))
    plot_x, plot_width = 112, 310
    for ratio in (0.0, 0.5, 1.0):
        x = plot_x + plot_width * ratio
        drawing.add(base.Line(x, 23, x, 164, strokeColor=base.LIGHT_GRAY, strokeWidth=0.7))
        drawing.add(
            base.String(x, 10, f"{ratio:.1f}", textAnchor="middle", fontName="Times-Roman",
                        fontSize=7.2, fillColor=base.MID_GRAY)
        )
    for index, (label, key) in enumerate(labels):
        center_y = 150 - index * 28
        drawing.add(base.String(4, center_y - 1, label, fontName="Times-Roman", fontSize=8.0, fillColor=base.BLACK))
        for offset, model, color in ((5, "qwen3.5:2b", base.BLUE), (-6, "qwen3.5:9b", base.GOLD)):
            value = metrics[model][key]
            width = value * plot_width
            drawing.add(base.Rect(plot_x, center_y + offset, width, 7, fillColor=color, strokeColor=None))
            drawing.add(
                base.String(min(plot_x + width + 4, 439), center_y + offset,
                            f"{value:.3f}", fontName="Courier-Bold", fontSize=6.8, fillColor=base.BLACK)
            )
    return drawing


def selective_rag_figure():
    metrics = load_selective_metrics()
    drawing = base.Drawing(455, 218)
    drawing.add(
        base.String(4, 203, "9B Selective RAG preserves accuracy while reducing retrieval cost",
                    fontName="Times-Bold", fontSize=10, fillColor=base.BLACK)
    )
    drawing.add(base.Rect(286, 198, 9, 6, fillColor=base.GOLD, strokeColor=None))
    drawing.add(base.String(299, 197, "Always RAG", fontName="Times-Roman", fontSize=7.4, fillColor=base.BLACK))
    drawing.add(base.Rect(374, 198, 9, 6, fillColor=base.BLUE, strokeColor=None))
    drawing.add(base.String(387, 197, "Learned gate", fontName="Times-Roman", fontSize=7.4, fillColor=base.BLACK))

    panels = [
        ("Accuracy", "accuracy", 1.0, ".3f", "higher is better"),
        ("RAG invocation rate", "rag_invocation_rate", 1.0, ".3f", "lower is better"),
        ("Harmful switches", "harmed", 16.0, ".0f", "lower is better"),
        ("Sequential latency (s)", "mean_sequential_latency_seconds", 4.5, ".3f", "lower is better"),
    ]
    for index, (title, key, maximum, fmt, direction) in enumerate(panels):
        column, row = index % 2, index // 2
        x0 = 4 + column * 226
        y0 = 108 - row * 89
        drawing.add(base.String(x0, y0 + 66, title, fontName="Times-Bold", fontSize=8.4, fillColor=base.BLACK))
        drawing.add(base.String(x0 + 209, y0 + 66, direction, textAnchor="end", fontName="Times-Italic", fontSize=6.6, fillColor=base.MID_GRAY))
        label_width, bar_width = 54, 132
        for line_index, (gate, label, color) in enumerate(
            (("always", "Always", base.GOLD), ("learned", "Learned", base.BLUE))
        ):
            y = y0 + 40 - line_index * 23
            value = metrics[gate][key]
            drawing.add(base.String(x0, y, label, fontName="Times-Roman", fontSize=7.5, fillColor=base.BLACK))
            drawing.add(base.Rect(x0 + label_width, y - 3, bar_width, 9, fillColor=base.LIGHT_GRAY, strokeColor=None))
            drawing.add(base.Rect(x0 + label_width, y - 3, value / maximum * bar_width, 9, fillColor=color, strokeColor=None))
            drawing.add(base.String(x0 + label_width + bar_width + 5, y - 1, format(value, fmt),
                                    fontName="Courier-Bold", fontSize=7.0, fillColor=base.BLACK))
    return drawing


def demo_flow_figure():
    incident, tfidf, rag, _, active = load_demo_case()
    red = base.colors.HexColor("#FEE2E2")
    green = base.colors.HexColor("#DCFCE7")
    drawing = base.Drawing(455, 174)
    drawing.add(
        base.String(4, 159, f"Saved end-to-end case: {DEMO_INCIDENT_ID}",
                    fontName="Times-Bold", fontSize=10, fillColor=base.BLACK)
    )
    drawing.add(
        base.String(4, 146, "The same held-out incident supports a static comparison and a sequential correction demo",
                    fontName="Times-Roman", fontSize=7.8, fillColor=base.MID_GRAY)
    )
    _box(
        drawing, 4, 59, 102, 62,
        [("Incident evidence", "Times-Bold", 8.2, base.BLACK),
         (f"memory {incident['resource_usage']['memory_percent']}%", "Times-Roman", 7.4, base.BLACK),
         ("worker exit 137", "Times-Roman", 7.4, base.BLACK)],
        base.LIGHT_GRAY,
    )
    _box(
        drawing, 132, 91, 112, 43,
        [("9B + RAG", "Times-Bold", 8.2, base.BLACK),
         (rag["predicted"], "Times-Roman", 6.8, base.BLACK),
         ("correct, p=0.85", "Times-Bold", 7.2, base.colors.HexColor("#166534"))],
        green,
    )
    _box(
        drawing, 132, 35, 112, 43,
        [("TF-IDF baseline", "Times-Bold", 8.2, base.BLACK),
         (tfidf["predicted"], "Times-Roman", 6.8, base.BLACK),
         ("incorrect", "Times-Bold", 7.2, base.colors.HexColor("#991B1B"))],
        red,
    )
    _box(
        drawing, 274, 35, 96, 43,
        [("2 diagnostic actions", "Times-Bold", 7.8, base.BLACK),
         ("validate config", "Times-Roman", 7.0, base.BLACK),
         ("inspect resources", "Times-Roman", 7.0, base.BLACK)],
        base.PALE_BLUE,
    )
    _box(
        drawing, 392, 35, 59, 43,
        [("Final", "Times-Bold", 8.0, base.BLACK),
         ("correct", "Times-Bold", 7.2, base.colors.HexColor("#166534")),
         (f"cost {active['accumulated_cost']}", "Times-Roman", 7.0, base.BLACK)],
        green,
    )
    _arrow(drawing, 106, 91, 132, 112)
    _arrow(drawing, 106, 85, 132, 56)
    _arrow(drawing, 244, 56, 274, 56)
    _arrow(drawing, 370, 56, 392, 56)
    drawing.add(
        base.String(191, 16, "true root cause: resource_exhaustion", textAnchor="middle",
                    fontName="Times-Italic", fontSize=7.4, fillColor=base.DARK_GRAY)
    )
    return drawing


def offline_classifier_figure():
    _, summary, _, _, _ = base.load_results()
    classification = summary["classification"]
    rows = [
        ("Manual rules", classification["rules"]["macro_f1"]["mean"]),
        (
            "TF-IDF + logistic regression",
            classification["tfidf_logistic_regression"]["macro_f1"]["mean"],
        ),
        (
            "TF-IDF nearest neighbor",
            classification["tfidf_nearest_neighbor"]["macro_f1"]["mean"],
        ),
        ("Majority", classification["majority"]["macro_f1"]["mean"]),
    ]
    return base.horizontal_bar_chart(
        "Offline classifier macro F1",
        "Four-fold mean; each fold holds out one causal scenario per label",
        rows,
        0.7,
    )


def active_cost_figure():
    _, summary, _, _, _ = base.load_results()
    active = summary["active_diagnosis"]
    rows = sorted(
        [
            ("Cheapest first", active["cheapest_first"]["average_cost"]),
            ("Fixed order", active["fixed_order"]["average_cost"]),
            ("Rule based", active["rule_based"]["average_cost"]),
            (
                "Cost-adjusted EIG",
                active["cost_adjusted_expected_information_gain"]["average_cost"],
            ),
            ("Random", active["random"]["average_cost"]),
            ("EIG", active["expected_information_gain"]["average_cost"]),
        ],
        key=lambda item: item[1],
    )
    return base.horizontal_bar_chart(
        "Average diagnostic cost by policy",
        "Shared four-action and eight-cost budget; lower is better",
        rows,
        8.0,
        color=base.BLUE,
    )


def export_figures():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figures = {
        "figure-1-active-diagnosis-pipeline.svg": base.pipeline_diagram,
        "figure-2-offline-classifier-macro-f1.svg": offline_classifier_figure,
        "figure-3-average-diagnostic-cost.svg": active_cost_figure,
        "figure-4-demo-incident-021-flow.svg": demo_flow_figure,
        "figure-5-controlled-retrieval-help-harm.svg": controlled_retrieval_figure,
        "figure-6-selective-rag-tradeoff.svg": selective_rag_figure,
    }
    for filename, factory in figures.items():
        renderSVG.drawToFile(factory(), str(FIGURE_DIR / filename))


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
        base.P("August 31, 2026", "meta"),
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
        KeepTogether(
            [
                demo_flow_figure(),
                base.P(
                    "Figure 4. A saved baseline failure, best-model success, and two-action sequential correction on the same held-out incident.",
                    "caption",
                ),
            ]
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
    in_controlled_section = False
    selective_figure_added = False
    for flowable in robust_body:
        story.append(flowable)
        if paragraph_text(flowable) == "3.5.3 Controlled retrieval and Selective RAG":
            in_controlled_section = True
            story.append(
                base.P(
                    "Aggregation note: the full-model comparison reports the mean of the "
                    "four fold-level macro F1 values (0.780 for 9B + RAG), whereas the "
                    "Selective RAG table reports macro F1 pooled over all out-of-fold "
                    "predictions (0.792 for Always RAG). Accuracy is identical under the "
                    "two aggregations because every fold has the same number of examples."
                )
            )
            story.append(
                KeepTogether(
                    [
                        controlled_retrieval_figure(),
                        base.P(
                            "Figure 5. Controlled retrieval separates helpful relevant context from harmful distractors, especially for the smaller model.",
                            "caption",
                        ),
                    ]
                )
            )
        elif in_controlled_section and isinstance(flowable, Table) and not selective_figure_added:
            story.append(
                KeepTogether(
                    [
                        selective_rag_figure(),
                        base.P(
                            "Figure 6. The 9B learned gate preserves measured accuracy while reducing retrieval use, harmful switches, and sequential latency.",
                            "caption",
                        ),
                    ]
                )
            )
            selective_figure_added = True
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
        base.P("4. References and Resources Used", "h1"),
    ]
    story += rewrite(old[indices["resources"] + 1 :])
    return story


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    export_figures()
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
