"""Build the CS 175 progress-report PDF from the latest validated offline run."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    KeepTogether,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "output" / "pdf" / "Project_Progress_Report_Group8.pdf"
RUNS = ROOT / "output" / "experiments"
LLM_FULL_RUNS = {
    "qwen3.5:2b": ROOT
    / "output"
    / "llm-experiments"
    / "full_run_01_qwen3.5-2b_20260819T235312Z",
    "qwen3.5:9b": ROOT
    / "output"
    / "llm-experiments"
    / "full_run_qwen3.5-9b_20260823T022136Z",
}

BLACK = colors.HexColor("#111827")
DARK_GRAY = colors.HexColor("#374151")
MID_GRAY = colors.HexColor("#6B7280")
RULE_GRAY = colors.HexColor("#9CA3AF")
LIGHT_GRAY = colors.HexColor("#F3F4F6")
PALE_BLUE = colors.HexColor("#DBEAFE")
BLUE = colors.HexColor("#2563EB")
GOLD = colors.HexColor("#D97706")


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="Times-Bold",
            fontSize=19,
            leading=24,
            textColor=BLACK,
            alignment=TA_CENTER,
            spaceAfter=16,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=12,
            leading=16,
            textColor=BLACK,
            alignment=TA_CENTER,
            spaceAfter=12,
        ),
        "meta": ParagraphStyle(
            "Meta",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=10.5,
            leading=16,
            alignment=TA_CENTER,
            textColor=BLACK,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Times-Bold",
            fontSize=13,
            leading=16,
            textColor=BLACK,
            spaceBefore=10,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Times-Bold",
            fontSize=10.8,
            leading=14,
            textColor=DARK_GRAY,
            spaceBefore=8,
            spaceAfter=5,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Times-Roman",
            fontSize=9.8,
            leading=13.4,
            alignment=TA_LEFT,
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["BodyText"],
            fontName="Times-Roman",
            fontSize=9.6,
            leading=13,
            leftIndent=16,
            firstLineIndent=-8,
            bulletIndent=4,
            spaceAfter=3,
        ),
        "code": ParagraphStyle(
            "Code",
            parent=base["Code"],
            fontName="Courier",
            fontSize=8.1,
            leading=10.8,
            leftIndent=18,
            rightIndent=18,
            borderColor=RULE_GRAY,
            borderWidth=0.4,
            borderPadding=7,
            backColor=LIGHT_GRAY,
            spaceAfter=8,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Times-Italic",
            fontSize=8.3,
            leading=10.5,
            alignment=TA_CENTER,
            textColor=MID_GRAY,
            spaceAfter=7,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=8.6,
            leading=11.2,
            textColor=DARK_GRAY,
        ),
        "table": ParagraphStyle(
            "Table",
            parent=base["Normal"],
            fontName="Times-Roman",
            fontSize=8.0,
            leading=9.8,
            textColor=BLACK,
        ),
        "table_header": ParagraphStyle(
            "TableHeader",
            parent=base["Normal"],
            fontName="Times-Bold",
            fontSize=8.0,
            leading=9.8,
            textColor=BLACK,
        ),
    }


S = styles()


def P(text: str, style: str = "body") -> Paragraph:
    return Paragraph(text, S[style])


def bullet(text: str) -> Paragraph:
    return Paragraph(f"&#8226;&nbsp; {text}", S["bullet"])


def header_footer(canvas, doc):
    canvas.saveState()
    width, height = letter
    canvas.setStrokeColor(RULE_GRAY)
    canvas.setLineWidth(0.5)
    canvas.line(
        doc.leftMargin,
        height - 0.48 * inch,
        width - doc.rightMargin,
        height - 0.48 * inch,
    )
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(MID_GRAY)
    canvas.drawString(
        doc.leftMargin,
        height - 0.37 * inch,
        "CS 175 Project Progress Report - Group 8",
    )
    canvas.drawRightString(width - doc.rightMargin, 0.43 * inch, f"Page {doc.page}")
    canvas.restoreState()


def title_page(canvas, doc):
    """Leave the title page free of running headers and page numbers."""


def latest_validated_run() -> Path:
    candidates = [
        path
        for path in RUNS.iterdir()
        if path.is_dir()
        and (path / "summary.json").exists()
        and (path / "validation-report.json").exists()
    ]
    if not candidates:
        raise FileNotFoundError("No validated experiment run was found")
    return sorted(candidates, key=lambda path: path.name)[-1]


def load_results():
    run = latest_validated_run()
    summary = json.loads((run / "summary.json").read_text())
    validation = json.loads((run / "validation-report.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    quality = json.loads((ROOT / "output" / "audits" / "dataset-quality.json").read_text())
    if validation["failure_count"]:
        raise RuntimeError("Latest experiment run has validation failures")
    return run, summary, validation, manifest, quality


def load_llm_full_results():
    results = {}
    for model, run in LLM_FULL_RUNS.items():
        manifest = json.loads((run / "session-manifest.json").read_text())
        summary = json.loads((run / "aggregate-summary.json").read_text())
        if manifest["status"] != "complete" or summary["status"] != "complete":
            raise RuntimeError(f"The organized full {model} LLM session is not complete")
        if summary["coverage"]["prediction_count_across_conditions"] != 768:
            raise RuntimeError(f"The organized full {model} session has incomplete coverage")
        if (
            summary["coverage"]["prediction_error_count"]
            or summary["coverage"]["provider_error_count"]
        ):
            raise RuntimeError(f"The organized full {model} session contains errors")
        results[model] = {"run": run, "manifest": manifest, "summary": summary}
    return results


def pipeline_diagram() -> Drawing:
    drawing = Drawing(455, 102)
    labels = [
        "Incident\nevidence",
        "Root-cause\nprobabilities",
        "Action\npolicy",
        "Simulator\nobservation",
    ]
    x_positions = [4, 120, 236, 352]
    for index, (label, x) in enumerate(zip(labels, x_positions)):
        fill = colors.white if index < 3 else PALE_BLUE
        drawing.add(
            Rect(x, 35, 96, 42, fillColor=fill, strokeColor=BLACK, strokeWidth=0.8)
        )
        first, second = label.split("\n")
        drawing.add(
            String(
                x + 48,
                59,
                first,
                textAnchor="middle",
                fontName="Times-Bold",
                fontSize=8.2,
                fillColor=BLACK,
            )
        )
        drawing.add(
            String(
                x + 48,
                46,
                second,
                textAnchor="middle",
                fontName="Times-Roman",
                fontSize=8.0,
                fillColor=BLACK,
            )
        )
        if index < 3:
            drawing.add(Line(x + 96, 56, x + 114, 56, strokeColor=BLACK, strokeWidth=1))
            drawing.add(Line(x + 110, 60, x + 114, 56, strokeColor=BLACK, strokeWidth=1))
            drawing.add(Line(x + 110, 52, x + 114, 56, strokeColor=BLACK, strokeWidth=1))
    drawing.add(Line(400, 35, 400, 16, strokeColor=DARK_GRAY, strokeWidth=0.9))
    drawing.add(Line(400, 16, 52, 16, strokeColor=DARK_GRAY, strokeWidth=0.9))
    drawing.add(Line(52, 16, 52, 35, strokeColor=DARK_GRAY, strokeWidth=0.9))
    drawing.add(
        String(
            226,
            4,
            "append observation and update belief/cost",
            textAnchor="middle",
            fontName="Times-Italic",
            fontSize=7.4,
            fillColor=DARK_GRAY,
        )
    )
    return drawing


def horizontal_bar_chart(
    title: str,
    subtitle: str,
    rows: list[tuple[str, float]],
    maximum: float,
    color=BLUE,
) -> Drawing:
    row_gap = 22
    height = 54 + len(rows) * row_gap + 20
    drawing = Drawing(455, height)
    drawing.add(
        String(4, height - 15, title, fontName="Times-Bold", fontSize=10, fillColor=BLACK)
    )
    drawing.add(
        String(4, height - 29, subtitle, fontName="Times-Roman", fontSize=7.8, fillColor=MID_GRAY)
    )
    plot_x = 178
    plot_width = 232
    top_y = height - 51
    for ratio in (0.0, 0.5, 1.0):
        x = plot_x + plot_width * ratio
        drawing.add(Line(x, 22, x, top_y + 13, strokeColor=LIGHT_GRAY, strokeWidth=0.7))
        drawing.add(
            String(
                x,
                8,
                f"{maximum * ratio:.1f}",
                textAnchor="middle",
                fontName="Times-Roman",
                fontSize=7.2,
                fillColor=MID_GRAY,
            )
        )
    for index, (label, value) in enumerate(rows):
        y = top_y - index * row_gap
        drawing.add(
            String(4, y + 2, label, fontName="Times-Roman", fontSize=8.2, fillColor=BLACK)
        )
        width = max(1.0, min(plot_width, value / maximum * plot_width))
        drawing.add(
            Rect(
                plot_x,
                y - 2,
                width,
                11,
                fillColor=color if index else GOLD,
                strokeColor=None,
            )
        )
        drawing.add(
            String(
                min(plot_x + width + 5, 430),
                y,
                f"{value:.3f}" if maximum <= 1 else f"{value:.2f}",
                fontName="Courier-Bold",
                fontSize=7.5,
                fillColor=BLACK,
            )
        )
    return drawing


def table(data, widths, header=True, compact=False):
    wrapped = [
        [
            P(str(value), "table_header" if header and row_index == 0 else "table")
            for value in row
        ]
        for row_index, row in enumerate(data)
    ]
    result = Table(
        wrapped,
        colWidths=widths,
        repeatRows=1 if header else 0,
        hAlign="LEFT",
    )
    vertical_padding = 2.5 if compact else 4
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, RULE_GRAY),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), vertical_padding),
        ("BOTTOMPADDING", (0, 0), (-1, -1), vertical_padding),
        (
            "ROWBACKGROUNDS",
            (0, 1 if header else 0),
            (-1, -1),
            [colors.white, LIGHT_GRAY],
        ),
    ]
    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PALE_BLUE),
                ("TEXTCOLOR", (0, 0), (-1, 0), BLACK),
            ]
        )
    result.setStyle(TableStyle(commands))
    return result


def metric_mean(metric) -> float:
    return float(metric["mean"] if isinstance(metric, dict) else metric)


def build_story():
    run, summary, validation, manifest, quality = load_results()
    llm_full = load_llm_full_results()
    two_b_full = llm_full["qwen3.5:2b"]
    nine_b_full = llm_full["qwen3.5:9b"]
    classification = summary["classification"]
    active = summary["active_diagnosis"]
    retrieval = summary["retrieval"]
    robustness = summary["robustness"]["tfidf_logistic_regression"]
    ablations = summary["ablations"]
    checks = sum(validation["checks_performed"].values())
    eig_cost = active["expected_information_gain"]["average_cost"]
    adjusted_cost = active["cost_adjusted_expected_information_gain"]["average_cost"]
    eig_savings = (eig_cost - adjusted_cost) / eig_cost
    report_date = "Updated August 29, 2026"
    llm_conditions = nine_b_full["summary"]["conditions"]
    rag_llm = llm_conditions["rag_llm"]

    classifier_rows = [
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
    policy_cost_rows = sorted(
        [
            ("Cheapest first", active["cheapest_first"]["average_cost"]),
            ("Fixed order", active["fixed_order"]["average_cost"]),
            ("Rule based", active["rule_based"]["average_cost"]),
            ("Cost-adjusted EIG", adjusted_cost),
            ("Random", active["random"]["average_cost"]),
            ("EIG", eig_cost),
        ],
        key=lambda item: item[1],
    )

    story = [Spacer(1, 0.95 * inch)]
    story += [
        P("University of California, Irvine", "subtitle"),
        P("CS 175: Project in AI, Summer 10w 2026", "subtitle"),
        Spacer(1, 0.35 * inch),
        P("Updated Project Status Report", "title"),
        P(
            "<i>Cost-Aware Active Failure Diagnosis with<br/>"
            "Retrieval-Augmented Language Models</i>",
            "subtitle",
        ),
        Spacer(1, 0.55 * inch),
        P(
            "<b>Group 8</b><br/><br/>Bingxi Jiang<br/>UCI NetID: bingxij"
            "<br/><br/>Stella Jiang<br/>UCI NetID: yuxuj10",
            "meta",
        ),
        Spacer(1, 0.55 * inch),
        P(report_date, "meta"),
        Spacer(1, 0.18 * inch),
        P(f"Validated offline run: {run.name}", "meta"),
        P("Full four-fold LLM runs: qwen3.5:2b and qwen3.5:9b", "meta"),
        PageBreak(),
        P("1. Technical Summary", "h1"),
        P(
            "The offline pipeline is implemented end to end: leakage-controlled data, "
            "four scenario-group folds, four classifiers, scenario-deduplicated retrieval, "
            "six active policies, robustness and ablation experiments, saved traces, and "
            "independent validation. Frozen qwen3.5:2b and qwen3.5:9b models both "
            "completed four folds with and without training-only RAG. Qwen 9B + RAG "
            "is the strongest Always-RAG diagnostic method. The completed A0-A6 "
            "expansion adds controlled retrieval, grouped cross-fitted Selective RAG, "
            "and scenario-aware uncertainty estimates. C1-A adds a blinded automated "
            "relevance audit over 132 unique retrieval pairs. No LLM training or "
            "fine-tuning is required."
        ),
    ]

    headline_data = [
        ["Headline", "Validated result", "Interpretation"],
        [
            "Best offline baseline macro F1",
            f"{classification['rules']['macro_f1']['mean']:.3f}",
            "Rules lead by 0.007, but TF-IDF is much more stable across folds.",
        ],
        [
            "Retrieval MRR",
            f"{retrieval['mean_reciprocal_rank']:.3f}",
            "Supports RAG testing; label-based relevance remains an optimistic proxy.",
        ],
        [
            "Best calibrated active result",
            f"{active['rule_based']['final_accuracy']:.3f} at cost "
            f"{active['rule_based']['average_cost']:.2f}",
            "Rule-based, fixed-order, and cheapest-first tie on accuracy; rule-based has the lowest cost.",
        ],
        [
            "EIG pair cost reduction",
            f"{eig_savings:.1%}",
            "Cost-adjusted EIG is both cheaper and more accurate than EIG in the B0 run.",
        ],
        [
            "9B + RAG vs. TF-IDF accuracy",
            f"{rag_llm['fold_metrics']['accuracy']['mean']:.3f} vs. "
            f"{classification['tfidf_logistic_regression']['accuracy']['mean']:.3f}",
            "9B + RAG leads on every fold; correlated variants still limit inference.",
        ],
        [
            "9B Selective vs. Always RAG",
            "0.794 vs. 0.792 accuracy; 0.344 vs. 1.000 RAG rate",
            "Preserves measured accuracy while reducing retrieval use, harm, and latency.",
        ],
    ]
    story += [
        table(headline_data, [1.45 * inch, 1.35 * inch, 3.55 * inch]),
        Spacer(1, 8),
        P(
            "<b>Interpretation boundary.</b> These are synthetic results from 32 "
            "independent causal scenarios. The 384 generated rows are correlated variants, "
            "not 384 independent production incidents."
        ),
        pipeline_diagram(),
        P(
            "Figure 1. Implemented active-diagnosis loop. Outcomes stay private until the "
            "selected action is executed.",
            "caption",
        ),
        PageBreak(),
        P("2. Approach and Evaluation Design", "h1"),
        P("2.1 Incident environment and taxonomy", "h2"),
        P(
            "Diagnosis is a partially observed sequential decision process with one hidden "
            "root cause among eight frozen categories. Evidence includes logs, errors, HTTP "
            "status, configuration, resource measurements, service health, and prior "
            "observations. Every incident exposes the same ten action names and costs so "
            "action availability cannot reveal the label."
        ),
        P("2.2 Dataset, privacy boundary, and grouped folds", "h2"),
        P(
            "The dataset contains 32 manually authored causal scenarios, four per label. "
            "Each scenario generates twelve paired variants, producing 384 public incident "
            "states. Public evidence, labels, and future simulator outcomes are stored "
            "separately. Feature construction never receives labels, oracle outcomes, IDs, "
            "or perturbation tags."
        ),
        P(
            "Four stratified scenario-group folds each hold out one scenario from every "
            "label: 8 scenarios and 96 variants per test fold. The other 24 scenarios are "
            "available for training. Rotating the test fold evaluates every scenario once "
            "without allowing variants of one causal template to cross folds."
        ),
        P("2.3 Classification and retrieval", "h2"),
        P(
            "The suite compares majority class, manual rules, native TF-IDF with multinomial "
            "logistic regression, and TF-IDF nearest-neighbor classification. The primary "
            "metric is eight-label macro F1. Accuracy, scenario accuracy, top-three recall, "
            "Brier score, log loss, label support, predictions, and confusion matrices are "
            "also saved. Retrieval is fit on training scenarios only and returns at most one "
            "representative per scenario."
        ),
        P("2.4 Active diagnosis", "h2"),
        P(
            "All policies use the same initial states, maximum of four actions, maximum cost "
            "of eight, and stopping rule. B0 combines initial classifier probabilities with "
            "train-only action-outcome likelihoods. Bayesian smoothing and update strength "
            "are selected on validation transitions; held-out test labels are used only for "
            "final evaluation."
        ),
        P(
            "p_(t+1)(y) proportional to p_t(y) * P(o_t | a_t, y)^lambda<br/>"
            "C_(t+1) = C_t + cost(a_t)<br/>"
            "a* = argmax_a EIG(a | s_t) / cost(a)",
            "code",
        ),
        P("2.5 LLM and RAG implementation status", "h2"),
        P(
            "Instruction-only, RAG, and LLM action adapters use structured eight-label "
            "probabilities, per-incident evidence-ID constraints, prompt versioning, "
            "caching, and explicit error retention. Thinking is disabled, evidence is "
            "limited to three unique IDs, and generation is capped at 512 tokens. Both "
            "full LLM sessions completed 768 calls with zero prediction or provider "
            "errors. Qwen 9B + RAG exceeds TF-IDF on accuracy and macro F1."
        ),
        PageBreak(),
        P("3. Milestones and Validation", "h1"),
    ]

    milestone_data = [
        ["Week", "Target", "Status", "Evidence"],
        ["1", "Taxonomy, schema, costs, metrics", "Complete", "Frozen contracts and pilot scenarios"],
        ["2", "Dataset, generator, simulator, folds", "Complete", "32 scenarios; 384 incidents; four group folds"],
        ["3", "Classifiers and retrieval", "Complete", "Four baselines, predictions, retrieval metrics"],
        ["4", "Active diagnosis, LLM, and RAG paths", "Complete", "Six policies and verified local LLM/RAG adapters"],
        ["5", "Final experiments and communication", "Complete", "Offline and full 2B/9B results validated; presentation assets ready"],
        ["A0-A6", "Controlled retrieval, Selective RAG, statistics", "Complete", "Grouped gates, bootstrap intervals, tables, and figures"],
        ["C1-A", "Automated retrieval-relevance audit", "Complete", "132 blind pairs, two judges, agreement, and adjudication"],
        ["B0", "Calibrated sequential belief updater", "Complete", "Root cause isolated; six policies rerun and validated"],
    ]
    validation_data = [
        ["Validation measure", "Result"],
        ["Independent causal scenarios", str(quality["scenario_count"])],
        ["Generated incident rows", str(quality["incident_count"])],
        ["Automated tests", "64 / 64 passing"],
        ["Dataset-quality checks", f"{sum(quality['checks'].values())} / {len(quality['checks'])} passing"],
        ["Duplicate incident IDs / feature rows", "0 / 0"],
        ["Independent experiment checks", f"{checks:,}"],
        ["Experiment-validation failures", str(validation["failure_count"])],
    ]
    story += [
        table(milestone_data, [0.45 * inch, 2.0 * inch, 1.0 * inch, 3.0 * inch]),
        Spacer(1, 10),
        P("3.1 Reproducibility and readiness", "h2"),
        table(validation_data, [4.7 * inch, 1.75 * inch]),
        Spacer(1, 7),
        P(
            "The independent validator recomputed classifier, retrieval, robustness, "
            "ablation, active-policy, budget, confusion-matrix, trace-cost, and SVG results. "
            "The run is ready to share with caveats: validation establishes internal "
            "consistency and artifact integrity, not production generalization."
        ),
        P("3.2 Remaining research targets", "h2"),
        bullet("B1: compare rule-based, LLM-only, RAG-LLM, and hybrid action selection on the frozen B0 state."),
        bullet("Optionally calibrate C1-A with a small two-reviewer human subset."),
        bullet("Add independently authored scenarios or external evaluation before stronger generalization claims."),
        bullet("Optionally compare sentence-transformer retrieval after the core Selective RAG contribution."),
        PageBreak(),
        P("4. Offline Classification and Retrieval Results", "h1"),
        P(
            "Rules have the highest mean macro F1, but TF-IDF/logistic regression is "
            "numerically close and varies much less across folds. TF-IDF also has the "
            "strongest top-three recall, making it the more stable probabilistic baseline."
        ),
        horizontal_bar_chart(
            "Offline classifier macro F1",
            "Four-fold mean; each fold holds out one causal scenario per label",
            classifier_rows,
            0.7,
        ),
        P("Figure 2. Absolute bars use a zero baseline; exact mean values are labeled.", "caption"),
    ]
    classification_table = [["Model", "Macro F1", "F1 std", "Accuracy", "Top-3"]]
    names = [
        ("Manual rules", "rules"),
        ("TF-IDF + logistic regression", "tfidf_logistic_regression"),
        ("TF-IDF nearest neighbor", "tfidf_nearest_neighbor"),
        ("Majority", "majority"),
    ]
    for name, key in names:
        values = classification[key]
        classification_table.append(
            [
                name,
                f"{values['macro_f1']['mean']:.3f}",
                f"{values['macro_f1']['std']:.3f}",
                f"{values['accuracy']['mean']:.3f}",
                f"{values['top_3_recall']['mean']:.3f}",
            ]
        )
    retrieval_table = [
        ["Retrieval metric", "Result"],
        ["Precision@3", f"{retrieval['precision_at_k']:.3f}"],
        ["Recall@3", f"{retrieval['recall_at_k']:.3f}"],
        ["Mean reciprocal rank", f"{retrieval['mean_reciprocal_rank']:.3f}"],
    ]
    story += [
        table(classification_table, [2.3 * inch, 0.85 * inch, 0.75 * inch, 0.85 * inch, 0.75 * inch]),
        Spacer(1, 9),
        P("4.1 Retrieval", "h2"),
        table(retrieval_table, [4.7 * inch, 1.0 * inch]),
        Spacer(1, 6),
        P(
            "Retrieval relevance is defined as same root-cause label. This is reproducible "
            "but broader than expert incident-similarity judgments. Qwen 9B + RAG "
            "improves both top-one accuracy and top-three recall over instruction only."
        ),
        P("4.2 Qwen 9B + RAG leads the full model comparison", "h2"),
        P(
            "Every method is evaluated on the same 384 held-out incidents from 32 "
            "scenarios and twelve variants. Each LLM condition uses frozen weights, "
            "temperature zero, thinking disabled, and RAG k=3; no LLM training or "
            "fine-tuning is performed."
        ),
        table(
            [
                ["Method", "Accuracy +/- std", "Macro F1 +/- std", "Top-3", "Errors"],
                ["TF-IDF logistic", "0.630 +/- 0.071", "0.583 +/- 0.052", "0.893", "0 / 384"],
                ["Qwen 2B instruction", "0.401 +/- 0.056", "0.341 +/- 0.059", "0.771", "0 / 384"],
                ["Qwen 2B + RAG", "0.411 +/- 0.106", "0.375 +/- 0.088", "0.857", "0 / 384"],
                ["Qwen 9B instruction", "0.677 +/- 0.110", "0.638 +/- 0.124", "0.872", "0 / 384"],
                ["Qwen 9B + RAG", "0.792 +/- 0.134", "0.780 +/- 0.145", "0.945", "0 / 384"],
            ],
            [1.25 * inch, 1.55 * inch, 1.65 * inch, 0.7 * inch, 0.8 * inch],
            compact=True,
        ),
        Spacer(1, 3),
        KeepTogether(
            [
                table(
                    [
                        ["Fold", "TF-IDF acc.", "9B instruction", "9B + RAG"],
                        ["0", "0.688", "0.583", "0.698"],
                        ["1", "0.542", "0.552", "0.635"],
                        ["2", "0.688", "0.781", "0.979"],
                        ["3", "0.604", "0.792", "0.854"],
                    ],
                    [0.8 * inch, 1.45 * inch, 1.45 * inch, 1.2 * inch],
                    compact=True,
                )
            ]
        ),
        Spacer(1, 3),
        P(
            "Qwen 9B + RAG exceeds TF-IDF accuracy on every fold and adds 0.161 mean "
            "accuracy and 0.197 macro F1 overall. At incident level, 9B + RAG alone is "
            "correct on 99 cases versus 37 for TF-IDF alone. The gain is not universal: "
            "TF-IDF still wins seven of 32 causal scenarios, and 9B + RAG log loss "
            "(1.394) is slightly worse than TF-IDF (1.327), indicating residual "
            "overconfident errors."
        ),
        Spacer(1, 8),
        P("5. Active-Diagnosis Results", "h1"),
        P(
            "The active results aggregate 32 clean held-out episodes across four folds. "
            f"Rule-based reaches {active['rule_based']['final_accuracy']:.3f} final accuracy "
            f"at {active['rule_based']['average_cost']:.2f} average cost. Fixed-order and "
            "cheapest-first reach the same final accuracy. Every calibrated policy improves "
            "over the shared 0.688 initial accuracy."
        ),
        horizontal_bar_chart(
            "Average diagnostic cost by policy",
            "Shared four-action and eight-cost budget; lower is better",
            policy_cost_rows,
            8.0,
            color=BLUE,
        ),
        P("Figure 3. Average accumulated cost; final accuracy appears in Table 4.", "caption"),
    ]
    active_table = [["Policy", "Initial acc.", "Final acc.", "Actions", "Cost", "Corrected"]]
    policy_names = [
        ("Cheapest first", "cheapest_first"),
        ("Fixed order", "fixed_order"),
        ("Cost-adjusted EIG", "cost_adjusted_expected_information_gain"),
        ("Random", "random"),
        ("EIG", "expected_information_gain"),
        ("Rule based", "rule_based"),
    ]
    for name, key in policy_names:
        values = active[key]
        active_table.append(
            [
                name,
                f"{values['initial_accuracy']:.3f}",
                f"{values['final_accuracy']:.3f}",
                f"{values['average_actions']:.2f}",
                f"{values['average_cost']:.2f}",
                f"{values['corrected_after_evidence_rate']:.3f}",
            ]
        )
    story += [
        table(
            active_table,
            [1.55 * inch, 0.78 * inch, 0.78 * inch, 0.65 * inch, 0.6 * inch, 0.85 * inch],
        ),
        Spacer(1, 7),
        P(
            "<b>B0 updater audit.</b> The legacy updater diluted initial TF-IDF evidence and "
            "evaluated multi-observation states outside its training distribution. The "
            "validation-calibrated Bayesian replacement gives positive average entropy "
            "reduction for all six policies (+0.628 to +0.983). Paired accuracy gains are "
            "statistically resolved for fixed-order and rule-based, but not every policy."
        ),
        PageBreak(),
        P("6. Robustness, Ablations, and Limitations", "h1"),
        P("6.1 Robustness", "h2"),
        P(
            "For TF-IDF/logistic regression, numeric jitter does not reduce macro F1, while "
            "missing or reworded evidence causes the clearest failures. The model is more "
            "sensitive to evidence removal and wording than to small numeric changes."
        ),
    ]
    robustness_data = [
        ["Condition", "Macro F1", "Accuracy"],
        ["Numeric jitter", f"{metric_mean(robustness['numeric_jitter']['macro_f1']):.3f}", f"{metric_mean(robustness['numeric_jitter']['accuracy']):.3f}"],
        ["Clean", f"{metric_mean(robustness['clean']['macro_f1']):.3f}", f"{metric_mean(robustness['clean']['accuracy']):.3f}"],
        ["Paraphrase + noise", f"{metric_mean(robustness['paraphrase_noise']['macro_f1']):.3f}", f"{metric_mean(robustness['paraphrase_noise']['accuracy']):.3f}"],
        ["Paraphrase", f"{metric_mean(robustness['paraphrase']['macro_f1']):.3f}", f"{metric_mean(robustness['paraphrase']['accuracy']):.3f}"],
        ["Combined stress", f"{metric_mean(robustness['combined_stress']['macro_f1']):.3f}", f"{metric_mean(robustness['combined_stress']['accuracy']):.3f}"],
        ["Multiple missing", f"{metric_mean(robustness['multiple_missing']['macro_f1']):.3f}", f"{metric_mean(robustness['multiple_missing']['accuracy']):.3f}"],
    ]
    ablation_data = [
        ["Feature configuration", "Macro F1", "F1 std", "Accuracy"],
        ["Truncated to 500 chars", f"{ablations['tfidf_truncated_500_chars']['macro_f1']['mean']:.3f}", f"{ablations['tfidf_truncated_500_chars']['macro_f1']['std']:.3f}", f"{ablations['tfidf_truncated_500_chars']['accuracy']['mean']:.3f}"],
        ["Full TF-IDF model", f"{classification['tfidf_logistic_regression']['macro_f1']['mean']:.3f}", f"{classification['tfidf_logistic_regression']['macro_f1']['std']:.3f}", f"{classification['tfidf_logistic_regression']['accuracy']['mean']:.3f}"],
        ["Text only", f"{ablations['tfidf_text_only']['macro_f1']['mean']:.3f}", f"{ablations['tfidf_text_only']['macro_f1']['std']:.3f}", f"{ablations['tfidf_text_only']['accuracy']['mean']:.3f}"],
        ["Structured only", f"{ablations['tfidf_structured_only']['macro_f1']['mean']:.3f}", f"{ablations['tfidf_structured_only']['macro_f1']['std']:.3f}", f"{ablations['tfidf_structured_only']['accuracy']['mean']:.3f}"],
    ]
    story += [
        table(robustness_data, [3.7 * inch, 1.1 * inch, 1.1 * inch]),
        Spacer(1, 9),
        P("6.2 Feature ablations", "h2"),
        table(ablation_data, [2.85 * inch, 1.0 * inch, 0.9 * inch, 0.9 * inch]),
        Spacer(1, 7),
        P(
            "Truncation is effectively tied with the full model. Structured-only features "
            "lose substantial performance; text carries the main signal, while structured "
            "evidence still improves on text alone."
        ),
        P("6.3 Controlled retrieval and Selective RAG", "h2"),
        P(
            "The A0-A6 expansion separates retrieval quality from model use of context. "
            "On 32 clean scenarios, Gold-only retrieval raises 2B accuracy from 0.438 "
            "to 0.688 and 9B accuracy from 0.719 to 0.906. Mixing a hard distractor "
            "reduces 2B accuracy to 0.281, showing that retrieved evidence can harm a "
            "smaller model even when a relevant demonstration is present."
        ),
        table(
            [
                ["Model and policy", "Accuracy", "Macro F1", "RAG rate", "Harmed", "Latency"],
                ["2B Always RAG", "0.411", "0.405", "1.000", "45", "2.066s"],
                ["2B Confidence gate", "0.456", "0.426", "0.284", "3", "1.328s"],
                ["9B Always RAG", "0.792", "0.792", "1.000", "14", "4.050s"],
                ["9B Learned gate", "0.794", "0.796", "0.344", "6", "2.703s"],
            ],
            [1.75 * inch, 0.75 * inch, 0.75 * inch, 0.7 * inch, 0.6 * inch, 0.75 * inch],
        ),
        Spacer(1, 7),
        P(
            "Grouped four-fold cross-fitting keeps every variant of a causal scenario on "
            "one side of the gate-fitting boundary. Scenario bootstrap supports the 9B "
            "Learned gate over Never RAG (+0.117, 95% CI [+0.029, +0.219]). Its difference "
            "from Always RAG is +0.003 with 95% CI [-0.021, +0.023], so the defensible "
            "claim is accuracy preservation with fewer calls, harmful switches, and lower "
            "latency - not significantly higher 9B accuracy."
        ),
        P("6.4 Automated retrieval-relevance audit", "h2"),
        P(
            "C1-A covers all 132 unique pairs appearing in Natural Top-3, Gold-only, "
            "and hard-only contexts for the 32 clean scenarios. Two isolated LLM judges "
            "use different rubrics and sample orders without access to true labels, "
            "similarity, selection reason, model outcomes, or each other's outputs. Raw "
            "agreement is 0.780 and quadratic weighted Cohen's kappa is 0.832; a third "
            "isolated pass resolves 29 disagreements."
        ),
        table(
            [
                ["Condition", "Pairs", "Useful rate", "Misleading rate"],
                ["Gold-only", "64", "1.000", "0.000"],
                ["Natural Top-3", "96", "0.438", "0.229"],
                ["Hard-only", "64", "0.000", "0.375"],
            ],
            [2.2 * inch, 0.8 * inch, 1.1 * inch, 1.25 * inch],
        ),
        Spacer(1, 7),
        P(
            "The 9B learned gate invokes RAG on 0.071 of clean queries containing a "
            "judged misleading Natural Top-3 example versus 0.444 when no example is "
            "judged misleading. This is post-hoc descriptive alignment: the gate was not "
            "trained on C1-A labels. C1-A is an automated diagnostic audit, not a human "
            "relevance study."
        ),
        P("6.5 Limitations and uncertainty", "h2"),
        bullet("Only 32 causal scenarios are independent; four scenarios per label produce wide fold uncertainty."),
        bullet("Synthetic language and deterministic outcomes are easier than production incidents."),
        bullet("Label-based retrieval relevance may overstate practical incident similarity."),
        bullet(
            "The full 9B run covers 32 scenarios, but variants are correlated and seven "
            "scenarios still favor TF-IDF; sentence-transformer results remain unmeasured."
        ),
        bullet("The calibrated updater assumes stable train-derived outcome likelihoods; ambiguous or contradictory observations remain untested."),
        PageBreak(),
        P("7. Recommended Next Steps and Further Questions", "h1"),
        P("7.1 Recommended next steps", "h2"),
        bullet("Compare rule-based, LLM-only, RAG-LLM, and hybrid action selection on the frozen B0 state."),
        bullet("Optionally calibrate C1-A with a small independently labeled human subset."),
        bullet("Add more independent scenarios or an external evaluation set before strong generalization claims."),
        bullet("Keep recording model, prompt, parse failures, latency, and cache status."),
        P("7.2 Further questions", "h2"),
        bullet("Which scenario and perturbation groups explain the remaining 9B errors?"),
        bullet("Does EIG-per-cost remain competitive when outcomes can be inconclusive?"),
        bullet("Which confusion pairs persist after adding independent scenarios?"),
        bullet("Can LLM or hybrid policies improve decisions without erasing B0's calibration and cost gains?"),
        PageBreak(),
        P("8. Resources Used and Research Background", "h1"),
        P("8.1 Implementation and experiment infrastructure", "h2"),
        P(
            "Python 3.10 or later and the Python standard library implement data contracts, "
            "deterministic generation, native TF-IDF models, retrieval, simulation, "
            "policies, metrics, persistence, and experiment orchestration. Pytest runs the "
            "64 automated tests; ReportLab generates this PDF; Git and GitHub preserve "
            "version history and collaboration."
        ),
        P(
            "Ollama provides local inference for the frozen qwen3.5:2b and qwen3.5:9b "
            "model tags. Neither model is trained or fine-tuned. Saved artifacts record "
            "model and prompt identifiers, settings, latency, cache state, and errors. "
            "Sentence-transformers remains optional and has no formal measured result."
        ),
        P(
            "Official documentation: Python (docs.python.org/3/); pytest "
            "(docs.pytest.org); ReportLab User Guide (reportlab.com/docs/); Ollama Qwen3.5 "
            "registry (ollama.com/library/qwen3.5/tags); and Qwen3.5 "
            "(github.com/QwenLM/Qwen3.5).",
            "small",
        ),
        P("8.2 Research background", "h2"),
        P(
            "These works provide conceptual background; the project does not claim to "
            "reproduce their models or datasets."
        ),
        bullet("Lewis et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 33, 2020."),
        bullet("Heckerman, Breese, and Rommelse. Decision-Theoretic Troubleshooting. Communications of the ACM 38(3):49-57, 1995."),
        bullet("Geifman and El-Yaniv. Selective Classification for Deep Neural Networks. NeurIPS 30, 2017."),
        bullet("Shi et al. Large Language Models Can Be Easily Distracted by Irrelevant Context. ICML, PMLR 202:31210-31227, 2023."),
        bullet("Yoran et al. Making Retrieval-Augmented Language Models Robust to Irrelevant Context. arXiv:2310.01558, 2023."),
        P("8.3 Development assistance and evidence provenance", "h2"),
        P(
            "OpenAI Codex assisted with basic components, tests, validation, and report "
            "generation. The "
            "team independently developed the architecture, research questions, diagnostic "
            "taxonomy, scenario catalog, causal data design, evaluation rules, and primary "
            "project logic."
        ),
        P(
            f"Evidence sources: validated run {run.name}; dataset-quality audit; row-level "
            "predictions and traces; independent validation report; the canonical offline "
            f"HTML report; full LLM sessions {two_b_full['run'].name} and "
            f"{nine_b_full['run'].name}; the cross-model comparison report; and the "
            "controlled-retrieval, Selective RAG, and scenario-bootstrap artifacts under "
            "output/research/, including the C1-A blind judgments, adjudication, and "
            "B0 updater audit.",
            "small",
        ),
    ]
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
        title="CS 175 Project Progress Report - Group 8",
        author="Bingxi Jiang and Stella Jiang",
        subject="Cost-Aware Active Failure Diagnosis with Retrieval-Augmented Language Models",
    )
    doc.build(build_story(), onFirstPage=title_page, onLaterPages=header_footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
