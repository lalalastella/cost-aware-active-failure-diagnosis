"""Build the CS 175 Project Progress Report PDF from verified project facts."""

from __future__ import annotations

from pathlib import Path

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "output" / "pdf" / "Project_Progress_Report_Group8.pdf"

BLACK = colors.HexColor("#111111")
DARK_GRAY = colors.HexColor("#333333")
MID_GRAY = colors.HexColor("#666666")
RULE_GRAY = colors.HexColor("#999999")
LIGHT_GRAY = colors.HexColor("#F2F2F2")


def styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title", parent=base["Title"], fontName="Times-Bold",
            fontSize=19, leading=24, textColor=BLACK, alignment=TA_CENTER,
            spaceAfter=16,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle", parent=base["Normal"], fontName="Times-Roman",
            fontSize=12, leading=16, textColor=BLACK, alignment=TA_CENTER,
            spaceAfter=12,
        ),
        "meta": ParagraphStyle(
            "Meta", parent=base["Normal"], fontName="Times-Roman",
            fontSize=11, leading=17, alignment=TA_CENTER, textColor=BLACK,
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="Times-Bold",
            fontSize=13, leading=16, textColor=BLACK, spaceBefore=11,
            spaceAfter=6, keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Times-Bold",
            fontSize=11, leading=14, textColor=DARK_GRAY, spaceBefore=8,
            spaceAfter=5, keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["BodyText"], fontName="Times-Roman",
            fontSize=10.25, leading=14, alignment=TA_LEFT, spaceAfter=7,
        ),
        "bullet": ParagraphStyle(
            "Bullet", parent=base["BodyText"], fontName="Times-Roman",
            fontSize=10.1, leading=13.5, leftIndent=16, firstLineIndent=-8,
            bulletIndent=4, spaceAfter=3,
        ),
        "code": ParagraphStyle(
            "Code", parent=base["Code"], fontName="Courier", fontSize=8.2,
            leading=11, leftIndent=18, rightIndent=18, borderColor=RULE_GRAY,
            borderWidth=0.4, borderPadding=7, backColor=LIGHT_GRAY, spaceAfter=8,
        ),
        "caption": ParagraphStyle(
            "Caption", parent=base["Normal"], fontName="Times-Italic",
            fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=MID_GRAY,
            spaceAfter=7,
        ),
        "small": ParagraphStyle(
            "Small", parent=base["Normal"], fontName="Times-Roman", fontSize=9, leading=11.5,
        ),
        "table": ParagraphStyle(
            "Table", parent=base["Normal"], fontName="Times-Roman",
            fontSize=8.3, leading=10.2, textColor=BLACK,
        ),
        "table_header": ParagraphStyle(
            "TableHeader", parent=base["Normal"], fontName="Times-Bold",
            fontSize=8.3, leading=10.2, textColor=BLACK,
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
    canvas.line(doc.leftMargin, height - 0.48 * inch, width - doc.rightMargin, height - 0.48 * inch)
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(MID_GRAY)
    canvas.drawString(doc.leftMargin, height - 0.37 * inch, "CS 175 Project Progress Report - Group 8")
    canvas.drawRightString(width - doc.rightMargin, 0.43 * inch, f"Page {doc.page}")
    canvas.restoreState()


def title_page(canvas, doc):
    """Leave the formal title page free of running headers and page numbers."""
    return None


def pipeline_diagram() -> Drawing:
    drawing = Drawing(455, 102)
    labels = ["Incident\nevidence", "Root-cause\nmodel", "Action\npolicy", "Simulator\nobservation"]
    x_positions = [4, 120, 236, 352]
    for index, (label, x) in enumerate(zip(labels, x_positions)):
        fill = colors.white if index < 3 else LIGHT_GRAY
        drawing.add(Rect(x, 35, 96, 42, fillColor=fill, strokeColor=BLACK, strokeWidth=0.8))
        lines = label.split("\n")
        drawing.add(String(x + 48, 59, lines[0], textAnchor="middle", fontName="Times-Bold", fontSize=8.4, fillColor=BLACK))
        drawing.add(String(x + 48, 46, lines[1], textAnchor="middle", fontName="Times-Roman", fontSize=8.1, fillColor=BLACK))
        if index < 3:
            drawing.add(Line(x + 96, 56, x + 114, 56, strokeColor=BLACK, strokeWidth=1))
            drawing.add(Line(x + 110, 60, x + 114, 56, strokeColor=BLACK, strokeWidth=1))
            drawing.add(Line(x + 110, 52, x + 114, 56, strokeColor=BLACK, strokeWidth=1))
    drawing.add(Line(400, 35, 400, 16, strokeColor=DARK_GRAY, strokeWidth=0.9))
    drawing.add(Line(400, 16, 52, 16, strokeColor=DARK_GRAY, strokeWidth=0.9))
    drawing.add(Line(52, 16, 52, 35, strokeColor=DARK_GRAY, strokeWidth=0.9))
    drawing.add(String(226, 4, "append observation and update belief/cost", textAnchor="middle", fontName="Times-Italic", fontSize=7.4, fillColor=DARK_GRAY))
    return drawing


def table(data, widths, header=True):
    wrapped = [
        [P(str(value), "table_header" if header and row_index == 0 else "table") for value in row]
        for row_index, row in enumerate(data)
    ]
    t = Table(wrapped, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("LEADING", (0, 0), (-1, -1), 10.5),
        ("GRID", (0, 0), (-1, -1), 0.4, RULE_GRAY),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, LIGHT_GRAY]),
    ]
    if header:
        commands.extend([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9D9D9")),
            ("TEXTCOLOR", (0, 0), (-1, 0), BLACK),
            ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ])
    t.setStyle(TableStyle(commands))
    return t


def build_story():
    story = [Spacer(1, 1.05 * inch)]
    story += [
        P("University of California, Irvine", "subtitle"),
        P("CS 175: Project in AI, Summer 10w 2026", "subtitle"),
        Spacer(1, 0.40 * inch),
        P("Project Progress Report", "title"),
        P("<i>Cost-Aware Active Failure Diagnosis with<br/>Retrieval-Augmented Language Models</i>", "subtitle"),
        Spacer(1, 0.65 * inch),
        P("<b>Group 8</b><br/><br/>Bingxi Jiang<br/>UCI NetID: bingxij<br/><br/>Stella Jiang<br/>UCI NetID: yuxuj10", "meta"),
        Spacer(1, 0.85 * inch),
        P("August 11, 2026", "meta"),
        PageBreak(),
        P("1. Project Summary", "h1"),
        P("This project develops a decision-support system for diagnosing failures in software services and APIs when the available evidence is incomplete, noisy, or misleading. Given logs, error messages, HTTP status codes, configuration, resource measurements, service-health summaries, and previously executed tests, the final system will rank eight possible root-cause categories, retrieve similar historical incidents, cite supporting evidence, and recommend the next diagnostic action. A deterministic simulator returns the outcome of the selected action so the system can update its diagnosis. The main research goal is to determine whether retrieval-augmented language models improve classification and whether cost-aware action selection can reach accurate diagnoses using fewer or less expensive tests. The current proof-of-concept implements the complete synthetic incident environment, dataset pipeline, leakage-safe split, and sequential diagnostic simulator. Classification, retrieval, and action-selection experiments are the next milestone."),
        pipeline_diagram(),
        P("Figure 1. Planned end-to-end active diagnosis loop. The current prototype implements the incident environment and simulator.", "caption"),
        P("2. Approach/Algorithm", "h1"),
        P("2.1 Incident environment and taxonomy", "h2"),
        P("We model diagnosis as a partially observed sequential decision process with a hidden root cause. The root-cause variable belongs to eight frozen categories: authentication/authorization, configuration error, network communication, external dependency failure, resource exhaustion, timeout/performance degradation, inconsistent system state, and data/schema mismatch. An incident state contains natural-language evidence, structured measurements, available diagnostic actions, prior observations, and accumulated cost. Each action has a normalized integer cost from 1 to 5 and a scenario-defined observation. The current catalog has 32 manually designed base scenarios, four for each category, and exactly four actions per scenario."),
        P("2.2 Dataset generation and leakage control", "h2"),
        P("For each base scenario, the generator creates 12 variants while preserving the hidden causal structure. A seeded pseudo-random process changes log wording, continuous numeric values, evidence order, optional missing fields, and irrelevant warnings. It does not perturb categorical values such as HTTP status codes. Each generated incident receives a stable identifier. With seed 175, the process produces 384 unique incidents, including 48 examples for each root-cause category."),
        P("All variants derived from the same base scenario are assigned to one split. Let <i>g(i)</i> denote the base-scenario ID for incident <i>i</i>, and let the three <i>S</i> sets contain disjoint scenario IDs:", "body"),
        P("g(i) in S_k  =&gt;  i belongs only to split k<br/>S_train, S_validation, and S_test are pairwise disjoint", "code"),
        P("The closest integer allocation to 70/15/15 for 32 indivisible scenarios is 22/5/5, yielding 264 training, 60 validation, and 60 test incidents. Group-level splitting prevents paraphrased variants of the same causal template from appearing in both training and evaluation data."),
        P("2.3 Diagnostic simulator", "h2"),
        P("At step <i>t</i>, the state contains the initial evidence, returned observations, available actions, action count, and accumulated cost. If policy <i>pi</i> selects action <i>a_t</i>, the simulator returns the scenario-defined observation and applies:"),
        P("s_(t+1) = append(s_t, O(a_t))<br/>n_(t+1) = n_t + 1<br/>C_(t+1) = C_t + cost(a_t)", "code"),
        P("An action cannot be executed twice. This common environment will allow random, fixed-order, cheapest-first, rule-based, information-gain, direct-LLM, and retrieval-augmented policies to be compared under identical evidence and budgets."),
        P("2.4 Planned diagnosis and action selection", "h2"),
        P("The classification stage will establish majority-class, rule-based, TF-IDF/Logistic Regression, and embedding nearest-neighbor baselines before comparing an instruction-only LLM with a retrieval-augmented LLM. The retriever will index training incidents only. All approaches will return scores over the same eight labels."),
        P("For belief distribution p_t(y), uncertainty is H(Y|s_t) = -sum_y p_t(y) log p_t(y). For action a, expected information gain is the current entropy minus expected posterior entropy. The cost-aware policy selects:", "body"),
        P("a* = argmax_a  EIG(a | s_t) / cost(a)", "code"),
        P("These classifiers and policies are designed but not yet implemented; this report does not claim classification or active-policy accuracy."),
        P("2.5 Changes from the proposal", "h2"),
        P("We fixed the original 32-40 scenario range at 32 and generated 12 variants per scenario, producing 384 incidents. This narrower target preserves category balance and leaves time for evaluation. We also formalized the 1-5 cost scale, added schema validation, made generation byte-reproducible, and documented that five-scenario held-out splits cannot each contain all eight labels."),
        P("3. Schedule/Milestones, Remaining Goals and Challenges", "h1"),
    ]

    milestone_data = [
        ["Milestone", "Planned target", "Status", "Evidence"],
        ["Week 1", "Taxonomy, schema, costs, metrics, pilots", "Complete", "Specification, typed models, 8 pilots"],
        ["Week 2", "Scenarios, generator, simulator, safe split", "Complete", "32 scenarios, 384 incidents, 22/5/5 split"],
        ["Week 3", "Four traditional baselines", "Next", "Dataset and interfaces ready"],
        ["Week 4", "LLM, RAG, information gain, LLM policies", "Pending", "Algorithms specified"],
        ["Week 5", "Experiments, analysis, demo, final materials", "Pending", "Evaluation design documented"],
    ]
    story += [
        table(milestone_data, [0.75 * inch, 2.15 * inch, 0.7 * inch, 2.9 * inch]),
        Spacer(1, 7),
        P("The current implementation includes typed schemas, scenario loading, seeded generation, dataset export, validation, and the sequential simulator. Fifteen automated tests pass. An independent acceptance audit executed all 128 catalog actions and verified observations, counts, and cumulative costs. Seed 175 regenerates byte-identical files."),
        KeepTogether([
            P("3.2 Remaining development targets", "h2"),
            bullet("Implement a shared incident-to-text representation and evaluation interface."),
            bullet("Build majority, rule-based, TF-IDF/Logistic Regression, and embedding nearest-neighbor baselines."),
            bullet("Establish classification and retrieval results before adding LLM components."),
            bullet("Add validated structured LLM diagnosis, RAG, and seven active-diagnosis policies."),
            bullet("Run robustness tests, ablations, diagnostic traces, error analysis, and the interactive demo."),
        ]),
        P("3.3 Current limitations and anticipated challenges", "h2"),
        P("The current prototype executes incidents but does not yet infer their root causes. It demonstrates the environment and sequential interaction loop rather than the complete decision-support system. The immediate schedule risk is integrating LLMs before trustworthy baselines exist. We will keep one prediction format and finish the simplest baselines first."),
        P("Grouped evaluation is another challenge. With four base scenarios per label, a near-70/15/15 group split cannot place every label in each held-out split. We will report label support, use an explicit eight-label ordering, and preserve the no-leakage rule. If time permits, we will add scenarios rather than split variants across sets."),
        P("Finally, retrieval may encourage label copying and LLM outputs may be prompt-sensitive. Retrieval will search training data only and exclude same-scenario variants. Responses will be schema validated, and parse failures, unsupported explanations, and failures to update after evidence will be reported. Model and prompt versions will be saved with every run."),
        P("4. Evaluation Plan", "h1"),
        P("4.1 Current prototype validation", "h2"),
        P("The current quantitative evaluation establishes that the environment is reliable. The dataset contains 384 unique incidents and 32 unique base scenarios. All eight categories have 48 incidents. The 264/60/60 split has zero base-scenario overlap. Every action has one outcome, costs are valid, and visible logs do not contain the exact ground-truth label."),
    ]
    validation_data = [
        ["Validation measure", "Result"],
        ["Generated incidents", "384"],
        ["Base scenarios", "32"],
        ["Incidents per root-cause label", "48"],
        ["Train / validation / test", "264 / 60 / 60"],
        ["Duplicate incident IDs", "0"],
        ["Base-scenario split overlap", "0"],
        ["Automated tests", "15 / 15 passing"],
        ["Catalog actions in acceptance audit", "128 / 128 passing"],
    ]
    story += [
        KeepTogether([table(validation_data, [4.75 * inch, 1.75 * inch])]),
        Spacer(1, 6),
        P("These measurements validate the data and simulator, not diagnostic accuracy. They demonstrate that the current proof-of-concept is reproducible and ready for model comparisons."),
        P("4.2 Quantitative model evaluation", "h2"),
        P("Root-cause classification will use macro F1 as the primary metric, followed by accuracy, macro precision/recall, top-3 recall, and an explicitly ordered confusion matrix. All methods will train on the same training scenarios; validation will guide configuration; test will be used only after configurations are fixed. Every result will report label support and sample size, and saved per-incident predictions will permit metric recomputation."),
        P("Retrieval will use Precision@K, Recall@K, and Mean Reciprocal Rank over a training-only index. Active diagnosis will use final accuracy, average action count, accumulated cost, and solved-within-budget rates. Policies will receive identical initial states, action sets, budgets, and stopping rules."),
        P("4.3 Robustness, ablations, and qualitative analysis", "h2"),
        P("Robustness experiments will compare clean incidents with missing evidence, irrelevant warnings, numeric noise, and unfamiliar paraphrases. Ablations compare retrieval/no retrieval, structured/text-only, full/truncated evidence, and cost-aware/cost-agnostic action selection. The proposed 5-10 point macro-F1 gain for RAG and 15-25% cost reduction remain hypotheses until measured."),
        P("Qualitative evaluation will present complete traces for expired-token, dependency-health, and memory-pressure cases. Each trace will show evidence, probabilities, retrieved cases, selected action, returned observation, entropy change, and accumulated cost. Failure analysis will cover related-label confusion, unsupported explanations, failure to update, and low-information actions."),
        P("5. Resources Used", "h1"),
        P("The implementation currently uses Python 3.10 or later. Standard-library resources include <font name='Courier'>dataclasses</font> and <font name='Courier'>enum</font> for data contracts, <font name='Courier'>json</font> and <font name='Courier'>pathlib</font> for artifacts, <font name='Courier'>random</font> for seeded generation, <font name='Courier'>copy</font> and <font name='Courier'>re</font> for controlled variation, <font name='Courier'>collections</font> for summaries, and <font name='Courier'>unittest</font> for tests. Git and GitHub provide version control and collaboration. OpenAI Codex was used only to assist with generating code for basic project components and foundational functionality. The team independently developed the core system architecture, algorithmic design, diagnostic logic, scenario and data design, and the project's primary implementation logic. The proposal, course instructions, and manually authored scenario catalog supply the domain requirements. As of this report, the team has not identified additional external tutorials, third-party source code, or other crucial resources used in the current implementation."),
        P("The next phase plans to use scikit-learn for TF-IDF, Logistic Regression, metrics, and confusion matrices; a sentence-embedding model for retrieval; and an LLM API or local instruction model for diagnosis and action selection. Exact package versions, model identifiers, documentation, and external examples will be recorded after those components are implemented."),
    ]
    return story


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=letter,
        rightMargin=0.85 * inch, leftMargin=0.85 * inch,
        topMargin=0.78 * inch, bottomMargin=0.78 * inch,
        title="CS 175 Project Progress Report - Group 8",
        author="Bingxi Jiang and Stella Jiang",
        subject="Cost-Aware Active Failure Diagnosis with Retrieval-Augmented Language Models",
    )
    doc.build(build_story(), onFirstPage=title_page, onLaterPages=header_footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
