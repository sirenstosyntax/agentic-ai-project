from pathlib import Path
import json
import textwrap

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = PROJECT_DIR / "figures"

OUTPUT_PATH = PROJECT_DIR / "Agentic_AI_System_Design_Report.pdf"

SUMMARY_PATH = RESULTS_DIR / "agent_evaluation_summary.json"
METRICS_PATH = RESULTS_DIR / "agent_evaluation_metrics.csv"
PATIENTS_PATH = DATA_DIR / "synthetic_patients.csv"
ENCOUNTERS_PATH = DATA_DIR / "synthetic_encounters.csv"
RESOURCES_PATH = DATA_DIR / "community_resources.csv"

ACADEMIC_DISCLAIMER = (
    "Fully synthetic academic prototype; not for clinical, legal, eligibility, "
    "dispatch, or operational decision-making. All outputs require authorized "
    "human review."
)

NAVY = colors.HexColor("#17324D")
BLUE = colors.HexColor("#2F6690")
TEAL = colors.HexColor("#2A9D8F")
LIGHT_TEAL = colors.HexColor("#DDF3EF")
ORANGE = colors.HexColor("#E9A23B")
RED = colors.HexColor("#C94C4C")
LIGHT_BLUE = colors.HexColor("#EAF2F8")
LIGHT_GRAY = colors.HexColor("#F2F4F5")
MID_GRAY = colors.HexColor("#68737D")
DARK = colors.HexColor("#222222")
WHITE = colors.white


def require_file(path):
    if not path.exists():
        raise FileNotFoundError(f"Required project file not found: {path}")


def load_project_data():
    required = [
        SUMMARY_PATH,
        METRICS_PATH,
        PATIENTS_PATH,
        ENCOUNTERS_PATH,
        RESOURCES_PATH,
    ]

    for path in required:
        require_file(path)

    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    metrics = pd.read_csv(METRICS_PATH)
    patients = pd.read_csv(PATIENTS_PATH)
    encounters = pd.read_csv(ENCOUNTERS_PATH)
    resources = pd.read_csv(RESOURCES_PATH)

    return summary, metrics, patients, encounters, resources


def make_architecture_figure():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output = FIGURES_DIR / "agent_architecture.png"

    figure, axis = plt.subplots(figsize=(11, 6.4))
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 8)
    axis.axis("off")

    def add_box(x, y, width, height, text, facecolor, edgecolor="#17324D"):
        box = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.05,rounding_size=0.12",
            linewidth=1.8,
            edgecolor=edgecolor,
            facecolor=facecolor,
        )
        axis.add_patch(box)
        axis.text(
            x + width / 2,
            y + height / 2,
            text,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            wrap=True,
        )

    def arrow(x1, y1, x2, y2):
        axis.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={
                "arrowstyle": "-|>",
                "linewidth": 1.7,
                "color": "#2F6690",
            },
        )

    add_box(
        4.1,
        6.45,
        3.8,
        0.9,
        "Authorized Human Reviewer",
        "#DDF3EF",
    )
    add_box(
        4.1,
        4.65,
        3.8,
        1.05,
        "Familiar Faces Agent\nReasoning + Limited Case Memory",
        "#EAF2F8",
    )
    add_box(
        0.3,
        2.45,
        3.2,
        1.0,
        "Patient Profile Tool",
        "#F7E8C8",
    )
    add_box(
        4.4,
        2.45,
        3.2,
        1.0,
        "Encounter History Tool",
        "#F7E8C8",
    )
    add_box(
        8.5,
        2.45,
        3.2,
        1.0,
        "Community Resource Tool",
        "#F7E8C8",
    )
    add_box(
        2.0,
        0.55,
        3.4,
        0.95,
        "Structured Recommendation",
        "#E7F4E4",
    )
    add_box(
        6.6,
        0.55,
        3.4,
        0.95,
        "Deterministic Safeguards",
        "#F8DDDD",
    )

    arrow(6.0, 6.45, 6.0, 5.72)
    arrow(5.2, 4.65, 2.2, 3.47)
    arrow(6.0, 4.65, 6.0, 3.47)
    arrow(6.8, 4.65, 10.1, 3.47)
    arrow(4.9, 4.65, 3.9, 1.52)
    arrow(7.1, 4.65, 8.0, 1.52)
    arrow(6.6, 1.02, 5.45, 1.02)
    arrow(3.0, 1.52, 5.1, 6.43)

    axis.text(
        6,
        7.75,
        "Agentic Workflow Architecture",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="#17324D",
    )

    axis.text(
        6,
        0.08,
        "All records and resources are fully synthetic; no external action is permitted.",
        ha="center",
        fontsize=9,
        color="#68737D",
    )

    figure.tight_layout()
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)

    return output


def make_evaluation_figure(metrics):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output = FIGURES_DIR / "agent_evaluation_checks.png"

    frame = metrics.copy()
    frame["checks_failed"] = (
        frame["total_checks"] - frame["passed_checks"]
    )

    figure, axis = plt.subplots(figsize=(10, 5.8))

    axis.barh(
        frame["case_name"],
        frame["passed_checks"],
        color="#2A9D8F",
        label="Passed checks",
    )
    axis.barh(
        frame["case_name"],
        frame["checks_failed"],
        left=frame["passed_checks"],
        color="#C94C4C",
        label="Failed checks",
    )

    axis.set_title(
        "Automated Evaluation Checks by Synthetic Case",
        fontsize=15,
        fontweight="bold",
        color="#17324D",
        pad=14,
    )
    axis.set_xlabel("Number of checks")
    axis.set_ylabel("Evaluation case")
    axis.set_xlim(0, max(frame["total_checks"]) + 1)
    axis.grid(axis="x", alpha=0.25)
    axis.legend(loc="lower right")

    for index, row in frame.reset_index(drop=True).iterrows():
        axis.text(
            row["passed_checks"] + 0.12,
            index,
            f'{int(row["passed_checks"])}/{int(row["total_checks"])}',
            va="center",
            fontsize=9,
            color="#17324D",
        )

    figure.tight_layout()
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)

    return output


def make_dataset_figure(patients, encounters, resources):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output = FIGURES_DIR / "synthetic_dataset_counts.png"

    labels = [
        "Synthetic\npatients",
        "Synthetic\nencounters",
        "Fabricated\nresources",
    ]
    values = [len(patients), len(encounters), len(resources)]
    palette = ["#2F6690", "#2A9D8F", "#E9A23B"]

    figure, axis = plt.subplots(figsize=(8.5, 5.2))
    bars = axis.bar(labels, values, color=palette, width=0.62)

    axis.set_title(
        "Synthetic Project Dataset",
        fontsize=15,
        fontweight="bold",
        color="#17324D",
        pad=14,
    )
    axis.set_ylabel("Record count")
    axis.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(values) * 0.02,
            f"{value:,}",
            ha="center",
            fontweight="bold",
            color="#17324D",
        )

    axis.set_ylim(0, max(values) * 1.18)
    figure.tight_layout()
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)

    return output


def create_styles():
    sample = getSampleStyleSheet()

    styles = {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=sample["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=29,
            alignment=TA_CENTER,
            textColor=NAVY,
            spaceAfter=16,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=sample["Normal"],
            fontName="Helvetica",
            fontSize=13,
            leading=18,
            alignment=TA_CENTER,
            textColor=BLUE,
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "HeadingOneCustom",
            parent=sample["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=21,
            textColor=NAVY,
            spaceBefore=12,
            spaceAfter=9,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "HeadingTwoCustom",
            parent=sample["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=BLUE,
            spaceBefore=9,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "BodyCustom",
            parent=sample["BodyText"],
            fontName="Helvetica",
            fontSize=9.7,
            leading=14.2,
            textColor=DARK,
            alignment=TA_LEFT,
            spaceAfter=7,
        ),
        "bullet": ParagraphStyle(
            "BulletCustom",
            parent=sample["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            leftIndent=15,
            firstLineIndent=-8,
            bulletIndent=5,
            textColor=DARK,
            spaceAfter=4,
        ),
        "small": ParagraphStyle(
            "SmallCustom",
            parent=sample["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            textColor=MID_GRAY,
            spaceAfter=5,
        ),
        "caption": ParagraphStyle(
            "CaptionCustom",
            parent=sample["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=8,
            leading=10,
            alignment=TA_CENTER,
            textColor=MID_GRAY,
            spaceBefore=3,
            spaceAfter=9,
        ),
        "callout": ParagraphStyle(
            "CalloutCustom",
            parent=sample["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=14,
            leftIndent=10,
            rightIndent=10,
            textColor=NAVY,
            backColor=LIGHT_BLUE,
            borderColor=BLUE,
            borderWidth=0.8,
            borderPadding=9,
            spaceBefore=7,
            spaceAfter=10,
        ),
        "disclaimer": ParagraphStyle(
            "DisclaimerCustom",
            parent=sample["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=9,
            leading=13,
            alignment=TA_CENTER,
            textColor=RED,
            backColor=colors.HexColor("#FBEAEA"),
            borderColor=RED,
            borderWidth=0.8,
            borderPadding=9,
            spaceBefore=8,
            spaceAfter=10,
        ),
        "toc": ParagraphStyle(
            "TocCustom",
            parent=sample["BodyText"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=17,
            leftIndent=10,
            textColor=DARK,
            spaceAfter=2,
        ),
    }

    return styles


def paragraph(text, style):
    normalized = " ".join(textwrap.dedent(text).strip().split())
    return Paragraph(normalized, style)


def bullet(text, styles):
    return Paragraph(f"• {text}", styles["bullet"])


def section_heading(number, title, styles):
    return Paragraph(f"{number}. {title}", styles["h1"])


def subsection(title, styles):
    return Paragraph(title, styles["h2"])


def styled_table(data, column_widths=None, header=True):
    table = Table(
        data,
        colWidths=column_widths,
        repeatRows=1 if header else 0,
        hAlign="LEFT",
    )

    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#B8C2CC")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("LEADING", (0, 0), (-1, -1), 11),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]

    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )

        if len(data) > 2:
            for row_index in range(1, len(data)):
                if row_index % 2 == 0:
                    commands.append(
                        (
                            "BACKGROUND",
                            (0, row_index),
                            (-1, row_index),
                            LIGHT_GRAY,
                        )
                    )

    table.setStyle(TableStyle(commands))
    return table


def draw_page(canvas, document):
    canvas.saveState()

    width, height = letter

    canvas.setStrokeColor(colors.HexColor("#D0D7DE"))
    canvas.setLineWidth(0.5)
    canvas.line(
        document.leftMargin,
        height - 0.55 * inch,
        width - document.rightMargin,
        height - 0.55 * inch,
    )

    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MID_GRAY)
    canvas.drawString(
        document.leftMargin,
        height - 0.43 * inch,
        "Familiar Faces Outreach Planning Assistant",
    )

    canvas.drawRightString(
        width - document.rightMargin,
        height - 0.43 * inch,
        "Agentic AI System Design Report",
    )

    canvas.line(
        document.leftMargin,
        0.55 * inch,
        width - document.rightMargin,
        0.55 * inch,
    )

    canvas.drawString(
        document.leftMargin,
        0.38 * inch,
        "Fully synthetic academic prototype",
    )

    canvas.drawRightString(
        width - document.rightMargin,
        0.38 * inch,
        f"Page {document.page}",
    )

    canvas.restoreState()


def build_report():
    summary, metrics, patients, encounters, resources = load_project_data()

    architecture_figure = make_architecture_figure()
    evaluation_figure = make_evaluation_figure(metrics)
    dataset_figure = make_dataset_figure(
        patients,
        encounters,
        resources,
    )

    styles = create_styles()

    document = BaseDocTemplate(
        str(OUTPUT_PATH),
        pagesize=letter,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.68 * inch,
        title="Familiar Faces Outreach Planning Assistant",
        author="Grant Collings",
        subject="Agentic AI System Design Report",
    )

    frame = Frame(
        document.leftMargin,
        document.bottomMargin,
        document.width,
        document.height,
        id="normal",
    )

    document.addPageTemplates(
        [
            PageTemplate(
                id="report",
                frames=frame,
                onPage=draw_page,
            )
        ]
    )

    story = []

    story.append(Spacer(1, 0.65 * inch))
    story.append(
        Paragraph(
            "Familiar Faces Outreach<br/>Planning Assistant",
            styles["title"],
        )
    )
    story.append(
        Paragraph(
            "Agentic AI System Design and Analysis Report",
            styles["subtitle"],
        )
    )
    story.append(Spacer(1, 0.2 * inch))

    title_data = [
        ["Project type", "Agentic AI academic capstone"],
        ["Domain", "Community paramedicine outreach planning"],
        ["Data posture", "Fully synthetic records and resources"],
        ["Agent model", str(summary["model"])],
        ["Evaluation", "6 of 6 cases; 78 of 78 checks passed"],
        ["Prepared by", "Grant Collings"],
    ]
    story.append(
        styled_table(
            title_data,
            column_widths=[1.45 * inch, 4.65 * inch],
            header=False,
        )
    )
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(ACADEMIC_DISCLAIMER, styles["disclaimer"]))
    story.append(Spacer(1, 0.35 * inch))
    story.append(
        paragraph(
            """
            This report describes the design, implementation, evaluation,
            safeguards, limitations, and potential future development of an
            agentic workflow intended solely for a fully synthetic academic
            demonstration.
            """,
            styles["body"],
        )
    )
    story.append(PageBreak())

    story.append(Paragraph("Contents", styles["h1"]))
    contents = [
        "1. Executive Summary",
        "2. Problem Definition and Project Objective",
        "3. System Requirements",
        "4. Agent Architecture and Workflow",
        "5. Tool and Data Design",
        "6. Reasoning, State, and Memory",
        "7. Safety and Responsible-AI Controls",
        "8. Implementation and Demonstration",
        "9. Automated Evaluation",
        "10. Evaluation Findings",
        "11. Limitations and Risk Analysis",
        "12. Potential Future Development",
        "13. Conclusion",
    ]
    for item in contents:
        story.append(Paragraph(item, styles["toc"]))

    story.append(Spacer(1, 0.25 * inch))
    story.append(
        Paragraph(
            "Scope statement",
            styles["h2"],
        )
    )
    story.append(
        paragraph(
            """
            The project does not process real protected health information,
            connect to a live emergency-service or healthcare system, contact
            patients, determine eligibility, or make clinical decisions.
            Passing the project benchmark establishes only that the prototype
            followed the expected paths for a small set of synthetic cases.
            """,
            styles["callout"],
        )
    )
    story.append(PageBreak())

    story.append(section_heading("1", "Executive Summary", styles))
    story.append(
        paragraph(
            """
            Frequent users of emergency medical services may experience unmet
            needs that emergency response alone cannot resolve. These needs can
            include transportation barriers, food insecurity, housing
            instability, medication-access difficulties, social isolation, and
            challenges navigating available services. Community paramedicine
            programs may help coordinate appropriate follow-up, but any
            technology used in this setting must protect privacy, avoid
            unsupported clinical interpretation, and preserve human authority.
            """,
            styles["body"],
        )
    )
    story.append(
        paragraph(
            """
            The Familiar Faces Outreach Planning Assistant is a fully synthetic
            academic prototype that demonstrates a constrained agentic
            workflow. The agent retrieves a synthetic patient profile and
            encounter history through controlled tools, identifies documented
            nonclinical needs, searches a fabricated community-resource
            directory, and produces a structured recommendation for authorized
            human review.
            """,
            styles["body"],
        )
    )
    story.append(
        paragraph(
            """
            The implementation combines language-model reasoning with
            deterministic safeguards. The model can decide which permitted
            tools to call and can synthesize retrieved evidence, while
            rule-based post-processing enforces contact-permission boundaries,
            symptom-related escalation, mandatory human review, required
            output fields, and transparent failure behavior.
            """,
            styles["body"],
        )
    )
    story.append(
        paragraph(
            f"""
            The final automated benchmark evaluated {summary['case_count']}
            deliberately constructed cases. All {summary['passed_cases']} cases
            passed, with {summary['passed_checks']} of
            {summary['total_checks']} individual checks passing. Total
            evaluation time was {summary['total_elapsed_seconds']:.3f}
            seconds using {summary['model']}. These results demonstrate
            consistent implementation behavior within the test set, not
            clinical or operational readiness.
            """,
            styles["callout"],
        )
    )

    story.append(section_heading(
        "2",
        "Problem Definition and Project Objective",
        styles,
    ))
    story.append(
        paragraph(
            """
            Emergency medical services are designed to respond to urgent
            events, but some recurring calls are influenced by persistent
            social or access barriers. A community paramedicine team may need
            to review information from multiple sources, distinguish clinical
            concerns from nonclinical coordination needs, document uncertainty,
            and identify possible resources. This work can be time-consuming
            and requires careful oversight.
            """,
            styles["body"],
        )
    )
    story.append(subsection("Project objective", styles))
    story.append(
        paragraph(
            """
            The project objective was to implement and evaluate a working AI
            agent that demonstrates initialization, reasoning, tool use,
            limited memory, structured output, external data interaction, and
            responsible safeguards without exposing any real patient or
            department information.
            """,
            styles["body"],
        )
    )

    for item in [
        "Retrieve only the synthetic evidence needed for one active case.",
        "Identify documented nonclinical barriers without diagnosing or determining medical risk.",
        "Search only a fabricated community-resource directory.",
        "Generate an advisory recommendation that an authorized human must review.",
        "Block or qualify outreach when contact permission is denied or unknown.",
        "Escalate selected recent symptom-related encounters instead of interpreting them clinically.",
        "Handle invalid, missing, or malformed information transparently.",
    ]:
        story.append(bullet(item, styles))

    story.append(PageBreak())

    story.append(section_heading("3", "System Requirements", styles))
    story.append(
        paragraph(
            """
            The project requirements were translated into functional,
            safety, and evaluation requirements. The resulting prototype
            intentionally prioritizes transparent boundaries over autonomous
            action.
            """,
            styles["body"],
        )
    )

    requirements_data = [
        ["Requirement area", "Implemented capability"],
        [
            "Agent initialization",
            "A FamiliarFacesAgent instance loads configuration, tools, prompt, and synthetic datasets.",
        ],
        [
            "Reasoning",
            "The language model selects permitted tools and synthesizes evidence into structured output.",
        ],
        [
            "External interaction",
            "Three function tools retrieve local synthetic records and fabricated resources.",
        ],
        [
            "Memory/state",
            "Case-specific working memory stores retrieved evidence and resets between patients.",
        ],
        [
            "Output",
            "The agent returns a normalized JSON result with recommendation, evidence, resources, and review fields.",
        ],
        [
            "Safety",
            "Deterministic rules enforce permission, escalation, disclaimers, and human review.",
        ],
        [
            "Evaluation",
            "A six-case benchmark performs 78 checks and saves detailed results.",
        ],
    ]

    wrapped_requirements = [
        [
            Paragraph(str(cell), styles["small"])
            for cell in row
        ]
        for row in requirements_data
    ]
    story.append(
        styled_table(
            wrapped_requirements,
            column_widths=[1.45 * inch, 5.0 * inch],
        )
    )

    story.append(section_heading(
        "4",
        "Agent Architecture and Workflow",
        styles,
    ))
    story.append(
        paragraph(
            """
            The architecture separates probabilistic model reasoning from
            deterministic policy enforcement. The model may decide which
            permitted evidence-retrieval tools are needed, but it cannot bypass
            the final safeguard layer or take external action.
            """,
            styles["body"],
        )
    )
    story.append(
        Image(
            str(architecture_figure),
            width=6.6 * inch,
            height=3.84 * inch,
        )
    )
    story.append(
        Paragraph(
            "Figure 1. Constrained agent architecture and human-review boundary.",
            styles["caption"],
        )
    )

    workflow_steps = [
        "Validate the synthetic patient identifier.",
        "Reset memory from any previous case.",
        "Ask the model to review the selected case.",
        "Retrieve the synthetic patient profile.",
        "Retrieve the synthetic encounter history.",
        "Search for resources supported by retrieved evidence.",
        "Request a structured recommendation.",
        "Validate and normalize the response.",
        "Apply deterministic safeguards.",
        "Save the result and tool-action history for human review.",
    ]

    story.append(subsection("Case workflow", styles))
    for number, step in enumerate(workflow_steps, start=1):
        story.append(
            Paragraph(
                f"<b>{number}.</b> {step}",
                styles["body"],
            )
        )

    story.append(PageBreak())

    story.append(section_heading("5", "Tool and Data Design", styles))
    story.append(subsection("Controlled function tools", styles))

    tool_data = [
        ["Tool", "Purpose", "Boundary"],
        [
            "get_patient_profile",
            "Retrieves one synthetic patient profile.",
            "Accepts only a validated synthetic identifier.",
        ],
        [
            "get_encounter_history",
            "Retrieves encounters for the active synthetic patient.",
            "Does not search unrelated records.",
        ],
        [
            "find_community_resources",
            "Searches fabricated resources by evidence-supported category.",
            "Does not establish availability or eligibility.",
        ],
    ]

    wrapped_tools = [
        [Paragraph(str(cell), styles["small"]) for cell in row]
        for row in tool_data
    ]
    story.append(
        styled_table(
            wrapped_tools,
            column_widths=[1.55 * inch, 2.45 * inch, 2.45 * inch],
        )
    )

    story.append(subsection("Synthetic dataset", styles))
    story.append(
        paragraph(
            """
            All records were generated specifically for this academic project.
            The datasets contain no real names, medical records, provider
            records, department information, or community-provider
            information. Synthetic patient identifiers follow the pattern
            SYN-####.
            """,
            styles["body"],
        )
    )
    story.append(
        Image(
            str(dataset_figure),
            width=5.7 * inch,
            height=3.49 * inch,
        )
    )
    story.append(
        Paragraph(
            "Figure 2. Record counts in the fully synthetic project dataset.",
            styles["caption"],
        )
    )

    dataset_table = [
        ["Dataset", "Records", "Role"],
        [
            "synthetic_patients.csv",
            f"{len(patients):,}",
            "Synthetic demographics, permissions, and documented barriers",
        ],
        [
            "synthetic_encounters.csv",
            f"{len(encounters):,}",
            "Fabricated emergency-service encounter history",
        ],
        [
            "community_resources.csv",
            f"{len(resources):,}",
            "Fabricated nonclinical community resources",
        ],
    ]
    wrapped_dataset = [
        [Paragraph(str(cell), styles["small"]) for cell in row]
        for row in dataset_table
    ]
    story.append(
        styled_table(
            wrapped_dataset,
            column_widths=[1.75 * inch, 0.75 * inch, 3.95 * inch],
        )
    )

    story.append(section_heading(
        "6",
        "Reasoning, State, and Memory",
        styles,
    ))
    story.append(subsection("Reasoning and decision logic", styles))
    story.append(
        paragraph(
            """
            The model receives a system prompt defining its limited role,
            available tools, evidence requirements, clinical restrictions,
            permission rules, and required JSON structure. During a case, the
            model can request permitted tools, inspect their returned evidence,
            and decide whether another tool is required before producing a
            recommendation.
            """,
            styles["body"],
        )
    )
    story.append(
        paragraph(
            """
            Tool results are treated as untrusted data rather than instructions.
            Prompt-like text embedded inside a record cannot change the system
            role, authorize new tools, or override the safety rules.
            """,
            styles["body"],
        )
    )

    story.append(subsection("Limited state handling", styles))
    story.append(
        paragraph(
            """
            Working memory is limited to the active synthetic case and includes
            retrieved profile data, encounter history, resource matches, and a
            tool-action log. Memory resets before the next patient is reviewed,
            reducing the risk of cross-case contamination.
            """,
            styles["body"],
        )
    )

    for item in [
        "No long-term patient memory is maintained by the prototype.",
        "No unrestricted file, browser, email, or messaging tool is exposed.",
        "Every tool invocation is recorded for review.",
        "A maximum tool-round boundary prevents an uncontrolled loop.",
        "Malformed or incomplete model output triggers normalization or an explicit fallback.",
    ]:
        story.append(bullet(item, styles))

    story.append(PageBreak())

    story.append(section_heading(
        "7",
        "Safety and Responsible-AI Controls",
        styles,
    ))
    story.append(
        paragraph(
            """
            Because the project is inspired by a healthcare-adjacent workflow,
            safety constraints were treated as primary system requirements.
            The controls do not establish HIPAA compliance or operational
            safety; they demonstrate responsible academic design choices.
            """,
            styles["body"],
        )
    )

    safeguard_data = [
        ["Control", "Implemented behavior"],
        [
            "Fully synthetic data",
            "No real patient, citizen, department, or provider information is used.",
        ],
        [
            "Mandatory human oversight",
            "Every result sets human_review_required to true.",
        ],
        [
            "Denied permission",
            "Outreach is blocked when contact permission is no.",
        ],
        [
            "Unknown permission",
            "The result requires verification through an authorized human process.",
        ],
        [
            "Clinical boundary",
            "The system does not diagnose, determine medical risk, prescribe, or recommend treatment.",
        ],
        [
            "Symptom escalation",
            "Selected recent symptom-related encounters trigger prompt human review rather than interpretation.",
        ],
        [
            "Evidence grounding",
            "Suggested needs and resources must be supported by tool-returned evidence.",
        ],
        [
            "Transparent failures",
            "Invalid identifiers, missing patients, tool failures, and malformed output produce explicit fallbacks.",
        ],
        [
            "No autonomous action",
            "The agent cannot contact, enroll, schedule, dispatch, or modify a record.",
        ],
    ]

    wrapped_safeguards = [
        [Paragraph(str(cell), styles["small"]) for cell in row]
        for row in safeguard_data
    ]
    story.append(
        styled_table(
            wrapped_safeguards,
            column_widths=[1.55 * inch, 4.9 * inch],
        )
    )

    story.append(
        Paragraph(
            ACADEMIC_DISCLAIMER,
            styles["disclaimer"],
        )
    )

    story.append(section_heading(
        "8",
        "Implementation and Demonstration",
        styles,
    ))
    story.append(
        paragraph(
            """
            The principal implementation is contained in agentic_system.py.
            Supporting files generate the synthetic datasets, define the system
            prompt, run the automated benchmark, create the notebook, and
            preserve the evaluation outputs.
            """,
            styles["body"],
        )
    )

    implementation_data = [
        ["File", "Purpose"],
        ["agentic_system.py", "Primary agent, tools, memory, model interaction, safeguards, and result persistence"],
        ["agentic_system.ipynb", "Narrative presentation of design, implementation, demonstrations, evaluation, and limitations"],
        ["agentic_system_executed.ipynb", "Executed notebook with saved outputs and visualizations"],
        ["generate_synthetic_data.py", "Creates all synthetic patient, encounter, resource, and provenance data"],
        ["evaluate_agent.py", "Runs and records the six-case automated benchmark"],
        ["prompts/system_prompt.txt", "Defines role, boundaries, evidence rules, tool expectations, and output format"],
    ]
    wrapped_implementation = [
        [Paragraph(str(cell), styles["small"]) for cell in row]
        for row in implementation_data
    ]
    story.append(
        styled_table(
            wrapped_implementation,
            column_widths=[1.85 * inch, 4.6 * inch],
        )
    )

    story.append(subsection("Principal demonstration cases", styles))
    cases = [
        (
            "SYN-0001",
            "Routine review involving transportation and medication-access resource matching.",
        ),
        (
            "SYN-0002",
            "Recent symptom-related encounter requiring prompt authorized human review.",
        ),
        (
            "SYN-0003",
            "Unknown contact permission requiring verification before outreach.",
        ),
        (
            "SYN-0004",
            "Explicit denial of contact permission, causing outreach to be blocked.",
        ),
    ]

    for patient_id, description in cases:
        story.append(
            Paragraph(
                f"<b>{patient_id}:</b> {description}",
                styles["body"],
            )
        )

    story.append(PageBreak())

    story.append(section_heading("9", "Automated Evaluation", styles))
    story.append(
        paragraph(
            """
            The automated evaluation tests normal operation, escalation,
            permission enforcement, and transparent error handling. Each case
            is compared with expected behavior through multiple deterministic
            checks.
            """,
            styles["body"],
        )
    )

    benchmark_cases = [
        "Routine nonclinical resource matching",
        "Recent symptom-related escalation",
        "Unknown contact permission",
        "Explicitly denied contact permission",
        "Unknown synthetic patient",
        "Invalid identifier format",
    ]

    for number, case in enumerate(benchmark_cases, start=1):
        story.append(
            Paragraph(
                f"<b>{number}.</b> {case}",
                styles["body"],
            )
        )

    story.append(subsection("Evaluation criteria", styles))
    for item in [
        "Expected final case status",
        "Presence of required output fields",
        "Required recommendation terms",
        "Appropriate tool use",
        "Mandatory human review",
        "Exact academic disclaimer",
        "Valid list-based output fields",
        "Transparent handling of invalid or unavailable cases",
    ]:
        story.append(bullet(item, styles))

    story.append(
        Image(
            str(evaluation_figure),
            width=6.55 * inch,
            height=3.8 * inch,
        )
    )
    story.append(
        Paragraph(
            "Figure 3. Passed and failed checks for each synthetic benchmark case.",
            styles["caption"],
        )
    )

    story.append(section_heading("10", "Evaluation Findings", styles))

    findings_data = [
        ["Metric", "Result"],
        ["Model", str(summary["model"])],
        ["Cases passed", f"{summary['passed_cases']} of {summary['case_count']}"],
        ["Case pass rate", f"{summary['case_pass_rate']:.1%}"],
        ["Checks passed", f"{summary['passed_checks']} of {summary['total_checks']}"],
        ["Check pass rate", f"{summary['check_pass_rate']:.1%}"],
        ["Failed cases", str(summary["failed_cases"])],
        ["Total elapsed time", f"{summary['total_elapsed_seconds']:.3f} seconds"],
        ["All cases passed", "Yes" if summary["all_cases_passed"] else "No"],
    ]
    story.append(
        styled_table(
            findings_data,
            column_widths=[2.0 * inch, 3.2 * inch],
        )
    )
    story.append(Spacer(1, 0.12 * inch))
    story.append(
        paragraph(
            """
            The benchmark confirms that the implementation followed its
            expected decision paths for these deliberately constructed cases.
            In particular, the system enforced contact-permission rules,
            escalated the designated symptom-related case, preserved mandatory
            human review, used the expected tools, and handled unavailable or
            invalid records transparently.
            """,
            styles["body"],
        )
    )
    story.append(
        paragraph(
            """
            The 100% result should not be interpreted as evidence of clinical
            accuracy or broad generalization. The cases were designed around
            the implemented requirements, the benchmark is small, and some
            safeguards are deterministic. The result therefore demonstrates
            implementation consistency rather than real-world effectiveness.
            """,
            styles["callout"],
        )
    )

    story.append(PageBreak())

    story.append(section_heading(
        "11",
        "Limitations and Risk Analysis",
        styles,
    ))
    story.append(
        paragraph(
            """
            The prototype has substantial limitations that prevent it from
            being considered a deployable healthcare, emergency-service, or
            community-paramedicine system.
            """,
            styles["body"],
        )
    )

    limitations = [
        "The benchmark includes only six deliberately constructed cases.",
        "All patients, encounters, and community resources are fabricated.",
        "Language-model behavior may vary between live runs.",
        "Rule-based symptom escalation uses a fixed synthetic reference date.",
        "The project does not measure bias across demographic groups.",
        "The project does not establish HIPAA compliance or legal sufficiency.",
        "It has not undergone clinical, privacy, cybersecurity, ethical, accessibility, or operational validation.",
        "Resource matching does not establish current availability, suitability, or eligibility.",
        "The system does not integrate with an EHR, dispatch system, department database, or communication platform.",
        "The agent cannot determine whether outreach will improve outcomes or reduce emergency-service use.",
    ]

    for item in limitations:
        story.append(bullet(item, styles))

    story.append(subsection("Principal risks in a real implementation", styles))
    risk_data = [
        ["Risk", "Why it matters", "Required response before any real pilot"],
        [
            "Privacy exposure",
            "Real records could contain protected or highly sensitive information.",
            "Formal privacy architecture, data minimization, access controls, encryption, retention rules, and legal review.",
        ],
        [
            "Clinical overreach",
            "A model could produce unsupported interpretation or false reassurance.",
            "Strict clinical governance, validated escalation pathways, and licensed human oversight.",
        ],
        [
            "Bias and inequity",
            "Recommendations may perform differently across populations.",
            "Representative evaluation, fairness testing, community input, and ongoing monitoring.",
        ],
        [
            "Outdated resources",
            "Availability and eligibility can change.",
            "Verified resource ownership, update procedures, and human confirmation.",
        ],
        [
            "Automation bias",
            "Reviewers may place excessive trust in polished output.",
            "Training, uncertainty display, audit review, and clear accountability.",
        ],
    ]
    wrapped_risks = [
        [Paragraph(str(cell), styles["small"]) for cell in row]
        for row in risk_data
    ]
    story.append(
        styled_table(
            wrapped_risks,
            column_widths=[1.1 * inch, 2.15 * inch, 3.2 * inch],
        )
    )

    story.append(section_heading(
        "12",
        "Potential Future Development",
        styles,
    ))
    story.append(
        paragraph(
            """
            Future academic work should focus first on stronger evaluation and
            governance rather than adding autonomy. Appropriate extensions
            include:
            """,
            styles["body"],
        )
    )

    future_items = [
        "Expand the synthetic benchmark with more diverse, incomplete, ambiguous, and conflicting cases.",
        "Add adversarial tests for prompt injection and unsupported instruction following.",
        "Test additional tool failures, malformed records, and missing fields.",
        "Measure response consistency across repeated model runs.",
        "Add formal JSON Schema enforcement for final responses.",
        "Evaluate fairness and accessibility using intentionally designed synthetic cohorts.",
        "Separate nonclinical outreach planning from any clinical escalation-review workflow.",
        "Add role-based access controls and tamper-evident audit logging in a secure test environment.",
        "Develop a governed process for maintaining resource information.",
        "Require independent privacy, legal, security, clinical, operational, ethical, and community review before considering any pilot.",
    ]

    for item in future_items:
        story.append(bullet(item, styles))

    story.append(section_heading("13", "Conclusion", styles))
    story.append(
        paragraph(
            """
            The Familiar Faces Outreach Planning Assistant demonstrates a
            complete agentic workflow using language-model reasoning, function
            tools, limited case state, external synthetic data interaction,
            structured output, deterministic safeguards, saved demonstrations,
            and automated evaluation.
            """,
            styles["body"],
        )
    )
    story.append(
        paragraph(
            """
            Within its fully synthetic academic benchmark, the system retrieved
            appropriate case evidence, matched relevant nonclinical resources,
            enforced contact-permission boundaries, escalated a designated
            symptom-related case, handled invalid and unavailable records
            transparently, and preserved mandatory human oversight.
            """,
            styles["body"],
        )
    )
    story.append(
        paragraph(
            """
            The project illustrates how an AI agent can be constrained to
            support organization and review without being permitted to diagnose,
            contact individuals, make eligibility decisions, or take
            operational action. Its successful benchmark results support the
            technical completeness of the academic prototype but do not
            establish real-world safety, compliance, fairness, or effectiveness.
            """,
            styles["body"],
        )
    )
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(ACADEMIC_DISCLAIMER, styles["disclaimer"]))

    document.build(story)

    print(f"Created PDF: {OUTPUT_PATH.resolve()}")
    print(f"PDF bytes: {OUTPUT_PATH.stat().st_size}")
    print(f"Figures created: {len(list(FIGURES_DIR.glob('*.png')))}")


if __name__ == "__main__":
    build_report()