import os
from io import BytesIO
from pathlib import Path
from datetime import datetime
from uuid import uuid4
from xml.sax.saxutils import escape

import pandas as pd
from matplotlib.figure import Figure
from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, LongTable,
    TableStyle, Image, KeepTogether
)

from src.agent import METRICS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
NAVY = colors.HexColor("#16324F")
TEAL = colors.HexColor("#087E83")


def format_value(metric, value):
    if pd.isna(value):
        return "Not available"
    if METRICS[metric].endswith("(USD)"):
        return f"${value / 1e9:,.3f} B"
    if metric.endswith("_pct"):
        return f"{value:.2f}%"
    return f"{value:.2f}x"


def metric_chart(df, metric):
    valid = df.dropna(subset=[metric])
    if valid.empty:
        return None

    is_money = METRICS[metric].endswith("(USD)")
    values = valid[metric] / 1e9 if is_money else valid[metric]
    labels = valid["company"] + "\nFY" + valid["fiscal_year"].astype(str)
    fig = Figure(figsize=(7, 3.1), layout="constrained")
    ax = fig.subplots()
    bars = ax.bar(labels, values, color=[
        "#BB5353" if v < 0 else "#087E83" for v in values
    ])
    ax.set_title(METRICS[metric].replace("(USD)", "(USD billions)"), fontsize=11)
    ax.axhline(0, color="#16324F", linewidth=0.8)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=8)
    ax.margins(y=0.18)
    ax.bar_label(bars, labels=[f"{v:,.2f}" for v in values], fontsize=8, padding=3)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=160, facecolor="white")
    buffer.seek(0)
    return Image(buffer, width=470, height=208)


def generate_financial_report(result):
    records = result.get("financial_results") or []
    rag = result.get("rag_result") or {}
    usable_rag = (
        rag.get("status") == "answered"
        and rag.get("citation_validation") is True
        and bool(rag.get("citations"))
    )
    if not records and not usable_rag:
        raise ValueError("No usable financial evidence to export.")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    path = REPORTS_DIR / (
        f"FinVariety_Report_{now:%Y%m%d_%H%M%S}_{uuid4().hex[:6]}.pdf"
    )

    # Use a Unicode-capable font already supplied with Matplotlib.
    for name, weight in [("FVRegular", "normal"), ("FVBold", "bold")]:
        font_path = font_manager.findfont(
            font_manager.FontProperties(family="DejaVu Sans", weight=weight)
        )
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, font_path))

    styles = getSampleStyleSheet()
    for name in ["Normal", "BodyText", "Title", "Heading2"]:
        styles[name].fontName = "FVRegular" if name in ["Normal", "BodyText"] else "FVBold"
    styles["Title"].textColor = NAVY
    styles["Heading2"].textColor = TEAL
    styles["BodyText"].fontSize = 9
    styles["BodyText"].leading = 14
    styles["BodyText"].spaceAfter = 6
    story = []

    def para(text, style="BodyText"):
        return Paragraph(escape(str(text)).replace("\n", "<br/>"), styles[style])

    def add(text, style="BodyText"):
        story.append(para(text, style))

    def page_footer(canvas, doc):
        canvas.setStrokeColor(colors.HexColor("#D5E1E8"))
        canvas.line(42, 40, A4[0] - 42, 40)
        canvas.setFillColor(NAVY)
        canvas.setFont("FVRegular", 8)
        canvas.drawString(42, 27, "FinVariety AI | Historical financial research")
        canvas.drawRightString(A4[0] - 42, 27, f"Page {doc.page}")

    add("FinVariety AI", "Title")
    add("Financial Intelligence Report", "Heading2")
    add(f"Generated: {now:%d %B %Y, %H:%M} | Route: {result.get('route', 'unknown')} | Status: {result.get('status', 'unknown')}")
    add("Research question", "Heading2")
    add(result.get("question", ""))
    add("Scope and limitations", "Heading2")
    add("Historical data only. Fiscal year-end dates may differ across companies. "
        "Document quotations are checked against retrieved dataset passages, not independently verified against original filings. "
        "This report is not investment advice.")
    if result.get("message"):
        add(result["message"])
    if rag and not usable_rag:
        add(f"Document analysis unavailable (status: {rag.get('status', 'unknown')}). "
            "Unvalidated qualitative content has been omitted.")

    source_ids = {}
    def source_id(url):
        if not url or pd.isna(url):
            return None
        if url not in source_ids:
            source_ids[url] = f"F{len(source_ids) + 1}"
        return source_ids[url]

    if records:
        df = pd.DataFrame(records).sort_values(["fiscal_year", "company"])
        metrics = [m for m in METRICS if m in df.columns]
        add("Executive highlights - calculated", "Heading2")
        for year, group in df.groupby("fiscal_year"):
            for metric in metrics[:3]:
                valid = group.dropna(subset=[metric])
                if valid.empty:
                    add(f"FY{year}: {METRICS[metric]} is not available.")
                elif len(valid) == 1:
                    row = valid.iloc[0]
                    add(f"FY{year}: {row['company']} - {METRICS[metric]}: {format_value(metric, row[metric])}.")
                else:
                    maximum = valid[metric].max()
                    leaders = ", ".join(valid.loc[valid[metric].eq(maximum), "company"])
                    add(f"FY{year}: Highest reported {METRICS[metric]} among available selected companies: {leaders} ({format_value(metric, maximum)}).")

        add("Financial results", "Heading2")
        rows = [["Company / FY end", "Metric", "Value", "Source"]]
        for row in df.to_dict("records"):
            for metric in metrics:
                refs = [source_id(row.get("source_url"))]
                if metric == "revenue_growth_pct" and not pd.isna(row[metric]):
                    refs.append(source_id(row.get("previous_year_source_url")))
                refs_text = ", ".join(dict.fromkeys(r for r in refs if r)) or "N/A"
                rows.append([
                    f"{row['company']} FY{row['fiscal_year']}\n{row['period_end']}",
                    METRICS[metric], format_value(metric, row[metric]), refs_text
                ])
        table = LongTable([[para(cell) for cell in row] for row in rows],
                          colWidths=[130, 165, 105, 90], repeatRows=1, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCEBF1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F7FA")]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, NAVY),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.extend([table, Spacer(1, 10)])
        for i, metric in enumerate(metrics[:3]):
            chart = metric_chart(df, metric)
            if chart is not None:
                heading = "Financial visualizations" if i == 0 else "Financial visualization (continued)"
                story.append(KeepTogether([para(heading, "Heading2"), chart, Spacer(1, 8)]))

    if usable_rag:
        add("AI-generated document analysis", "Heading2")
        add(rag["answer"])
        add("Supporting document evidence", "Heading2")
        rag_sources = {s["source_id"]: s for s in rag.get("sources", [])}
        for citation in rag["citations"]:
            sid = citation["source_id"]
            source = rag_sources.get(sid, {})
            add(f"{sid} | Dataset passage: {source.get('context_id', 'Unavailable')} ")
            add(citation["quote"])

    if source_ids:
        add("Financial source references - SEC EDGAR", "Heading2")
        for url, sid in source_ids.items():
            add(f"{sid}: {url}")

    add("Methodology", "Heading2")
    add("The agent routes requests to deterministic Python financial tools and/or a retrieval-augmented Gemini workflow. "
        "Growth calculations compare consecutive fiscal years. Only the first three requested metrics in the configured metric order are charted.")
    add("Execution trace: " + " > ".join(result.get("execution_trace", [])))

    doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=42, leftMargin=42,
                            topMargin=42, bottomMargin=54, title="FinVariety AI - Financial Intelligence Report")
    doc.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    return path
