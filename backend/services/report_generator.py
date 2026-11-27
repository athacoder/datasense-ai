"""
DataSense AI — PDF Report Generator (Feature 11)
Creates a full analysis PDF using ReportLab with charts, insights, and KPIs.
"""

import io
import logging
from datetime import datetime
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger(__name__)

# Colour palette
BRAND_BLUE = colors.HexColor("#3B82F6")
BRAND_DARK = colors.HexColor("#1E293B")
BRAND_LIGHT = colors.HexColor("#F8FAFC")
ACCENT = colors.HexColor("#6366F1")


def generate_pdf_report(
    session_info: Dict,
    eda: Dict,
    cleaning_report: Dict,
    insights: List[Dict],
    quality: Dict,
    domain_info: Dict,
) -> bytes:
    """
    Build a professional multi-section PDF report.
    Returns raw bytes for streaming download.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=2.5 * cm,
        bottomMargin=2 * cm,
        title="DataSense AI Report",
        author="DataSense AI",
    )

    styles = _build_styles()
    story = []

    # ── Cover Section ─────────────────────────────────────────────────────────
    story.append(Paragraph("DataSense AI", styles["brand"]))
    story.append(Paragraph("Automated Data Analysis Report", styles["subtitle"]))
    story.append(HRFlowable(width="100%", thickness=2, color=BRAND_BLUE))
    story.append(Spacer(1, 0.5 * cm))

    meta = [
        ["File", session_info.get("filename", "N/A")],
        ["Session ID", session_info.get("session_id", "N/A")[:16] + "…"],
        ["Generated", datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")],
        ["Dataset Size", f"{eda.get('row_count', 0):,} rows × {eda.get('column_count', 0)} columns"],
        ["Detected Domain", domain_info.get("domain", "General").title()],
        ["Data Quality Score", f"{quality.get('score', 0)}/100 (Grade {quality.get('grade', 'N/A')})"],
    ]
    story.append(_build_table(meta, styles, col_widths=[4 * cm, 12 * cm]))
    story.append(Spacer(1, 0.5 * cm))

    # ── Data Quality ──────────────────────────────────────────────────────────
    story.append(Paragraph("Data Quality Overview", styles["h2"]))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT))
    story.append(Spacer(1, 0.3 * cm))
    story.append(Paragraph(quality.get("explanation", ""), styles["body"]))
    story.append(Spacer(1, 0.3 * cm))

    quality_data = [
        ["Dimension", "Score", "Weight"],
        ["Completeness (no missing values)", f"{quality.get('completeness', 0):.1f}/100", "35%"],
        ["Uniqueness (no duplicates)", f"{quality.get('uniqueness', 0):.1f}/100", "25%"],
        ["Consistency (uniform formats)", f"{quality.get('consistency', 0):.1f}/100", "20%"],
        ["Validity (no anomalies)", f"{quality.get('validity', 0):.1f}/100", "20%"],
        ["Overall Score", f"{quality.get('score', 0):.1f}/100", "Grade " + quality.get("grade", "N/A")],
    ]
    story.append(_build_table(quality_data, styles, header=True))
    story.append(Spacer(1, 0.5 * cm))

    # ── Cleaning Report ───────────────────────────────────────────────────────
    story.append(Paragraph("Data Cleaning Summary", styles["h2"]))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT))
    story.append(Spacer(1, 0.3 * cm))

    clean_data = [
        ["Metric", "Value"],
        ["Rows Before Cleaning", f"{cleaning_report.get('rows_before', 0):,}"],
        ["Rows After Cleaning", f"{cleaning_report.get('rows_after', 0):,}"],
        ["Duplicates Removed", str(cleaning_report.get("duplicates_removed", 0))],
        ["Missing Values Filled", str(cleaning_report.get("nulls_filled", 0))],
        ["Outliers Flagged", str(cleaning_report.get("outliers_flagged", 0))],
    ]
    story.append(_build_table(clean_data, styles, header=True))
    story.append(Spacer(1, 0.3 * cm))

    for t in cleaning_report.get("transformations", [])[:6]:
        story.append(Paragraph(f"• {t}", styles["body"]))
    story.append(Spacer(1, 0.5 * cm))

    # ── Statistical Summary ───────────────────────────────────────────────────
    story.append(Paragraph("Statistical Summary", styles["h2"]))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT))
    story.append(Spacer(1, 0.3 * cm))

    stats = eda.get("summary_stats", {})
    if stats:
        stat_data = [["Column", "Mean", "Median", "Std Dev", "Min", "Max"]]
        for col, s in list(stats.items())[:8]:
            stat_data.append([
                col[:20],
                f"{s.get('mean', 0):.2f}",
                f"{s.get('median', 0):.2f}",
                f"{s.get('std', 0):.2f}",
                f"{s.get('min', 0):.2f}",
                f"{s.get('max', 0):.2f}",
            ])
        story.append(_build_table(stat_data, styles, header=True, col_widths=[4.5*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.2*cm, 2.2*cm]))
    story.append(Spacer(1, 0.5 * cm))

    # ── Insights ──────────────────────────────────────────────────────────────
    story.append(Paragraph("Key Insights", styles["h2"]))
    story.append(HRFlowable(width="100%", thickness=1, color=ACCENT))
    story.append(Spacer(1, 0.3 * cm))

    importance_colors = {"high": "#EF4444", "medium": "#F59E0B", "low": "#10B981"}
    for ins in insights[:10]:
        color = importance_colors.get(ins.get("importance", "low"), "#6B7280")
        label = f"<font color='{color}'>[{ins.get('importance','').upper()}]</font>"
        story.append(Paragraph(
            f"{ins.get('rank', '?')}. {label} <b>{ins.get('category', '')}</b> — {ins.get('insight', '')}",
            styles["body"],
        ))
        story.append(Spacer(1, 0.15 * cm))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1 * cm))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.lightgrey))
    story.append(Paragraph(
        "Generated by DataSense AI | github.com/athacoder/datasense-ai",
        styles["footer"],
    ))

    doc.build(story)
    return buffer.getvalue()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_styles() -> Dict:
    base = getSampleStyleSheet()
    return {
        "brand": ParagraphStyle("brand", fontSize=28, textColor=BRAND_BLUE, spaceAfter=6, alignment=TA_CENTER, fontName="Helvetica-Bold"),
        "subtitle": ParagraphStyle("subtitle", fontSize=14, textColor=BRAND_DARK, spaceAfter=12, alignment=TA_CENTER),
        "h2": ParagraphStyle("h2", fontSize=14, textColor=BRAND_DARK, spaceBefore=12, spaceAfter=4, fontName="Helvetica-Bold"),
        "body": ParagraphStyle("body", fontSize=9, textColor=BRAND_DARK, spaceAfter=4, leading=14),
        "footer": ParagraphStyle("footer", fontSize=8, textColor=colors.grey, alignment=TA_CENTER, spaceBefore=6),
    }


def _build_table(data: List, styles: Dict, header: bool = False, col_widths=None) -> Table:
    table = Table(data, colWidths=col_widths)
    style_cmds = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [BRAND_LIGHT, colors.white]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.lightgrey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        style_cmds += [
            ("BACKGROUND", (0, 0), (-1, 0), BRAND_BLUE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]
    table.setStyle(TableStyle(style_cmds))
    return table
