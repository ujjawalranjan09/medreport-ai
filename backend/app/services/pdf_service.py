"""
Patient-friendly summary PDF generation (reportlab).

Renders the plain-language summary stored in ``RiskAssessment.gemini_insights``
together with the abnormal-marker table into a printable A4 PDF that patients
can download from the portal.
"""
import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

TIER_COLORS = {
    "Low": colors.HexColor("#16a34a"),
    "Moderate": colors.HexColor("#d97706"),
    "High": colors.HexColor("#ea580c"),
    "Critical": colors.HexColor("#dc2626"),
}

FLAG_LABELS = {
    "NORMAL": "Normal",
    "LOW": "Low",
    "HIGH": "High",
    "CRITICAL_LOW": "Critically low",
    "CRITICAL_HIGH": "Critically high",
}


def _fmt(value, digits=2):
    if value is None:
        return "-"
    if isinstance(value, float):
        rounded = round(value, digits)
        return str(int(rounded)) if rounded == int(rounded) else str(rounded)
    return str(value)


def build_patient_summary_pdf(data: dict) -> bytes:
    """Build the summary PDF. ``data`` keys: patient_name, hospital_mrn,
    report_date, original_filename, risk_tier, composite_score, insights
    (dict from gemini_insights), entities (list of dicts), signed_off."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleX", parent=styles["Title"], fontSize=18, spaceAfter=2)
    sub_style = ParagraphStyle("SubX", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#555555"))
    h2 = ParagraphStyle("H2X", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("BodyX", parent=styles["Normal"], fontSize=10, leading=14)
    bullet = ParagraphStyle("BulletX", parent=body, leftIndent=12, bulletIndent=4)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=16 * mm,
        title="MedReport AI - Patient Summary",
        author="MedReport AI",
    )
    story = []

    insights = data.get("insights") or {}
    tier = data.get("risk_tier") or "Low"
    tier_color = TIER_COLORS.get(tier, colors.HexColor("#16a34a"))

    story.append(Paragraph("MedReport AI &mdash; Your Lab Report Summary", title_style))
    story.append(Paragraph(
        f"Patient: <b>{data.get('patient_name', 'Patient')}</b> &nbsp;|&nbsp; "
        f"MRN: {data.get('hospital_mrn') or '-'} &nbsp;|&nbsp; "
        f"Report date: {data.get('report_date') or '-'}",
        sub_style,
    ))
    story.append(Spacer(1, 8))

    risk_tbl = Table(
        [[Paragraph(f"<b>Overall risk: {tier}</b>", ParagraphStyle("rt", parent=body, textColor=colors.white, fontSize=11)),
          Paragraph(f"<b>Score: {_fmt(data.get('composite_score'), 1)} / 100</b>",
                    ParagraphStyle("rs", parent=body, textColor=colors.white, fontSize=11, alignment=2))]],
        colWidths=[92 * mm, 82 * mm],
    )
    risk_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), tier_color),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("ROUNDEDCORNERS", (0, 0), (-1, -1), [4, 4, 4, 4]),
    ]))
    story.append(risk_tbl)
    story.append(Spacer(1, 10))

    explanation = insights.get("patient_friendly_explanation")
    story.append(Paragraph("What this means in simple words", h2))
    if explanation:
        story.append(Paragraph(str(explanation), body))
    else:
        story.append(Paragraph(
            "Your report was analysed by the MedReport AI system. No narrative summary is "
            "available for this report yet; please review the marker table below with your doctor.",
            body,
        ))

    urgency = insights.get("urgency_level")
    if urgency:
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"<b>Urgency:</b> {urgency}", body))

    abnormal = [
        e for e in (data.get("entities") or [])
        if e.get("flag") and e["flag"] != "NORMAL"
    ]
    story.append(Paragraph("Markers that need attention", h2))
    if abnormal:
        rows = [["Marker", "Your value", "Normal range", "Status"]]
        for e in abnormal:
            ref = f"{_fmt(e.get('reference_low'))} - {_fmt(e.get('reference_high'))} {e.get('unit') or ''}".strip()
            rows.append([
                e.get("parameter_name") or "-",
                f"{_fmt(e.get('numeric_value'))} {e.get('unit') or ''}".strip(),
                ref,
                FLAG_LABELS.get(e.get("flag"), e.get("flag") or "-"),
            ])
        tbl = Table(rows, colWidths=[58 * mm, 38 * mm, 48 * mm, 30 * mm], repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(tbl)
    else:
        story.append(Paragraph("All extracted markers were within their normal reference ranges.", body))

    next_steps = insights.get("recommended_next_steps") or []
    if next_steps:
        story.append(Paragraph("Suggested next steps", h2))
        for step in next_steps:
            story.append(Paragraph(str(step), bullet, bulletText="\u2022"))

    key_abnormalities = insights.get("key_abnormalities") or []
    if key_abnormalities:
        story.append(Paragraph("Key findings", h2))
        for item in key_abnormalities:
            story.append(Paragraph(str(item), bullet, bulletText="\u2022"))

    story.append(Spacer(1, 14))
    if data.get("signed_off"):
        story.append(Paragraph("This summary has been reviewed and signed off by your clinician.", sub_style))
    story.append(Paragraph(
        f"Generated by MedReport AI on {datetime.now().strftime('%Y-%m-%d %H:%M')}. "
        "This document is an AI-assisted summary for information only and is not a diagnosis. "
        "Always consult a qualified healthcare professional.",
        sub_style,
    ))

    doc.build(story)
    return buf.getvalue()
