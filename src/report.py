"""PDF report (product feature: "Download report").

The layout mirrors the on-screen report: the indicator and its components, then
the requirement-by-requirement evidence ledger, the gaps, the improvement plan
and the interview topics. Every claim that the product cannot support is
labelled in the document itself, so a report forwarded to someone else carries
its own caveats.
"""
from __future__ import annotations

import io
from datetime import date

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (HRFlowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

INK = colors.HexColor("#14181F")
INK_SOFT = colors.HexColor("#4B5563")
BLUE = colors.HexColor("#23407A")
GREEN = colors.HexColor("#1F6B4E")
AMBER = colors.HexColor("#B07A16")
RED = colors.HexColor("#B3402C")
HAIR = colors.HexColor("#E4E2DD")
STRENGTH_COLOUR = {"Strong match": GREEN, "Moderate match": AMBER, "Weak match": RED,
                   "Matched": GREEN, "Partial": AMBER, "Missing": RED, "Not assessed": INK_SOFT}
LEDGER_LABEL = {"Matched": "Strong match", "Partial": "Moderate match",
                "Missing": "Weak match", "Not assessed": "Not assessed"}


def _styles():
    return {
        "title": ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=17, leading=21,
                                textColor=INK, spaceAfter=2),
        "sub": ParagraphStyle("s", fontName="Helvetica", fontSize=9.5, leading=13, textColor=INK_SOFT),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5, leading=15,
                             textColor=INK, spaceBefore=13, spaceAfter=4),
        "body": ParagraphStyle("b", fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=INK,
                               spaceAfter=3),
        "quote": ParagraphStyle("q", fontName="Times-Italic", fontSize=9.5, leading=13.5,
                                textColor=INK, leftIndent=9, spaceAfter=2),
        "req": ParagraphStyle("r", fontName="Helvetica-Bold", fontSize=9.5, leading=13, textColor=INK),
        "meta": ParagraphStyle("m", fontName="Helvetica", fontSize=8, leading=11, textColor=INK_SOFT),
        "foot": ParagraphStyle("f", fontName="Helvetica", fontSize=7.5, leading=10, textColor=INK_SOFT),
    }


def _header_footer(canvas, doc, brand: str):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(INK_SOFT)
    canvas.drawString(18 * mm, 12 * mm, f"{brand} · compatibility report · not a prediction of hiring outcomes")
    canvas.drawRightString(A4[0] - 18 * mm, 12 * mm, f"page {canvas.getPageNumber()}")
    canvas.setStrokeColor(HAIR)
    canvas.line(18 * mm, 15 * mm, A4[0] - 18 * mm, 15 * mm)
    canvas.restoreState()


def build_report(result: dict, job_title: str | None = None, candidate_label: str = "Your CV",
                 brand: str = "CV Compatibility") -> bytes:
    """Render one analysis to PDF bytes.

    Inputs: the dict returned by `pipeline.analyze`.
    Output: PDF bytes, ready for a download button.
    """
    st = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=20 * mm,
                            title=f"Compatibility report — {job_title or 'role'}", author=brand)
    flow = []
    flow.append(Paragraph(f"Compatibility report: {job_title or 'this role'}", st["title"]))
    flow.append(Paragraph(f"{candidate_label} · generated {date.today():%d %B %Y}", st["sub"]))
    flow.append(Spacer(1, 7))
    flow.append(HRFlowable(width="100%", color=HAIR, thickness=0.7, spaceAfter=9))

    # indicator + components
    overall = result.get("overall")
    method = ("from a model validated on this study's data" if result.get("overall_method") == "model"
              else "an equal-weight average of the components below, before calibration")
    flow.append(Paragraph(
        f"<b>Indicator: {('%.0f' % overall) if overall is not None else 'n/a'} / 100</b> — {method}. "
        "It describes how well this CV evidences this job description's stated requirements. "
        "It is not a probability of being shortlisted or hired.", st["body"]))
    comps = result.get("components", {})
    names = {"skill": "Skill match", "semantic": "Requirement evidence", "experience": "Experience",
             "education": "Education", "keyword": "Key terms"}
    rows = [[Paragraph(names.get(k, k), st["body"]),
             Paragraph(f"{v:.0f} / 100" if v is not None else "not stated in the job description", st["body"])]
            for k, v in comps.items()]
    if rows:
        t = Table(rows, colWidths=[55 * mm, 118 * mm])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("LINEBELOW", (0, 0), (-1, -2), 0.4, HAIR),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                               ("TOPPADDING", (0, 0), (-1, -1), 4)]))
        flow.append(t)

    # evidence ledger
    flow.append(Paragraph("Every requirement, and the line that supports it", st["h2"]))
    flow.append(Paragraph("Match strength compares meaning, not keywords. The bands are provisional: they "
                          "have not yet been calibrated against human judgement, so read the quoted line "
                          "before trusting a weak result.", st["meta"]))
    flow.append(Spacer(1, 4))
    for m in result.get("requirement_matches", []):
        label = LEDGER_LABEL.get(m["status"], m["status"])
        colour = STRENGTH_COLOUR.get(label, INK_SOFT)
        block = [Paragraph(m["requirement"], st["req"]),
                 Paragraph(f'<font color="#{colour.hexval()[2:]}">{label}</font> · {m["importance"]} · '
                           f'closeness {m["similarity"]:.2f}', st["meta"])]
        block.append(Paragraph(f'“{m["best_sentence"]}”', st["quote"]) if m.get("best_sentence")
                     else Paragraph("No line in the CV came close to this requirement.", st["quote"]))
        block.append(Spacer(1, 5))
        flow.append(KeepTogether(block))

    # gaps
    gaps = result.get("skill_gaps", [])
    if gaps:
        flow.append(Paragraph("Skills named in the job description", st["h2"]))
        data = [[Paragraph("<b>Skill</b>", st["meta"]), Paragraph("<b>Importance</b>", st["meta"]),
                 Paragraph("<b>Status</b>", st["meta"]), Paragraph("<b>Why</b>", st["meta"])]]
        for g in gaps:
            data.append([Paragraph(g["skill"], st["body"]), Paragraph(g["importance"], st["body"]),
                         Paragraph(f'<font color="#{STRENGTH_COLOUR.get(g["status"], INK_SOFT).hexval()[2:]}">'
                                   f'{g["status"]}</font>', st["body"]),
                         Paragraph(g["reason"], st["meta"])])
        t = Table(data, colWidths=[38 * mm, 22 * mm, 20 * mm, 93 * mm], repeatRows=1)
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("LINEBELOW", (0, 0), (-1, 0), 0.7, INK),
                               ("LINEBELOW", (0, 1), (-1, -2), 0.3, HAIR),
                               ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]))
        flow.append(t)

    # plan
    if result.get("roadmap"):
        flow.append(PageBreak())
        flow.append(Paragraph("What to change, in order", st["h2"]))
        flow.append(Paragraph("Only describe skills and experience you actually have. Anything else is a "
                              "learning goal, not a line to add to the CV.", st["meta"]))
        flow.append(Spacer(1, 4))
        for i, item in enumerate(result["roadmap"], 1):
            flow.append(KeepTogether([Paragraph(f"{i}. {item['title']}", st["req"]),
                                      Paragraph(item["detail"], st["body"]), Spacer(1, 4)]))

    if result.get("interview_topics"):
        flow.append(Paragraph("Interview topics from this job description", st["h2"]))
        for t_ in result["interview_topics"]:
            flow.append(Paragraph(f"<b>{t_['topic']}</b> ({t_['type']}) — {t_['prompt']}", st["body"]))

    flow.append(Spacer(1, 10))
    flow.append(HRFlowable(width="100%", color=HAIR, thickness=0.7, spaceAfter=6))
    flow.append(Paragraph(
        "How to read this report: it measures how well the CV evidences the requirements written in this job "
        "description. It does not model recruiter behaviour, applicant tracking systems, or hiring outcomes, "
        "and no part of it should be read as a prediction of whether you will be shortlisted. "
        "Extraction and match strength are rule-based and can be wrong; the quoted lines let you check.",
        st["foot"]))

    doc.build(flow, onFirstPage=lambda c, d: _header_footer(c, d, brand),
              onLaterPages=lambda c, d: _header_footer(c, d, brand))
    return buf.getvalue()
