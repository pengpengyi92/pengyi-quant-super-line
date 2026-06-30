"""
Convert Project_Update_Paradigm.md to Word (.docx) and PDF.
Run: E:/anaconda/envs/pengyi/python.exe build_docs.py
"""

from pathlib import Path
import re

BASE = Path(__file__).parent
MD_FILE = BASE / "Project_Update_Paradigm.md"
DOCX_FILE = BASE / "Project_Update_Paradigm.docx"
PDF_FILE = BASE / "Project_Update_Paradigm.pdf"

md_text = MD_FILE.read_text(encoding="utf-8")


# ── Word ──────────────────────────────────────────────────────────────────────
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

doc = Document()

# Page margins
for section in doc.sections:
    section.top_margin    = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin   = Inches(1.1)
    section.right_margin  = Inches(1.1)

# Default body font
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)

def add_heading(doc, text, level):
    sizes   = {1: 20, 2: 15, 3: 13, 4: 12}
    h = doc.add_paragraph()
    run = h.add_run(text)
    run.bold = True
    run.font.size = Pt(sizes.get(level, 11))
    if level == 1:
        run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    elif level == 2:
        run.font.color.rgb = RGBColor(0x2E, 0x74, 0xB5)
    elif level == 3:
        run.font.color.rgb = RGBColor(0x1F, 0x49, 0x7D)
    h.paragraph_format.space_before = Pt(8)
    h.paragraph_format.space_after  = Pt(2)
    return h

in_code_block = False
code_lines = []

def flush_code(doc, lines):
    if not lines:
        return
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after  = Pt(2)
    run = p.add_run("\n".join(lines))
    run.font.name = "Courier New"
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x24, 0x29, 0x2E)

for raw_line in md_text.splitlines():
    line = raw_line

    # Code block toggle
    if line.strip().startswith("```"):
        if not in_code_block:
            in_code_block = True
            code_lines = []
        else:
            in_code_block = False
            flush_code(doc, code_lines)
        continue

    if in_code_block:
        code_lines.append(line)
        continue

    # Skip HTML comments / separators
    if line.strip().startswith(">"):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.3)
        run = p.add_run(line.strip().lstrip("> "))
        run.italic = True
        run.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
        continue

    if re.match(r"^#{1,4} ", line):
        level = len(re.match(r"^(#+)", line).group(1))
        text  = re.sub(r"^#+\s*", "", line)
        add_heading(doc, text, level)
        continue

    if re.match(r"^[-•]\s+|^\d+\.\s+", line):
        bullet = re.sub(r"^[-•]\s+|^\d+\.\s+", "", line)
        bullet = re.sub(r"\*\*(.+?)\*\*", r"\1", bullet)
        bullet = re.sub(r"`(.+?)`", r"\1", bullet)
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(bullet)
        p.paragraph_format.space_after = Pt(1)
        continue

    if re.match(r"^-{3,}$", line.strip()):
        doc.add_paragraph("─" * 60)
        continue

    if line.strip() == "":
        doc.add_paragraph()
        continue

    # Table row
    if "|" in line and not line.strip().startswith("|-"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        p = doc.add_paragraph("  |  ".join(cells))
        p.paragraph_format.space_after = Pt(1)
        continue

    # Normal paragraph
    line_clean = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
    line_clean = re.sub(r"`(.+?)`", r"\1", line_clean)
    doc.add_paragraph(line_clean)

doc.save(DOCX_FILE)
print(f"Word saved: {DOCX_FILE}")


# ── PDF ───────────────────────────────────────────────────────────────────────
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                Preformatted, HRFlowable)
from reportlab.lib.enums import TA_LEFT

doc_pdf = SimpleDocTemplate(
    str(PDF_FILE), pagesize=A4,
    leftMargin=2.5*cm, rightMargin=2.5*cm,
    topMargin=2.5*cm, bottomMargin=2.5*cm,
)

styles = getSampleStyleSheet()

s_h1 = ParagraphStyle("H1", fontSize=18, textColor=colors.HexColor("#1F497D"),
                       spaceAfter=6, spaceBefore=12, fontName="Helvetica-Bold")
s_h2 = ParagraphStyle("H2", fontSize=13, textColor=colors.HexColor("#2E74B5"),
                       spaceAfter=4, spaceBefore=10, fontName="Helvetica-Bold")
s_h3 = ParagraphStyle("H3", fontSize=11, textColor=colors.HexColor("#1F497D"),
                       spaceAfter=3, spaceBefore=8, fontName="Helvetica-Bold")
s_body = ParagraphStyle("Body", fontSize=10, leading=15, spaceAfter=4,
                         fontName="Helvetica")
s_bullet = ParagraphStyle("Bullet", fontSize=10, leading=14, leftIndent=20,
                           spaceAfter=2, fontName="Helvetica",
                           bulletIndent=10)
s_code = ParagraphStyle("Code", fontSize=8.5, leading=12, leftIndent=20,
                         fontName="Courier", backColor=colors.HexColor("#F5F5F5"),
                         textColor=colors.HexColor("#24292E"), spaceAfter=4)
s_quote = ParagraphStyle("Quote", fontSize=10, leftIndent=20, textColor=colors.grey,
                          fontName="Helvetica-Oblique", spaceAfter=4)

story = []
in_code_block = False
code_lines = []

def flush_code_pdf(lines):
    if lines:
        story.append(Preformatted("\n".join(lines), s_code))

for raw_line in md_text.splitlines():
    line = raw_line

    if line.strip().startswith("```"):
        if not in_code_block:
            in_code_block = True
            code_lines = []
        else:
            in_code_block = False
            flush_code_pdf(code_lines)
        continue

    if in_code_block:
        code_lines.append(line)
        continue

    if re.match(r"^-{3,}$", line.strip()):
        story.append(HRFlowable(width="100%", thickness=0.5,
                                color=colors.HexColor("#CCCCCC"), spaceAfter=6))
        continue

    if line.strip().startswith(">"):
        text = line.strip().lstrip("> ")
        story.append(Paragraph(text, s_quote))
        continue

    if re.match(r"^# ", line):
        story.append(Paragraph(line[2:], s_h1))
        continue
    if re.match(r"^## ", line):
        story.append(Paragraph(line[3:], s_h2))
        continue
    if re.match(r"^### ", line):
        story.append(Paragraph(line[4:], s_h3))
        continue
    if re.match(r"^#### ", line):
        story.append(Paragraph(line[5:], s_h3))
        continue

    if re.match(r"^[-•□✅⬜]\s+|^\d+\.\s+", line):
        text = re.sub(r"^[-•□✅⬜]\s+|^\d+\.\s+", "• ", line)
        text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
        text = re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", text)
        story.append(Paragraph(text, s_bullet))
        continue

    if "|" in line and not line.strip().startswith("|-"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        row_text = "  |  ".join(cells)
        story.append(Paragraph(row_text, s_body))
        continue

    if line.strip() == "":
        story.append(Spacer(1, 0.2*cm))
        continue

    line_clean = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", line)
    line_clean = re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", line_clean)
    story.append(Paragraph(line_clean, s_body))

doc_pdf.build(story)
print(f"PDF  saved: {PDF_FILE}")
print("Done.")
