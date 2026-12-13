"""Render docs/artikel/artikel-imrad-en.md into both PDF and Microsoft Word (.docx)."""
from __future__ import annotations

import re
import shutil
from html import escape
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs/artikel/artikel-imrad-en.md"

OUT_PDF = ROOT / "output/pdf/final-imrad-article-group-1-en.pdf"
DEST_PDF = ROOT / "docs/artikel/final-imrad-article-group-1-en.pdf"
OUT_DOCX = ROOT / "output/artikel/final-imrad-article-group-1-en.docx"
DEST_DOCX = ROOT / "docs/artikel/final-imrad-article-group-1-en.docx"

WIDTH = 164 * mm
NAVY_HEX = "0F2942"
ALT_HEX = "F1F5F9"
BORDER_HEX = "CBD5E1"


def clean_md(text: str) -> str:
    return text.replace("`", "")


def build_pdf():
    pdfmetrics.registerFont(TTFont("ArticleArial", "C:/Windows/Fonts/arial.ttf"))
    pdfmetrics.registerFont(TTFont("ArticleArialBold", "C:/Windows/Fonts/arialbd.ttf"))
    body = ParagraphStyle(
        "ArticleBody",
        fontName="ArticleArial",
        fontSize=10.5,
        leading=15,
        spaceAfter=8,
        textColor=colors.black,
        allowWidows=0,
        allowOrphans=0,
        alignment=TA_JUSTIFY,
    )
    title = ParagraphStyle("ArticleTitle", parent=body, fontName="ArticleArialBold", fontSize=16.5, leading=21.5, alignment=TA_CENTER, spaceAfter=12, keepWithNext=True)
    heading = ParagraphStyle("ArticleHeading", parent=body, fontName="ArticleArialBold", fontSize=13, leading=17, spaceBefore=12, spaceAfter=8, keepWithNext=True, alignment=TA_LEFT)
    subheading = ParagraphStyle("ArticleSubheading", parent=heading, fontSize=11, leading=15, spaceBefore=9)
    small = ParagraphStyle("ArticleSmall", parent=body, fontSize=9, leading=12, spaceAfter=7, alignment=TA_LEFT)
    caption = ParagraphStyle("ArticleCaption", parent=small, fontName="ArticleArialBold", keepWithNext=True, spaceBefore=6, spaceAfter=6)
    author = ParagraphStyle("ArticleAuthor", parent=small, alignment=TA_CENTER, keepWithNext=True)
    cell = ParagraphStyle("ArticleCell", parent=small, fontSize=8.5, leading=11.5, spaceAfter=0)
    cell_head = ParagraphStyle("ArticleCellHead", parent=cell, fontName="ArticleArialBold")

    def paragraph(text, style=body):
        return Paragraph(escape(clean_md(text)), style)

    def make_table(lines):
        rows = [[clean_md(v.strip()) for v in line.strip().strip("|").split("|")] for line in lines]
        rows = [rows[0], *rows[2:]]
        n = len(rows[0])
        if n == 2:
            widths = [36, 128]
        elif n == 8:
            widths = [36, 16, 18, 18, 19, 19, 20, 18]
        elif n == 7:
            widths = [44, 20, 20, 20, 20, 20, 20]
        elif n == 6:
            widths = [42, 22, 22, 28, 26, 24]
        else:
            widths = [48] + [116 / (n - 1)] * (n - 1)
        data = [[paragraph(v, cell_head if i == 0 else cell) for v in row] for i, row in enumerate(rows)]
        tbl = Table(data, colWidths=[v * mm for v in widths], repeatRows=1, hAlign="LEFT", spaceAfter=9)
        tbl.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9d9d9")),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6e9ed")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f8fa")]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        return tbl

    lines = SRC.read_text(encoding="utf-8").splitlines()
    story, index = [], 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line:
            continue
        if line.startswith("# "):
            story.append(paragraph(line[2:], title))
        elif line.startswith("## "):
            if line == "## References":
                story.append(PageBreak())
            story.append(paragraph(line[3:], heading))
        elif line.startswith("### "):
            story.append(paragraph(line[4:], subheading))
        elif line.startswith("|"):
            t_lines = [line]
            while index < len(lines) and lines[index].strip().startswith("|"):
                t_lines.append(lines[index].strip())
                index += 1
            story.append(make_table(t_lines))
        elif line.startswith("!["):
            m = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
            if not m:
                raise ValueError(f"Invalid image line: {line}")
            image = Image(str((SRC.parent / m[2]).resolve()))
            height = WIDTH * image.imageHeight / image.imageWidth
            image.drawWidth, image.drawHeight = WIDTH, height
            story.append(KeepTogether([Spacer(1, 4), image, paragraph(m[1], small)]))
        else:
            while index < len(lines) and lines[index].strip() and not lines[index].startswith(("#", "|", "![")):
                line += " " + lines[index].strip()
                index += 1
            style = caption if line.startswith("Table ") else small if re.match(r"\[\d+\]", line) else body
            if line.startswith(("Bambang Herlambang", "Department of Informatics")):
                style = author
            story.append(paragraph(line, style))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("ArticleArial", 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawCentredString(A4[0] / 2, 13 * mm, str(doc.page))
        canvas.restoreState()

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=23 * mm,
        rightMargin=23 * mm,
        topMargin=20 * mm,
        bottomMargin=22 * mm,
        title=clean_md(lines[0].removeprefix("# ")),
        author="Bambang Herlambang; Benedictus Erlangga; Robertus Geraldyn Alexandro Gabeler",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    shutil.copy2(OUT_PDF, DEST_PDF)
    reader = PdfReader(OUT_PDF)
    print(f"English PDF built: {DEST_PDF}; pages={len(reader.pages)}")


def _set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def _set_cell_margins(cell, top=60, bottom=60, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table):
    tblPr = table._tbl.tblPr
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            f"</w:tblBorders>"
        )
    )


def build_docx():
    doc = Document()
    for section in doc.sections:
        section.page_width = Mm(210)
        section.page_height = Mm(297)
        section.top_margin = Mm(22)
        section.bottom_margin = Mm(22)
        section.left_margin = Mm(23)
        section.right_margin = Mm(23)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    lines = SRC.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(10)
            r = p.add_run(clean_md(line[2:]))
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(15)
            r.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)
        elif line.startswith("## "):
            if line == "## References":
                doc.add_page_break()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(clean_md(line[3:]))
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(12.5)
            r.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)
        elif line.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(clean_md(line[4:]))
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(11.5)
            r.font.color.rgb = RGBColor(0x0E, 0x7C, 0x7B)
        elif line.startswith("|"):
            tbl_lines = [line]
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            parsed = [[clean_md(c.strip()) for c in ln.strip().strip("|").split("|")] for ln in tbl_lines]
            rows = [parsed[0], *parsed[2:]]
            table = doc.add_table(rows=len(rows), cols=len(rows[0]))
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            _set_table_borders(table)
            for r_idx, row in enumerate(rows):
                for c_idx, val in enumerate(row):
                    cell = table.cell(r_idx, c_idx)
                    _set_cell_margins(cell)
                    if r_idx == 0:
                        _set_cell_shading(cell, NAVY_HEX)
                    elif r_idx % 2 == 0:
                        _set_cell_shading(cell, ALT_HEX)
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    run = p.add_run(val)
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(9)
                    run.bold = r_idx == 0
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if r_idx == 0 else RGBColor(0x1E, 0x29, 0x3B)
            doc.add_paragraph().paragraph_format.space_after = Pt(4)
        elif line.startswith("!["):
            m = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
            if not m:
                continue
            caption, rel = clean_md(m[1]), m[2]
            img_path = (SRC.parent / rel).resolve()
            p_img = doc.add_paragraph()
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(6)
            p_img.paragraph_format.space_after = Pt(3)
            p_img.add_run().add_picture(str(img_path), width=Inches(6.2))
            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.paragraph_format.space_after = Pt(8)
            rc = p_cap.add_run(caption)
            rc.italic = True
            rc.font.name = "Times New Roman"
            rc.font.size = Pt(9.5)
        else:
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "![")):
                line += " " + lines[i].strip()
                i += 1
            text = clean_md(line)
            p = doc.add_paragraph()
            if text.startswith(("Bambang Herlambang", "Department of Informatics")):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(3)
                r = p.add_run(text)
                r.font.name = "Times New Roman"
                r.font.size = Pt(10)
            elif text.startswith("Table "):
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.keep_with_next = True
                r = p.add_run(text)
                r.bold = True
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.5)
            elif re.match(r"^\[\d+\]", text):
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_after = Pt(5)
                r = p.add_run(text)
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.5)
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_after = Pt(6)
                p.paragraph_format.line_spacing = 1.15
                r = p.add_run(text)
                r.font.name = "Times New Roman"
                r.font.size = Pt(11)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT_DOCX))
    shutil.copy2(OUT_DOCX, DEST_DOCX)
    print(f"English DOCX built: {DEST_DOCX}")


if __name__ == "__main__":
    build_pdf()
    build_docx()
