"""Konversi docs/artikel/artikel-imrad.md menjadi dokumen Microsoft Word (.docx) bergaya jurnal."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs/artikel/artikel-imrad.md"
OUT = ROOT / "output/artikel/week-15-artikel-imrad-kelompok-1.docx"
DEST = ROOT / "docs/artikel/week-15-artikel-imrad-kelompok-1.docx"
OUT.parent.mkdir(parents=True, exist_ok=True)
DEST.parent.mkdir(parents=True, exist_ok=True)

NAVY_HEX = "0F2942"
ALT_HEX = "F1F5F9"
BORDER_HEX = "CBD5E1"


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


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
            r = p.add_run(line[2:])
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(15)
            r.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)

        elif line.startswith("## "):
            if line == "## Daftar pustaka":
                doc.add_page_break()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(line[3:])
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(12.5)
            r.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)

        elif line.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(line[4:])
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(11.5)
            r.font.color.rgb = RGBColor(0x0E, 0x7C, 0x7B)

        elif line.startswith("|"):
            tbl_lines = [line]
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            parsed = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in tbl_lines]
            rows = [parsed[0], *parsed[2:]]
            table = doc.add_table(rows=len(rows), cols=len(rows[0]))
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            set_table_borders(table)
            for r_idx, row in enumerate(rows):
                for c_idx, val in enumerate(row):
                    cell = table.cell(r_idx, c_idx)
                    set_cell_margins(cell)
                    if r_idx == 0:
                        set_cell_shading(cell, NAVY_HEX)
                    elif r_idx % 2 == 0:
                        set_cell_shading(cell, ALT_HEX)
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    run = p.add_run(val)
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(9)
                    run.bold = r_idx == 0
                    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if r_idx == 0 else RGBColor(0x1E, 0x29, 0x3B)
            sp = doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(4)

        elif line.startswith("!["):
            m = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
            if not m:
                continue
            caption, rel = m[1], m[2]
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
            p = doc.add_paragraph()
            if line.startswith(("Bambang Herlambang", "Program Studi")):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(3)
                r = p.add_run(line)
                r.font.name = "Times New Roman"
                r.font.size = Pt(10)
            elif line.startswith("Tabel "):
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.keep_with_next = True
                r = p.add_run(line)
                r.bold = True
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.5)
            elif re.match(r"^\[\d+\]", line):
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                p.paragraph_format.space_after = Pt(5)
                r = p.add_run(line)
                r.font.name = "Times New Roman"
                r.font.size = Pt(9.5)
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.space_after = Pt(6)
                p.paragraph_format.line_spacing = 1.15
                r = p.add_run(line)
                r.font.name = "Times New Roman"
                r.font.size = Pt(11)

    doc.save(str(OUT))
    shutil.copy2(OUT, DEST)
    print(f"DOCX built: {OUT}; copied to: {DEST}")


if __name__ == "__main__":
    build_docx()
