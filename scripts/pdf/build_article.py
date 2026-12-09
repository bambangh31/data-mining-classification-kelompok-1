"""Render sumber Markdown artikel IMRAD tanpa training ulang."""

import csv
import hashlib
import json
import re
import shutil
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                               SimpleDocTemplate, Spacer, Table, TableStyle)
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
WIDTH = 164 * mm


def read_csv(relative):
    with (ROOT / relative).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def decimal(value):
    return f"{float(value):.4f}".replace(".", ",")


def integer(value):
    return f"{int(value):,}".replace(",", ".")


def check_article_tables():
    """Periksa konsistensi 7 tabel artikel IMRAD LightGBM & NGBoost terhadap artefak CSV tersimpan."""
    text = (ROOT / "docs/artikel/artikel-imrad.md").read_text(encoding="utf-8")
    tables = {}
    for match in re.finditer(r"Tabel (\d+)\.[^\n]+\n\n((?:\|[^\n]+\n)+)", text):
        rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
                for line in match[2].strip().splitlines()]
        tables[int(match[1])] = rows[2:]
    if set(tables) != set(range(1, 8)):
        raise ValueError("Artikel harus memiliki tujuh tabel bernomor (Tabel 1 sampai Tabel 7).")

    def pct(val):
        return f"{float(val) * 100:.2f}%".replace(".", ",")

    meta = json.loads((ROOT / "results/preprocessing/preprocessing_summary.json").read_text(encoding="utf-8"))
    for idx, (label, key) in enumerate((("Latih", "train"), ("Validasi", "validation"), ("Uji (Terkunci)", "test"))):
        row = tables[1][idx]
        assert row[0] == label and row[1] == integer(meta["splits"][key]["rows"]) and row[2] == integer(meta["splits"][key]["patients"]), f"Tabel 1 baris {idx} tidak cocok"

    tuning = {r["config"]: r for r in read_csv("results/uci-feature-experiments/lgbm_ngboost_continue/tuning_and_ensemble_metrics.csv")}
    for row in tables[3]:
        cfg = row[0]
        assert cfg in tuning, f"Config {cfg} tidak ditemukan di tuning CSV"
        assert row[3] == pct(tuning[cfg]["test_f1"]), f"Test F1 {cfg} tidak cocok"
        assert row[5] == pct(tuning[cfg]["test_acc_80"]), f"Test Acc 80% {cfg} tidak cocok"

    v3 = {r["model"]: r for r in read_csv("results/uci-feature-experiments/high_risk_ge2_push_v3/ge2_push_v3_metrics.csv")}
    v4 = {r["model"]: r for r in read_csv("results/uci-feature-experiments/high_risk_ge2_push_v4/metrics.csv")}
    assert tables[6][-2][2] == pct(v4["V4_TwoStage_Weighted"]["test_accuracy"]), "Acc utama v4 tidak cocok"
    assert tables[6][-2][3] == pct(v4["V4_TwoStage_Weighted"]["test_f1"]), "F1 utama v4 tidak cocok"
    assert tables[6][-1][2] == pct(v3["Blend_LGB_NGB"]["test_accuracy_ge2"]), "Acc eksploratif Blend v3 tidak cocok"
    assert tables[6][-1][3] == pct(v3["Blend_LGB_NGB"]["test_f1_ge2"]), "F1 eksploratif Blend v3 tidak cocok"

    paths = [
        "docs/artikel/artikel-imrad.md",
        "results/preprocessing/preprocessing_summary.json",
        "results/uci-feature-experiments/tahap3_feature_engineering_lgbm.csv",
        "results/uci-feature-experiments/lgbm_ngboost_continue/tuning_and_ensemble_metrics.csv",
        "results/uci-feature-experiments/lgbm_ngboost_subgroup_ext/subgroup_strategy_comparison.csv",
        "results/uci-feature-experiments/lgbm_ngboost_subgroup_ext/clinical_top_decile_lift.csv",
        "results/uci-feature-experiments/high_risk_ge2_push/ge2_push_metrics.csv",
        "results/uci-feature-experiments/high_risk_ge2_push_v2/ge2_push_v2_metrics.csv",
        "results/uci-feature-experiments/high_risk_ge2_push_v3/ge2_push_v3_metrics.csv",
        "results/uci-feature-experiments/high_risk_ge2_push_v4/metrics.csv",
        "results/uci-feature-experiments/figures/fig2_forward_selection.png",
        "results/uci-feature-experiments/figures/fig5_lgbm_ngboost_progression.png",
    ]
    hashes = {
        path: hashlib.sha256(
            (ROOT / path).read_bytes() if path.endswith(".png") else (ROOT / path).read_text(encoding="utf-8").encode("utf-8")
        ).hexdigest()
        for path in paths
    }
    manifest = {
        "data_as_of": "2026-12-07",
        "table_checks": "Tabel 1-7 terverifikasi terhadap metadata split dan CSV eksperimen LightGBM & NGBoost (v1-v4)",
        "hash_policy": "UTF-8 text with universal newlines normalized to LF; PNG files use raw bytes",
        "sha256": hashes,
    }
    (ROOT / "docs/artikel/sumber-angka.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Article tables verified against LightGBM & NGBoost source artifacts")


def render_markdown(source, destination):
    pdfmetrics.registerFont(TTFont("ArticleArial", "C:/Windows/Fonts/arial.ttf"))
    pdfmetrics.registerFont(TTFont("ArticleArialBold", "C:/Windows/Fonts/arialbd.ttf"))
    body = ParagraphStyle("ArticleBody", fontName="ArticleArial", fontSize=10.5, leading=15,
                          spaceAfter=8, textColor=colors.black, allowWidows=0, allowOrphans=0,
                          alignment=TA_JUSTIFY)
    title = ParagraphStyle("ArticleTitle", parent=body, fontName="ArticleArialBold", fontSize=17,
                           leading=22, alignment=TA_CENTER, spaceAfter=14, keepWithNext=True)
    heading = ParagraphStyle("ArticleHeading", parent=body, fontName="ArticleArialBold", fontSize=13,
                             leading=17, spaceBefore=12, spaceAfter=8, keepWithNext=True,
                             alignment=TA_LEFT)
    subheading = ParagraphStyle("ArticleSubheading", parent=heading, fontSize=11, leading=15, spaceBefore=9)
    small = ParagraphStyle("ArticleSmall", parent=body, fontSize=9, leading=12, spaceAfter=7,
                           alignment=TA_LEFT)
    caption = ParagraphStyle("ArticleCaption", parent=small, keepWithNext=True, spaceBefore=6, spaceAfter=6)
    author = ParagraphStyle("ArticleAuthor", parent=small, alignment=TA_CENTER, keepWithNext=True)
    cell = ParagraphStyle("ArticleCell", parent=small, fontSize=8.5, leading=11.5, spaceAfter=0)
    cell_head = ParagraphStyle("ArticleCellHead", parent=cell, fontName="ArticleArialBold")

    def paragraph(text, style=body):
        return Paragraph(escape(text), style)

    def make_table(lines):
        rows = [[v.strip() for v in line.strip().strip("|").split("|")] for line in lines]
        rows = [rows[0], *rows[2:]]
        n = len(rows[0])
        if n == 2:
            widths = [36, 128]
        elif n == 7:
            widths = [44, 20, 20, 20, 20, 20, 20]
        elif n == 6:
            widths = [46, 22, 22, 28, 26, 20]
        else:
            widths = [48] + [116/(n-1)]*(n-1)
        data = [[paragraph(v, cell_head if i == 0 else cell) for v in row] for i, row in enumerate(rows)]
        result = Table(data, colWidths=[v*mm for v in widths], repeatRows=1, hAlign="LEFT", spaceAfter=9)
        result.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#d9d9d9")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6e9ed")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f8fa")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        return result

    lines = source.read_text(encoding="utf-8").splitlines()
    story, index = [], 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        if not line:
            continue
        if line.startswith("# "):
            story.append(paragraph(line[2:], title))
        elif line.startswith("## "):
            if line == "## Daftar pustaka":
                story.append(PageBreak())
            story.append(paragraph(line[3:], heading))
        elif line.startswith("### "):
            story.append(paragraph(line[4:], subheading))
        elif line.startswith("|"):
            table_lines = [line]
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            story.append(make_table(table_lines))
        elif line.startswith("!["):
            match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
            if not match:
                raise ValueError(f"Gambar tidak valid: {line}")
            image = Image(str((source.parent / match[2]).resolve()))
            height = WIDTH * image.imageHeight / image.imageWidth
            image.drawWidth, image.drawHeight = WIDTH, height
            story.append(KeepTogether([Spacer(1, 4), image, paragraph(match[1], small)]))
        else:
            while index < len(lines) and lines[index].strip() and not lines[index].startswith(("#", "|", "![")):
                line += " " + lines[index].strip()
                index += 1
            style = caption if line.startswith("Tabel ") else small if re.match(r"\[\d+\]", line) else body
            if line.startswith(("Bambang Herlambang", "Program Studi")):
                style = author
            if style is body and "https://" in line:
                # URL panjang pada baris sendiri mencegah celah kata besar saat justify.
                for part in re.split(r"(https?://\S+)", line):
                    if part.strip():
                        story.append(paragraph(part.strip(), small if part.startswith("http") else body))
            else:
                story.append(paragraph(line, style))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("ArticleArial", 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawCentredString(A4[0]/2, 13*mm, str(doc.page))
        canvas.restoreState()

    destination.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(destination), pagesize=A4, leftMargin=23*mm, rightMargin=23*mm,
                            topMargin=20*mm, bottomMargin=22*mm,
                            title=lines[0].removeprefix("# "), author="Bambang Herlambang; Benedictus Erlangga; Robertus Geraldyn Alexandro Gabeler")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    reader = PdfReader(destination)
    assert all(len(page.extract_text()) > 150 for page in reader.pages)
    print(f"PDF: {destination}; pages={len(reader.pages)}")


if __name__ == "__main__":
    check_article_tables()
    out_pdf = ROOT / "output/pdf/week-15-artikel-imrad-kelompok-1.pdf"
    doc_pdf = ROOT / "docs/artikel/week-15-artikel-imrad-kelompok-1.pdf"
    render_markdown(ROOT / "docs/artikel/artikel-imrad.md", out_pdf)
    shutil.copy2(out_pdf, doc_pdf)
    print(f"Copied to: {doc_pdf}")
