"""Bangun Slide Presentasi UAS Week 16 dalam format PowerPoint (.pptx, 16:9 widescreen, 100% editable)."""
from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/presentasi/week-16-presentasi-uas-kelompok-1.pptx"
DEST = ROOT / "docs/presentasi/week-16-presentasi-uas-kelompok-1.pptx"
OUT.parent.mkdir(parents=True, exist_ok=True)
DEST.parent.mkdir(parents=True, exist_ok=True)

GITHUB_URL = "https://github.com/bambangh31/data-mining-classification-kelompok-1"
TOTAL_SLIDES = 11

NAVY = RGBColor(0x0F, 0x29, 0x42)
NAVY_MID = RGBColor(0x1E, 0x3A, 0x5F)
TEAL = RGBColor(0x0E, 0x7C, 0x7B)
CYAN_LIGHT = RGBColor(0x5E, 0xEA, 0xD4)
AMBER = RGBColor(0xD9, 0x77, 0x06)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
LIGHT_TEXT = RGBColor(0xCB, 0xD5, 0xE1)
BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
SOFT_TEAL = RGBColor(0xE6, 0xF4, 0xF1)
SOFT_AMBER = RGBColor(0xFE, 0xF3, 0xC7)
ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)

FONT_NAME = "Arial"


def set_slide_bg(slide, color: RGBColor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color: RGBColor, line_color: RGBColor | None = None, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(0.9)
    else:
        shp.line.fill.background()
    if rounded:
        try:
            shp.adjustments[0] = 0.04
        except Exception:
            pass
    return shp


def add_textbox(slide, left, top, width, height, text="", font_size=12, bold=False, color=SLATE, align=PP_ALIGN.LEFT, hyperlink: str | None = None):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT_NAME
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    if hyperlink:
        tb.click_action.hyperlink.address = hyperlink
    return tb


def add_header(slide, slide_no: int, title: str, subtitle: str):
    set_slide_bg(slide, BG_LIGHT)
    add_rect(slide, 0, 0, 13.333, 1.0, NAVY)
    add_rect(slide, 0, 1.0, 13.333, 0.06, TEAL)
    add_textbox(slide, 0.5, 0.14, 12.3, 0.42, title, font_size=21, bold=True, color=WHITE)
    add_textbox(slide, 0.5, 0.57, 12.3, 0.32, subtitle, font_size=11.5, bold=False, color=LIGHT_TEXT)
    # Footer
    add_textbox(
        slide,
        0.5,
        7.12,
        10.0,
        0.28,
        "Data Mining | Kelompok 1 | Prediksi Readmission 30 Hari Pasien Diabetes (LightGBM & NGBoost)",
        font_size=9,
        color=MUTED,
    )
    add_textbox(slide, 11.4, 7.12, 1.43, 0.28, f"Slide {slide_no} / {TOTAL_SLIDES}", font_size=9, color=MUTED, align=PP_ALIGN.RIGHT)


def add_card(slide, left, top, width, height, title="", accent=TEAL, bg=WHITE):
    add_rect(slide, left, top, width, height, bg, line_color=BORDER, rounded=True)
    if accent is not None:
        add_rect(slide, left + 0.04, top, width - 0.08, 0.06, accent)
    if title:
        add_textbox(slide, left + 0.18, top + 0.12, width - 0.36, 0.34, title, font_size=13.5, bold=True, color=NAVY)


def add_kpi(slide, left, top, width, height, label: str, value: str, sub: str, accent=TEAL):
    add_card(slide, left, top, width, height, accent=accent)
    add_textbox(slide, left + 0.16, top + 0.12, width - 0.32, 0.24, label, font_size=9.5, bold=True, color=MUTED)
    add_textbox(slide, left + 0.16, top + 0.38, width - 0.32, 0.48, value, font_size=24, bold=True, color=NAVY)
    add_textbox(slide, left + 0.16, top + height - 0.34, width - 0.32, 0.26, sub, font_size=9.5, color=SLATE)


def add_bullets(slide, left, top, width, height, items: list[tuple[str, str]], font_size=11.0):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(6)
        r_bul = p.add_run()
        r_bul.text = "•  "
        r_bul.font.name = FONT_NAME
        r_bul.font.size = Pt(font_size)
        r_bul.font.bold = True
        r_bul.font.color.rgb = TEAL
        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_NAME
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = NAVY
        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_NAME
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = SLATE


def add_table(slide, left, top, width, height, rows: list[list[str]], col_ratios: list[float], font_size=9.5):
    nrows, ncols = len(rows), len(rows[0])
    tbl_shape = slide.shapes.add_table(nrows, ncols, Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    total_r = sum(col_ratios)
    for j, r in enumerate(col_ratios):
        tbl.columns[j].width = Inches(width * (r / total_r))
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            cell.fill.solid()
            if i == 0:
                cell.fill.fore_color.rgb = NAVY
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 == 1 else ROW_ALT
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            run = p.add_run()
            run.text = str(val)
            run.font.name = FONT_NAME
            run.font.size = Pt(font_size)
            run.font.bold = i == 0
            run.font.color.rgb = WHITE if i == 0 else SLATE
    return tbl_shape


def add_picture_fit(slide, rel_path: str, left, top, max_w, max_h):
    full = ROOT / rel_path
    with PILImage.open(full) as im:
        iw, ih = im.size
    ratio = iw / ih
    w, h = max_w, max_w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    cx = left + (max_w - w) / 2
    cy = top + (max_h - h) / 2
    slide.shapes.add_picture(str(full), Inches(cx), Inches(cy), width=Inches(w), height=Inches(h))


def build_pptx():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==========================================================================
    # SLIDE 1: COVER
    # ==========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, NAVY)
    add_rect(s1, 0, 0, 0.30, 7.5, TEAL)
    add_rect(s1, 0.30, 0, 0.08, 7.5, AMBER)

    add_textbox(s1, 0.88, 0.82, 8.8, 0.35, "PRESENTASI UAS  |  MATA KULIAH DATA MINING  |  WEEK 16", font_size=12, bold=True, color=RGBColor(0x94, 0xA3, 0xB8))
    add_textbox(
        s1,
        0.88,
        1.28,
        8.7,
        2.15,
        "Optimasi Fitur Klinis, Penyetelan Ambang, dan Kohort Risiko Tinggi untuk Prediksi Readmission 30 Hari Pasien Diabetes",
        font_size=30,
        bold=True,
        color=WHITE,
    )
    add_textbox(s1, 0.88, 3.48, 8.8, 0.4, "Fokus Algoritma: LightGBM & NGBoost  |  Dataset UCI Diabetes 130-US Hospitals", font_size=15, bold=True, color=CYAN_LIGHT)

    # Logo card
    add_rect(s1, 10.0, 1.05, 2.65, 2.65, WHITE, rounded=True)
    add_picture_fit(s1, "docs/assets/logo-ukwms.png", 10.2, 1.25, 2.25, 2.25)

    # Team & lecturer info box
    add_rect(s1, 0.88, 4.48, 11.77, 2.22, NAVY_MID, rounded=True)
    add_textbox(s1, 1.18, 4.65, 5.2, 0.32, "Disusun oleh Kelompok 1:", font_size=12, bold=True, color=WHITE)
    add_textbox(
        s1,
        1.18,
        4.98,
        5.5,
        1.1,
        "•  Bambang Herlambang (5803024019)\n•  Benedictus Erlangga (5803024011)\n•  Robertus Geraldyn Alexandro Gabeler (5803024025)",
        font_size=12,
        color=WHITE,
    )
    add_textbox(s1, 6.7, 4.65, 5.6, 0.32, "Dosen Pengampu:", font_size=12, bold=True, color=WHITE)
    add_textbox(s1, 6.7, 4.98, 5.6, 0.34, "Ir. Devi Dwi Purwanto, S.Kom., M.Kom., CQAI., IPM.", font_size=12, color=WHITE)
    add_textbox(
        s1,
        6.7,
        5.42,
        5.6,
        0.6,
        "Program Studi Informatika — Fakultas Teknik\nUniversitas Katolik Widya Mandala Surabaya  |  2026",
        font_size=11,
        color=LIGHT_TEXT,
    )
    add_textbox(
        s1,
        1.18,
        6.18,
        11.2,
        0.34,
        f"GitHub Repository:  {GITHUB_URL}",
        font_size=11,
        bold=True,
        color=CYAN_LIGHT,
        hyperlink=GITHUB_URL,
    )

    # ==========================================================================
    # SLIDE 2: LATAR BELAKANG & RUMUSAN MASALAH
    # ==========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, 2, "Latar Belakang & Rumusan Masalah", "Mengapa pendekatan awal (SVD32 + ROS) belum cukup dan apa target optimasi UAS")
    add_card(s2, 0.5, 1.32, 6.0, 3.48, "Tantangan Klinis & Temuan Awal (Week 12–13)", accent=AMBER)
    add_bullets(
        s2,
        0.68,
        1.82,
        5.62,
        2.85,
        [
            ("Target Biner Kritis:", "Mengenali kunjungan pasien diabetes yang mengalami readmission < 30 hari saat pulang (at discharge)."),
            ("Ketidakseimbangan Ekstrem:", "Hanya 11,56% kunjungan positif; akurasi mentah mudah menipu jika hanya menebak kelas mayoritas."),
            ("Risiko Patient Leakage:", "71.518 pasien muncul berulang (101.766 kunjungan); split acak per kunjungan menyebabkan kebocoran."),
            ("Temuan Awal:", "NGBoost SVD32 hanya mencapai F1 26,06% (recall inpatient=0 cuma 3,28%); ROS tidak menaikkan F1 setelah ambang disetarakan (25,34% vs 25,40%)."),
        ],
        font_size=10.8,
    )

    add_card(s2, 6.78, 1.32, 6.05, 3.48, "3 Pertanyaan Penelitian (Revisi & UAS)", accent=TEAL)
    add_bullets(
        s2,
        6.96,
        1.82,
        5.68,
        2.85,
        [
            ("RQ1 (Seleksi & FE Klinis):", "Seberapa besar kenaikan performa melalui seleksi bertahap (43 → 16), fitur klinis & riwayat kausal (Top-35/40) tanpa kebocoran data?"),
            ("RQ2 (Penghapusan SVD32):", "Apakah melatih NGBoost langsung pada fitur kompak (Direct Depth 5) memulihkan recall pasien tanpa riwayat rawat inap?"),
            ("RQ3 (Kohort Risiko Tinggi):", "Sejauh mana F1 pada number_inpatient ≥ 2 dapat melampaui Dummy (37,01%), dan bagaimana sensitivitasnya pada ≥ 5 & ≥ 6?"),
        ],
        font_size=10.8,
    )

    add_card(s2, 0.5, 5.02, 12.33, 1.85, "Prinsip Metodologi & Integritas Evaluasi", accent=NAVY, bg=SOFT_TEAL)
    add_bullets(
        s2,
        0.68,
        5.50,
        11.95,
        1.25,
        [
            ("100% Data Asli:", "Seluruh fitur baru diturunkan dari kolom asli UCI Diabetes + IDS_mapping.csv (tanpa data sintetis)."),
            ("Zero Leakage:", "Split patient-disjoint identik sejak Week 11; fitur riwayat kausal strictly prior; OOF target encoding hanya dari train."),
            ("Standar TRIPOD+AI:", "Memisahkan tegas angka utama terpilih pra-uji (41,17%), puncak uji eksploratif (41,29%), dan skor validasi semata (41,43%)."),
        ],
        font_size=10.5,
    )

    # ==========================================================================
    # SLIDE 3: DATASET, COHORT & SPLIT ANTI-LEAKAGE
    # ==========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, 3, "Dataset, Pembagian Pasien, dan Pencegahan Kebocoran", "UCI Diabetes 130-US Hospitals (1999–2008) dengan GroupShuffleSplit (seed 42)")
    add_kpi(s3, 0.50, 1.32, 2.88, 1.32, "DATA VALID (COHORT)", "100.114", "1.652 meninggal/hospice dibuang", NAVY)
    add_kpi(s3, 3.65, 1.32, 2.88, 1.32, "PASIEN UNIK", "71.518", "Overlap pasien antarset = 0", TEAL)
    add_kpi(s3, 6.80, 1.32, 2.88, 1.32, "PREVALENSI UJI", "11,56%", "1.731 positif dari 14.978 uji", AMBER)
    add_kpi(s3, 9.95, 1.32, 2.88, 1.32, "SUB-GRUP RISIKO >= 2", "22,71%", "501 positif dari 2.206 uji", TEAL)

    add_table(
        s3,
        0.5,
        2.86,
        12.33,
        1.92,
        [
            ["Set Data", "Kunjungan", "Pasien Unik", "Negatif (0)", "Positif (<30)", "Prevalensi", "Overlap Pasien"],
            ["Train", "70.071", "49.307", "62.104", "7.967", "11,37%", "0"],
            ["Validation", "15.065", "10.566", "13.406", "1.659", "11,01%", "0"],
            ["Test (Terkunci)", "14.978", "10.566", "13.247", "1.731", "11,56%", "0"],
            ["Sub-Grup Test >= 2", "2.206", "1.148", "1.705", "501", "22,71%", "0 (subset test)"],
        ],
        [2.0, 1.4, 1.45, 1.45, 1.5, 1.45, 2.3],
        font_size=10.2,
    )

    add_card(s3, 0.5, 5.02, 12.33, 1.85, "Mekanisme Pencegahan Kebocoran (Anti-Leakage Guardrails)", accent=NAVY)
    add_bullets(
        s3,
        0.68,
        5.50,
        11.95,
        1.25,
        [
            ("Fitur Riwayat Kausal (41 + 5 fitur eskalasi):", "Diurutkan per patient_nbr berdasarkan encounter_id, lalu di-shift sehingga hanya menghitung kunjungan sebelum indeks saat ini (strictly prior)."),
            ("OOF Target & Frequency Encoding (10 fitur):", "Dihitung dengan GroupKFold berbasis pasien di dalam set train saja, lalu dipetakan ke validation dan test."),
            ("Pemilihan Ambang OOF/Validasi:", "Seluruh ambang (F1_Optimal, HighAcc_80pct, dan ambang kohort ≥ 2) ditetapkan sebelum evaluasi pada set uji."),
        ],
        font_size=10.3,
    )

    # ==========================================================================
    # SLIDE 4: SELEKSI FITUR & REKAYASA FITUR KLINIS
    # ==========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, 4, "Seleksi Fitur Bertahap & Rekayasa Fitur Klinis", "Dari 43 fitur mentah -> 16 inti -> 85 kausal/OOF -> Top-35 & Top-40")
    add_card(s4, 0.5, 1.32, 7.5, 5.52, "Kurva Forward Selection & Pruning LightGBM (Validasi)", accent=TEAL)
    add_picture_fit(s4, "results/uci-feature-experiments/figures/fig2_forward_selection.png", 0.65, 1.82, 7.2, 4.82)

    add_card(s4, 8.25, 1.32, 4.58, 5.52, "Ringkasan 4 Tahap Fitur", accent=NAVY)
    add_bullets(
        s4,
        8.42,
        1.85,
        4.22,
        4.8,
        [
            ("1. Audit Korelasi:", "Prediktor terkuat adalah number_inpatient (V=0,1328), discharge_disposition_id (0,1147), diag_1 (0,1074), diag_3 (0,0840)."),
            ("2. Forward Selection:", "22 langkah pruning memangkas 43 → 16 fitur inti (Val F1 28,57%, AUC 0,6776)."),
            ("3. Ablasi FE1–FE5:", "Gabungan FE1 (status pulang) + FE2 (ICD-9/komorbid) + FE3 (regimen obat) = 34 fitur (Val F1 29,00%, AUC 0,6796)."),
            ("4. Kausal & Pruning:", "Tambah 41 fitur riwayat kausal + 10 OOF → 85 fitur, pangkas berbasis gain menjadi Top-35 (cegah overfitting kontrol negatif 119 fitur) dan Top-40 (+5 eskalasi kekambuhan untuk kohort ≥ 2)."),
        ],
        font_size=10.4,
    )

    # ==========================================================================
    # SLIDE 5: ARSITEKTUR PEMODELAN LIGHTGBM & NGBOOST
    # ==========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, 5, "Arsitektur Pemodelan: LightGBM & NGBoost Direct D5", "Menghapus bottleneck SVD32 dan menyelaraskan kebijakan ambang OOF")
    add_card(s5, 0.5, 1.32, 6.0, 3.05, "LightGBM (4 Konfigurasi + Two-Stage)", accent=TEAL)
    add_bullets(
        s5,
        0.68,
        1.80,
        5.62,
        2.45,
        [
            ("Handling Kategorikal & Regularisasi:", "Default31, Shallow15_Reg, Balanced23, dan ExtraTrees31 pada fitur kompak Top-35."),
            ("Kebijakan Ambang Ganda OOF:", "F1_Optimal (maksimalkan F1 positif) & HighAcc_80pct (jaga akurasi uji ≥ 80%)."),
            ("Ambang Per Sub-Grup:", "Ambang terpisah untuk inpatient = 0, 1, 2+ (0,137 / 0,123 / 0,167) menaikkan F1 keseluruhan ke 30,93%."),
            ("Khusus Kohort ≥ 2:", "10-fold CV, arsitektur dua tahap berbobot (V4_TwoStage_Weighted)."),
        ],
        font_size=10.5,
    )

    add_card(s5, 6.78, 1.32, 6.05, 3.05, "NGBoost Direct Depth 5 (Tanpa SVD32)", accent=AMBER)
    add_bullets(
        s5,
        6.96,
        1.80,
        5.68,
        2.45,
        [
            ("Mengapa SVD32 Dibuang?", "Proyeksi linear 32 dimensi menghilangkan interaksi klinis penting dan membuat recall inpatient=0 anjlok ke 3,28%."),
            ("Direct Tree Depth 3, 4, 5:", "Melatih NGBoost langsung pada Top-35/Top-40 fitur dengan natural gradient probabilistik."),
            ("Hasil Lonjakan:", "Test F1 melonjak +4,40 poin dari 26,06% (Week 12) ke 30,46%, ROC-AUC naik ke 0,6914."),
            ("Sinergi Ensemble:", "Blend & Stacking LightGBM + NGBoost mencetak rekor ROC-AUC keseluruhan 0,6956 dan F1 ≥ 2 41,29%."),
        ],
        font_size=10.5,
    )

    add_card(s5, 0.5, 4.56, 12.33, 2.30, "Perbandingan Ringkas Baseline Week 12 vs Optimasi UAS (Whole-Cohort Test = 14.978)", accent=NAVY)
    add_table(
        s5,
        0.68,
        5.04,
        11.96,
        1.68,
        [
            ["Tahap / Model", "Representasi Fitur", "Test Acc", "Test F1", "Test ROC-AUC", "Catatan Utama"],
            ["Baseline Week 12 (NGBoost)", "1.222 OHE -> SVD32", "75,70%", "26,06%", "0,6589", "Recall inpatient=0 hanya 3,28%"],
            ["UAS: NGBoost Direct D5", "Top-35 Kausal (Direct)", "74,72%", "30,46%", "0,6914", "+4,40 pt F1; Recall inpatient=0 -> 20,98%"],
            ["UAS: LightGBM (HighAcc)", "Top-35 Kausal", "80,85%", "30,32%", "0,6925", "Akurasi tertinggi > 80% tanpa drop F1"],
            ["UAS: LightGBM (Sub-Grup)", "Top-35 Kausal + 3 Thr", "74,75%", "30,93%", "0,6928", "+10,21 pt di atas Dummy (20,72%); ECE 0,0035"],
        ],
        [2.5, 2.0, 1.1, 1.0, 1.3, 3.8],
        font_size=9.3,
    )

    # ==========================================================================
    # SLIDE 6: HASIL WHOLE-COHORT (14.978 UJI)
    # ==========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, 6, "Hasil Evaluasi Keseluruhan Kohort (14.978 Kunjungan Uji)", "Peningkatan konsisten pada Accuracy, F1 Positif, dan ROC-AUC")
    add_kpi(s6, 0.50, 1.32, 2.88, 1.28, "TEST ACCURACY (LGB)", "80,85%", "LGB_T3_Balanced23 (HighAcc)", NAVY)
    add_kpi(s6, 3.65, 1.32, 2.88, 1.28, "TEST F1 KESELURUHAN", "30,93%", "+10,21 pt di atas Dummy 20,72%", TEAL)
    add_kpi(s6, 6.80, 1.32, 2.88, 1.28, "NGBOOST DIRECT D5", "30,46%", "Naik +4,40 pt dari Week 12", AMBER)
    add_kpi(s6, 9.95, 1.32, 2.88, 1.28, "TEST ROC-AUC TERBAIK", "0,6956", "Blend LGB + NGB v3 (Top-40)", TEAL)

    add_card(s6, 0.5, 2.82, 12.33, 4.02, "Progres Performa LightGBM & NGBoost dari Baseline 43 Fitur hingga Top-35", accent=NAVY)
    add_picture_fit(s6, "results/uci-feature-experiments/figures/fig5_lgbm_ngboost_progression.png", 0.7, 3.30, 11.9, 3.40)

    # ==========================================================================
    # SLIDE 7: ERROR ANALYSIS SUB-GRUP & TOP-DECILE LIFT
    # ==========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, 7, "Analisis Kesalahan Sub-Grup & Prioritisasi Klinis", "Perbaikan recall pasien baru (>6x) dan efisiensi tindak lanjut Top-5% (Lift 3,20x)")
    add_card(s7, 0.5, 1.32, 6.0, 3.08, "Recall NGBoost pada Pasien Tanpa Riwayat Rawat Inap", accent=AMBER)
    add_table(
        s7,
        0.66,
        1.80,
        5.68,
        1.85,
        [
            ["Grup Inpatient (n_test)", "LGB Rec / F1", "NGB D5 Rec / F1", "Perbaikan"],
            ["0 (n = 10.013; 853 pos)", "19,93% / 21,17%", "20,98% / 21,03%", "NGB naik >6x (3,28%->20,98%)"],
            ["1 (n = 2.759; 377 pos)", "36,60% / 27,06%", "50,66% / 28,96%", "NGB unggul F1 di grup 1"],
            ["2+ (n = 2.206; 501 pos)", "86,83% / 39,28%", "91,62% / 37,89%", "Landasan optimasi kohort >= 2"],
        ],
        [1.8, 1.25, 1.28, 1.35],
        font_size=8.6,
    )
    add_bullets(
        s7,
        0.68,
        3.82,
        5.62,
        0.5,
        [("Kalibrasi Terjaga:", "LightGBM Brier 0,0959 & ECE 0,0035; NGBoost D5 Brier 0,0964 & ECE 0,0116.")],
        font_size=9.8,
    )

    add_card(s7, 6.78, 1.32, 6.05, 3.08, "Clinical Top-Decile Lift (LightGBM Top-35)", accent=TEAL)
    add_table(
        s7,
        6.94,
        1.80,
        5.72,
        2.10,
        [
            ["Peringkat Risiko", "Ditandai", "TP", "PPV (Prec)", "Recall", "Lift"],
            ["Top 5% tertinggi", "749", "277", "36,98%", "16,00%", "3,20x"],
            ["Top 10% tertinggi", "1.498", "455", "30,37%", "26,29%", "2,63x"],
            ["Top 20% tertinggi", "2.996", "721", "24,07%", "41,65%", "2,08x"],
            ["Acak (Base Rate)", "14.978", "1.731", "11,56%", "100%", "1,00x"],
        ],
        [1.6, 0.85, 0.65, 0.95, 0.85, 0.8],
        font_size=9.2,
    )

    add_card(s7, 0.5, 4.64, 12.33, 2.20, "Makna Operasional bagi Rumah Sakit", accent=NAVY, bg=SOFT_TEAL)
    add_bullets(
        s7,
        0.68,
        5.12,
        11.95,
        1.55,
        [
            ("Prioritisasi Top-5%:", "Meninjau 5% pasien berisiko tertinggi (749 dari 14.978 kunjungan) sudah menangkap 277 kasus readmission dengan kepadatan 3,20 kali lipat dibanding pemilihan acak."),
            ("Kapasitas Top-10%:", "Dengan meninjau 10% kunjungan (1.498 pasien), model menangkap lebih dari seperempat (26,29%) seluruh kejadian readmission 30 hari."),
            ("Ambang Fleksibel:", "Peringkat probabilitas terkalibrasi (ECE 0,0035) memungkinkan rumah sakit menyesuaikan ambang sesuai kapasitas tim perawat tindak lanjut."),
        ],
        font_size=10.6,
    )

    # ==========================================================================
    # SLIDE 8: OPTIMASI KOHORT RISIKO TINGGI (>= 2, v1-v4)
    # ==========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, 8, "Optimasi Kohort Risiko Tinggi (number_inpatient >= 2)", "Progres terukur v1 hingga v4 pada 2.206 kunjungan uji (501 positif; Dummy 37,01%)")
    add_kpi(s8, 0.50, 1.32, 2.88, 1.24, "DUMMY KOHORT >= 2", "37,01%", "Semua 2.206 ditandai positif", SLATE)
    add_kpi(s8, 3.65, 1.32, 2.88, 1.24, "UTAMA PRA-UJI (v4)", "41,17%", "LightGBM TwoStage Weighted", TEAL)
    add_kpi(s8, 6.80, 1.32, 2.88, 1.24, "PUNCAK EKSPLORATIF", "41,29%", "Blend LGB + NGB v3 (+4,28 pt)", AMBER)
    add_kpi(s8, 9.95, 1.32, 2.88, 1.24, "NGBOOST TUNGGAL", "39,84%", "NGBoost D5 v3 (+2,83 pt)", NAVY)

    add_table(
        s8,
        0.5,
        2.78,
        12.33,
        4.05,
        [
            ["Tahap & Model", "Fitur / Strategi", "Val F1", "Test Acc", "Test F1", "Prec / Rec Uji", "AUC >=2 (All)", "Delta Dummy"],
            ["Dummy (All Positive)", "Baseline semua positif", "36,62%", "22,71%", "37,01%", "22,71% / 100%", "0,5000 (-)", "0,00 poin"],
            ["Baseline Top-35 (LGB)", "Global threshold", "-", "39,03%", "39,28%", "25,38% / 86,83%", "0,6360 (-)", "+2,27 poin"],
            ["v1: LGB_Global_w1", "70k latih + thr OOF >=2", "39,44%", "46,01%", "40,18%", "26,85% / 79,84%", "0,6413 (-)", "+3,17 poin"],
            ["v2: NGB5_Top40_D5_w1", "Top-40 (+5 eskalasi)", "38,56%", "46,51%", "39,73%", "26,70% / 77,64%", "0,6326 (0,6919)", "+2,72 poin"],
            ["v2: Stack LGB + NGB", "10-fold LGB + NGB Stack", "39,18%", "53,58%", "41,01%", "28,83% / 71,06%", "0,6428 (0,6955)", "+4,00 poin"],
            ["v3: LGB_Full_TwoStage", "Terpilih pra-uji v3", "41,29%", "55,26%", "40,86%", "29,20% / 68,06%", "0,6422 (0,6926)", "+3,85 poin"],
            ["v4: TwoStage Weighted", "Utama pra-uji v4 (Main)", "41,05%", "53,63%", "41,17%", "28,92% / 71,46%", "0,6336 (-)", "+4,16 poin"],
            ["v3: Blend LGB + NGB", "Puncak uji eksploratif", "40,08%", "57,07%", "41,29%", "29,95% / 66,47%", "0,6451 (0,6956)", "+4,28 poin"],
        ],
        [2.05, 1.95, 0.95, 0.98, 1.0, 1.75, 1.85, 1.3],
        font_size=9.2,
    )

    # ==========================================================================
    # SLIDE 9: INTEGRITAS ILMIAH (TRIPOD+AI) & SENSITIVITAS >=5 / >=6
    # ==========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, 9, "Integritas Pelaporan (TRIPOD+AI) & Sensitivitas Sub-Kelompok", "Membedakan skor utama, eksploratif, validasi, serta batas efektif kohort")
    add_card(s9, 0.5, 1.32, 12.33, 2.95, "3 Angka pada Kohort >= 2 yang Wajib Dibedakan Secara Transparan", accent=NAVY)
    add_bullets(
        s9,
        0.68,
        1.82,
        11.95,
        2.3,
        [
            ("1. Angka Utama Jurnal — 41,17% (V4_TwoStage_Weighted, LightGBM):", "Model & ambang dipilih sebelum melihat set uji (kriteria gabungan validasi + OOF). Menangkap +17 readmission dibanding v3 (358 vs 341), meski IK 95% selisih F1 (-0,96 s.d. +1,63 poin) belum signifikan secara statistik."),
            ("2. Puncak Uji Eksploratif — 41,29% (Blend LightGBM + NGBoost v3):", "Skor F1 uji tertinggi (+4,28 poin di atas Dummy) sekaligus ROC-AUC keseluruhan tertinggi 0,6956. Dilaporkan pada tabel perbandingan kandidat sebagai hasil eksploratif."),
            ("3. Skor Validasi Semata — 41,43% (BUKAN Skor Uji):", "Berasal dari pencarian cutoff langsung di validasi (0,1981 pada v4). Saat diterapkan ke set uji, F1-nya turun ke 39,85% (overfitting ambang) sehingga tidak dilaporkan sebagai rekor uji."),
        ],
        font_size=10.6,
    )

    add_card(s9, 0.5, 4.50, 12.33, 2.35, "Mengapa Tidak Mempersempit Kohort ke >= 5 atau >= 6? (Uji Sensitivitas)", accent=AMBER, bg=SOFT_AMBER)
    add_table(
        s9,
        0.68,
        5.00,
        11.96,
        1.65,
        [
            ["Kohort Uji", "Kunjungan / Pasien", "Positif (<30)", "F1 Terbaik (v3)", "F1 Dummy", "Selisih vs Dummy", "Kesimpulan Operasional"],
            ["inpatient >= 2", "2.206 / 1.148", "501 (22,71%)", "41,29% (Main 41,17%)", "37,01%", "+4,28 poin", "Unggul bermakna; layak prioritisasi"],
            ["inpatient >= 5", "298 / 139", "115 (38,59%)", "55,96% (Stack LGB)", "55,69%", "+0,27 poin", "Hanya kurangi 2 alarm palsu (183 -> 181)"],
            ["inpatient >= 6", "162 / 81", "63 (38,89%)", "56,00% (Blend v3)", "56,00%", "0,00 poin", "Semua ditandai positif (identik Dummy)"],
        ],
        [1.45, 1.5, 1.4, 1.85, 1.05, 1.4, 3.3],
        font_size=9.2,
    )

    # ==========================================================================
    # SLIDE 10: KESIMPULAN & KETERBATASAN
    # ==========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, 10, "Kesimpulan & Keterbatasan Penelitian", "Ringkasan kontribusi utama dan batasan ilmiah dataset UCI Diabetes")
    add_card(s10, 0.5, 1.32, 6.0, 5.52, "4 Kesimpulan Utama", accent=TEAL)
    add_bullets(
        s10,
        0.68,
        1.84,
        5.62,
        4.7,
        [
            ("Rekayasa Fitur Mengalahkan ROS:", "Seleksi bertahap (43 → 16), FE klinis, riwayat kausal bebas kebocoran, dan pemangkasan Top-35/40 memberikan lonjakan performa jauh lebih besar daripada oversampling."),
            ("Whole-Cohort (14.978 uji):", "LightGBM mencapai Akurasi 80,85% (HighAcc), F1 30,93% (+10,21 pt vs Dummy), ECE 0,0035, dan Top-5% lift 3,20x."),
            ("Penghapusan SVD32 Memulihkan NGBoost:", "NGBoost Direct D5 naik dari 26,06% → 30,46% (AUC 0,6914) dan recall pasien baru melonjak >6x (3,28% → 20,98%)."),
            ("Kohort Risiko Tinggi (≥ 2):", "Model utama pra-uji 41,17% (LightGBM) dan puncak eksploratif 41,29% (Blend LGB+NGB, AUC 0,6956, +4,28 pt vs Dummy 37,01%)."),
        ],
        font_size=11.0,
    )

    add_card(s10, 6.78, 1.32, 6.05, 5.52, "Keterbatasan & Arah Lanjutan", accent=AMBER)
    add_bullets(
        s10,
        6.96,
        1.84,
        5.68,
        4.7,
        [
            ("Batas Sinyal Dataset UCI:", "Tidak memuat catatan dokter, tanda vital berurutan, maupun kondisi sosioekonomi pasca-pulang → ROC-AUC wajar di ~0,69–0,70 pada protokol bebas kebocoran."),
            ("Satu Split Pasien & Data AS:", "Belum divalidasi lintas rumah sakit atau data klinis Indonesia."),
            ("Sifat Eksploratif Skor Puncak:", "Perbandingan beberapa iterasi (v2–v4) pada set uji yang sama membuat 41,29% bersifat eksploratif; angka utama tetap 41,17%."),
            ("Rekomendasi Implementasi:", "Gunakan peringkat probabilitas (Top-5%/10%) untuk prioritisasi perawat pasca-pulang, dan lakukan validasi prospektif sebelum produksi."),
        ],
        font_size=11.0,
    )

    # ==========================================================================
    # SLIDE 11: THANK YOU + GITHUB LINK
    # ==========================================================================
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11, NAVY)
    add_rect(s11, 0, 0, 0.30, 7.5, TEAL)
    add_rect(s11, 0.30, 0, 0.08, 7.5, AMBER)

    add_textbox(s11, 0.8, 2.05, 12.0, 1.0, "Terima Kasih", font_size=48, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_textbox(
        s11,
        0.8,
        3.12,
        12.0,
        0.45,
        "Kelompok 1  |  Mata Kuliah Data Mining  |  Universitas Katolik Widya Mandala Surabaya",
        font_size=16,
        color=LIGHT_TEXT,
        align=PP_ALIGN.CENTER,
    )
    add_rect(s11, 4.2, 3.72, 5.2, 0.03, TEAL)

    # GitHub box
    add_rect(s11, 2.35, 4.18, 8.9, 1.02, NAVY_MID, line_color=TEAL, rounded=True)
    add_textbox(
        s11,
        2.55,
        4.30,
        8.5,
        0.32,
        "KODE SUMBER, HASIL EKSPERIMEN, LAPORAN UAS & ARTIKEL IMRAD:",
        font_size=10.5,
        bold=True,
        color=RGBColor(0x94, 0xA3, 0xB8),
        align=PP_ALIGN.CENTER,
    )
    add_textbox(
        s11,
        2.55,
        4.66,
        8.5,
        0.40,
        GITHUB_URL,
        font_size=13.5,
        bold=True,
        color=CYAN_LIGHT,
        align=PP_ALIGN.CENTER,
        hyperlink=GITHUB_URL,
    )

    add_textbox(
        s11,
        0.8,
        6.68,
        12.0,
        0.35,
        "Bambang Herlambang (5803024019)  •  Benedictus Erlangga (5803024011)  •  Robertus Geraldyn A. G. (5803024025)",
        font_size=10,
        color=RGBColor(0x94, 0xA3, 0xB8),
        align=PP_ALIGN.CENTER,
    )

    prs.save(str(OUT))
    shutil.copy2(OUT, DEST)
    print(f"PPTX built: {OUT}; copied to: {DEST}; slides={len(prs.slides)}")


if __name__ == "__main__":
    build_pptx()
