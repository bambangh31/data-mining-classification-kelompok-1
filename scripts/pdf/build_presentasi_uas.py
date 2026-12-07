"""Bangun Slide Presentasi UAS Week 16 (format 16:9 widescreen PDF) untuk Kelompok 1."""
from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/pdf/week-16-presentasi-uas-kelompok-1.pdf"
DEST = ROOT / "docs/presentasi/week-16-presentasi-uas-kelompok-1.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)
DEST.parent.mkdir(parents=True, exist_ok=True)

# 16:9 widescreen (960 x 540 pt)
W, H = 960.0, 540.0

NAVY = colors.HexColor("#0F2942")
TEAL = colors.HexColor("#0E7C7B")
AMBER = colors.HexColor("#D97706")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
BG_LIGHT = colors.HexColor("#F8FAFC")
CARD_BG = colors.HexColor("#FFFFFF")
BORDER = colors.HexColor("#CBD5E1")
SOFT_TEAL = colors.HexColor("#E6F4F1")
SOFT_AMBER = colors.HexColor("#FEF3C7")

pdfmetrics.registerFont(TTFont("SlideFont", "C:/Windows/Fonts/arial.ttf"))
pdfmetrics.registerFont(TTFont("SlideFont-Bold", "C:/Windows/Fonts/arialbd.ttf"))

TOTAL_SLIDES = 11


def draw_header(c: canvas.Canvas, slide_no: int, title: str, subtitle: str, speaker: str):
    c.setFillColor(BG_LIGHT)
    c.rect(0, 0, W, H, stroke=0, fill=1)
    # Top navy bar
    c.setFillColor(NAVY)
    c.rect(0, H - 72, W, 72, stroke=0, fill=1)
    # Teal accent line
    c.setFillColor(TEAL)
    c.rect(0, H - 76, W, 4, stroke=0, fill=1)
    # Title & subtitle
    c.setFillColor(colors.white)
    c.setFont("SlideFont-Bold", 20)
    c.drawString(36, H - 34, title)
    c.setFillColor(colors.HexColor("#CBD5E1"))
    c.setFont("SlideFont", 11)
    c.drawString(36, H - 56, subtitle)
    # Speaker badge top-right
    badge_w = 185
    c.setFillColor(TEAL)
    c.roundRect(W - badge_w - 30, H - 52, badge_w, 26, 5, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("SlideFont-Bold", 10)
    c.drawCentredString(W - badge_w / 2 - 30, H - 43, f"Pembicara: {speaker}")
    # Footer
    c.setFillColor(MUTED)
    c.setFont("SlideFont", 9)
    c.drawString(36, 16, "Data Mining | Kelompok 1 | Prediksi Readmission 30 Hari Pasien Diabetes (LightGBM & NGBoost)")
    c.drawRightString(W - 36, 16, f"Slide {slide_no} / {TOTAL_SLIDES}")


def draw_card(c: canvas.Canvas, x: float, y: float, w: float, h: float, title: str = "", accent=TEAL, bg=CARD_BG):
    c.setFillColor(bg)
    c.setStrokeColor(BORDER)
    c.setLineWidth(1)
    c.roundRect(x, y, w, h, 8, stroke=1, fill=1)
    if accent is not None:
        c.setFillColor(accent)
        c.roundRect(x, y + h - 5, w, 5, 2, stroke=0, fill=1)
    if title:
        c.setFillColor(NAVY)
        c.setFont("SlideFont-Bold", 13)
        c.drawString(x + 14, y + h - 26, title)


def draw_kpi(c: canvas.Canvas, x: float, y: float, w: float, h: float, label: str, value: str, sub: str, accent=TEAL):
    draw_card(c, x, y, w, h, accent=accent)
    c.setFillColor(MUTED)
    c.setFont("SlideFont-Bold", 9.5)
    c.drawString(x + 12, y + h - 22, label)
    c.setFillColor(NAVY)
    c.setFont("SlideFont-Bold", 24)
    c.drawString(x + 12, y + h - 54, value)
    c.setFillColor(SLATE)
    c.setFont("SlideFont", 9.0)
    c.drawString(x + 12, y + 12, sub)


def draw_bullets(c: canvas.Canvas, x: float, y_top: float, w: float, items: list[str], font_size=11.5, leading=16.5):
    style = ParagraphStyle("B", fontName="SlideFont", fontSize=font_size, leading=leading, textColor=SLATE)
    y = y_top
    for item in items:
        p = Paragraph(f"<b>&bull;</b>  {item}", style)
        _, ph = p.wrap(w, 300)
        p.drawOn(c, x, y - ph)
        y -= ph + 7
    return y


def draw_table(c: canvas.Canvas, x: float, y_top: float, rows: list[list[str]], col_widths: list[float], font_size=9.5):
    body_st = ParagraphStyle("TC", fontName="SlideFont", fontSize=font_size, leading=font_size + 2.8, textColor=SLATE)
    head_st = ParagraphStyle("TH", fontName="SlideFont-Bold", fontSize=font_size, leading=font_size + 2.8, textColor=colors.white)
    data = [[Paragraph(str(v), head_st if i == 0 else body_st) for v in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=col_widths)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    _, th = t.wrap(sum(col_widths), 400)
    t.drawOn(c, x, y_top - th)
    return y_top - th


def draw_img_fit(c: canvas.Canvas, rel_path: str, x: float, y: float, max_w: float, max_h: float):
    full = ROOT / rel_path
    with PILImage.open(full) as im:
        iw, ih = im.size
    ratio = iw / ih
    w, h = max_w, max_w / ratio
    if h > max_h:
        h = max_h
        w = h * ratio
    cx = x + (max_w - w) / 2
    cy = y + (max_h - h) / 2
    c.drawImage(str(full), cx, cy, width=w, height=h, preserveAspectRatio=True, mask="auto")


def build_deck():
    c = canvas.Canvas(str(OUT), pagesize=(W, H))
    c.setTitle("Presentasi UAS Data Mining Kelompok 1 - LightGBM & NGBoost")
    c.setAuthor("Kelompok 1 - UKWMS")

    # ==========================================================================
    # SLIDE 1: COVER
    # ==========================================================================
    c.setFillColor(NAVY)
    c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(TEAL)
    c.rect(0, 0, 22, H, stroke=0, fill=1)
    c.setFillColor(AMBER)
    c.rect(22, 0, 6, H, stroke=0, fill=1)

    c.setFillColor(colors.HexColor("#94A3B8"))
    c.setFont("SlideFont-Bold", 12)
    c.drawString(64, H - 82, "PRESENTASI UAS  |  MATA KULIAH DATA MINING  |  WEEK 16")

    title_style = ParagraphStyle("CoverTitle", fontName="SlideFont-Bold", fontSize=30, leading=37, textColor=colors.white)
    p = Paragraph("Optimasi Fitur Klinis, Penyetelan Ambang, dan Kohort Risiko Tinggi untuk Prediksi Readmission 30 Hari Pasien Diabetes", title_style)
    _, ph = p.wrap(620, 200)
    p.drawOn(c, 64, H - 108 - ph)

    c.setFillColor(colors.HexColor("#5EEAD4"))
    c.setFont("SlideFont-Bold", 15)
    c.drawString(64, H - 258, "Fokus Algoritma: LightGBM & NGBoost  |  Dataset UCI Diabetes 130-US Hospitals")

    # UKWMS Logo on right
    c.setFillColor(colors.white)
    c.roundRect(720, H - 270, 190, 190, 14, stroke=0, fill=1)
    draw_img_fit(c, "docs/assets/logo-ukwms.png", 735, H - 255, 160, 160)

    # Team & lecturer info box
    c.setFillColor(colors.HexColor("#1E3A5F"))
    c.roundRect(64, 62, 846, 152, 10, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("SlideFont-Bold", 12)
    c.drawString(86, 186, "Disusun oleh Kelompok 1:")
    c.setFont("SlideFont", 12)
    c.drawString(86, 162, "•  Bambang Herlambang (5803024019)")
    c.drawString(86, 140, "•  Benedictus Erlangga (5803024011)")
    c.drawString(86, 118, "•  Robertus Geraldyn Alexandro Gabeler (5803024025)")

    c.setFont("SlideFont-Bold", 12)
    c.drawString(480, 186, "Dosen Pengampu:")
    c.setFont("SlideFont", 12)
    c.drawString(480, 162, "Ir. Devi Dwi Purwanto, S.Kom., M.Kom., CQAI., IPM.")
    c.setFillColor(colors.HexColor("#CBD5E1"))
    c.setFont("SlideFont", 11)
    c.drawString(480, 130, "Program Studi Informatika — Fakultas Teknik")
    c.drawString(480, 112, "Universitas Katolik Widya Mandala Surabaya  |  2026")
    c.showPage()

    # ==========================================================================
    # SLIDE 2: LATAR BELAKANG & RUMUSAN MASALAH
    # ==========================================================================
    draw_header(c, 2, "Latar Belakang & Rumusan Masalah", "Mengapa pendekatan awal (SVD32 + ROS) belum cukup dan apa target optimasi UAS", "Bambang")
    draw_card(c, 36, 195, 430, 248, "Tantangan Klinis & Temuan Awal (Week 12–13)", accent=AMBER)
    draw_bullets(
        c,
        52,
        405,
        398,
        [
            "<b>Target Biner Kritis:</b> Mengenali kunjungan pasien diabetes yang mengalami readmission <b>&lt; 30 hari</b> saat pulang (<i>at discharge</i>).",
            "<b>Ketidakseimbangan Ekstrem:</b> Hanya <b>11,56%</b> kunjungan positif; akurasi mentah mudah menipu jika hanya menebak kelas mayoritas.",
            "<b>Risiko Patient Leakage:</b> 71.518 pasien muncul berulang (101.766 kunjungan); split acak per kunjungan menyebabkan kebocoran.",
            "<b>Temuan Awal:</b> NGBoost SVD32 hanya mencapai F1 <b>26,06%</b> (recall <i>inpatient=0</i> cuma <b>3,28%</b>); ROS tidak menaikkan F1 setelah ambang disetarakan (25,34% vs 25,40%).",
        ],
        font_size=11,
        leading=15.5,
    )

    draw_card(c, 490, 195, 434, 248, "3 Pertanyaan Penelitian (Revisi & UAS)", accent=TEAL)
    draw_bullets(
        c,
        506,
        405,
        402,
        [
            "<b>RQ1 (Seleksi &amp; FE Klinis):</b> Seberapa besar kenaikan performa melalui seleksi bertahap (43 &rarr; 16), fitur klinis &amp; riwayat kausal (Top-35/40) tanpa kebocoran data?",
            "<b>RQ2 (Penghapusan SVD32):</b> Apakah melatih NGBoost langsung pada fitur kompak (Direct Depth 5) memulihkan recall pasien tanpa riwayat rawat inap?",
            "<b>RQ3 (Kohort Risiko Tinggi):</b> Sejauh mana F1 pada <i>number_inpatient &ge; 2</i> dapat melampaui Dummy (37,01%), dan bagaimana sensitivitasnya pada &ge; 5 &amp; &ge; 6?",
        ],
        font_size=11,
        leading=15.5,
    )

    draw_card(c, 36, 48, 888, 128, "Prinsip Metodologi & Integritas Evaluasi", accent=NAVY, bg=SOFT_TEAL)
    draw_bullets(
        c,
        52,
        140,
        856,
        [
            "<b>100% Data Asli:</b> Seluruh fitur baru diturunkan dari kolom asli UCI Diabetes + <i>IDS_mapping.csv</i> (tanpa data sintetis).",
            "<b>Zero Leakage:</b> Split <i>patient-disjoint</i> identik sejak Week 11; fitur riwayat kausal <i>strictly prior</i>; OOF target encoding hanya dari train.",
            "<b>Standar TRIPOD+AI:</b> Memisahkan tegas angka utama terpilih pra-uji (<b>41,17%</b>), puncak uji eksploratif (<b>41,29%</b>), dan skor validasi semata (41,43%).",
        ],
        font_size=10.8,
        leading=15,
    )
    c.showPage()

    # ==========================================================================
    # SLIDE 3: DATASET, COHORT & SPLIT ANTI-LEAKAGE
    # ==========================================================================
    draw_header(c, 3, "Dataset, Pembagian Pasien, dan Pencegahan Kebocoran", "UCI Diabetes 130-US Hospitals (1999–2008) dengan GroupShuffleSplit (seed 42)", "Bambang")
    draw_kpi(c, 36, 345, 208, 96, "DATA VALID (COHORT)", "100.114", "1.652 meninggal/hospice dibuang", NAVY)
    draw_kpi(c, 262, 345, 208, 96, "PASIEN UNIK", "71.518", "Overlap pasien antarset = 0", TEAL)
    draw_kpi(c, 488, 345, 208, 96, "PREVALENSI UJI", "11,56%", "1.731 positif dari 14.978 uji", AMBER)
    draw_kpi(c, 714, 345, 210, 96, "SUB-GRUP RISIKO >= 2", "22,71%", "501 positif dari 2.206 uji", TEAL)

    draw_table(
        c,
        36,
        322,
        [
            ["Set Data", "Kunjungan", "Pasien Unik", "Negatif (0)", "Positif (<30)", "Prevalensi", "Overlap Pasien"],
            ["Train", "70.071", "49.307", "62.104", "7.967", "11,37%", "0"],
            ["Validation", "15.065", "10.566", "13.406", "1.659", "11,01%", "0"],
            ["Test (Terkunci)", "14.978", "10.566", "13.247", "1.731", "11,56%", "0"],
            ["Sub-Grup Test >= 2", "2.206", "1.148", "1.705", "501", "22,71%", "0 (subset test)"],
        ],
        [150, 105, 110, 110, 115, 110, 188],
        font_size=10.5,
    )

    draw_card(c, 36, 48, 888, 128, "Mekanisme Pencegahan Kebocoran (Anti-Leakage Guardrails)", accent=NAVY)
    draw_bullets(
        c,
        52,
        142,
        856,
        [
            "<b>Fitur Riwayat Kausal (41 + 5 fitur eskalasi):</b> Diurutkan per <i>patient_nbr</i> berdasarkan <i>encounter_id</i>, lalu di-shift sehingga hanya menghitung kunjungan <b>sebelum</b> indeks saat ini (<i>strictly prior</i>).",
            "<b>OOF Target &amp; Frequency Encoding (10 fitur):</b> Dihitung dengan GroupKFold berbasis pasien di dalam set train saja, lalu dipetakan ke validation dan test.",
            "<b>Pemilihan Ambang OOF/Validasi:</b> Seluruh ambang (<i>F1_Optimal</i>, <i>HighAcc_80pct</i>, dan ambang kohort &ge; 2) ditetapkan sebelum evaluasi pada set uji.",
        ],
        font_size=10.5,
        leading=14.8,
    )
    c.showPage()

    # ==========================================================================
    # SLIDE 4: SELEKSI FITUR & REKAYASA FITUR KLINIS
    # ==========================================================================
    draw_header(c, 4, "Seleksi Fitur Bertahap & Rekayasa Fitur Klinis", "Dari 43 fitur mentah -> 16 inti -> 85 kausal/OOF -> Top-35 & Top-40", "Robertus")
    draw_card(c, 36, 52, 540, 392, "Kurva Forward Selection & Pruning LightGBM (Validasi)", accent=TEAL)
    draw_img_fit(c, "results/uci-feature-experiments/figures/fig2_forward_selection.png", 46, 64, 520, 344)

    draw_card(c, 594, 52, 330, 392, "Ringkasan 4 Tahap Fitur", accent=NAVY)
    draw_bullets(
        c,
        610,
        406,
        298,
        [
            "<b>1. Audit Korelasi:</b> Prediktor terkuat adalah <i>number_inpatient</i> (V=0,1328), <i>discharge_disposition_id</i> (0,1147), <i>diag_1</i> (0,1074), <i>diag_3</i> (0,0840).",
            "<b>2. Forward Selection:</b> 22 langkah pruning memangkas 43 &rarr; <b>16 fitur inti</b> (Val F1 28,57%, AUC 0,6776).",
            "<b>3. Ablasi FE1–FE5:</b> Gabungan <b>FE1</b> (status pulang) + <b>FE2</b> (ICD-9/komorbid) + <b>FE3</b> (regimen obat) = 34 fitur (Val F1 29,00%, AUC 0,6796).",
            "<b>4. Kausal &amp; Pruning:</b> Tambah 41 fitur riwayat kausal + 10 OOF &rarr; 85 fitur, lalu pangkas berbasis <i>gain</i> menjadi <b>Top-35</b> (cegah overfitting kontrol negatif 119 fitur) dan <b>Top-40</b> (+5 eskalasi kekambuhan untuk kohort &ge; 2).",
        ],
        font_size=10.5,
        leading=14.8,
    )
    c.showPage()

    # ==========================================================================
    # SLIDE 5: ARSITEKTUR PEMODELAN LIGHTGBM & NGBOOST
    # ==========================================================================
    draw_header(c, 5, "Arsitektur Pemodelan: LightGBM & NGBoost Direct D5", "Menghapus bottleneck SVD32 dan menyelaraskan kebijakan ambang OOF", "Robertus")
    draw_card(c, 36, 225, 430, 218, "LightGBM (4 Konfigurasi + Two-Stage)", accent=TEAL)
    draw_bullets(
        c,
        52,
        405,
        398,
        [
            "<b>Handling Kategorikal &amp; Regularisasi:</b> <i>Default31</i>, <i>Shallow15_Reg</i>, <i>Balanced23</i>, dan <i>ExtraTrees31</i> pada fitur kompak Top-35.",
            "<b>Kebijakan Ambang Ganda OOF:</b> <i>F1_Optimal</i> (maksimalkan F1 positif) &amp; <i>HighAcc_80pct</i> (jaga akurasi uji &ge; 80%).",
            "<b>Ambang Per Sub-Grup:</b> Ambang terpisah untuk <i>inpatient = 0, 1, 2+</i> (0,137 / 0,123 / 0,167) menaikkan F1 keseluruhan ke <b>30,93%</b>.",
            "<b>Khusus Kohort &ge; 2:</b> 10-fold CV, arsitektur dua tahap berbobot (<i>V4_TwoStage_Weighted</i>).",
        ],
        font_size=10.8,
        leading=15,
    )

    draw_card(c, 490, 225, 434, 218, "NGBoost Direct Depth 5 (Tanpa SVD32)", accent=AMBER)
    draw_bullets(
        c,
        506,
        405,
        402,
        [
            "<b>Mengapa SVD32 Dibuang?</b> Proyeksi linear 32 dimensi sebelumnya menghilangkan interaksi klinis penting dan membuat recall <i>inpatient=0</i> anjlok ke 3,28%.",
            "<b>Direct Tree Depth 3, 4, 5:</b> Melatih NGBoost langsung pada Top-35/Top-40 fitur dengan natural gradient probabilistik.",
            "<b>Hasil Lonjakan:</b> Test F1 melonjak +4,40 poin dari <b>26,06%</b> (Week 12) ke <b>30,46%</b>, ROC-AUC naik ke <b>0,6914</b>.",
            "<b>Sinergi Ensemble:</b> Blend &amp; Stacking LightGBM + NGBoost mencetak rekor ROC-AUC keseluruhan <b>0,6956</b> dan F1 &ge; 2 <b>41,29%</b>.",
        ],
        font_size=10.8,
        leading=15,
    )

    draw_card(c, 36, 52, 888, 152, "Perbandingan Ringkas Baseline Week 12 vs Optimasi UAS (Whole-Cohort Test = 14.978)", accent=NAVY)
    draw_table(
        c,
        52,
        166,
        [
            ["Tahap / Model", "Representasi Fitur", "Test Acc", "Test F1", "Test ROC-AUC", "Catatan Utama"],
            ["Baseline Week 12 (NGBoost)", "1.222 OHE -> SVD32", "75,70%", "26,06%", "0,6589", "Recall inpatient=0 hanya 3,28%"],
            ["UAS: NGBoost Direct D5", "Top-35 Kausal (Direct)", "74,72%", "30,46%", "0,6914", "+4,40 pt F1; Recall inpatient=0 -> 20,98%"],
            ["UAS: LightGBM (HighAcc)", "Top-35 Kausal", "80,85%", "30,32%", "0,6925", "Akurasi tertinggi > 80% tanpa drop F1"],
            ["UAS: LightGBM (Sub-Grup)", "Top-35 Kausal + 3 Thr", "74,75%", "30,93%", "0,6928", "+10,21 pt di atas Dummy (20,72%); ECE 0,0035"],
        ],
        [185, 145, 80, 75, 95, 276],
        font_size=9.5,
    )
    c.showPage()

    # ==========================================================================
    # SLIDE 6: HASIL WHOLE-COHORT (14.978 UJI)
    # ==========================================================================
    draw_header(c, 6, "Hasil Evaluasi Keseluruhan Kohort (14.978 Kunjungan Uji)", "Peningkatan konsisten pada Accuracy, F1 Positif, dan ROC-AUC", "Benedictus")
    draw_kpi(c, 36, 352, 208, 92, "TEST ACCURACY (LGB)", "80,85%", "LGB_T3_Balanced23 (HighAcc)", NAVY)
    draw_kpi(c, 262, 352, 208, 92, "TEST F1 KESELURUHAN", "30,93%", "+10,21 pt di atas Dummy 20,72%", TEAL)
    draw_kpi(c, 488, 352, 208, 92, "NGBOOST DIRECT D5", "30,46%", "Naik +4,40 pt dari Week 12", AMBER)
    draw_kpi(c, 714, 352, 210, 92, "TEST ROC-AUC TERBAIK", "0,6956", "Blend LGB + NGB v3 (Top-40)", TEAL)

    draw_card(c, 36, 48, 888, 286, "Progres Performa LightGBM & NGBoost dari Baseline 43 Fitur hingga Top-35", accent=NAVY)
    draw_img_fit(c, "results/uci-feature-experiments/figures/fig5_lgbm_ngboost_progression.png", 50, 58, 860, 240)
    c.showPage()

    # ==========================================================================
    # SLIDE 7: ERROR ANALYSIS SUB-GRUP & TOP-DECILE LIFT
    # ==========================================================================
    draw_header(c, 7, "Analisis Kesalahan Sub-Grup & Prioritisasi Klinis", "Perbaikan recall pasien baru (>6x) dan efisiensi tindak lanjut Top-5% (Lift 3,20x)", "Benedictus")
    draw_card(c, 36, 224, 430, 220, "Recall NGBoost pada Pasien Tanpa Riwayat Rawat Inap", accent=AMBER)
    draw_table(
        c,
        50,
        406,
        [
            ["Grup Inpatient (n_test)", "LGB Rec / F1", "NGB D5 Rec / F1", "Perbaikan"],
            ["0 (n = 10.013; 853 pos)", "19,93% / 21,17%", "20,98% / 21,03%", "NGB naik >6x (3,28%->20,98%)"],
            ["1 (n = 2.759; 377 pos)", "36,60% / 27,06%", "50,66% / 28,96%", "NGB unggul F1 di grup 1"],
            ["2+ (n = 2.206; 501 pos)", "86,83% / 39,28%", "91,62% / 37,89%", "Landasan optimasi kohort >= 2"],
        ],
        [130, 88, 92, 92],
        font_size=8.6,
    )
    draw_bullets(
        c,
        50,
        266,
        400,
        ["<b>Kalibrasi Terjaga:</b> LightGBM Brier <b>0,0959</b> &amp; ECE <b>0,0035</b>; NGBoost D5 Brier <b>0,0964</b> &amp; ECE <b>0,0116</b>."],
        font_size=10,
        leading=14,
    )

    draw_card(c, 488, 224, 436, 220, "Clinical Top-Decile Lift (LightGBM Top-35)", accent=TEAL)
    draw_table(
        c,
        502,
        406,
        [
            ["Peringkat Risiko", "Ditandai", "TP", "PPV (Prec)", "Recall", "Lift"],
            ["Top 5% tertinggi", "749", "277", "36,98%", "16,00%", "3,20x"],
            ["Top 10% tertinggi", "1.498", "455", "30,37%", "26,29%", "2,63x"],
            ["Top 20% tertinggi", "2.996", "721", "24,07%", "41,65%", "2,08x"],
            ["Acak (Base Rate)", "14.978", "1.731", "11,56%", "100%", "1,00x"],
        ],
        [115, 58, 46, 68, 62, 58],
        font_size=9.2,
    )

    draw_card(c, 36, 52, 888, 152, "Makna Operasional bagi Rumah Sakit", accent=NAVY, bg=SOFT_TEAL)
    draw_bullets(
        c,
        52,
        166,
        856,
        [
            "Dengan meninjau hanya <b>5% pasien berisiko tertinggi</b> (749 dari 14.978 kunjungan), tim medis sudah menangkap <b>277 kasus readmission</b> dengan kepadatan kasus <b>3,20 kali lipat</b> dibanding pemilihan acak.",
            "Dengan kapasitas <b>Top 10%</b> (1.498 kunjungan), model menangkap lebih dari seperempat (<b>26,29%</b>) seluruh kejadian readmission 30 hari.",
            "Peringkat probabilitas terkalibrasi (ECE 0,0035) memungkinkan rumah sakit menyesuaikan ambang secara fleksibel sesuai kapasitas perawat tindak lanjut.",
        ],
        font_size=10.8,
        leading=15,
    )
    c.showPage()

    # ==========================================================================
    # SLIDE 8: OPTIMASI KOHORT RISIKO TINGGI (>= 2, v1-v4)
    # ==========================================================================
    draw_header(c, 8, "Optimasi Kohort Risiko Tinggi (number_inpatient >= 2)", "Progres terukur v1 hingga v4 pada 2.206 kunjungan uji (501 positif; Dummy 37,01%)", "Robertus")
    draw_kpi(c, 36, 356, 208, 88, "DUMMY KOHORT >= 2", "37,01%", "Semua 2.206 ditandai positif", SLATE)
    draw_kpi(c, 262, 356, 208, 88, "UTAMA PRA-UJI (v4)", "41,17%", "LightGBM TwoStage Weighted", TEAL)
    draw_kpi(c, 488, 356, 208, 88, "PUNCAK EKSPLORATIF", "41,29%", "Blend LGB + NGB v3 (+4,28 pt)", AMBER)
    draw_kpi(c, 714, 356, 210, 88, "NGBOOST TUNGGAL", "39,84%", "NGBoost D5 v3 (+2,83 pt)", NAVY)

    draw_table(
        c,
        36,
        336,
        [
            ["Tahap & Model", "Fitur / Strategi", "Val F1 >=2", "Test F1 >=2", "Prec / Rec Uji", "AUC >=2 (All)", "Delta Dummy"],
            ["Dummy (All Positive)", "Baseline semua positif", "36,62%", "37,01%", "22,71% / 100%", "0,5000 (-)", "0,00 poin"],
            ["Baseline Top-35 (LGB)", "Global threshold", "-", "39,28%", "25,38% / 86,83%", "0,6360 (-)", "+2,27 poin"],
            ["v1: LGB_Global_w1", "70k latih + thr OOF >=2", "39,44%", "40,18%", "26,85% / 79,84%", "0,6413 (-)", "+3,17 poin"],
            ["v2: NGB5_Top40_D5_w1", "Top-40 (+5 eskalasi)", "38,56%", "39,73%", "26,70% / 77,64%", "0,6326 (0,6919)", "+2,72 poin"],
            ["v2: Stack LGB + NGB", "10-fold LGB + NGB Stack", "39,18%", "41,01%", "28,83% / 71,06%", "0,6428 (0,6955)", "+4,00 poin"],
            ["v3: LGB_Full_TwoStage", "Terpilih pra-uji v3", "41,29%", "40,86%", "29,20% / 68,06%", "0,6422 (0,6926)", "+3,85 poin"],
            ["v4: TwoStage Weighted", "Utama pra-uji v4 (Main)", "41,05%", "41,17%", "28,92% / 71,46%", "0,6336 (-)", "+4,16 poin"],
            ["v3: Blend LGB + NGB", "Puncak uji eksploratif", "40,08%", "41,29%", "29,95% / 66,47%", "0,6451 (0,6956)", "+4,28 poin"],
        ],
        [152, 146, 78, 82, 128, 134, 168],
        font_size=9.2,
    )
    c.showPage()

    # ==========================================================================
    # SLIDE 9: INTEGRITAS ILMIAH (TRIPOD+AI) & SENSITIVITAS >=5 / >=6
    # ==========================================================================
    draw_header(c, 9, "Integritas Pelaporan (TRIPOD+AI) & Sensitivitas Sub-Kelompok", "Membedakan skor utama, eksploratif, validasi, serta batas efektif kohort", "Benedictus")
    draw_card(c, 36, 232, 888, 212, "3 Angka pada Kohort >= 2 yang Wajib Dibedakan Secara Transparan", accent=NAVY)
    draw_bullets(
        c,
        52,
        406,
        856,
        [
            "<b>1. Angka Utama Jurnal — 41,17% (V4_TwoStage_Weighted, LightGBM):</b> Model &amp; ambang dipilih <b>sebelum melihat set uji</b> (kriteria gabungan validasi + OOF). Menangkap +17 readmission dibanding v3 (358 vs 341), meski IK 95% selisih F1 (-0,96 s.d. +1,63 poin) belum signifikan secara statistik.",
            "<b>2. Puncak Uji Eksploratif — 41,29% (Blend LightGBM + NGBoost v3):</b> Skor F1 uji tertinggi (+4,28 poin di atas Dummy) sekaligus ROC-AUC keseluruhan tertinggi <b>0,6956</b>. Dilaporkan pada tabel perbandingan kandidat sebagai hasil eksploratif.",
            "<b>3. Skor Validasi Semata — 41,43% (BUKAN Skor Uji):</b> Berasal dari pencarian cutoff langsung di validasi (0,1981 pada v4). Saat diterapkan ke set uji, F1-nya turun ke <b>39,85%</b> (overfitting ambang) sehingga <b>tidak dilaporkan sebagai rekor uji</b>.",
        ],
        font_size=10.8,
        leading=15,
    )

    draw_card(c, 36, 48, 888, 166, "Mengapa Tidak Mempersempit Kohort ke >= 5 atau >= 6? (Uji Sensitivitas)", accent=AMBER, bg=SOFT_AMBER)
    draw_table(
        c,
        52,
        178,
        [
            ["Kohort Uji", "Kunjungan / Pasien", "Positif (<30)", "F1 Terbaik (v3)", "F1 Dummy", "Selisih vs Dummy", "Kesimpulan Operasional"],
            ["inpatient >= 2", "2.206 / 1.148", "501 (22,71%)", "41,29% (Main 41,17%)", "37,01%", "+4,28 poin", "Unggul bermakna; layak prioritisasi"],
            ["inpatient >= 5", "298 / 139", "115 (38,59%)", "55,96% (Stack LGB)", "55,69%", "+0,27 poin", "Hanya kurangi 2 alarm palsu (183 -> 181)"],
            ["inpatient >= 6", "162 / 81", "63 (38,89%)", "56,00% (Blend v3)", "56,00%", "0,00 poin", "Semua ditandai positif (identik Dummy)"],
        ],
        [105, 110, 100, 132, 76, 102, 231],
        font_size=9.2,
    )
    c.showPage()

    # ==========================================================================
    # SLIDE 10: KESIMPULAN & KETERBATASAN
    # ==========================================================================
    draw_header(c, 10, "Kesimpulan & Keterbatasan Penelitian", "Ringkasan kontribusi utama dan batasan ilmiah dataset UCI Diabetes", "Bambang")
    draw_card(c, 36, 56, 430, 386, "4 Kesimpulan Utama", accent=TEAL)
    draw_bullets(
        c,
        52,
        404,
        398,
        [
            "<b>Rekayasa Fitur Mengalahkan ROS:</b> Seleksi bertahap (43 &rarr; 16), FE klinis, riwayat kausal bebas kebocoran, dan pemangkasan Top-35/40 memberikan lonjakan performa jauh lebih besar daripada oversampling.",
            "<b>Whole-Cohort (14.978 uji):</b> LightGBM mencapai Akurasi <b>80,85%</b> (HighAcc), F1 <b>30,93%</b> (+10,21 pt vs Dummy), ECE <b>0,0035</b>, dan Top-5% lift <b>3,20x</b>.",
            "<b>Penghapusan SVD32 Memulihkan NGBoost:</b> NGBoost Direct D5 naik dari 26,06% &rarr; <b>30,46%</b> (AUC 0,6914) dan recall pasien baru melonjak &gt;6x (3,28% &rarr; 20,98%).",
            "<b>Kohort Risiko Tinggi (&ge; 2):</b> Model utama pra-uji <b>41,17%</b> (LightGBM) dan puncak eksploratif <b>41,29%</b> (Blend LGB+NGB, AUC <b>0,6956</b>, +4,28 pt vs Dummy 37,01%).",
        ],
        font_size=11,
        leading=15.5,
    )

    draw_card(c, 490, 56, 434, 386, "Keterbatasan & Arah Lanjutan", accent=AMBER)
    draw_bullets(
        c,
        506,
        404,
        402,
        [
            "<b>Batas Sinyal Dataset UCI:</b> Tidak memuat catatan dokter, tanda vital berurutan, maupun kondisi sosioekonomi pasca-pulang &rarr; ROC-AUC wajar di ~0,69–0,70 pada protokol bebas kebocoran.",
            "<b>Satu Split Pasien &amp; Data AS:</b> Belum divalidasi lintas rumah sakit atau data klinis Indonesia.",
            "<b>Sifat Eksploratif Skor Puncak:</b> Perbandingan beberapa iterasi (v2–v4) pada set uji yang sama membuat 41,29% bersifat eksploratif; angka utama tetap <b>41,17%</b>.",
            "<b>Rekomendasi Implementasi:</b> Gunakan peringkat probabilitas (Top-5%/10%) untuk prioritisasi perawat pasca-pulang, dan lakukan validasi prospektif sebelum produksi.",
        ],
        font_size=11,
        leading=15.5,
    )
    c.showPage()

    # ==========================================================================
    # SLIDE 11: ANTISIPASI PERTANYAAN DOSEN (Q&A)
    # ==========================================================================
    draw_header(c, 11, "Antisipasi Pertanyaan Dosen (Ringkasan Q&A)", "Jawaban singkat berbasis bukti eksperimen & standar metodologi", "Semua")
    draw_table(
        c,
        36,
        438,
        [
            ["Pertanyaan Potensial Dosen", "Jawaban Singkat Berbasis Bukti"],
            [
                "1. Kenapa F1 keseluruhan masih ~30,9% (tidak bisa 80%)?",
                "Prevalensi positif hanya 11,56% (1:8,6). Dengan batas sinyal dataset UCI (AUC ~0,696 tanpa leakage), F1 ~30,9% sudah +10,21 poin di atas Dummy (20,72%) dan Top-5% lift mencapai 3,20x. Di kohort >= 2 (prevalensi 22,71%), F1 naik ke 41,17%–41,29%.",
            ],
            [
                "2. Apakah fitur riwayat kausal membocorkan data masa depan?",
                "Tidak. Pertama, split 100% patient-disjoint (0 overlap pasien). Kedua, seluruh fitur riwayat diurutkan per encounter_id lalu di-shift (strictly prior) sehingga kunjungan ke-t hanya melihat kunjungan 1..(t-1).",
            ],
            [
                "3. Kenapa tidak pakai kohort >= 5 atau >= 6 saja yg F1-nya 56%?",
                "Karena di >= 5 dan >= 6, Dummy all-positive juga 55,69% dan 56,00%. Selisih model hanya +0,27 poin (>= 5) dan 0,00 poin (>= 6), sehingga tidak memberi manfaat pemilahan dibanding >= 2 (+4,28 poin).",
            ],
            [
                "4. Yang 41% itu milik LightGBM atau NGBoost?",
                "41,17% (utama pra-uji) milik LightGBM tunggal (V4_TwoStage_Weighted); 41,29% (puncak eksploratif) milik Ensemble Blend LightGBM + NGBoost v3; NGBoost tunggal maksimal 39,84%.",
            ],
            [
                "5. Kenapa NGBoost jauh membaik dibanding Week 12?",
                "Karena kompresi SVD 32 komponen dihapus. Melatih NGBoost Direct Depth 5 pada fitur kompak Top-35 memulihkan interaksi klinis, menaikkan F1 26,06% -> 30,46% dan recall inpatient=0 >6x (3,28% -> 20,98%).",
            ],
        ],
        [285, 603],
        font_size=9.8,
    )
    c.showPage()

    c.save()
    shutil.copy2(OUT, DEST)
    print(f"Presentation PDF built: {OUT}; copied to: {DEST}; slides={TOTAL_SLIDES}")


if __name__ == "__main__":
    build_deck()
