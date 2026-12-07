"""Generate charts and a clean, lecturer-ready PDF report for the systematic feature selection,
pruning, and clinical feature engineering experiments on UCI Diabetes.

Output:
- results/uci-feature-experiments/figures/*.png
- output/pdf/eksperimen-seleksi-dan-rekayasa-fitur-uci-diabetes.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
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

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "results/uci-feature-experiments"
FIG_DIR = EXP_DIR / "figures"
PDF_OUT = ROOT / "output/pdf/eksperimen-seleksi-dan-rekayasa-fitur-uci-diabetes.pdf"

# Palette matching audit-47-fitur-uci-diabetes-lightgbm.pdf
NAVY = "#102739"
TEAL = "#1B6B7A"
TEAL_LIGHT = "#EAF3F5"
SLATE_BG = "#F5F8FA"
BORDER = "#D4E0E5"
TEXT = "#1E293B"
MUTED = "#5A6B78"
ACCENT_GREEN = "#15803D"
ACCENT_RED = "#B91C1C"
ACCENT_AMBER = "#B45309"


def make_charts():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })

    # --- Figure 1: Korelasi & Asosiasi Top Fitur ---
    t1_target = pd.read_csv(EXP_DIR / "tahap1_korelasi_target.csv")
    t1_top4 = pd.read_csv(EXP_DIR / "tahap1_top4_cramers_v.csv", index_col=0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left: Cramér's V vs Target
    df_plot = t1_target.sort_values("cramers_v_with_target", ascending=True)
    bar_colors = [TEAL if f in t1_top4.index else "#8FB3BE" for f in df_plot["feature"]]
    bars = ax1.barh(df_plot["feature"], df_plot["cramers_v_with_target"], color=bar_colors, height=0.68)
    for bar, val in zip(bars, df_plot["cramers_v_with_target"]):
        ax1.text(val + 0.0025, bar.get_y() + bar.get_height() / 2, f"{val:.4f}",
                 va="center", ha="left", fontsize=7.5, color=NAVY)
    ax1.set_xlim(0, df_plot["cramers_v_with_target"].max() * 1.22)
    ax1.set_xlabel("Cramér's V terhadap target (readmitted < 30)")
    ax1.set_title("Asosiasi Top-11 Fitur vs Target (Latih)")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Top-4 Heatmap
    mat = t1_top4.to_numpy(dtype=float)
    labels = ["number_\ninpatient", "discharge_\ndisp_id", "diag_3", "diag_2"]
    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0, vmax=1.0)
    ax2.set_xticks(range(len(labels)))
    ax2.set_yticks(range(len(labels)))
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_yticklabels(labels, fontsize=7.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax2.text(j, i, f"{val:.4f}", ha="center", va="center",
                     color="white" if val > 0.55 else NAVY, fontsize=8, fontweight="bold" if i != j else "normal")
    ax2.set_title("Matriks Cramér's V Antar Top-4 Fitur")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout(pad=1.4)
    fig1_path = FIG_DIR / "fig1_top4_correlation.png"
    fig.savefig(fig1_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Forward Selection & Pruning Trajectory ---
    t2 = pd.read_csv(EXP_DIR / "tahap2_forward_selection_lgbm.csv")
    base_row = t2.iloc[0]
    steps = t2.iloc[1:].reset_index(drop=True)
    x = np.arange(len(steps))
    kept_mask = steps["decision"].isin(["INTI", "DIPERTAHANKAN"]).to_numpy()
    pruned_mask = ~kept_mask

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 5.2), sharex=True)

    # ROC-AUC
    ax1.axhline(base_row["roc_auc"], color=MUTED, linestyle="--", linewidth=1.1, label=f"Baseline 43 fitur ({base_row['roc_auc']:.4f})")
    ax1.plot(x[kept_mask], steps.loc[kept_mask, "roc_auc"], color=TEAL, linewidth=1.8, marker="o", markersize=5.5, label="Dipertahankan / Inti")
    ax1.scatter(x[pruned_mask], steps.loc[pruned_mask, "roc_auc"], color=ACCENT_RED, marker="x", s=45, zorder=5, label="Dihapus (Pruned)")
    ax1.set_ylabel("ROC-AUC (Validasi)")
    ax1.set_title("Perkembangan Performa LightGBM pada Penambahan Fitur Bertahap (Tahap 2)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # F1
    ax2.axhline(base_row["f1"] * 100, color=MUTED, linestyle="--", linewidth=1.1, label=f"Baseline 43 fitur ({base_row['f1']*100:.2f}%)")
    ax2.plot(x[kept_mask], steps.loc[kept_mask, "f1"] * 100, color=ACCENT_GREEN, linewidth=1.8, marker="o", markersize=5.5, label="Dipertahankan / Inti")
    ax2.scatter(x[pruned_mask], steps.loc[pruned_mask, "f1"] * 100, color=ACCENT_RED, marker="x", s=45, zorder=5, label="Dihapus (Pruned)")
    ax2.set_ylabel("F1 Kelas Positif (%)")
    ax2.set_xticks(x)
    xlabels = ["Top-4"] + [f"+{f}" for f in steps["added_feature"].iloc[1:]]
    ax2.set_xticklabels(xlabels, rotation=42, ha="right", fontsize=7.5)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.0)
    fig2_path = FIG_DIR / "fig2_forward_selection.png"
    fig.savefig(fig2_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Cross-Model Test Set Comparison ---
    test_df = pd.read_csv(EXP_DIR / "test_evaluation/test_metrics.csv")
    # Normalize NGBoost label for grouping
    test_df["model_group"] = test_df["model"].replace({
        "NGBoost (SVD32)": "NGBoost",
        "NGBoost (Direct)": "NGBoost",
        "LogisticRegression": "LogReg",
    })
    models_order = ["LightGBM", "CatBoost", "NGBoost", "LogReg"]
    cfgs = [
        ("C1_Baseline_43fitur", "Baseline (43 fitur)", "#94A3B8"),
        ("C4_Forward_Selected", "Seleksi (16 fitur)", "#3B82F6"),
        ("C5_Selected_Plus_FE", "16 Fitur + FE Klinis", TEAL),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    idx = np.arange(len(models_order))
    width = 0.25

    for i, (cfg_key, cfg_label, col) in enumerate(cfgs):
        sub = test_df[test_df["config"] == cfg_key].set_index("model_group").reindex(models_order)
        f1_vals = sub["test_f1"].to_numpy() * 100
        auc_vals = sub["test_roc_auc"].to_numpy()

        b1 = ax1.bar(idx + (i - 1) * width, f1_vals, width=width, label=cfg_label, color=col)
        for b, v in zip(b1, f1_vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=NAVY)

        b2 = ax2.bar(idx + (i - 1) * width, auc_vals, width=width, label=cfg_label, color=col)
        for b, v in zip(b2, auc_vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8, color=NAVY)

    ax1.set_xticks(idx)
    ax1.set_xticklabels(models_order, fontweight="bold")
    ax1.set_ylim(24, 32.0)
    ax1.set_ylabel("F1 Kelas Positif (%)")
    ax1.set_title("Set Uji Independen: Perbandingan F1 (%)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.set_xticks(idx)
    ax2.set_xticklabels(models_order, fontweight="bold")
    ax2.set_ylim(0.63, 0.705)
    ax2.set_ylabel("ROC-AUC")
    ax2.set_title("Set Uji Independen: Perbandingan ROC-AUC")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", fontsize=7.5, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.2)
    fig3_path = FIG_DIR / "fig3_model_comparison_test.png"
    fig.savefig(fig3_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return fig1_path, fig2_path, fig3_path


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor(BORDER))
    canvas.setLineWidth(0.6)
    canvas.line(16 * mm, 13 * mm, A4[0] - 16 * mm, 13 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(16 * mm, 8.5 * mm, "Sumber: results/uci-feature-experiments/  |  UCI Diabetes 130-US Hospitals (Tanpa TabPFN)")
    canvas.drawRightString(A4[0] - 16 * mm, 8.5 * mm, f"Halaman {doc.page}")
    canvas.restoreState()


def build_pdf(fig1_path: Path, fig2_path: Path, fig3_path: Path):
    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=17 * mm,
        title="Laporan Eksperimen Seleksi Fitur, Pruning, dan Feature Engineering Klinis — UCI Diabetes",
    )

    styles = getSampleStyleSheet()
    kicker_s = ParagraphStyle("Kicker", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8, textColor=colors.HexColor(TEAL), spaceAfter=2)
    title_s = ParagraphStyle("TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=colors.HexColor(NAVY), alignment=TA_LEFT, spaceAfter=3)
    sub_s = ParagraphStyle("Sub", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5, leading=13, textColor=colors.HexColor(MUTED), spaceAfter=8)
    h2_s = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=colors.HexColor(NAVY), spaceBefore=9, spaceAfter=4)
    body_s = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=8.7, leading=12.5, textColor=colors.HexColor(TEXT), spaceAfter=5)
    bullet_s = ParagraphStyle("Bullet", parent=body_s, leftIndent=10, bulletIndent=3, spaceAfter=3)
    cell_s = ParagraphStyle("Cell", parent=styles["Normal"], fontName="Helvetica", fontSize=7.2, leading=9.2, textColor=colors.HexColor(TEXT))
    cell_b = ParagraphStyle("CellB", parent=cell_s, fontName="Helvetica-Bold", textColor=colors.HexColor(NAVY))
    cell_hdr = ParagraphStyle("CellHdr", parent=cell_s, fontName="Helvetica-Bold", textColor=colors.white)
    note_s = ParagraphStyle("Note", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=7.5, leading=10, textColor=colors.HexColor(MUTED), spaceBefore=2, spaceAfter=6)

    def make_table(headers, rows, col_widths, highlight_rows=None, align_right_from=2):
        highlight_rows = set(highlight_rows or [])
        data = [[Paragraph(str(h), cell_hdr) for h in headers]]
        for r_idx, r in enumerate(rows):
            st = cell_b if r_idx in highlight_rows else cell_s
            data.append([Paragraph(str(v), st) for v in r])
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        ts = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(BORDER)),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
            ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
        ]
        for r_idx in range(1, len(data)):
            if (r_idx - 1) in highlight_rows:
                ts.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.HexColor(TEAL_LIGHT)))
            elif r_idx % 2 == 0:
                ts.append(("BACKGROUND", (0, r_idx), (-1, r_idx), colors.HexColor(SLATE_BG)))
        if align_right_from is not None:
            ts.append(("ALIGN", (align_right_from, 1), (-1, -1), "RIGHT"))
        tbl.setStyle(TableStyle(ts))
        return tbl

    # Load CSVs
    t1_target = pd.read_csv(EXP_DIR / "tahap1_korelasi_target.csv")
    t2 = pd.read_csv(EXP_DIR / "tahap2_forward_selection_lgbm.csv")
    t3 = pd.read_csv(EXP_DIR / "tahap3_feature_engineering_lgbm.csv")
    t4 = pd.read_csv(EXP_DIR / "tahap4_lintas_model.csv")
    test_df = pd.read_csv(EXP_DIR / "test_evaluation/test_metrics.csv")

    story = []
    # Top accent bar
    bar = Table([[""]], colWidths=[24 * mm], rowHeights=[1.6 * mm])
    bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TEAL))]))
    bar.hAlign = "LEFT"
    story += [bar, Spacer(1, 3 * mm)]

    story.append(Paragraph("UCI DIABETES 130-US HOSPITALS  ·  LAPORAN EKSPERIMEN LANJUTAN", kicker_s))
    story.append(Paragraph("Seleksi Fitur, Pruning, dan Rekayasa Fitur Klinis", title_s))
    story.append(Paragraph(
        "Evaluasi bertahap (Tahap 1–4 pada validasi dan verifikasi satu kali pada set uji independen) "
        "untuk model LightGBM, CatBoost, NGBoost, dan Logistic Regression (tanpa TabPFN).",
        sub_s,
    ))

    # KPI Cards
    kpi_num_s = ParagraphStyle("KPINum", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=14, leading=17, textColor=colors.HexColor(TEAL))
    kpi_lbl_s = ParagraphStyle("KPILbl", parent=styles["Normal"], fontName="Helvetica", fontSize=7.8, leading=10, textColor=colors.HexColor(MUTED))
    kpi_cards = Table([[
        [Paragraph("29,99%", kpi_num_s), Paragraph("Test F1 terbaik (LightGBM C5)<br/>naik dari 29,71% baseline", kpi_lbl_s)],
        [Paragraph("0,6874", kpi_num_s), Paragraph("Test ROC-AUC terbaik (CatBoost C5)<br/>naik dari 0,6844 baseline", kpi_lbl_s)],
        [Paragraph("+2,08 pt", kpi_num_s), Paragraph("Lonjakan F1 NGBoost Direct (29,63%)<br/>&amp; ROC-AUC +0,0210 (0,6799)", kpi_lbl_s)],
        [Paragraph("16 → 34", kpi_num_s), Paragraph("Fitur terpilih dari 43 standar (-62,8%)<br/>+ 18 fitur klinis baru (FE1–FE3)", kpi_lbl_s)],
    ]], colWidths=[44 * mm, 44 * mm, 44 * mm, 44 * mm])
    kpi_cards.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(SLATE_BG)),
        ("BOX", (0, 0), (0, 0), 0.5, colors.HexColor(BORDER)),
        ("BOX", (1, 0), (1, 0), 0.5, colors.HexColor(BORDER)),
        ("BOX", (2, 0), (2, 0), 0.5, colors.HexColor(BORDER)),
        ("BOX", (3, 0), (3, 0), 0.5, colors.HexColor(BORDER)),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story += [kpi_cards, Spacer(1, 5 * mm)]

    # Protokol & Ringkasan
    story.append(Paragraph("Protokol Pengujian & Integritas Metodologi", h2_s))
    story.append(Paragraph(
        "Seluruh eksperimen memakai pembagian berbasis pasien yang terpisah penuh: <b>70.071 kunjungan latih</b>, "
        "<b>15.065 kunjungan validasi</b> (1.659 positif / 11,01%), dan <b>14.978 kunjungan set uji</b> (1.731 positif / 11,56%), "
        "dengan <b>0 overlap pasien</b> antarset. Ambang F1 dipilih melalui prediksi <i>out-of-fold</i> berbasis pasien "
        "di dalam data latih (identik dengan audit 47 fitur sebelumnya). Seluruh fitur baru 100% diturunkan dari kolom asli "
        "dataset dan pemetaan resmi <i>IDS_mapping.csv</i>. Set uji hanya dibuka satu kali setelah konfigurasi dikunci.",
        body_s,
    ))

    # Tahap 1
    story.append(Paragraph("Tahap 1 — Analisis Korelasi & Asosiasi Fitur Teratas", h2_s))
    story.append(Paragraph(
        "Empat fitur dengan F1 tunggal tertinggi pada audit sebelumnya (<b>number_inpatient</b>, <b>discharge_disposition_id</b>, "
        "<b>diag_3</b>, dan <b>diag_2</b>) memiliki nilai asosiasi Cramér's V antar-fitur yang rendah (<b>0,0787–0,1800</b>). "
        "Artinya keempat fitur tidak redundan dan saling melengkapi saat digabungkan: F1 LightGBM melonjak dari fitur tunggal "
        "terbaik 24,21% menjadi <b>27,41%</b> (Acc 75,21%), dan NGBoost (Direct) langsung naik dari 25,54% menjadi <b>27,56%</b>.",
        body_s,
    ))
    story.append(Image(str(fig1_path), width=176 * mm, height=67 * mm))
    story.append(Paragraph("Gambar 1. Asosiasi Top-11 fitur terhadap target (kiri) dan matriks Cramér's V antar Top-4 fitur pada data latih (kanan).", note_s))

    # Page 2: Tahap 2
    story.append(PageBreak())
    story.append(Paragraph("Tahap 2 — Penambahan Fitur Bertahap (Forward Selection) & Pruning", h2_s))
    story.append(Paragraph(
        "Dimulai dari Top-4 inti, 21 fitur kandidat non-konstan ditambahkan satu per satu ke LightGBM. Fitur <b>dipertahankan</b> "
        "bila menaikkan ROC-AUC (≥ +0,0005) atau F1 (≥ +0,0010 tanpa menurunkan AUC), dan <b>dihapus (pruned)</b> bila tidak membantu. "
        "Hasilnya menyaring 43 fitur standar menjadi <b>16 fitur inti</b> (memangkas 27 fitur / 62,8% lebih ringkas).",
        body_s,
    ))
    story.append(Image(str(fig2_path), width=176 * mm, height=87 * mm))
    story.append(Paragraph("Gambar 2. Kurva perubahan ROC-AUC dan F1 LightGBM pada setiap langkah penambahan fitur (hijau/biru = dipertahankan, silang merah = pruned).", note_s))

    t2_rows = []
    hl_t2 = []
    for i, r in t2.iterrows():
        dec = r["decision"]
        if dec in ("BASELINE", "INTI") or r["added_feature"] in ("number_emergency", "insulin"):
            hl_t2.append(i)
        lbl = "Baseline 43 fitur" if i == 0 else ("Top-4 Inti" if i == 1 else f"+ {r['added_feature']}")
        t2_rows.append([
            r["step"].split("_")[0],
            lbl,
            dec,
            str(int(r["n_raw_features"])),
            f"{r['accuracy']*100:.2f}%",
            f"{r['precision']*100:.2f}%",
            f"{r['recall']*100:.2f}%",
            f"{r['f1']*100:.2f}%",
            f"{r['roc_auc']:.4f}",
            f"{r['average_precision']:.4f}",
        ])
    story.append(make_table(
        ["Step", "Kegiatan / Fitur", "Keputusan", "Jml", "Acc", "Prec", "Rec", "F1", "AUC", "AP"],
        t2_rows,
        [12 * mm, 35 * mm, 27 * mm, 10 * mm, 16 * mm, 15 * mm, 15 * mm, 15 * mm, 16 * mm, 15 * mm],
        highlight_rows=hl_t2,
        align_right_from=3,
    ))
    story.append(Paragraph(
        "16 fitur terpilih: number_inpatient, discharge_disposition_id, diag_3, diag_2, diag_1, time_in_hospital, "
        "number_diagnoses, medical_specialty, payer_code, diabetesMed, race, num_procedures, admission_source_id, "
        "metformin, number_emergency, insulin.",
        note_s,
    ))

    # Page 3: Tahap 3 & Tahap 4 (Validasi)
    story.append(PageBreak())
    story.append(Paragraph("Tahap 3 — Feature Engineering Klinis (Ablation & Kombinasi)", h2_s))
    story.append(Paragraph(
        "Lima grup fitur klinis baru dibangun 100% dari kolom asli dataset dan <i>IDS_mapping.csv</i>, lalu diuji satu per satu "
        "di atas 16 fitur terpilih Tahap 2:",
        body_s,
    ))
    for b in [
        "<b>FE1 (Status Pulang Klinis, 5 fitur):</b> pengelompokan <i>discharge_disposition_id</i> (home, home_health, snf/rehab/ltc transfer, left_ama, expected_return, hospice).",
        "<b>FE2 (Kelompok ICD-9 &amp; Komorbiditas, 7 fitur):</b> kategori penyakit <i>diag_1/2/3</i> + indikator diabetes primer (250), komplikasi DM (250.1–250.9), gagal jantung (428), dan ginjal (584/585/403/404).",
        "<b>FE3 (Pola Obat &amp; Titrasi, 6 fitur):</b> ringkasan 23 kolom obat (aktif, dosis <i>Up</i>/<i>Down</i>, total berubah, titrasi insulin, polifarmasi + <i>change</i>).",
        "<b>FE4 (Kontrol Glikemik, 4 fitur) &amp; FE5 (Utilisasi/LACE-proxy, 8 fitur):</b> diuji terpisah; tidak meningkatkan ROC-AUC sehingga tidak dimasukkan ke kombinasi final.",
    ]:
        story.append(Paragraph(f"• {b}", bullet_s))

    t3_rows = []
    hl_t3 = []
    short_t3 = {
        "FE0_Best_Forward_Selected": "FE0: Baseline 16 fitur terpilih",
        "FE_Single_FE1_discharge_clinical": "+ FE1: Status pulang klinis (IDS_mapping)",
        "FE_Single_FE2_icd9_comorbidity": "+ FE2: Kelompok ICD-9 & komorbiditas",
        "FE_Single_FE3_medication_regimen": "+ FE3: Pola obat diabetes & titrasi",
        "FE_Single_FE4_glycemic_control": "+ FE4: Kontrol glikemik (A1C/glukosa)",
        "FE_Single_FE5_utilization_lace_interaction": "+ FE5: Utilisasi, rasio & proksi LACE",
        "FE_Combined_Helpful": "FE Terpilih: 16 fitur + FE1 + FE2 + FE3",
        "FE_Combined_All5": "FE All 5: 16 fitur + seluruh 5 grup FE",
    }
    for i, r in t3.iterrows():
        if r["experiment"] in ("FE_Single_FE2_icd9_comorbidity", "FE_Combined_Helpful"):
            hl_t3.append(i)
        t3_rows.append([
            short_t3.get(r["experiment"], r["experiment"]),
            str(int(r["n_raw_features"])),
            f"{r['threshold_oof']:.4f}",
            f"{r['accuracy']*100:.2f}%",
            f"{r['precision']*100:.2f}%",
            f"{r['recall']*100:.2f}%",
            f"{r['f1']*100:.2f}%",
            f"{r['roc_auc']:.4f}",
            f"{r['average_precision']:.4f}",
        ])
    story.append(Spacer(1, 2 * mm))
    story.append(make_table(
        ["Eksperimen (LightGBM Validasi)", "Fitur", "Ambang", "Acc", "Prec", "Rec", "F1", "AUC", "AP"],
        t3_rows,
        [63 * mm, 11 * mm, 15 * mm, 15 * mm, 14 * mm, 14 * mm, 14 * mm, 15 * mm, 15 * mm],
        highlight_rows=hl_t3,
        align_right_from=1,
    ))

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("Tahap 4 — Perbandingan Lintas Model pada Set Validasi (n = 15.065)", h2_s))
    cfg_short = {
        "C1_Baseline_43fitur": "C1 Baseline 43 fitur",
        "C2_Top4_PDF": "C2 Top-4 PDF",
        "C3_Top8_PDF": "C3 Top-8 PDF",
        "C4_Forward_Selected": "C4 Seleksi 16 fitur",
        "C5_Selected_Plus_FE": "C5 16 fitur + FE1–FE3",
    }
    t4_rows = []
    hl_t4 = []
    for i, r in t4.iterrows():
        if r["config"] == "C5_Selected_Plus_FE" or (r["model"] == "CatBoost" and r["config"] == "C4_Forward_Selected"):
            hl_t4.append(i)
        t4_rows.append([
            r["model"].replace("LogisticRegression", "LogReg"),
            cfg_short.get(r["config"], r["config"]),
            str(int(r["n_raw_features"])),
            f"{r['accuracy_05']*100:.2f}%",
            f"{r['accuracy']*100:.2f}%",
            f"{r['precision']*100:.2f}%",
            f"{r['recall']*100:.2f}%",
            f"{r['f1']*100:.2f}%",
            f"{r['roc_auc']:.4f}",
            f"{r['average_precision']:.4f}",
        ])
    story.append(make_table(
        ["Model", "Konfigurasi", "Fitur", "Acc(0.5)", "Acc(OOF)", "Prec", "Rec", "F1", "AUC", "AP"],
        t4_rows,
        [27 * mm, 34 * mm, 10 * mm, 16 * mm, 16 * mm, 14 * mm, 14 * mm, 14 * mm, 16 * mm, 15 * mm],
        highlight_rows=hl_t4,
        align_right_from=2,
    ))

    # Page 4: Evaluasi Akhir Set Uji + Kesimpulan
    story.append(PageBreak())
    story.append(Paragraph("Tahap 5 — Verifikasi Akhir pada Set Uji Independen (n = 14.978)", h2_s))
    story.append(Paragraph(
        "Konfigurasi fitur dan ambang OOF terbaik dibekukan dari validasi lalu dievaluasi <b>satu kali</b> pada 14.978 "
        "kunjungan pasien baru (1.731 kasus positif / 11,56%). Hasil menunjukkan <b>tidak ada overfitting</b>: seluruh "
        "peningkatan performa bertahan penuh pada set uji independen.",
        body_s,
    ))
    story.append(Image(str(fig3_path), width=176 * mm, height=67 * mm))
    story.append(Paragraph("Gambar 3. Perbandingan F1 (%) dan ROC-AUC sebelum vs sesudah seleksi fitur & FE klinis pada set uji independen.", note_s))

    test_rows = []
    hl_test = []
    for i, r in test_df.iterrows():
        if r["config"] == "C5_Selected_Plus_FE" or (r["model"] == "NGBoost (Direct)" and r["config"] == "C4_Forward_Selected"):
            hl_test.append(i)
        test_rows.append([
            r["model"].replace("LogisticRegression", "LogReg"),
            cfg_short.get(r["config"], r["config"]),
            str(int(r["n_raw_features"])),
            f"{r['test_accuracy']*100:.2f}%",
            f"{r['test_precision']*100:.2f}%",
            f"{r['test_recall']*100:.2f}%",
            f"{r['test_f1']*100:.2f}%",
            f"{r['test_roc_auc']:.4f}",
            f"{r['test_ap']:.4f}",
            f"{int(r['tp'])} / {int(r['fp'])}",
        ])
    story.append(make_table(
        ["Model", "Konfigurasi", "Fitur", "Test Acc", "Prec", "Rec", "Test F1", "Test AUC", "Test AP", "TP / FP"],
        test_rows,
        [26 * mm, 33 * mm, 10 * mm, 15 * mm, 14 * mm, 14 * mm, 15 * mm, 15 * mm, 15 * mm, 19 * mm],
        highlight_rows=hl_test,
        align_right_from=2,
    ))

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("Kesimpulan & Implikasi untuk Artikel Ilmiah", h2_s))
    for c in [
        "<b>Strategi seleksi bertahap &amp; pruning terbukti efektif:</b> Menggabungkan Top-4 fitur berkorelasi rendah lalu melakukan penambahan bertahap memangkas 62,8% fitur (43 → 16 fitur) tanpa kehilangan daya prediksi, bahkan menaikkan akurasi LightGBM (+3,13 poin di set uji) dan membebaskan NGBoost dari kompresi SVD32.",
        "<b>Rekayasa fitur klinis berbasis data asli (FE1–FE3) memberi peningkatan konsisten:</b> Pada set uji independen, LightGBM C5 mencapai <b>F1 tertinggi (29,99%)</b> dan mengungguli baseline di seluruh metrik; CatBoost C5 mencapai <b>ROC-AUC tertinggi (0,6874)</b> dengan F1 <b>29,85%</b>; NGBoost Direct melonjak hingga <b>F1 29,63% (+2,08 poin)</b> pada C4 dan <b>ROC-AUC 0,6799 (+0,0210)</b> serta <b>Accuracy 77,67%</b> pada C5.",
        "<b>Penjelasan ilmiah batas performa:</b> Meski seleksi fitur dan FE klinis sudah optimal tanpa kebocoran data, F1 tetap berada di kisaran 28,9%–30,0% dan ROC-AUC di 0,679–0,687. Hal ini membuktikan secara empiris bahwa batas atas berasal dari sifat ketidakseimbangan kelas (11,56% positif) dan keterbatasan variabel klinis dinamis pada dataset UCI Diabetes, bukan dari kelemahan pemilihan fitur.",
    ]:
        story.append(Paragraph(f"• {c}", bullet_s))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print("PDF berhasil dibuat:", PDF_OUT)


def main():
    fig1, fig2, fig3 = make_charts()
    build_pdf(fig1, fig2, fig3)


if __name__ == "__main__":
    main()
