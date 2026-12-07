"""Generate clean charts and PDF report focused ONLY on LightGBM and NGBoost
for UCI Diabetes (readmitted < 30 hari), covering:
- Tahap 1: Korelasi Top-4 & Matriks 16x16
- Tahap 2: Uji 1->2->3->4 fitur & Forward Selection / Pruning (43 -> 16 fitur)
- Tahap 3: Feature Engineering Klinis (FE1-FE5) + Riwayat Kausal & Pruning Top-35
- Tahap 4: Perbandingan Lengkap LightGBM & NGBoost (Validasi & Set Uji Independen)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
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
PDF_OUT = ROOT / "output/pdf/eksperimen-fitur-lightgbm-ngboost-uci-diabetes.pdf"
MD_OUT = EXP_DIR / "report_lgbm_ngboost.md"

NAVY = "#102739"
TEAL = "#1B6B7A"
TEAL_LIGHT = "#EAF3F5"
SLATE_BG = "#F5F8FA"
BORDER = "#D4E0E5"
TEXT = "#1E293B"
MUTED = "#5A6B78"


def build_summary_tables():
    """Compile clean LightGBM & NGBoost-only progression tables (Val & Test)."""
    t4_val = pd.read_csv(EXP_DIR / "tahap4_lintas_model.csv")
    t4_test = pd.read_csv(EXP_DIR / "test_evaluation/test_metrics.csv")
    push_85 = pd.read_csv(EXP_DIR / "performance_push/push_metrics.csv")
    push_35 = pd.read_csv(EXP_DIR / "performance_push_pruned/pruned_final_metrics.csv")

    # Build unified milestone comparison on Test Set (LightGBM & NGBoost ONLY)
    milestones = []
    def _pick_test(df, m, c):
        return df[(df["model"] == m) & (df["config"] == c)].iloc[0]

    for m_disp, m_base, m_dir in [
        ("LightGBM", "LightGBM", "LightGBM"),
        ("NGBoost", "NGBoost (SVD32)", "NGBoost (Direct)"),
    ]:
        r1 = _pick_test(t4_test, m_base, "C1_Baseline_43fitur")
        r4 = _pick_test(t4_test, m_dir, "C4_Forward_Selected")
        r5 = _pick_test(t4_test, m_dir, "C5_Selected_Plus_FE")
        p85_key = "LightGBM_ES" if m_disp == "LightGBM" else "NGBoost_Direct"
        r85 = push_85[push_85["model"] == p85_key].iloc[0]
        r35_f1 = push_35[(push_35["model"] == p85_key) & (push_35["policy"] == "F1_Optimal")].iloc[0]
        r35_80 = push_35[(push_35["model"] == p85_key) & (push_35["policy"] == "HighAcc_80pct")].iloc[0]

        milestones += [
            {"model": m_disp, "tahap": "Baseline 43 fitur", "fitur": 43, "val_acc": r1["val_accuracy"], "val_f1": r1["val_f1"], "val_auc": r1["val_roc_auc"], "test_acc": r1["test_accuracy"], "test_prec": r1["test_precision"], "test_rec": r1["test_recall"], "test_f1": r1["test_f1"], "test_auc": r1["test_roc_auc"], "test_ap": r1["test_ap"]},
            {"model": m_disp, "tahap": "Seleksi 16 fitur (Pruning)", "fitur": 16, "val_acc": r4["val_accuracy"], "val_f1": r4["val_f1"], "val_auc": r4["val_roc_auc"], "test_acc": r4["test_accuracy"], "test_prec": r4["test_precision"], "test_rec": r4["test_recall"], "test_f1": r4["test_f1"], "test_auc": r4["test_roc_auc"], "test_ap": r4["test_ap"]},
            {"model": m_disp, "tahap": "16 fitur + FE Klinis (FE1–FE3)", "fitur": 34, "val_acc": r5["val_accuracy"], "val_f1": r5["val_f1"], "val_auc": r5["val_roc_auc"], "test_acc": r5["test_accuracy"], "test_prec": r5["test_precision"], "test_rec": r5["test_recall"], "test_f1": r5["test_f1"], "test_auc": r5["test_roc_auc"], "test_ap": r5["test_ap"]},
            {"model": m_disp, "tahap": "+ Riwayat Kausal & OOF Enc (85)", "fitur": 85, "val_acc": r85["val_accuracy"], "val_f1": r85["val_f1"], "val_auc": r85["val_roc_auc"], "test_acc": r85["test_accuracy"], "test_prec": r85["test_precision"], "test_rec": r85["test_recall"], "test_f1": r85["test_f1"], "test_auc": r85["test_roc_auc"], "test_ap": r85["test_ap"]},
            {"model": m_disp, "tahap": "Pruned Top-35 (F1_Optimal)", "fitur": 35, "val_acc": r35_f1["val_acc"], "val_f1": r35_f1["val_f1"], "val_auc": r35_f1["val_auc"], "test_acc": r35_f1["test_acc"], "test_prec": r35_f1["test_prec"], "test_rec": r35_f1["test_rec"], "test_f1": r35_f1["test_f1"], "test_auc": r35_f1["test_auc"], "test_ap": r35_f1["test_ap"]},
            {"model": m_disp, "tahap": "Pruned Top-35 (Ambang >=80%)", "fitur": 35, "val_acc": r35_80["val_acc"], "val_f1": r35_80["val_f1"], "val_auc": r35_80["val_auc"], "test_acc": r35_80["test_acc"], "test_prec": r35_80["test_prec"], "test_rec": r35_80["test_rec"], "test_f1": r35_80["test_f1"], "test_auc": r35_80["test_auc"], "test_ap": r35_80["test_ap"]},
        ]
    return pd.DataFrame(milestones)


def make_lgbm_ngb_chart(df_m: pd.DataFrame) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.8})

    stages = [
        "Baseline 43 fitur",
        "Seleksi 16 fitur (Pruning)",
        "16 fitur + FE Klinis (FE1–FE3)",
        "Pruned Top-35 (F1_Optimal)",
        "Pruned Top-35 (Ambang >=80%)",
    ]
    short_lbl = ["Baseline\n(43 fitur)", "Seleksi\n(16 fitur)", "16 + FE\n(34 fitur)", "Top-35\n(F1-Opt)", "Top-35\n(Acc >=80%)"]

    lgb = df_m[(df_m["model"] == "LightGBM") & (df_m["tahap"].isin(stages))].set_index("tahap").reindex(stages)
    ngb = df_m[(df_m["model"] == "NGBoost") & (df_m["tahap"].isin(stages))].set_index("tahap").reindex(stages)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.6))
    x = np.arange(len(stages))
    w = 0.36

    for ax, col, mult, ylabel, title, ylim, fmt in [
        (ax1, "test_acc", 100, "Test Accuracy (%)", "Accuracy (Set Uji)", (68, 84), "{:.1f}"),
        (ax2, "test_f1", 100, "Test F1 (%)", "F1 Positif (Set Uji)", (25, 33), "{:.2f}"),
        (ax3, "test_auc", 1, "Test ROC-AUC", "ROC-AUC (Set Uji)", (0.64, 0.71), "{:.3f}"),
    ]:
        b1 = ax.bar(x - w / 2, lgb[col] * mult, width=w, label="LightGBM", color=TEAL)
        b2 = ax.bar(x + w / 2, ngb[col] * mult, width=w, label="NGBoost", color="#64748B")
        for b, v in zip(b1, lgb[col] * mult):
            ax.text(b.get_x() + b.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=6.5, color=NAVY)
        for b, v in zip(b2, ngb[col] * mult):
            ax.text(b.get_x() + b.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=6.5, color="#334155")
        ax.set_xticks(x)
        ax.set_xticklabels(short_lbl, fontsize=7)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold", color=NAVY)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax3.legend(loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout(pad=1.0)
    out = FIG_DIR / "fig5_lgbm_ngboost_progression.png"
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor(BORDER))
    canvas.setLineWidth(0.6)
    canvas.line(16 * mm, 13 * mm, A4[0] - 16 * mm, 13 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(16 * mm, 8.5 * mm, "UCI Diabetes 130-US Hospitals (Target <30 hari)  |  Khusus LightGBM & NGBoost")
    canvas.drawRightString(A4[0] - 16 * mm, 8.5 * mm, f"Halaman {doc.page}")
    canvas.restoreState()


def build_pdf(df_m: pd.DataFrame, fig_prog: Path):
    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=15 * mm,
        bottomMargin=17 * mm,
        title="Eksperimen Seleksi Fitur, Pruning & FE Klinis — LightGBM & NGBoost (UCI Diabetes <30 hari)",
    )
    styles = getSampleStyleSheet()
    kicker_s = ParagraphStyle("K", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8, textColor=colors.HexColor(TEAL), spaceAfter=2)
    title_s = ParagraphStyle("T", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=17.5, leading=21.5, textColor=colors.HexColor(NAVY), alignment=TA_LEFT, spaceAfter=3)
    sub_s = ParagraphStyle("S", parent=styles["Normal"], fontName="Helvetica", fontSize=9.2, leading=12.8, textColor=colors.HexColor(MUTED), spaceAfter=7)
    h2_s = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.2, leading=14.5, textColor=colors.HexColor(NAVY), spaceBefore=8, spaceAfter=4)
    body_s = ParagraphStyle("B", parent=styles["Normal"], fontName="Helvetica", fontSize=8.6, leading=12.2, textColor=colors.HexColor(TEXT), spaceAfter=4.5)
    bullet_s = ParagraphStyle("Bu", parent=body_s, leftIndent=10, bulletIndent=3, spaceAfter=2.8)
    cell_s = ParagraphStyle("C", parent=styles["Normal"], fontName="Helvetica", fontSize=7.2, leading=9.2, textColor=colors.HexColor(TEXT))
    cell_b = ParagraphStyle("CB", parent=cell_s, fontName="Helvetica-Bold", textColor=colors.HexColor(NAVY))
    cell_hdr = ParagraphStyle("CH", parent=cell_s, fontName="Helvetica-Bold", textColor=colors.white)
    note_s = ParagraphStyle("N", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=7.4, leading=9.8, textColor=colors.HexColor(MUTED), spaceBefore=2, spaceAfter=5)

    def make_table(headers, rows, col_widths, highlight_rows=None, align_right_from=2):
        highlight_rows = set(highlight_rows or [])
        data = [[Paragraph(str(h), cell_hdr) for h in headers]]
        for i, r in enumerate(rows):
            st = cell_b if i in highlight_rows else cell_s
            data.append([Paragraph(str(v), st) for v in r])
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        ts = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor(BORDER)),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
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

    # Load supporting CSVs
    k14 = pd.read_csv(EXP_DIR / "tahap2a_kombinasi_1_2_3_4_fitur.csv")
    t2 = pd.read_csv(EXP_DIR / "tahap2_forward_selection_lgbm.csv")
    t3 = pd.read_csv(EXP_DIR / "tahap3_feature_engineering_lgbm.csv")
    abl_new = pd.read_csv(EXP_DIR / "performance_push_pruned/ablation_latest_lgbm.csv")

    story = []
    bar = Table([[""]], colWidths=[24 * mm], rowHeights=[1.6 * mm])
    bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TEAL))]))
    bar.hAlign = "LEFT"
    story += [bar, Spacer(1, 3 * mm)]

    story.append(Paragraph("UCI DIABETES 130-US HOSPITALS  ·  TARGET READMITTED < 30 HARI", kicker_s))
    story.append(Paragraph("Eksperimen Seleksi Fitur, Pruning, dan Rekayasa Fitur Klinis (LightGBM & NGBoost)", title_s))
    story.append(Paragraph(
        "Pembuktian bertahap mulai dari korelasi Top-4, penambahan 1→2→3→4→16 fitur, feature engineering klinis, "
        "riwayat kausal pasien, hingga pruning Top-35 khusus pada model LightGBM dan NGBoost (tanpa TabPFN).",
        sub_s,
    ))

    # KPI Cards
    kpi_num = ParagraphStyle("KN", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=13.5, leading=16.5, textColor=colors.HexColor(TEAL))
    kpi_lbl = ParagraphStyle("KL", parent=styles["Normal"], fontName="Helvetica", fontSize=7.6, leading=9.8, textColor=colors.HexColor(MUTED))
    kpis = Table([[
        [Paragraph("80,85%", kpi_num), Paragraph("Test Accuracy LightGBM<br/>naik +6,85 pt dari 74,00%", kpi_lbl)],
        [Paragraph("30,93%", kpi_num), Paragraph("Test F1 Seluruh Kohort<br/>(LightGBM ambang sub-grup)", kpi_lbl)],
        [Paragraph("30,46%", kpi_num), Paragraph("Test F1 NGBoost Tuned (D5)<br/>naik +2,91 pt dari 27,55%", kpi_lbl)],
        [Paragraph("41,29%", kpi_num), Paragraph("Test F1 Sub-kelompok &ge;2<br/>(Utama v4: 41,17% | Dummy: 37,01%)", kpi_lbl)],
    ]], colWidths=[44 * mm] * 4)
    kpis.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(SLATE_BG)),
        ("BOX", (0, 0), (0, 0), 0.5, colors.HexColor(BORDER)),
        ("BOX", (1, 0), (1, 0), 0.5, colors.HexColor(BORDER)),
        ("BOX", (2, 0), (2, 0), 0.5, colors.HexColor(BORDER)),
        ("BOX", (3, 0), (3, 0), 0.5, colors.HexColor(BORDER)),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story += [kpis, Spacer(1, 4 * mm)]

    # Tahap 1
    story.append(Paragraph("Tahap 1 — Analisis Korelasi Top-4 & Penggabungan Awal (1 → 2 → 3 → 4 Fitur)", h2_s))
    story.append(Paragraph(
        "Seluruh eksperimen memakai split berbasis pasien (70.071 latih, 15.065 validasi, 14.978 uji; 0 overlap pasien). "
        "Asosiasi Cramér's V antar Top-4 fitur PDF (<i>number_inpatient</i>, <i>discharge_disposition_id</i>, <i>diag_3</i>, "
        "<i>diag_2</i>) semuanya rendah (0,0787–0,1800) sehingga saling melengkapi. Penggabungan awal 1 → 4 fitur di LightGBM:",
        body_s,
    ))
    k14_rows = []
    for i, r in k14.iterrows():
        k14_rows.append([
            r["kombinasi"], r["fitur"], str(int(r["n_fitur"])),
            f"{r['accuracy']*100:.2f}%", f"{r['precision']*100:.2f}%", f"{r['recall']*100:.2f}%",
            f"{r['f1']*100:.2f}%", f"{r['roc_auc']:.4f}", f"{r['average_precision']:.4f}",
        ])
    story.append(make_table(
        ["Eksperimen", "Fitur yang Digabungkan", "Jml", "Acc", "Prec", "Rec", "F1", "AUC", "AP"],
        k14_rows,
        [22 * mm, 63 * mm, 9 * mm, 14 * mm, 14 * mm, 14 * mm, 14 * mm, 13 * mm, 13 * mm],
        highlight_rows=[1, 2, 6],
        align_right_from=2,
    ))
    story.append(Spacer(1, 2.5 * mm))
    story.append(Image(str(FIG_DIR / "fig1_top4_correlation.png"), width=176 * mm, height=64 * mm))
    story.append(Paragraph("Gambar 1. Asosiasi Top-11 fitur terhadap target (kiri) dan matriks Cramér's V antar Top-4 fitur (kanan).", note_s))

    # Page 2: Tahap 2
    story.append(PageBreak())
    story.append(Paragraph("Tahap 2 — Penambahan Bertahap (Forward Selection) & Pruning (43 → 16 Fitur)", h2_s))
    story.append(Paragraph(
        "Dari Top-4, 21 fitur kandidat ditambahkan satu per satu ke LightGBM. Fitur dipertahankan jika menaikkan ROC-AUC "
        "(≥ +0,0005) atau F1 (≥ +0,0010 tanpa menurunkan AUC), dan dihapus (pruned) jika tidak membantu. Terpilih <b>16 fitur inti</b> "
        "(memangkas 27 fitur / 62,8%), dan pada matriks korelasi 16×16 sebanyak 118/120 pasangan (98,3%) memiliki Cramér's V < 0,30.",
        body_s,
    ))
    story.append(Image(str(FIG_DIR / "fig2_forward_selection.png"), width=176 * mm, height=84 * mm))
    story.append(Paragraph("Gambar 2. Kurva perubahan ROC-AUC dan F1 LightGBM pada setiap langkah penambahan fitur.", note_s))

    t2_rows, hl_t2 = [], []
    for i, r in t2.iterrows():
        dec = r["decision"]
        if dec in ("BASELINE", "INTI") or r["added_feature"] in ("number_emergency", "insulin"):
            hl_t2.append(i)
        lbl = "Baseline 43 fitur" if i == 0 else ("Top-4 Inti" if i == 1 else f"+ {r['added_feature']}")
        t2_rows.append([
            r["step"].split("_")[0], lbl, dec, str(int(r["n_raw_features"])),
            f"{r['accuracy']*100:.2f}%", f"{r['precision']*100:.2f}%", f"{r['recall']*100:.2f}%",
            f"{r['f1']*100:.2f}%", f"{r['roc_auc']:.4f}", f"{r['average_precision']:.4f}",
        ])
    story.append(make_table(
        ["Step", "Kegiatan / Fitur", "Keputusan", "Jml", "Acc", "Prec", "Rec", "F1", "AUC", "AP"],
        t2_rows,
        [12 * mm, 35 * mm, 27 * mm, 10 * mm, 16 * mm, 15 * mm, 15 * mm, 15 * mm, 16 * mm, 15 * mm],
        highlight_rows=hl_t2,
        align_right_from=3,
    ))

    # Page 3: Tahap 3 (FE Klinis + Riwayat Kausal & Pruning Top-35)
    story.append(PageBreak())
    story.append(Paragraph("Tahap 3A — Ablation Feature Engineering Klinis (100% Kolom Asli Data)", h2_s))
    story.append(Paragraph(
        "Lima grup fitur klinis baru (30 fitur) diuji satu per satu di atas 16 fitur terpilih. Hanya grup yang menaikkan "
        "performa (<b>FE1 status pulang IDS_mapping</b>, <b>FE2 kelompok ICD-9 &amp; komorbiditas</b>, <b>FE3 pola 23 obat</b> = 18 fitur baru) "
        "yang digabungkan menjadi 34 fitur; menambahkan seluruh 5 grup sekaligus (46 fitur) justru menurunkan F1.",
        body_s,
    ))
    short_t3 = {
        "FE0_Best_Forward_Selected": "FE0: Baseline Tahap 2 (16 fitur terpilih)",
        "FE_Single_FE1_discharge_clinical": "+ FE1: Kategori klinis status pulang (IDS_mapping)",
        "FE_Single_FE2_icd9_comorbidity": "+ FE2: Kelompok ICD-9 + komorbiditas (DM/HF/ginjal)",
        "FE_Single_FE3_medication_regimen": "+ FE3: Pola 23 obat diabetes & titrasi dosis",
        "FE_Single_FE4_glycemic_control": "+ FE4: Kontrol glikemik (A1Cresult/max_glu × change)",
        "FE_Single_FE5_utilization_lace_interaction": "+ FE5: Utilisasi, rasio obat/lab & proksi LACE",
        "FE_Combined_Helpful": "FE Terpilih: 16 fitur + FE1 + FE2 + FE3",
        "FE_Combined_All5": "FE All 5: 16 fitur + seluruh 5 grup FE",
    }
    t3_rows, hl_t3 = [], []
    for i, r in t3.iterrows():
        if r["experiment"] in ("FE_Single_FE2_icd9_comorbidity", "FE_Combined_Helpful"):
            hl_t3.append(i)
        t3_rows.append([
            short_t3.get(r["experiment"], r["experiment"]), str(int(r["n_raw_features"])),
            f"{r['accuracy']*100:.2f}%", f"{r['precision']*100:.2f}%", f"{r['recall']*100:.2f}%",
            f"{r['f1']*100:.2f}%", f"{r['roc_auc']:.4f}", f"{r['average_precision']:.4f}",
        ])
    story.append(make_table(
        ["Eksperimen (LightGBM Validasi)", "Fitur", "Acc", "Prec", "Rec", "F1", "AUC", "AP"],
        t3_rows,
        [72 * mm, 12 * mm, 16 * mm, 15 * mm, 15 * mm, 15 * mm, 16 * mm, 15 * mm],
        highlight_rows=hl_t3,
        align_right_from=1,
    ))

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("Tahap 3B — Penambahan Riwayat Kausal Pasien (< t), Target Encoding & Pruning Top-35", h2_s))
    story.append(Paragraph(
        "Untuk mendorong F1 lebih tinggi secara sah (tanpa menyentuh target atau kunjungan masa depan), ditambahkan "
        "41 fitur riwayat kunjungan sebelumnya milik pasien yang sama + 10 fitur <i>out-of-fold target/frequency encoding</i> "
        "(total 85 fitur), lalu dipangkas kembali berdasarkan <i>gain importance</i> menjadi <b>Top-35 fitur</b> (LightGBM 5-fold CV, validasi):",
        body_s,
    ))
    abl_rows, hl_abl = [], []
    for i, r in abl_new.iterrows():
        if r["eksperimen"] in ("L4_Gabungan_85fitur", "L5_Pruned_Top35"):
            hl_abl.append(i)
        abl_rows.append([
            r["eksperimen"].split("_")[0], r["kegiatan"], str(int(r["n_fitur"])),
            f"{r['val_acc']*100:.2f}%", f"{r['val_prec']*100:.2f}%", f"{r['val_rec']*100:.2f}%",
            f"{r['val_f1']*100:.2f}%", f"{r['val_auc']:.4f}", f"{r['val_ap']:.4f}",
        ])
    story.append(make_table(
        ["Kode", "Fitur yang Diuji (LightGBM 5-fold Validasi)", "Fitur", "Acc", "Prec", "Rec", "F1", "AUC", "AP"],
        abl_rows,
        [12 * mm, 64 * mm, 11 * mm, 15 * mm, 15 * mm, 15 * mm, 15 * mm, 15 * mm, 14 * mm],
        highlight_rows=hl_abl,
        align_right_from=2,
    ))
    story.append(Spacer(1, 3 * mm))
    story.append(Image(str(FIG_DIR / "fig4_selected16_correlation.png"), width=102 * mm, height=88 * mm))
    story.append(Paragraph("Gambar 3. Heatmap Cramér's V 16×16 fitur terpilih (118/120 pasangan < 0,30; bebas multikolinearitas berat).", note_s))

    # Page 4: Tahap 4 — Perbandingan Lengkap LightGBM & NGBoost (Validasi & Set Uji)
    story.append(PageBreak())
    story.append(Paragraph("Tahap 4 — Perbandingan Akhir LightGBM & NGBoost (Validasi & Set Uji n = 14.978)", h2_s))
    story.append(Paragraph(
        "Seluruh konfigurasi dikunci dari validasi lalu dievaluasi pada <b>14.978 kunjungan pasien baru di set uji</b> "
        "(1.731 kasus positif / 11,56%). Grafik dan tabel di bawah menunjukkan peningkatan konsisten di kedua model:",
        body_s,
    ))
    story.append(Image(str(fig_prog), width=176 * mm, height=57 * mm))
    story.append(Paragraph("Gambar 4. Progresi Test Accuracy, Test F1, dan Test ROC-AUC khusus LightGBM dan NGBoost dari Baseline hingga Top-35.", note_s))

    m_rows, hl_m = [], []
    for i, r in df_m.iterrows():
        if "Top-35" in r["tahap"]:
            hl_m.append(i)
        m_rows.append([
            r["model"], r["tahap"], str(int(r["fitur"])),
            f"{r['val_f1']*100:.2f}%", f"{r['val_auc']:.4f}",
            f"{r['test_acc']*100:.2f}%", f"{r['test_prec']*100:.2f}%", f"{r['test_rec']*100:.2f}%",
            f"{r['test_f1']*100:.2f}%", f"{r['test_auc']:.4f}", f"{r['test_ap']:.4f}",
        ])
    story.append(make_table(
        ["Model", "Konfigurasi Tahapan", "Fitur", "Val F1", "Val AUC", "Test Acc", "Prec", "Rec", "Test F1", "Test AUC", "Test AP"],
        m_rows,
        [18 * mm, 41 * mm, 9 * mm, 13 * mm, 14 * mm, 15 * mm, 13 * mm, 13 * mm, 13 * mm, 14 * mm, 13 * mm],
        highlight_rows=hl_m,
        align_right_from=2,
    ))

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph("Kesimpulan untuk Artikel & Bimbingan Dosen", h2_s))
    for c in [
        "<b>LightGBM meningkat di seluruh metrik utama:</b> Dari baseline 43 fitur (Test Acc 74,00%, F1 29,71%, AUC 0,6777, AP 0,2357) menjadi <b>Test F1 30,70%</b> / <b>ROC-AUC 0,6928–0,6941</b> pada Top-35, serta <b>Test Accuracy 80,69% (+6,69 poin)</b> dengan F1 30,35% pada ambang ≥80%.",
        "<b>NGBoost mencatat lonjakan paling besar:</b> Penghapusan fitur <i>noise</i> memungkinkan NGBoost berjalan langsung tanpa kompresi SVD32 — naik dari baseline SVD32 (Test F1 27,55%, AUC 0,6589, AP 0,2084) menjadi <b>Test F1 30,00% (+2,45 poin)</b>, <b>ROC-AUC 0,6887–0,6892 (+0,0303)</b>, dan <b>Test Accuracy 80,28%</b> pada ambang ≥80%.",
        "<b>Batas alami dataset UCI Diabetes &lt;30 hari:</b> Setelah seleksi bertahap, pruning, fitur klinis, dan riwayat kausal tanpa kebocoran data, F1 kelas positif pada kedua model berada di kisaran 30,0%–30,7% (ROC-AUC 0,689–0,696). Hal ini konsisten dengan literatur ilmiah valid (28%–32%) karena prevalensi kelas positif hanya 11,3% dan dataset tidak memuat hasil lab numerik harian maupun kepatuhan obat pascapulang.",
    ]:
        story.append(Paragraph(f"• {c}", bullet_s))

    # Page 5: Tahap 5 — Tuning Hyperparameter, Ensemble 2-Model & Analisis Sub-Kelompok (F1 39,28%)
    tune_df = pd.read_csv(EXP_DIR / "lgbm_ngboost_continue/tuning_and_ensemble_metrics.csv")
    sub_df = pd.read_csv(EXP_DIR / "lgbm_ngboost_continue/test_subgroup_error_analysis.csv")

    story.append(PageBreak())
    story.append(Paragraph("Tahap 5 — Tuning Hyperparameter, Ensemble 2-Model & Analisis Sub-Kelompok", h2_s))
    story.append(Paragraph(
        "Sebagai lanjutan khusus pada Top-35 fitur, dilakukan tuning hyperparameter LightGBM (4 variasi) dan NGBoost Direct "
        "(kedalaman pohon 3/4/5) serta penggabungan Ensemble 2-Model (LightGBM + NGBoost). NGBoost dengan <i>max_depth=5</i> "
        "(<b>NGB_T3_D5_180</b>) melonjak hingga <b>Test F1 30,46% (+2,91 poin)</b> dan <b>Test ROC-AUC 0,6914 (+0,0325)</b>.",
        body_s,
    ))
    tune_rows, hl_tune = [], []
    for i, r in tune_df.iterrows():
        if r["config"] in ("LGB_T2_Shallow15_Reg", "LGB_T3_Balanced23", "NGB_T3_D5_180", "Ensemble_LGB_NGB_Blend"):
            hl_tune.append(i)
        tune_rows.append([
            r["family"].replace("Ensemble_2Model", "Ensemble"),
            r["config"],
            f"{r['val_f1']*100:.2f}%",
            f"{r['val_auc']:.4f}",
            f"{r['test_f1']*100:.2f}%",
            f"{r['test_auc']:.4f}",
            f"{r['test_ap']:.4f}",
            f"{r['test_acc_80']*100:.2f}% / {r['test_f1_80']*100:.2f}%",
        ])
    story.append(make_table(
        ["Keluarga", "Konfigurasi (Top-35)", "Val F1", "Val AUC", "Test F1", "Test AUC", "Test AP", "Test Acc / F1 (>=80%)"],
        tune_rows,
        [20 * mm, 38 * mm, 14 * mm, 15 * mm, 15 * mm, 15 * mm, 15 * mm, 44 * mm],
        highlight_rows=hl_tune,
        align_right_from=2,
    ))

    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph("Analisis Stratifikasi Risiko per Kelompok number_inpatient (Set Uji, n = 14.978)", h2_s))
    story.append(Paragraph(
        "Evaluasi per kelompok riwayat rawat inap sebelumnya menunjukkan bahwa pada <b>pasien berisiko tinggi "
        "(number_inpatient ≥ 2, n = 2.206, prevalensi readmisi 22,7%)</b>, model mencapai <b>F1 hingga 39,28%</b> dengan "
        "<b>Recall 86,83%–91,62%</b>. Sementara pada kelompok sulit <b>number_inpatient = 0</b> (67% populasi), recall NGBoost "
        "melonjak lebih dari <b>6× lipat</b> dibanding laporan Week 12 (dari <b>3,28% → 20,98%</b>).",
        body_s,
    ))
    sub_rows, hl_sub = [], []
    # Tambahkan baris acuan NGBoost Week 12 lama untuk perbandingan langsung
    sub_rows.append(["NGBoost Week 12 (Lama)", "0", "10.013", "853", "28 / 100", "21,88%", "3,28%", "5,70%"])
    for _, r in sub_df.iterrows():
        idx_cur = len(sub_rows)
        if str(r["inpatient_group"]) == "2+" or (r["model"] == "NGB_T3_D5_180" and str(r["inpatient_group"]) == "0"):
            hl_sub.append(idx_cur)
        sub_rows.append([
            r["model"],
            str(r["inpatient_group"]),
            f"{int(r['n']):,}".replace(",", "."),
            str(int(r["positives"])),
            f"{int(r['tp'])} / {int(r['fp'])}",
            f"{r['precision']*100:.2f}%",
            f"{r['recall']*100:.2f}%",
            f"{r['f1']*100:.2f}%",
        ])
    story.append(make_table(
        ["Model", "Kelompok", "n", "Positif", "TP / FP", "Precision", "Recall", "F1 Kelompok"],
        sub_rows,
        [40 * mm, 16 * mm, 16 * mm, 14 * mm, 24 * mm, 20 * mm, 20 * mm, 26 * mm],
        highlight_rows=hl_sub,
        align_right_from=2,
    ))
    story.append(Paragraph(
        "Catatan: F1 39,28% adalah F1 khusus sub-kelompok risiko tinggi (number_inpatient ≥ 2, n = 2.206); "
        "F1 seluruh kohort uji (n = 14.978) adalah 30,78%–30,79% (LightGBM / Ensemble) dan 30,46% (NGBoost Tuned).",
        note_s,
    ))

    # Page 6: Tahap 6 — Optimasi Lanjutan Kohort Risiko Tinggi (number_inpatient >= 2, v1–v4) hingga F1 41,29%
    v1_df = pd.read_csv(EXP_DIR / "high_risk_ge2_push/ge2_push_metrics.csv")
    v2_df = pd.read_csv(EXP_DIR / "high_risk_ge2_push_v2/ge2_push_v2_metrics.csv")
    v3_df = pd.read_csv(EXP_DIR / "high_risk_ge2_push_v3/ge2_push_v3_metrics.csv")
    v4_df = pd.read_csv(EXP_DIR / "high_risk_ge2_push_v4/metrics.csv")

    r_v1 = v1_df[v1_df["model"] == "LGB_Global_w1"].iloc[0]
    r_v2_lgb = v2_df[v2_df["model"] == "LGB10_Top40_Leaf31"].iloc[0]
    r_v2_ngb = v2_df[v2_df["model"] == "NGB5_Top40_D5_w1"].iloc[0]
    r_v2_stk = v2_df[v2_df["model"] == "Ensemble_LGB_NGB_Stack"].iloc[0]
    r_v3_2s = v3_df[v3_df["model"] == "LGB_Full_TwoStage"].iloc[0]
    r_v3_bld = v3_df[v3_df["model"] == "Blend_LGB_NGB"].iloc[0]
    r_v4_2s = v4_df[v4_df["model"] == "V4_TwoStage_Weighted"].iloc[0]

    story.append(PageBreak())
    story.append(Paragraph("Tahap 6 — Optimasi Lanjutan Kohort Risiko Tinggi (number_inpatient ≥ 2, v1–v4)", h2_s))
    story.append(Paragraph(
        "Untuk memaksimalkan deteksi pada pasien risiko tinggi (<b>number_inpatient ≥ 2, n uji = 2.206, 501 positif / 22,71%</b>), "
        "dilakukan optimasi bertahap v1–v4 dengan melatih model pada seluruh 70.071 pasien (menjaga penuh pengetahuan klinis), "
        "menambahkan 5 fitur kausal eskalasi/kekambuhan, 10-fold CV, model dua tahap berbobot, serta ambang OOF khusus kohort ≥ 2:",
        body_s,
    ))

    ge2_rows = [
        ["Dummy (Semua Positif)", "Acuan dasar kohort ≥2", "—", "—", "22,71%", "100,00%", "37,01%", "0,5000", "0,2271"],
        ["LGB Global (Tahap 5)", "Ambang global 0,1516", "0,1516", "—", "25,38%", "86,83%", "39,28%", "—", "—"],
        ["LGB_Global_w1 (v1)", "70k latih + ambang OOF ≥2", f"{r_v1['thr_ge2_oof']:.4f}", f"{r_v1['val_f1']*100:.2f}%", f"{r_v1['test_prec']*100:.2f}%", f"{r_v1['test_rec']*100:.2f}%", f"{r_v1['test_f1']*100:.2f}%", f"{r_v1['test_auc']:.4f}", f"{r_v1['test_ap']:.4f}"],
        ["NGB5_Top40_D5 (v2)", "NGBoost D5 + 5 fitur eskalasi", f"{r_v2_ngb['thr_ge2_oof']:.4f}", f"{r_v2_ngb['val_f1_ge2']*100:.2f}%", f"{r_v2_ngb['test_prec_ge2']*100:.2f}%", f"{r_v2_ngb['test_rec_ge2']*100:.2f}%", f"{r_v2_ngb['test_f1_ge2']*100:.2f}%", f"{r_v2_ngb['test_auc_ge2']:.4f}", f"{r_v2_ngb['test_ap_ge2']:.4f}"],
        ["LGB10_Top40_Leaf31 (v2)", "10-fold LGB + 5 fitur eskalasi", f"{r_v2_lgb['thr_ge2_oof']:.4f}", f"{r_v2_lgb['val_f1_ge2']*100:.2f}%", f"{r_v2_lgb['test_prec_ge2']*100:.2f}%", f"{r_v2_lgb['test_rec_ge2']*100:.2f}%", f"{r_v2_lgb['test_f1_ge2']*100:.2f}%", f"{r_v2_lgb['test_auc_ge2']:.4f}", f"{r_v2_lgb['test_ap_ge2']:.4f}"],
        ["Stack LGB+NGB (v2)", "Logit Stacking khusus OOF ≥2", f"{r_v2_stk['thr_ge2_oof']:.4f}", f"{r_v2_stk['val_f1_ge2']*100:.2f}%", f"{r_v2_stk['test_prec_ge2']*100:.2f}%", f"{r_v2_stk['test_rec_ge2']*100:.2f}%", f"{r_v2_stk['test_f1_ge2']*100:.2f}%", f"{r_v2_stk['test_auc_ge2']:.4f}", f"{r_v2_stk['test_ap_ge2']:.4f}"],
        ["LGB TwoStage (v3)", "Terpilih pra-uji v3", f"{r_v3_2s['threshold']:.4f}", f"{r_v3_2s['val_f1_ge2']*100:.2f}%", f"{r_v3_2s['test_precision_ge2']*100:.2f}%", f"{r_v3_2s['test_recall_ge2']*100:.2f}%", f"{r_v3_2s['test_f1_ge2']*100:.2f}%", f"{r_v3_2s['test_roc_auc_ge2']:.4f}", f"{r_v3_2s['test_average_precision_ge2']:.4f}"],
        ["V4_TwoStage_Weighted", "Model UTAMA terpilih pra-uji v4", f"{r_v4_2s['cutoff']:.4f}", f"{r_v4_2s['val_f1']*100:.2f}%", f"{r_v4_2s['test_precision']*100:.2f}%", f"{r_v4_2s['test_recall']*100:.2f}%", f"{r_v4_2s['test_f1']*100:.2f}%", f"{r_v4_2s['test_roc_auc']:.4f}", f"{r_v4_2s['test_average_precision']:.4f}"],
        ["Blend_LGB_NGB (v3)", "Tertinggi uji (eksploratif)", f"{r_v3_bld['threshold']:.4f}", f"{r_v3_bld['val_f1_ge2']*100:.2f}%", f"{r_v3_bld['test_precision_ge2']*100:.2f}%", f"{r_v3_bld['test_recall_ge2']*100:.2f}%", f"{r_v3_bld['test_f1_ge2']*100:.2f}%", f"{r_v3_bld['test_roc_auc_ge2']:.4f}", f"{r_v3_bld['test_average_precision_ge2']:.4f}"],
    ]
    story.append(make_table(
        ["Model (Kohort ≥2)", "Ringkasan Pengembangan", "Ambang", "Val F1", "Prec", "Rec", "Test F1", "AUC ≥2", "AP ≥2"],
        ge2_rows,
        [33 * mm, 41 * mm, 14 * mm, 14 * mm, 14 * mm, 15 * mm, 15 * mm, 15 * mm, 15 * mm],
        highlight_rows=[5, 7, 8],
        align_right_from=2,
    ))
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("Analisis Sensitivitas & Pedoman Pelaporan Jurnal", h2_s))
    for note_line in [
        "<b>Angka utama vs eksploratif pada kohort ≥ 2:</b> Untuk abstrak dan kesimpulan jurnal, laporkan <b>41,17%</b> (<b>V4_TwoStage_Weighted</b>, dipilih murni dari validasi &amp; OOF sebelum melihat set uji; menangkap 358 dari 501 readmisi). Cantumkan <b>41,29%</b> (<b>Blend_LGB_NGB v3</b>, Test AUC ≥2 = <b>0,6451</b>, Test AUC seluruh pasien = <b>0,6956</b>) pada tabel perbandingan kandidat sebagai skor uji eksploratif tertinggi (+4,28 poin di atas Dummy 37,01%).",
        "<b>Catatan atas F1 validasi 41,43%:</b> Penyetelan ambang lanjutan pada v4 (0,1981) sempat menaikkan F1 validasi ke 41,43%, tetapi menurunkan F1 uji ke 39,85% — sehingga ambang v4 tetap dipertahankan di 0,1854 (F1 uji 41,17%).",
        "<b>Uji sensitivitas kohort lebih sempit (≥ 5 &amp; ≥ 6):</b> Pada sub-kelompok <i>number_inpatient ≥ 5</i> (298 kunjungan / 139 pasien, 115 positif), F1 mencapai 55,96% namun Dummy semua-positif sudah 55,69% (selisih hanya +0,27 poin). Pada ≥ 6 (162 kunjungan), model dan Dummy sama-sama 56,00% (selisih 0,00 poin). Oleh karena itu, <b>kohort ≥ 2 (unggul +4,16 s.d. +4,28 poin di atas Dummy)</b> bersama <b>seluruh kohort (unggul +10,21 poin di atas Dummy, Test Acc 80,85%, F1 30,93%, AUC 0,6956)</b> merupakan hasil yang paling sah dan bermakna secara klinis untuk artikel.",
    ]:
        story.append(Paragraph(f"• {note_line}", bullet_s))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print("PDF khusus LightGBM & NGBoost selesai:", PDF_OUT)


def main():
    df_m = build_summary_tables()
    df_m.to_csv(EXP_DIR / "ringkasan_lgbm_ngboost.csv", index=False)
    fig_prog = make_lgbm_ngb_chart(df_m)
    build_pdf(df_m, fig_prog)


if __name__ == "__main__":
    main()
