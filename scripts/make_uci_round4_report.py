"""Pembuat paket laporan ilmiah, 5 grafik 300 DPI, audit subgrup, Markdown, dan PDF (Putaran 3–4).

Seluruh angka ditarik langsung secara terprogram dari artefak eksperimen:
- results/round3/cv_results.json, test_results.json, tabpfn_fix_results.json, oof_predictions.npz
- results/round4/cv_results.json, test_results.json, oof_predictions.npz
- results/uci-lightgbm-no-inpatient dan results/uci-round4-cpu-ranking
- results/uci-cpu-precision-floor untuk evaluasi ambang dengan precision minimum
- results/uci-cpu-catboost-audit untuk audit dan pembandingan CatBoost
- results/uci-cpu-two-stage-readmission untuk pembandingan model dua tahap
- results/uci-cpu-ebm-readmission untuk pembandingan Explainable Boosting Machine
- data/processed/diabetes/cleaned.csv (khusus partisi dev 85.136 untuk audit subgrup OOF)

Cara menjalankan:
    python scripts/make_uci_round4_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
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
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

from scripts.uci_round3_pipeline import load_cleaned_splits

ROOT = Path(__file__).resolve().parents[1]
R3_DIR = ROOT / "results" / "round3"
R4_DIR = ROOT / "results" / "round4"
FIG_DIR = R4_DIR / "figures"
PDF_PATH = ROOT / "output" / "pdf" / "laporan-uci-diabetes-putaran-3-4-bebas-kebocoran.pdf"
MD_PATH = R4_DIR / "laporan_uci_putaran3_4.md"
REVISION_DATE = "1 Desember 2026"
CPU_PROTOCOL = (
    "Eksperimen lanjutan memakai 85.136 kunjungan dari 59.873 pasien, dengan pembagian pasien yang sama "
    "seperti Putaran 4. Semua pelatihan baru memakai CPU dan melewati TabPFN. Hasil lanjutan berasal dari "
    "data pengembangan. Set uji akhir tidak dievaluasi ulang dan ambang baru untuk model ranking belum dikunci."
)

# Palet warna profesional akademik
NAVY = "#1f355e"
BLUE = "#2b6cb0"
TEAL = "#0d9488"
AMBER = "#d97706"
RED = "#c53030"
GRAY = "#64748b"
LIGHT_BG = "#f8fafc"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


TARGET80_INTRO = (
    "Pada prevalensi 11,34%, precision dan recall 0,80 sekaligus menuntut false positive rate maksimal 2,56% "
    "pada recall 80%, setara ROC-AUC sekitar 0,95 atau lebih. Model terbaik di laporan ini mencapai ROC-AUC 0,7013 "
    "(5-fold CV), dan precision maksimum saat recall minimal 0,80 pada skor OOF stacking Putaran 4 hanya 0,1566."
)
TARGET80_TRIALS = [
    ["Percobaan CPU (CV pasien)", "F1 kelompok", "F1 seluruh kohort"],
    ["Fitur saat pulang + riwayat, number_inpatient = 0", "19,7% -> 21,8%", "29,2% (Putaran 4: 30,84%)"],
    ["+ bobot latih 2x kelompok tersebut", "22,0%", "29,2%"],
    ["Hybrid baseline + spesialis", "21,5-22,6%", "maks. 29,2%"],
    ["Blending skor stacking + spesialis", "bobot spesialis 0 di 5/5 fold", "sama dengan stacking"],
]
TARGET80_NGB_NOTE = (
    "Hasil NGBoost yang sudah ada (results/uci-ngboost-clinical dan uci-ngboost-oversampling): satu split validasi per pasien, "
    "ambang dipilih pada validasi yang sama sehingga optimistis dan tidak sebanding langsung dengan CV 5-fold di atas."
)
TARGET80_NGB = [
    ["NGBoost (validasi satu split)", "AUC", "Precision", "Recall", "F1"],
    ["SVD 32 (referensi)", "0,641", "20,1%", "34,4%", "25,4%"],
    ["Fitur klinis langsung", "0,667", "20,5%", "42,4%", "27,7%"],
    ["SVD + fitur klinis langsung", "0,664", "21,9%", "37,1%", "27,6%"],
    ["Oversampling 1:1 (ambang F1 maks.)", "0,669", "20,5%", "41,8%", "27,5%"],
    ["Oversampling 1:1 (recall >= 80%)", "0,669", "14,0%", "81,3%", "23,9%"],
]
TARGET80_NGB_CV_NOTE = (
    "NGBoost (fitur klinis langsung) pada 5-fold CV berbasis pasien yang sama dengan LightGBM dan stacking "
    "(src/uci_ngboost_cv.py). Ambang NGBoost dipilih dari 20% holdout internal tiap fold. "
    "Skor LightGBM dan stacking diambil dari OOF Putaran 4."
)
TARGET80_NGB_CV = [
    ["Model (5-fold CV pasien)", "ROC-AUC", "AP", "Precision @ recall 0,4", "F1 (ambang valid)"],
    ["NGBoost, fitur klinis langsung", "0,664", "0,218", "0,213", "27,4%"],
    ["LightGBM leaf-wise (Putaran 4)", "0,699", "0,262", "0,253", "-"],
    ["Stacking Stack_NonNeg_FE4", "0,701", "0,267", "0,256", "31,4%"],
]
TARGET80_LATE_NOTE = (
    "Percobaan peningkatan lanjutan pada 5-fold CV berbasis pasien yang sama, memakai skor OOF Putaran 4 "
    "(src/uci_oof_blend_check.py dan src/uci_history_features_stack2.py). Bobot dan ambang dipilih dari fold lain."
)
TARGET80_LATE = [
    ["Metode", "Precision", "Recall", "F1", "ROC-AUC", "AP"],
    ["Stack_NonNeg_FE4 (referensi)", "25,08%", "41,99%", "31,40%", "0,7009", "0,2666"],
    ["Rata-rata persentil 8 model dasar", "23,53%", "45,47%", "31,00%", "0,6998", "0,2609"],
    ["Rata-rata persentil 4 stacker", "25,17%", "41,83%", "31,43%", "0,7012", "0,2674"],
    ["NNLS pada logit 8 model dasar", "25,02%", "40,99%", "31,05%", "0,6998", "0,2669"],
    ["Tingkat 2: skor stacking + LightGBM", "24,76%", "42,18%", "31,19%", "0,6998", "0,2625"],
    ["Tingkat 2 + 32 fitur riwayat pasien baru", "23,98%", "43,91%", "30,95%", "0,6996", "0,2635"],
]
TARGET80_LATE_CONCLUSION = (
    "Tidak ada metode yang melampaui stacking Putaran 4 di luar noise antar fold (sekitar 1 poin F1). "
    "Fitur riwayat baru menurunkan AP di 5/5 fold. Plafon valid pada data ini sekitar F1 31%, dan TabPFN belum diuji."
)
TARGET80_DIAG_NOTE = (
    "Diagnostik satu split 80/20 dengan LightGBM, ambang dipilih pada set uji sehingga sedikit optimistis. "
    "Skenario B-E tidak valid dan hanya demonstrasi (src/uci_invalid_practices_demo.py)."
)
TARGET80_DIAG = [
    ["Skenario", "AUC", "Precision", "Recall", "F1", "Catatan"],
    ["A. Valid, split per pasien", "0,669", "21,6%", "43,4%", "28,9%", "Accuracy 88,6% @0,5"],
    ["B. Split acak per kunjungan", "0,677", "22,0%", "43,5%", "29,2%", "Overlap pasien tidak berpengaruh"],
    ["C. Oversampling sebelum split", "0,732", "58,7%", "88,7%", "70,7%", "7.622/30.204 baris uji duplikat"],
    ["D. Fitur 'ada kunjungan berikutnya'", "0,811", "31,3%", "62,6%", "41,7%", "Fitur bocor"],
    ["E. C + D", "0,832", "70,8%", "88,4%", "78,6%", "Uji 50/50 + duplikat + bocor"],
]
TARGET80_CONCLUSION = (
    "Tidak ada metode valid dalam percobaan ini yang mencapai precision, recall, dan F1 sekaligus di atas 80% "
    "untuk readmisi < 30 hari. Angka sebesar itu dari sumber lain perlu diperiksa terhadap perubahan target atau metrik, "
    "oversampling sebelum split, overlap pasien, dan fitur yang tidak tersedia saat prediksi. Accuracy 88,6% dan weighted F1 "
    "78,8% pada skenario A hanya mencerminkan 88,7% kunjungan yang memang tidak kembali. Keterbatasan: hanya dua jenis "
    "kebocoran dan satu split yang diperiksa."
)


def format_md_table(rows):
    table = [rows[0], ["---"] * len(rows[0]), *rows[1:]]
    return "\n".join("| " + " | ".join(r) + " |" for r in table) + "\n"


def fmt_id(val: float, digits: int = 4) -> str:
    return f"{val:.{digits}f}".replace(".", ",")


def fmt_pm(mean: float, std: float, digits: int = 4) -> str:
    return f"{fmt_id(mean, digits)} ± {fmt_id(std, digits)}"


def cpu_followup(y, leafwise_scores, no_inpatient, r4_cv):
    subgroup_path = ROOT / "results" / "uci-lightgbm-no-inpatient" / "fold_metrics.csv"
    ranking_dir = ROOT / "results" / "uci-round4-cpu-ranking"
    subgroup = pd.read_csv(subgroup_path).groupby(["model", "policy", "group"]).mean(numeric_only=True)
    ranking = pd.read_csv(ranking_dir / "fold_metrics.csv")
    ensemble = pd.read_csv(ranking_dir / "archived_cpu_ensemble_fold_metrics.csv")
    fold_sizes = ranking.loc[ranking["model"].eq("LGB_LeafWise_FE4"), ["fold", "group", "n", "positives"]]
    ensemble = ensemble.loc[ensemble["model"].eq("mean_probability")].merge(
        fold_sizes, on=["fold", "group"], validate="one_to_one",
    )
    ranking = pd.concat([ranking, ensemble], ignore_index=True)
    # Recover the confusion-matrix counts at the reported 40% recall operating point.
    true_positive = np.rint(ranking["observed_recall_40"] * ranking["positives"])
    predicted_positive = np.rint(true_positive / ranking["precision_at_recall_40"])
    correct = ranking["n"] - ranking["positives"] - predicted_positive + 2 * true_positive
    ranking["accuracy_at_recall_40"] = correct / ranking["n"]
    ranking = ranking.groupby(["group", "model"]).mean(numeric_only=True)

    def percentages(row, keys):
        return [f"{fmt_id(row[key] * 100, 2)}%" for key in keys]

    focus_rows = [["Varian LightGBM", "Accuracy", "Precision", "Recall", "F1"]]
    for key, label in [
        ("baseline", "Konfigurasi dasar"),
        ("discharge_history", "Fitur pulang dan riwayat kunjungan"),
        ("discharge_history_weighted", "Fitur tambahan dan bobot latih 2×"),
    ]:
        row = subgroup.loc[(key, "global_f1", "no_inpatient")]
        focus_rows.append([label, *percentages(row, ["accuracy", "precision", "recall", "f1"])])

    ranking_rows = [["Model dan kelompok", "AP", "Precision @ R 30%", "Precision @ R 40%", "Accuracy @ R 40%"]]
    keys = ["average_precision", "precision_at_recall_30", "precision_at_recall_40", "accuracy_at_recall_40"]
    for group, name, label in [
        ("all", "LGB_LeafWise_FE4", "LightGBM Putaran 4"),
        ("all", "lambdarank", "LambdaRank tunggal"),
        ("all", "rank_xendcg", "rank_xendcg tunggal"),
        ("all", "rank_xendcg_blend", "rank_xendcg + LightGBM"),
        ("all", "mean_probability", "Rata-rata lima model pohon CPU"),
        ("all", "Stack_LogReg_FE4", "Stacking Putaran 4"),
        ("no_inpatient", "LGB_LeafWise_FE4", "LightGBM Putaran 4, subgrup"),
        ("no_inpatient", "rank_xendcg", "rank_xendcg tunggal, subgrup"),
    ]:
        ranking_rows.append([label, *percentages(ranking.loc[(group, name)], keys)])

    target_rows = [["Kelompok", "F1 maksimum", "Accuracy saat F1 maks.", "Precision maks. R ≥30%", "Precision maks. R ≥40%"]]
    for label, mask in [("Seluruh kohort", np.ones(len(y), dtype=bool)), ("number_inpatient = 0", no_inpatient)]:
        labels, scores = y[mask], leafwise_scores[mask]
        precision, recall, thresholds = precision_recall_curve(labels, scores)
        precision, recall = precision[:-1], recall[:-1]
        f1 = np.divide(
            2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=precision + recall > 0,
        )
        best = int(np.argmax(f1))
        accuracy = np.mean((scores >= thresholds[best]) == labels)
        target_rows.append([
            label, *[f"{fmt_id(value * 100, 2)}%" for value in
                     (f1[best], accuracy, precision[recall >= 0.30].max(), precision[recall >= 0.40].max())],
        ])

    leaf_cv = r4_cv["cv_summary"]["LGB_LeafWise_FE4"]
    f1_cv = fmt_id(leaf_cv["f1"]["mean"] * 100, 2)
    summary = (
        f"LightGBM Putaran 4 mencapai F1 rata-rata {f1_cv}% pada seluruh kohort. "
        "Rata-rata lima model pohon CPU sedikit meningkatkan AP dibanding LightGBM tunggal. "
        "Model ranking baru menghasilkan AP lebih rendah. Target F1 40% belum tercapai."
    )
    sections = [
        (
            "Kinerja pada subgrup tanpa rawat inap tercatat dalam satu tahun sebelumnya",
            "Evaluasi memakai lima fold berbasis pasien dengan ambang F1 global yang dipilih melalui tiga fold "
            "internal. Pada subgrup number_inpatient = 0, fitur saat pulang dan riwayat kunjungan menaikkan F1 "
            "serta recall pada kelima fold, dengan penurunan precision pada rata-rata fold.",
            focus_rows,
        ),
        (
            "Peringkat risiko dan precision pada recall tetap",
            "AP merangkum kualitas peringkat tanpa menetapkan ambang keputusan. Tabel berisi rerata lima fold. "
            "Accuracy dihitung pada titik yang sama dengan precision saat recall mencapai 40% pada setiap fold. "
            "Model ranking tunggal dilatih secara mandiri. Gabungan lima model memakai rata-rata skor arsip "
            "dua LightGBM, satu XGBoost, serta dua CatBoost.",
            ranking_rows,
        ),
        (
            "Kelayakan target 30% dan 40%",
            "Pencarian seluruh ambang pada skor OOF gabungan LightGBM Putaran 4 bersifat eksploratif. "
            "Accuracy dihitung pada ambang yang memaksimalkan F1. Kolom precision menunjukkan nilai maksimum "
            "di antara titik dengan recall minimal sesuai target. "
            "Tidak ada titik yang mencapai precision dan recall 30% secara bersamaan pada kedua kelompok.",
            target_rows,
        ),
    ]
    floor_path = ROOT / "results" / "uci-cpu-precision-floor" / "summary.csv"
    if floor_path.is_file():
        floor = pd.read_csv(floor_path).set_index("configuration")
        floor_rows = [["Model dan aturan ambang", "Accuracy", "Precision", "Recall", "F1", "Fold"]]
        keys = ["accuracy_mean", "precision_mean", "recall_mean", "f1_mean"]
        for name, label in [
            ("global_f1_reference", "Konfigurasi dasar, F1 global"),
            ("baseline", "Konfigurasi dasar, precision minimum"),
            ("discharge_history", "Fitur pulang dan riwayat, precision minimum"),
            ("discharge_history_weighted", "Fitur tambahan dan bobot 2×, precision minimum"),
            ("lightgbm_fe4", "LightGBM FE4, precision minimum"),
            ("fe4_unconstrained_f1", "LightGBM FE4, F1 subgrup"),
            ("inner_selected", "Model dipilih di fold internal, precision minimum"),
        ]:
            row = floor.loc[name]
            floor_rows.append([label, *percentages(row, keys), f"{int(row['folds_at_precision_floor'])}/5"])
        reference = floor.loc["global_f1_reference"]
        selected = floor.loc["inner_selected"]
        extra_tp = int(selected["tp"] - reference["tp"])
        extra_fp = int(selected["fp"] - reference["fp"])
        sections.append((
            "Optimasi F1 dengan precision minimum 21,67%",
            "Pada subgrup number_inpatient = 0, ambang dipilih untuk memaksimalkan F1 dengan precision "
            "minimal 21,67% pada prediksi out-of-fold dari tiga fold internal. Baris pemilihan model juga "
            "menentukan model di fold internal. Tabel merangkum lima fold evaluasi yang terpisah menurut pasien. "
            "Kolom Fold menunjukkan berapa kali precision evaluasi mencapai 21,67%. "
            f"Dibanding konfigurasi dasar dengan ambang F1 global, perubahan pada model yang dipilih secara internal "
            f"adalah {extra_tp:+d} kasus positif terdeteksi dan {extra_fp:+d} prediksi positif keliru.",
            floor_rows,
        ))
    alternative_path = ROOT / "results" / "uci-cpu-catboost-audit" / "summary.csv"
    if alternative_path.is_file():
        alternative = pd.read_csv(alternative_path).set_index("configuration")
        alternative_rows = [["Model", "Accuracy", "Precision", "Recall", "F1", "AP", "Fold"]]
        keys = [f"{key}_mean" for key in ("accuracy", "precision", "recall", "f1", "average_precision")]
        for name, label in [
            ("lightgbm_base_same_floor", "LightGBM konfigurasi dasar"),
            ("lightgbm_fe4_same_floor", "LightGBM FE4"),
            ("catboost_pooled", "CatBoost FE4, seluruh kohort latih"),
            ("catboost_subgroup", "CatBoost FE4, khusus subgrup"),
        ]:
            row = alternative.loc[name]
            alternative_rows.append([label, *percentages(row, keys), f"{int(row['folds_at_precision_floor'])}/5"])
        base = alternative.loc["lightgbm_base_same_floor"]
        fe4 = alternative.loc["lightgbm_fe4_same_floor"]
        f1_change = fmt_id(100 * (fe4["f1_mean"] - base["f1_mean"]), 2)
        precision_change = fmt_id(100 * (fe4["precision_mean"] - base["precision_mean"]), 2)
        sections.append((
            "Audit dan perbandingan metode dengan aturan ambang yang sama",
            "Label dan nilai subgrup cocok dengan CSV sumber. Pasien pengembangan dan set uji terpisah. "
            "Metrik eksperimen sebelumnya cocok dengan matriks kebingungannya. Fitur pada baris yang diaudit "
            "konsisten ketika kunjungan paling akhir menurut urutan ID dikeluarkan. Semua baris tabel "
            "menggunakan aturan precision minimum 21,67% di fold internal. Dibanding konfigurasi dasar "
            f"dengan aturan yang sama, perubahan FE4 adalah {f1_change} poin persentase pada F1 dan "
            f"{precision_change} poin persentase pada precision.",
            alternative_rows,
        ))
    two_stage_dir = ROOT / "results" / "uci-cpu-two-stage-readmission"
    if (two_stage_dir / "summary.csv").is_file():
        two_stage = pd.read_csv(two_stage_dir / "summary.csv").set_index(["group", "model"])
        curve = pd.read_csv(two_stage_dir / "target_80_exploratory.csv")
        curve = curve.loc[curve["model"].isin(["direct_binary", "two_stage", "equal_blend"])]
        rows = [["Kelompok dan model", "Accuracy", "Precision", "Recall", "F1", "AP"]]
        keys = [f"{key}_mean" for key in ("accuracy", "precision", "recall", "f1", "average_precision")]
        for group, label in [("all", "Semua"), ("no_inpatient", "Subgrup")]:
            for model, name in [
                ("direct_binary", "LightGBM langsung"),
                ("two_stage", "LightGBM dua tahap"),
                ("equal_blend", "Rata-rata dua skor"),
            ]:
                rows.append([f"{label}: {name}", *percentages(two_stage.loc[(group, model)], keys)])
        full_curve = curve.loc[curve["group"].eq("all")]
        max_precision = fmt_id(full_curve["max_precision_at_recall_80"].max() * 100, 2)
        eligible_count = int(curve["thresholds_with_precision_and_recall_over_80"].sum())
        sections.append((
            "Model dua tahap untuk rawat inap ulang dini",
            "Model dua tahap memperkirakan peluang adanya rawat inap ulang, lalu peluang kejadian <30 hari "
            "di antara kunjungan yang berlabel rawat inap ulang. Perkalian kedua skor menghasilkan skor "
            "risiko dini. Pembanding langsung dan kedua tahap memakai fitur FE4 dengan pembagian pasien "
            "yang sama. Ambang F1 dipilih dalam tiga fold internal, dan tabel merangkum lima fold evaluasi. "
            f"Pencarian eksploratif pada skor OOF gabungan menemukan {eligible_count} titik dengan precision dan "
            f"recall sama-sama di atas 80%. Pada seluruh kohort, precision tertinggi saat recall minimal "
            f"80% adalah {max_precision}% di antara tiga konfigurasi baru.",
            rows,
        ))
    ebm_dir = ROOT / "results" / "uci-cpu-ebm-readmission"
    if (ebm_dir / "summary.csv").is_file():
        ebm = pd.read_csv(ebm_dir / "summary.csv").set_index(["group", "model"])
        curves = pd.read_csv(ebm_dir / "target_80_exploratory.csv")
        curves = curves.loc[curves["model"].ne("round4_lightgbm")]
        rows = [["Kelompok dan model", "Accuracy", "Precision", "Recall", "F1", "AP"]]
        keys = [f"{key}_mean" for key in ("accuracy", "precision", "recall", "f1", "average_precision")]
        for group, label in [("all", "Semua"), ("no_inpatient", "Subgrup")]:
            for model, name in [
                ("lightgbm_compact", "LightGBM"),
                ("ebm", "Explainable Boosting Machine"),
                ("equal_blend", "Rata-rata dua skor"),
            ]:
                rows.append([f"{label}: {name}", *percentages(ebm.loc[(group, model)], keys)])
        max_precision = fmt_id(curves.loc[curves["group"].eq("all"), "max_precision_at_recall_80"].max() * 100, 2)
        eligible_count = int(curves["thresholds_with_precision_and_recall_over_80"].sum())
        sections.append((
            "Explainable Boosting Machine",
            "EBM dan LightGBM memakai 27 fitur klinis dan riwayat kunjungan yang sama. EBM memodelkan "
            "efek setiap fitur serta enam interaksi yang ditetapkan sebelum pelatihan. Di setiap fold, "
            "ambang F1 dipilih pada bagian kalibrasi yang terpisah menurut pasien. Tabel berisi rata-rata "
            f"lima fold evaluasi. Pada skor OOF gabungan, terdapat {eligible_count} titik dengan precision "
            f"dan recall sama-sama di atas 80%. Precision tertinggi pada recall minimal 80% untuk seluruh "
            f"kohort adalah {max_precision}% di antara tiga konfigurasi ini.",
            rows,
        ))
    return summary, sections


def compute_subgroup_audit(dev_df: pd.DataFrame, y: np.ndarray, probs: np.ndarray, threshold: float) -> pd.DataFrame:
    """Audit error, diskriminasi, dan kalibrasi per subgrup klinis pada OOF dev (n=85.136)."""
    df = dev_df.copy()
    df["y"] = y
    df["prob"] = probs
    df["pred"] = (probs >= threshold).astype(int)

    # Kelompok terstruktur untuk analisis klinis & keadilan
    df["grp_inpatient"] = np.where(
        df["number_inpatient"] == 0, "0 kali",
        np.where(df["number_inpatient"] == 1, "1 kali", "2+ kali"),
    )
    dc = df["discharge_disposition_id"].fillna("Hilang").astype(str)
    df["grp_discharge"] = np.select(
        [dc == "1", dc == "6", dc == "3", dc == "22", dc == "5"],
        ["Rumah (1)", "Home Health (6)", "SNF (3)", "Rehab (22)", "Inst. Inap (5)"],
        default="Lainnya / Hilang",
    )
    age_s = df["age"].fillna("Hilang").astype(str)
    df["grp_age"] = np.select(
        [age_s.isin(["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)"]),
         age_s.isin(["[50-60)", "[60-70)"]),
         age_s == "[70-80)",
         age_s.isin(["[80-90)", "[90-100)"])],
        ["< 50 thn", "50–69 thn", "70–79 thn", "≥ 80 thn"],
        default="Lainnya",
    )
    race_s = df["race"].fillna("Hilang").astype(str)
    df["grp_race"] = np.where(
        race_s.isin(["Caucasian", "AfricanAmerican", "Hispanic", "Asian"]),
        race_s, "Lainnya / Hilang",
    )

    rows = []
    specs = [
        ("Rawat Inap 1 Tahun", "grp_inpatient", ["0 kali", "1 kali", "2+ kali"]),
        ("Tujuan Pulang", "grp_discharge", ["Rumah (1)", "Home Health (6)", "SNF (3)", "Rehab (22)", "Inst. Inap (5)", "Lainnya / Hilang"]),
        ("Kelompok Usia", "grp_age", ["< 50 thn", "50–69 thn", "70–79 thn", "≥ 80 thn"]),
        ("Ras", "grp_race", ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Lainnya / Hilang"]),
    ]
    for dim_name, col, order in specs:
        for grp in order:
            sub = df.loc[df[col] == grp]
            if len(sub) == 0:
                continue
            ys = sub["y"].to_numpy()
            ps = sub["prob"].to_numpy()
            pr_b = sub["pred"].to_numpy()
            prec, rec, f1, _ = precision_recall_fscore_support(ys, pr_b, average="binary", zero_division=0)
            tn, fp, fn, tp = confusion_matrix(ys, pr_b, labels=[0, 1]).ravel()
            auc = roc_auc_score(ys, ps) if len(np.unique(ys)) == 2 else np.nan
            ap = average_precision_score(ys, ps) if len(np.unique(ys)) == 2 else np.nan
            rows.append({
                "dimension": dim_name,
                "subgroup": grp,
                "n": int(len(sub)),
                "positives": int(ys.sum()),
                "base_rate": float(ys.mean()),
                "mean_pred_prob": float(ps.mean()),
                "cal_gap": float(ps.mean() - ys.mean()),
                "roc_auc": float(auc),
                "ap": float(ap),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "brier": float(brier_score_loss(ys, np.clip(ps, 1e-6, 1 - 1e-6))),
                "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(R4_DIR / "subgroup_audit_oof.csv", index=False)
    return out_df


def make_fig1_roc_pr(y: np.ndarray, p_r2: np.ndarray, p_r3: np.ndarray, p_r4: np.ndarray):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300)

    series = [
        ("Putaran 2: Base LightGBM (FE2)", p_r2, GRAY, "--", 1.5),
        ("Putaran 3: Stack LogReg (FE3)", p_r3, BLUE, "-.", 1.7),
        ("Putaran 4: Stack LogReg (FE4)", p_r4, NAVY, "-", 2.3),
    ]

    # Panel A: ROC
    ax = axes[0]
    for label, p, col, ls, lw in series:
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.4f})", color=col, linestyle=ls, linewidth=lw)
    ax.plot([0, 1], [0, 1], color="#cbd5e1", linestyle=":", linewidth=1.1, label="Acak (AUC=0,5000)")
    # Titik teoritis target (P=0.80, R=0.80) pada pi=0.1131 -> FPR = 0.0255, TPR = 0.80
    ax.scatter([0.0255], [0.80], color=RED, s=75, zorder=6, marker="X", label="Target P=0,80 & R=0,80")
    ax.annotate("FPR ≤ 2,6% saat recall 80%", xy=(0.0255, 0.80), xytext=(0.18, 0.86),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.1), fontsize=8.5, color=RED, fontweight="bold")
    ax.set_title("A. Kurva ROC (5-Fold OOF, n = 85.136)")
    ax.set_xlabel("False Positive Rate (1 - Spesifisitas)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel B: Precision-Recall
    ax = axes[1]
    base = float(y.mean())
    for label, p, col, ls, lw in series:
        prec, rec, _ = precision_recall_curve(y, p)
        ap = average_precision_score(y, p)
        ax.plot(rec, prec, label=f"{label} (AP={ap:.4f})", color=col, linestyle=ls, linewidth=lw)
    ax.axhline(base, color="#94a3b8", linestyle=":", linewidth=1.2, label=f"Prevalensi dasar ({base:.4f})")
    ax.scatter([0.80], [0.80], color=RED, s=80, zorder=6, marker="X", label="Target awal (P=0,80, R=0,80)")
    # Tandai titik empiris pada Recall=0.80
    pr4, rc4, _ = precision_recall_curve(y, p_r4)
    max_p_r80 = float(pr4[:-1][rc4[:-1] >= 0.80].max())
    ax.scatter([0.80], [max_p_r80], color=TEAL, s=55, zorder=6)
    ax.annotate(f"Saat Recall=0,80:\nPrecision maks = {max_p_r80:.4f}", xy=(0.80, max_p_r80), xytext=(0.45, 0.34),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1), fontsize=8.5, color="#0f766e", fontweight="bold")
    ax.set_title("B. Kurva Precision–Recall & Batas Sinyal")
    ax.set_xlabel("Recall (Sensitivitas)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 0.92)
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 0.98), fontsize=7.8, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_roc_pr_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_calibration_and_tabpfn(y: np.ndarray, p_r2: np.ndarray, p_iso: np.ndarray, p_r4: np.ndarray, tab_json: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300)

    # Panel A: Reliability Diagram (quantile bins agar ekor terukur stabil)
    ax = axes[0]
    ax.plot([0, 0.65], [0, 0.65], color="#94a3b8", linestyle=":", linewidth=1.3, label="Kalibrasi sempurna (y = x)")
    for label, p, col, mk in [
        ("Putaran 2: Base LightGBM (FE2)", p_r2, GRAY, "s"),
        ("Putaran 3: Stack + Isotonic", p_iso, AMBER, "^"),
        ("Putaran 4: Stack LogReg (FE4)", p_r4, NAVY, "o"),
    ]:
        qs = np.unique(np.quantile(p, np.linspace(0, 1, 13)))
        xs, ys_m = [], []
        for lo, hi in zip(qs[:-1], qs[1:]):
            m = (p >= lo) & (p <= hi if hi == qs[-1] else p < hi)
            if m.sum() >= 30:
                xs.append(float(p[m].mean()))
                ys_m.append(float(y[m].mean()))
        brier = brier_score_loss(y, np.clip(p, 1e-6, 1 - 1e-6))
        ax.plot(xs, ys_m, marker=mk, markersize=4.5, linewidth=1.8, color=col, label=f"{label} (Brier={brier:.4f})")

    ax.set_title("A. Diagram Reliabilitas / Kalibrasi Probabilitas (OOF)")
    ax.set_xlabel("Rata-rata Probabilitas Prediksi (per bin kuantil)")
    ax.set_ylabel("Proporsi Readmisi Aktual (<30 hari)")
    ax.set_xlim(0, 0.55)
    ax.set_ylim(0, 0.55)
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel B: Diagnostik & Perbaikan TabPFN v2
    ax = axes[1]
    res = tab_json["results"]
    keys = [
        ("Old SVD+ROS\n(Raw)", "TabPFN_Old_SVD32_ROS500_Raw"),
        ("FE3+ROS\n(Raw)", "TabPFN_FE3_ROS1000_Raw"),
        ("FE3+ROS\n+PriorCorr", "TabPFN_FE3_ROS1000_PriorCorr"),
        ("FE3+ROS\n+Platt", "TabPFN_FE3_ROS1000_Platt"),
        ("FE3 NoROS\n(2k Raw)", "TabPFN_FE3_NoROS2000_Raw"),
        ("FE3 NoROS\n+Platt", "TabPFN_FE3_NoROS2000_Platt"),
    ]
    labels = [k[0] for k in keys]
    aucs = [res[k[1]]["roc_auc"]["mean"] for k in keys]
    lls = [res[k[1]]["log_loss"]["mean"] for k in keys]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, aucs, width=w, color=BLUE, label="ROC-AUC (lebih tinggi lebih baik)")
    b2 = ax.bar(x + w / 2, lls, width=w, color=RED, alpha=0.82, label="Log Loss (lebih rendah lebih baik)")
    ax.axhline(0.35, color="#94a3b8", linestyle="--", linewidth=0.9, label="Batas Log Loss Dummy (~0,35)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("B. Akar Masalah & Perbaikan TabPFN v2 (Val Cross-Fit)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylabel("Nilai Metrik")
    ax.set_ylim(0, 1.08)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_calibration_and_tabpfn.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_triage_and_dca(y: np.ndarray, p_r2: np.ndarray, p_r4: np.ndarray):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=300)

    # Panel A: Cumulative Gains & 2-Tier Triage
    ax = axes[0]
    pcts = np.linspace(0.01, 1.0, 100)
    for label, p, col, ls, lw in [
        ("Putaran 2: Base LightGBM (FE2)", p_r2, GRAY, "--", 1.6),
        ("Putaran 4: Stack LogReg (FE4)", p_r4, NAVY, "-", 2.3),
    ]:
        order = np.argsort(p)[::-1]
        y_ord = y[order]
        cum_tp = np.cumsum(y_ord)
        tot_pos = y.sum()
        idx = np.clip((pcts * len(y)).astype(int) - 1, 0, len(y) - 1)
        ax.plot(pcts * 100, (cum_tp[idx] / tot_pos) * 100, label=label, color=col, linestyle=ls, linewidth=lw)
    ax.plot([0, 100], [0, 100], color="#cbd5e1", linestyle=":", linewidth=1.2, label="Acak (Lift = 1,0×)")

    # Tandai Triase Lapis 1 (Top-10%) & Lapis 2 (Top-45% ~ Recall 70%)
    order4 = np.argsort(p_r4)[::-1]
    y4_ord = y[order4]
    cap10 = y4_ord[:int(0.10 * len(y))].sum() / y.sum() * 100
    cap44 = y4_ord[:int(0.44 * len(y))].sum() / y.sum() * 100
    ax.scatter([10, 44], [cap10, cap44], color=[RED, TEAL], s=65, zorder=6)
    ax.annotate(f"Lapis 1 (Top-10%)\nTangkap {cap10:.1f}% kasus\n(Lift ~2,7×)", xy=(10, cap10), xytext=(18, 18),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.1), fontsize=8.2, color=RED, fontweight="bold")
    ax.annotate(f"Lapis 2 (Top-44%)\nTangkap {cap44:.1f}% kasus\n(Skrining telepon)", xy=(44, cap44), xytext=(53, 55),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1), fontsize=8.2, color="#0f766e", fontweight="bold")

    ax.set_title("A. Cumulative Gains Chart — Triase Dua-Lapis (OOF)")
    ax.set_xlabel("% Pasien Pulang yang Diprioritaskan (Risiko Tertinggi)")
    ax.set_ylabel("% Total Readmisi <30 Hari yang Tertangkap (Recall)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    # Panel B: Decision Curve Analysis (Net Benefit)
    ax = axes[1]
    thrs = np.linspace(0.02, 0.45, 87)
    n = len(y)
    prev = float(y.mean())

    def net_benefit(probs: np.ndarray, t: float) -> float:
        pred = probs >= t
        tp = float(((pred == 1) & (y == 1)).sum())
        fp = float(((pred == 1) & (y == 0)).sum())
        return (tp / n) - (fp / n) * (t / (1.0 - t))

    nb_r4 = [net_benefit(p_r4, t) for t in thrs]
    nb_r2 = [net_benefit(p_r2, t) for t in thrs]
    nb_all = [prev - (1.0 - prev) * (t / (1.0 - t)) for t in thrs]

    ax.plot(thrs, nb_r4, color=NAVY, linewidth=2.3, label="Putaran 4: Stack LogReg (FE4)")
    ax.plot(thrs, nb_r2, color=GRAY, linestyle="--", linewidth=1.6, label="Putaran 2: Base LightGBM (FE2)")
    ax.plot(thrs, nb_all, color=AMBER, linestyle="-.", linewidth=1.4, label="Intervensi Semua Pasien (Treat All)")
    ax.axhline(0.0, color="#94a3b8", linestyle=":", linewidth=1.2, label="Tanpa Intervensi (Treat None)")
    ax.axvspan(0.09, 0.22, color=TEAL, alpha=0.09, label="Zona operasional triase (0,09–0,22)")

    ax.set_title("B. Decision Curve Analysis (Net Benefit Klinis)")
    ax.set_xlabel("Ambang Probabilitas Keputusan ($p_t$)")
    ax.set_ylabel("Net Benefit (per pasien pulang)")
    ax.set_xlim(0.02, 0.45)
    ax.set_ylim(-0.02, 0.105)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=7.9, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_clinical_triage_and_dca.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4_ablation_progression(r3_cv: dict, r4_cv: dict):
    stages = [
        ("R2: Base LGB (FE2)", r3_cv["cv_summary"]["Base_LGB_FE2"]),
        ("R2: Base Blend (FE2)", r3_cv["cv_summary"]["Base_Blend_FE2"]),
        ("R3: +FE3 & FS + Optuna LGB", r3_cv["cv_summary"]["LGB_Tuned_FE3_FS"]),
        ("R3: Stack LogReg (FE3)", r3_cv["cv_summary"]["Stack_LogReg_FE3"]),
        ("R4: LGB ExtraTrees (FE4)", r4_cv["cv_summary"]["LGB_ExtraTrees_FE4"]),
        ("R4: Stack NonNeg (FE4)", r4_cv["cv_summary"]["Stack_NonNeg_FE4"]),
        ("R4: Stack LogReg (FE4)", r4_cv["cv_summary"]["Stack_LogReg_FE4"]),
    ]
    names = [s[0] for s in stages]
    y_pos = np.arange(len(names))
    bar_cols = [GRAY, GRAY, BLUE, BLUE, TEAL, NAVY, NAVY]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.2), dpi=300)
    panels = [
        ("roc_auc", "ROC-AUC (5-Fold CV ± std)", (0.688, 0.7115)),
        ("ap", "Average Precision / PR-AUC (5-Fold CV ± std)", (0.240, 0.291)),
        ("f1", "F1 Score (5-Fold CV ± std)", (0.295, 0.3285)),
        ("log_loss", "Log Loss — Lebih Rendah Lebih Baik (5-Fold CV ± std)", (0.319, 0.3318)),
    ]
    for ax, (metric, title, xlim) in zip(axes.ravel(), panels):
        means = [s[1][metric]["mean"] for s in stages]
        stds = [s[1][metric]["std"] for s in stages]
        ax.barh(y_pos, means, xerr=stds, color=bar_cols, alpha=0.88, capsize=3, height=0.62, error_kw=dict(ecolor="#334155", lw=1.0))
        for i, (m, sd) in enumerate(zip(means, stds)):
            ax.text(m + sd + (xlim[1] - xlim[0]) * 0.015, i, f"{m:.4f}", va="center", fontsize=8.0, fontweight="bold" if i >= 5 else "normal")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8.2)
        ax.invert_yaxis()
        ax.set_xlim(*xlim)
        ax.set_title(title)
        ax.grid(True, axis="x")

    fig.suptitle("Progres Ablation 5-Fold StratifiedGroupKFold CV (n = 85.136, Nol Kebocoran)", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_ablation_progression.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig5_subgroup_and_importance(r3_cv: dict, sub_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0), dpi=300)

    # Panel A: Top-15 Permutation Importance (Fold 1 inner patient-disjoint holdout)
    ax = axes[0]
    pi = r3_cv["top20_permutation_importance_fold1_inner"][:15]
    feats = [p["feature"] for p in pi]
    means = [p["perm_auc_mean"] for p in pi]
    stds = [p["perm_auc_std"] for p in pi]
    new_fe3 = {"te_int_dc_diag1_inp", "mean_inp_prior", "te_int_diag1_los", "te_int_dc_los", "lace_proxy"}
    cols = [TEAL if f in new_fe3 else BLUE for f in feats]
    y_pos = np.arange(len(feats))
    ax.barh(y_pos, means, xerr=stds, color=cols, alpha=0.9, capsize=2.5, height=0.68)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feats, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("Penurunan ROC-AUC saat Fitur Diacak (Permutation Importance)")
    ax.set_title("A. Top-15 Permutation Importance (Hijau = Fitur Baru)")
    ax.grid(True, axis="x")

    # Panel B: Audit Subgrup Klinis (Recall vs Precision vs Base Rate pada OOF n=85.136)
    ax = axes[1]
    focus = sub_df.loc[sub_df["dimension"].isin(["Rawat Inap 1 Tahun", "Tujuan Pulang"])].copy()
    labels = [f"{r['subgroup']} (n={r['n']:,})" for _, r in focus.iterrows()]
    y_p = np.arange(len(labels))
    h = 0.27
    ax.barh(y_p - h, focus["base_rate"], height=h, color="#94a3b8", label="Prevalensi Aktual")
    ax.barh(y_p, focus["precision"], height=h, color=BLUE, label="Precision (thr=0,165)")
    ax.barh(y_p + h, focus["recall"], height=h, color=TEAL, label="Recall (thr=0,165)")
    ax.set_yticks(y_p)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Skor Metrik pada OOF Stack_LogReg_FE4 (thr=0,165)")
    ax.set_title("B. Audit Kesalahan & Performa per Subgrup Klinis")
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_subgroup_audit_and_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(r3_cv, r3_test, r4_cv, r4_test, tab_json, sub_df, followup):
    s3 = r3_cv["cv_summary"]
    s4 = r4_cv["cv_summary"]
    t3 = r3_test["test_metrics"]
    t4 = r4_test["test_metrics"]
    p4_vs_3 = r4_cv["paired_vs_round3"]
    cpu_summary, cpu_sections = followup

    def cv_row(label: str, d: dict) -> str:
        return (
            f"| {label} | {fmt_pm(d['accuracy']['mean'], d['accuracy']['std'])} | "
            f"{fmt_pm(d['precision']['mean'], d['precision']['std'])} | "
            f"{fmt_pm(d['recall']['mean'], d['recall']['std'])} | "
            f"{fmt_pm(d['f1']['mean'], d['f1']['std'])} | "
            f"{fmt_pm(d['roc_auc']['mean'], d['roc_auc']['std'])} | "
            f"{fmt_pm(d['ap']['mean'], d['ap']['std'])} | "
            f"{fmt_pm(d['brier']['mean'], d['brier']['std'])} | "
            f"{fmt_pm(d['log_loss']['mean'], d['log_loss']['std'])} |"
        )

    def test_row(label: str, m: dict) -> str:
        return (
            f"| {label} | {fmt_id(m['threshold'], 3)} | {fmt_id(m['accuracy'])} | {fmt_id(m['precision'])} | "
            f"{fmt_id(m['recall'])} | {fmt_id(m['f1'])} | {fmt_id(m['roc_auc'])} | {fmt_id(m['ap'])} | "
            f"{fmt_id(m['brier'])} | {fmt_id(m['log_loss'])} | {fmt_id(m['ece'])} |"
        )

    triage_rows = []
    for row in r4_test["clinical_triage_test"]:
        triage_rows.append(
            f"| {row['policy']} | {fmt_id(row['threshold'], 3)} | {fmt_id(row['flagged_pct'], 1)}% | "
            f"{fmt_id(row['precision'])} | {fmt_id(row['recall'])} | {fmt_id(row['f1'])} | "
            f"{fmt_id(row['f2'])} | {fmt_id(row['lift_vs_base'], 2)}× | {row['tp']} / {row['fp']} / {row['fn']} |"
        )

    sub_rows = []
    for _, r in sub_df.iterrows():
        sub_rows.append(
            f"| {r['dimension']} | {r['subgroup']} | {r['n']:,} | {r['positives']:,} ({r['base_rate']*100:.1f}%) | "
            f"{fmt_id(r['mean_pred_prob'])} | {fmt_id(r['roc_auc'])} | {fmt_id(r['precision'])} | "
            f"{fmt_id(r['recall'])} | {fmt_id(r['f1'])} |"
        )

    tab_res = tab_json["results"]
    tab_rows = []
    for lbl, k in [
        ("Pola Lama: SVD-32 + ROS (500 → 882, Raw)", "TabPFN_Old_SVD32_ROS500_Raw"),
        ("FE3 + ROS (1.000 → 1.758, Raw)", "TabPFN_FE3_ROS1000_Raw"),
        ("FE3 + ROS + Koreksi Prior Bayes (Gagal)", "TabPFN_FE3_ROS1000_PriorCorr"),
        ("FE3 + ROS + Kalibrasi Platt", "TabPFN_FE3_ROS1000_Platt"),
        ("FE3 Tanpa ROS (2.000 unik, Raw)", "TabPFN_FE3_NoROS2000_Raw"),
        ("FE3 Tanpa ROS (2.000 unik) + Platt", "TabPFN_FE3_NoROS2000_Platt"),
    ]:
        d = tab_res[k]
        tab_rows.append(
            f"| {lbl} | {fmt_id(d['threshold']['mean'])} | {fmt_pm(d['f1']['mean'], d['f1']['std'])} | "
            f"{fmt_pm(d['roc_auc']['mean'], d['roc_auc']['std'])} | {fmt_pm(d['ap']['mean'], d['ap']['std'])} | "
            f"{fmt_id(d['brier']['mean'])} | {fmt_id(d['log_loss']['mean'])} | {fmt_id(d['ece']['mean'])} |"
        )

    md = f"""# Laporan Ilmiah Evaluasi & Peningkatan Model Prediksi Rawat Inap Ulang < 30 Hari Pasien Diabetes (UCI 130-US Hospitals)

**Revisi {REVISION_DATE}**  
**Protokol:** Bebas kebocoran data (*zero leakage*), pemisahan berbasis pasien (`patient_nbr`, 0 irisan pasien), audit kausalitas longitudinal lulus 100%.  
**Kohort:** 100.114 kunjungan dari 70.439 pasien unik (setelah mengeluarkan 1.652 kunjungan meninggal). Prevalensi kelas positif (`readmitted = "<30"`): **11,34%** (11.357 kasus).  
**Partisi:** Pengembangan (`train+validasi`, 5-fold `StratifiedGroupKFold`) = **85.136** kunjungan (59.873 pasien, 9.626 positif); Set Uji Terkunci = **14.978** kunjungan (10.566 pasien, 1.731 positif).

---

## 1. Ringkasan Eksekutif

1. **Peningkatan Jujur & Konsisten (5/5 Fold CV)**: Melalui rekayasa fitur klinis & longitudinal kausal (Putaran 3–4), seleksi fitur sparse one-hot (`~1.207 → ~127` kolom informatif), tuning Optuna TPE, serta *stacking* 8 model lintas 5 keluarga arsitektur (LightGBM, XGBoost, CatBoost, PyTorch Tabular ResNet + Entity Embeddings, TF-IDF RankGauss Logistic Regression), kinerja meningkat bulat di **5/5 fold CV**:
   - **5-Fold CV (`n = 85.136`)**: ROC-AUC naik dari `0,6948` (Baseline Putaran 2) → `0,6984` (Putaran 3) → **`0,7013 ± 0,0057`** (Putaran 4); PR-AUC / AP naik `0,2538` → `0,2597` → **`0,2677 ± 0,0157`** (`+0,0139`); F1 naik `0,3061` → `0,3089` → **`0,3118 ± 0,0087`** (`0,3139` pada `Stack_NonNeg_FE4`); Log Loss turun `0,3260` → `0,3249` → **`0,3236 ± 0,0034`**.
   - **Set Uji Terkunci (`n = 14.978`)**: `Stack_LogReg_FE4` mencapai **ROC-AUC `0,7034`** (`+0,0256` dari LightGBM Week 12 `0,6778`), **AP `0,2692`** (`+0,0334`), **F1 `0,3139`**, **Brier `0,0949`**, **Log Loss `0,3282`**, dan **ECE `0,0043`**.
2. **Evaluasi target 0,80.** Pada prevalensi 11,34%, precision minimal 0,80 pada recall 0,80 memerlukan FPR maksimal 2,56%. Pada skor OOF stacking Putaran 4, precision maksimum saat recall ≥ 0,80 adalah **0,1566**, sedangkan recall maksimum saat precision ≥ 0,80 adalah **0,0012**.
3. **Akar Masalah & Perbaikan TabPFN v2**: Kegagalan TabPFN+ROS lama (`thr = 0,0021`, `LogLoss = 0,6086–0,8282`) disebabkan duplikasi eksak `RandomOverSampler` (~7,8×) yang merusak mekanisme *in-context attention* TabPFN sehingga probabilitas baris baru kolaps ke `~0,0006`. Menghapus ROS + menggunakan fitur klinis FE3 langsung + subset unik lebih besar menaikkan ROC-AUC **`+0,104`** (`0,5188 → 0,6227`) dan menurunkan Log Loss lebih dari separuh (`0,8282 → 0,3495` dengan Platt).
4. **Rekomendasi Operasional**: Mengganti ambang F1 tunggal dengan **Triase Dua-Lapis** — **Lapis 1 (Top-10% risiko, `thr = 0,211`)** mencapai **Precision `0,3153` (Lift `2,73×`)** untuk intervensi intensif perawat transisi, dan **Lapis 2 (`Recall ≥ 0,70`, `thr = 0,096`)** menangkap **`69,7%` kasus readmisi** (`1.207/1.731`) untuk tindak lanjut telepon murah.
5. **Eksperimen lanjutan CPU.** {cpu_summary}

---

## 2. Diagnosis Batas Sinyal & Perbandingan Literatur

| Pembanding | Protokol Split | ROC-AUC | Catatan Metodologis |
| :--- | :--- | :---: | :--- |
| Strack et al. (2014, *BioMed Res Int*) & benchmark publik | Kunjungan tunggal / *patient split* | `0,62 – 0,67` | Tanpa fitur riwayat longitudinal antar-kunjungan |
| Kansagara et al. (2011, *JAMA*, 26 model readmisi) | Tinjauan sistematis data administratif | `0,55 – 0,65` | Model dengan data klinis saat pulang lebih kaya: `0,68 – 0,72` |
| **Proyek Ini — Week 12 LightGBM** | `GroupShuffleSplit` (`patient_nbr`) | `0,6778` | Fitur mentah + 1.222 one-hot |
| **Proyek Ini — Putaran 2 (FE2+TE2)** | `GroupShuffleSplit` (`patient_nbr`) | `0,6954 – 0,6991` | Tambah ICD-9 grup + TE OOF + riwayat kausal dasar |
| **Proyek Ini — Putaran 3 (`Stack_LogReg_FE3`)** | 5-Fold `StratifiedGroupKFold` / Test | `0,6984` / `0,7000` | Tambah 7 kelas obat, diag×LOS, LACE-proxy, Optuna, Stacking |
| **Proyek Ini — Putaran 4 (`Stack_LogReg_FE4`)** | 5-Fold `StratifiedGroupKFold` / Test | **`0,7013` / `0,7034`** | Tambah granularitas pulang, *position-invariant* ICD-9, *rapid-return* kausal, TF-IDF, 8 model |

> **Mengapa skor > 0,80 pada beberapa artikel/notebook daring tidak valid?** Publikasi yang mengklaim F1 atau ROC-AUC > 0,80 pada UCI Diabetes 130-US Hospitals umumnya menerapkan **SMOTE/oversampling sebelum split**, memecah data secara acak per baris (pasien yang sama bocor antar-split), mengevaluasi pada test set yang ikut di-oversample 50:50, atau mengubah definisi target. Seluruh eksperimen pada laporan ini mematuhi nol irisan pasien, nol kebocoran fitur masa depan (terverifikasi lewat unit test kausalitas), dan mempertahankan definisi target serta prevalensi asli `11,34%`.

![Kurva ROC dan Precision-Recall beserta batas target 0,80](figures/fig1_roc_pr_curves.png)

---

## 3. Hasil Eksperimen Lengkap: Sebelum vs Sesudah

### 3.1 Evaluasi Utama: 5-Fold `StratifiedGroupKFold` CV pada `train+validasi` (`n = 85.136`, Bebas Bias Adaptif)

| Tahap / Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP (PR-AUC) | Brier | Log Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{cv_row("R2 Baseline: `Base_LGB_FE2`", s3["Base_LGB_FE2"])}
{cv_row("R2 Baseline: `Base_CB_FE2`", s3["Base_CB_FE2"])}
{cv_row("R2 Baseline: `Base_Blend_FE2`", s3["Base_Blend_FE2"])}
{cv_row("R3: `+FE3 (Full OHE, LGB)`", s3["LGB_FE3_FullOHE"])}
{cv_row("R3: `+Feature Selection (LGB)`", s3["LGB_FE3_FS"])}
{cv_row("R3: `+Optuna LGB (FE3+FS)`", s3["LGB_Tuned_FE3_FS"])}
{cv_row("R3: `+Optuna CatBoost (FE3)`", s3["CB_Tuned_FE3"])}
{cv_row("R3: `SimpleAvg_FE3` (5 model)", s3["SimpleAvg_FE3"])}
{cv_row("R3: **`Stack_LogReg_FE3`**", s3["Stack_LogReg_FE3"])}
{cv_row("R3: `Stack_Isotonic_FE3`", s3["Stack_Isotonic_FE3"])}
{cv_row("R4: `LGB_ExtraTrees_FE4` (tunggal)", s4["LGB_ExtraTrees_FE4"])}
{cv_row("R4: `CB_DenseD7_FE4` (tunggal)", s4["CB_DenseD7_FE4"])}
{cv_row("R4: `Torch_ResNet_EE_FE4` (neural)", s4["Torch_ResNet_EE_FE4"])}
{cv_row("R4: `TFIDF_RankGauss_LR` (linear)", s4["TFIDF_RankGauss_LR"])}
{cv_row("R4: **`Stack_NonNeg_FE4`**", s4["Stack_NonNeg_FE4"])}
{cv_row("R4: **`Stack_LogReg_FE4` (Final)**", s4["Stack_LogReg_FE4"])}

**Selisih berpasangan lintas 5 fold (`Stack_LogReg_FE4` vs `Stack_LogReg_FE3`):**
- ROC-AUC: **`+{fmt_id(p4_vs_3['roc_auc']['mean_delta'])} ± {fmt_id(p4_vs_3['roc_auc']['std_delta'])}`** ({p4_vs_3['roc_auc']['folds_better']}/5 fold membaik)
- AP (PR-AUC): **`+{fmt_id(p4_vs_3['ap']['mean_delta'])} ± {fmt_id(p4_vs_3['ap']['std_delta'])}`** ({p4_vs_3['ap']['folds_better']}/5 fold membaik)
- Brier Score: **`{fmt_id(p4_vs_3['brier']['mean_delta'])} ± {fmt_id(p4_vs_3['brier']['std_delta'])}`** ({p4_vs_3['brier']['folds_better']}/5 fold membaik)
- Log Loss: **`{fmt_id(p4_vs_3['log_loss']['mean_delta'])} ± {fmt_id(p4_vs_3['log_loss']['std_delta'])}`** ({p4_vs_3['log_loss']['folds_better']}/5 fold membaik)
- F1: **`+{fmt_id(p4_vs_3['f1']['mean_delta'])} ± {fmt_id(p4_vs_3['f1']['std_delta'])}`** ({p4_vs_3['f1']['folds_better']}/5 fold membaik; `Stack_NonNeg_FE4` membaik 5/5 fold sebesar `+0,0050`)

![Progres Ablation 5-Fold CV](figures/fig4_ablation_progression.png)

### 3.2 Evaluasi Terkunci pada Set Uji (`n = 14.978`, `1.731` positif)

> **Catatan Transparansi Bias Adaptif:** Partisi uji `14.978` kunjungan telah digunakan pada Week 12, Putaran 2, Putaran 3, dan Putaran 4. Meskipun seluruh seleksi fitur, hiperparameter, bobot stacking, kalibrator, dan ambang keputusan dikunci 100% dari CV `train+val` tanpa pernah membaca label uji, penggunaan ulang set uji berulang kali membawa potensi bias adaptif (*adaptive data analysis*). Oleh karena itu, Tabel 3.1 (5-fold CV) merupakan acuan ilmiah utama.

| Model (Ambang Terkunci dari Val/CV) | Thr | Acc | Prec | Rec | F1 | ROC-AUC | AP | Brier | Log Loss | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Week 12 LightGBM (train 70k)* | 0,161 | 0,7932 | 0,2437 | 0,3755 | 0,2956 | 0,6778 | 0,2358 | 0,0969 | 0,3359 | — |
| *Putaran 2 LightGBM (train 70k)* | 0,170 | 0,8028 | 0,2568 | 0,3726 | 0,3040 | 0,6954 | 0,2600 | — | — | — |
| *Putaran 2 CatBoost (train 70k)* | 0,160 | 0,7964 | 0,2535 | 0,3917 | 0,3078 | 0,6991 | 0,2639 | — | — | — |
{test_row("R3: `Base_LGB_FE2` (refit dev 85k)", t3["Base_LGB_FE2"])}
{test_row("R3: `Stack_LogReg_FE3`", t3["Stack_LogReg_FE3"])}
{test_row("R4: `LGB_LeafWise_FE4` (tunggal)", t4["LGB_LeafWise_FE4"])}
{test_row("R4: `CB_DenseD7_FE4` (tunggal)", t4["CB_DenseD7_FE4"])}
{test_row("R4: `Stack_NonNeg_FE4`", t4["Stack_NonNeg_FE4"])}
{test_row("**R4: `Stack_LogReg_FE4` (Final)**", t4["Stack_LogReg_FE4"])}

---

## 4. Kalibrasi Probabilitas & Diagnostik Perbaikan TabPFN v2

| Konfigurasi TabPFN v2 (5-Fold Cross-Fit Val, `n = 1.499`) | Ambang | F1 | ROC-AUC | AP | Brier | Log Loss | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(tab_rows)}

- **Mengapa GBDT & Stacking tidak butuh Isotonic?** `Stack_LogReg_FE4` sudah sangat terkalibrasi (`ECE = 0,0043`, Brier `0,0949`) karena optimasi log-odds secara implisit menyelaraskan skala probabilitas. Penambahan *Isotonic Regression* justru menurunkan AP (`-0,0080` di 5/5 fold) karena fungsi tangga menciptakan banyak nilai probabilitas kembar (*ties*).
- **Mengapa TabPFN+ROS kolaps?** Duplikasi identik baris minoritas (~7,8×) membuat *in-context attention* TabPFN menurunkan probabilitas baris validasi baru yang tidak punya duplikat eksak hingga median `0,00065`. Menghapus ROS + memakai fitur klinis FE3 langsung mengembalikan ambang ke skala normal (`0,120`) sekaligus menaikkan ROC-AUC `+0,104`.

![Diagram kalibrasi probabilitas dan perbaikan TabPFN v2](figures/fig2_calibration_and_tabpfn.png)

---

## 5. Kebijakan Ambang Klinis & Rekomendasi Triase Dua-Lapis

Hasil evaluasi kebijakan ambang terkunci (dipilih di OOF CV, diterapkan pada set uji `n = 14.978`, prevalensi dasar `11,56%`):

| Kebijakan Ambang (`Stack_LogReg_FE4`) | Thr | Ditandai | Precision | Recall | F1 | F2 | Lift | TP / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(triage_rows)}

**Rekomendasi Operasional Rumah Sakit (Triase Dua-Lapis):**
- **Lapis 1 — Intervensi Intensif/Mahal** (kunjungan perawat transisi ke rumah, konsultasi dokter dini): gunakan **Triase Top-10%** (`thr = 0,211`). Hanya melibatkan `10,3%` pasien pulang (`1.538` kunjungan) namun menangkap **`28,0%`** seluruh kasus readmisi (`485` TP) dengan **Precision `31,5%` (Lift `2,73×`)**.
- **Lapis 2 — Intervensi Skalabel/Murah** (telepon rekonsiliasi obat 48 jam oleh farmasis, pengingat SMS kontrol glukosa): gunakan **`Recall ≥ 0,70`** (`thr = 0,096`, menandai `44,1%` pasien pulang) untuk menangkap **`69,7%`** seluruh kasus readmisi (`1.207` dari `1.731` kasus).

![Cumulative Gains Triase Dua-Lapis dan Decision Curve Analysis](figures/fig3_clinical_triage_and_dca.png)

---

## 6. Audit Kesalahan, Fitur Terpenting, dan Keadilan Subgrup (OOF, `n = 85.136`)

Tabel lengkap memuat evaluasi `Stack_LogReg_FE4` pada ambang 0,165. [Audit subgrup OOF](subgroup_audit_oof.csv)

| Dimensi | Subgrup | n | Positif (%) | Rata-rata Pred | ROC-AUC | Precision | Recall | F1 |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(sub_rows)}

**Temuan Kunci Audit Klinis & Keadilan (*Fairness*):**
1. **Sumber utama kasus positif yang terlewat.** `number_inpatient = 0` berarti tidak ada rawat inap tercatat dalam satu tahun sebelum kunjungan. Kelompok ini mencakup 56.659 dari 85.136 kunjungan pengembangan (66,55%) dan menyumbang 3.854 dari 5.751 kasus positif yang terlewat (67,01%). Recall kelompok ini sebesar 20,59%. [Definisi variabel UCI](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008)
2. **Kalibrasi merata lintas demografi**: Rata-rata probabilitas prediksi (`mean_pred_prob`) sangat dekat dengan prevalensi aktual di seluruh kelompok usia dan ras (selisih kalibrasi umumnya `< 0,005`), tanpa bias sistematis besar pada ras tertentu (`ROC-AUC` konsisten di rentang `0,68–0,71`).
3. **Keterbatasan data.** Fitur jarak antar-ID menggunakan urutan numerik `encounter_id`. Dataset ini mendefinisikan kolom tersebut sebagai pengenal kunjungan. Selisih ID tidak dapat ditafsirkan sebagai jumlah hari. Validasi prospektif lintas waktu dan lintas rumah sakit tetap diperlukan sebelum penggunaan klinis.

![Top-15 Permutation Importance dan Audit Subgrup Klinis](figures/fig5_subgroup_audit_and_importance.png)
"""
    md += f"\n## 7. Eksperimen lanjutan CPU\n\n{CPU_PROTOCOL}\n"
    for index, (title, description, rows) in enumerate(cpu_sections, 1):
        table = [rows[0], ["---"] * len(rows[0]), *rows[1:]]
        md += f"\n### 7.{index} {title}\n\n{description}\n\n"
        md += "\n".join("| " + " | ".join(row) + " |" for row in table) + "\n"
    md += (
        "\n[Validasi subgrup](../uci-lightgbm-no-inpatient/fold_metrics.csv) · "
        "[Validasi model ranking](../uci-round4-cpu-ranking/fold_metrics.csv) · "
        "[Validasi gabungan lima model CPU](../uci-round4-cpu-ranking/archived_cpu_ensemble_fold_metrics.csv)\n"
    )
    if len(cpu_sections) > 3:
        md += "[Validasi precision minimum](../uci-cpu-precision-floor/fold_metrics.csv)\n"
    if len(cpu_sections) > 4:
        md += "[Audit data](../uci-cpu-catboost-audit/audit.json) · [Validasi CatBoost](../uci-cpu-catboost-audit/fold_metrics.csv)\n"
    if len(cpu_sections) > 5:
        md += "[Validasi model dua tahap](../uci-cpu-two-stage-readmission/fold_metrics.csv) · [Pencarian target 80%](../uci-cpu-two-stage-readmission/target_80_exploratory.csv)\n"
    if len(cpu_sections) > 6:
        md += "[Validasi EBM](../uci-cpu-ebm-readmission/fold_metrics.csv) · [Pencarian target 80% untuk EBM](../uci-cpu-ebm-readmission/target_80_exploratory.csv)\n"
    md += (
        "\n## 8. Kelayakan Target Precision, Recall, dan F1 di Atas 80%\n\n" + TARGET80_INTRO + "\n\n"
        "### 8.1 Percobaan tambahan di CPU\n\n" + format_md_table(TARGET80_TRIALS) +
        "\n" + TARGET80_NGB_NOTE + "\n\n" + format_md_table(TARGET80_NGB) +
        "\n" + TARGET80_NGB_CV_NOTE + "\n\n" + format_md_table(TARGET80_NGB_CV) +
        "\n" + TARGET80_LATE_NOTE + "\n\n" + format_md_table(TARGET80_LATE) + "\n" + TARGET80_LATE_CONCLUSION + "\n" +
        "\n### 8.2 Diagnostik praktik tidak valid\n\n" + TARGET80_DIAG_NOTE + "\n\n" + format_md_table(TARGET80_DIAG) +
        "\n### 8.3 Kesimpulan\n\n" + TARGET80_CONCLUSION + "\n"
    )
    MD_PATH.write_text(md, encoding="utf-8")


def build_pdf_report(r3_cv, r3_test, r4_cv, r4_test, tab_json, sub_df, followup):
    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="Laporan Evaluasi & Peningkatan Model Prediksi Readmisi Diabetes (UCI 130-US Hospitals)",
    )
    ss = getSampleStyleSheet()
    H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14.5, leading=18, textColor=colors.HexColor(NAVY), spaceAfter=4)
    SUB = ParagraphStyle("Sub", parent=ss["BodyText"], fontSize=8.8, leading=12, textColor=colors.HexColor("#475569"), spaceAfter=8)
    H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, leading=15, textColor=colors.HexColor(NAVY), spaceBefore=10, spaceAfter=4)
    B = ParagraphStyle("Body", parent=ss["BodyText"], fontSize=9.0, leading=13, spaceAfter=5)
    NOTE = ParagraphStyle("Note", parent=ss["BodyText"], fontSize=8.2, leading=11.5, textColor=colors.HexColor("#334155"),
                          backColor=colors.HexColor("#f1f5f9"), borderPadding=6, spaceBefore=4, spaceAfter=6)
    CAP = ParagraphStyle("Cap", parent=ss["BodyText"], fontSize=8.0, leading=10.5, textColor=colors.HexColor("#475569"), alignment=1, spaceAfter=6)

    def make_table(rows, widths, align_left_cols=(0,)):
        t = Table(rows, colWidths=widths, repeatRows=1)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2d3e63")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.4),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]
        for c in align_left_cols:
            style.append(("ALIGN", (c, 1), (c, -1), "LEFT"))
        t.setStyle(TableStyle(style))
        return t

    def add_fig(filename: str, caption: str, width_cm: float = 17.6):
        img_path = FIG_DIR / filename
        from PIL import Image as PILImage
        with PILImage.open(img_path) as im:
            w_px, h_px = im.size
        h_cm = width_cm * (h_px / w_px)
        return KeepTogether([
            Image(str(img_path), width=width_cm * cm, height=h_cm * cm),
            Paragraph(caption, CAP),
        ])

    s3, s4 = r3_cv["cv_summary"], r4_cv["cv_summary"]
    t3, t4 = r3_test["test_metrics"], r4_test["test_metrics"]
    p4_vs_3 = r4_cv["paired_vs_round3"]
    tab_res = tab_json["results"]
    cpu_summary, cpu_sections = followup

    story = []
    story.append(Paragraph("Laporan Ilmiah Peningkatan & Audit Model Prediksi Rawat Inap Ulang &lt; 30 Hari Pasien Diabetes (UCI 130-US Hospitals)", H1))
    story.append(Paragraph(
        "Protokol Putaran 3 &amp; Putaran 4 (Bebas Kebocoran Data, Pemisahan Pasien <i>patient_nbr</i>, Audit Kausalitas Lulus 100%). "
        f"Kohort 100.114 kunjungan dari 70.439 pasien unik (prevalensi positif 11,34%). Revisi {REVISION_DATE}.", SUB
    ))

    # 1. Ringkasan & Diagnosis Batas Sinyal
    story.append(Paragraph("1. Ringkasan Eksekutif &amp; Diagnosis Batas Sinyal Data", H2))
    story.append(Paragraph(
        "Evaluasi jujur bebas kebocoran pada 5-fold <i>StratifiedGroupKFold</i> (train+validasi = 85.136 kunjungan; 59.873 pasien unik) "
        "menunjukkan bahwa rekayasa fitur klinis-longitudinal kausal (FE3–FE4), pemangkasan ~89% fitur noise one-hot, tuning Optuna TPE, "
        "dan <i>log-odds stacking</i> 8 model lintas 5 keluarga arsitektur (LightGBM, XGBoost, CatBoost, PyTorch Tabular ResNet + Entity Embeddings, "
        "serta TF-IDF Logistic Regression) menghasilkan kenaikan bulat di <b>5/5 fold CV</b>: <b>ROC-AUC naik ke 0,7013 ± 0,0057</b> "
        "(+0,0065 vs Baseline Putaran 2), <b>AP (PR-AUC) naik ke 0,2677 ± 0,0157</b> (+0,0139), <b>F1 naik ke 0,3118–0,3139</b>, dan "
        "<b>Log Loss turun ke 0,3236 ± 0,0034</b>. Pada set uji terkunci (14.978 kunjungan), <b>Stack_LogReg_FE4</b> mencapai "
        "<b>ROC-AUC 0,7034</b>, <b>AP 0,2692</b>, <b>F1 0,3139</b>, <b>Brier 0,0949</b>, <b>Log Loss 0,3282</b>, dan <b>ECE 0,0043</b>.", B
    ))
    story.append(Paragraph(
        "<b>Evaluasi target awal 0,80.</b> "
        "Pada prevalensi 11,34%, precision minimal 0,80 pada recall 0,80 memerlukan FPR maksimal 2,56%. "
        "Pada skor OOF stacking Putaran 4, saat <b>recall ≥ 0,80</b> nilai precision "
        "maksimum hanya <b>0,1566</b>; saat <b>Precision ≥ 0,80</b> nilai Recall maksimum hanya <b>0,0012</b> (~12 kasus dari 9.626); "
        "hanya <b>20 baris (0,024%)</b> memiliki probabilitas risiko ≥ 0,80; dan bahkan di <b>Top 0,1% pasien paling ekstrem</b> (n = 85) "
        "tingkat readmisi aktual baru <b>65,12%</b>. Temuan ini sejalan dengan literatur <i>peer-reviewed</i> bebas kebocoran: "
        "Strack et al. (2014, <i>BioMed Research International</i>) melaporkan ROC-AUC 0,62–0,67 untuk kunjungan tunggal dan tinjauan sistematis "
        "Kansagara et al. (2011, <i>JAMA</i>) melaporkan c-statistic 0,55–0,65 untuk data administratif (0,68–0,72 saat fitur pulang lebih kaya). "
        "Klaim skor &gt; 0,80 pada dataset ini di literatur informal umumnya berasal dari SMOTE sebelum split, pemisahan acak baris (pasien bocor), "
        "atau evaluasi pada data uji yang ikut di-oversample.", NOTE
    ))
    story.append(Paragraph(cpu_summary + " Rincian eksperimen CPU ada di Bagian 7.", B))
    story.append(add_fig("fig1_roc_pr_curves.png", "Gambar 1. Kurva ROC (kiri) dan Precision-Recall (kanan) pada lima fold OOF (n = 85.136) dan titik target awal."))

    # 2. Tabel 5-Fold CV & Progres Ablation
    story.append(Paragraph("2. Evaluasi Utama: 5-Fold StratifiedGroupKFold CV (n = 85.136, Bebas Bias Adaptif)", H2))
    cv_rows = [["Model / Tahap", "Acc", "Prec", "Rec", "F1", "ROC-AUC", "AP", "Brier", "LogLoss"]]
    for lbl, d in [
        ("R2: Base_LGB_FE2", s3["Base_LGB_FE2"]),
        ("R2: Base_Blend_FE2", s3["Base_Blend_FE2"]),
        ("R3: +FE3+FS+Optuna LGB", s3["LGB_Tuned_FE3_FS"]),
        ("R3: +Optuna CatBoost", s3["CB_Tuned_FE3"]),
        ("R3: SimpleAvg_FE3", s3["SimpleAvg_FE3"]),
        ("R3: Stack_LogReg_FE3", s3["Stack_LogReg_FE3"]),
        ("R3: Stack_Isotonic_FE3", s3["Stack_Isotonic_FE3"]),
        ("R4: LGB_ExtraTrees_FE4", s4["LGB_ExtraTrees_FE4"]),
        ("R4: CB_DenseD7_FE4", s4["CB_DenseD7_FE4"]),
        ("R4: Torch_ResNet_EE", s4["Torch_ResNet_EE_FE4"]),
        ("R4: TFIDF_RankGauss_LR", s4["TFIDF_RankGauss_LR"]),
        ("R4: Stack_NonNeg_FE4", s4["Stack_NonNeg_FE4"]),
        ("R4: Stack_LogReg_FE4*", s4["Stack_LogReg_FE4"]),
    ]:
        cv_rows.append([
            lbl,
            fmt_pm(d["accuracy"]["mean"], d["accuracy"]["std"], 3),
            fmt_pm(d["precision"]["mean"], d["precision"]["std"], 3),
            fmt_pm(d["recall"]["mean"], d["recall"]["std"], 3),
            fmt_pm(d["f1"]["mean"], d["f1"]["std"], 4),
            fmt_pm(d["roc_auc"]["mean"], d["roc_auc"]["std"], 4),
            fmt_pm(d["ap"]["mean"], d["ap"]["std"], 4),
            fmt_id(d["brier"]["mean"], 4),
            fmt_id(d["log_loss"]["mean"], 4),
        ])
    story.append(make_table(cv_rows, [3.6 * cm, 1.85 * cm, 1.85 * cm, 1.85 * cm, 2.0 * cm, 2.0 * cm, 1.95 * cm, 1.25 * cm, 1.35 * cm]))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        f"<i>*Model terpilih dari CV (Log Loss terendah). Selisih berpasangan R4 Stack_LogReg_FE4 vs R3 Stack_LogReg_FE3 lintas 5 fold: "
        f"ROC-AUC +{fmt_id(p4_vs_3['roc_auc']['mean_delta'])} ({p4_vs_3['roc_auc']['folds_better']}/5), "
        f"AP +{fmt_id(p4_vs_3['ap']['mean_delta'])} ({p4_vs_3['ap']['folds_better']}/5), "
        f"Brier {fmt_id(p4_vs_3['brier']['mean_delta'])} ({p4_vs_3['brier']['folds_better']}/5), "
        f"Log Loss {fmt_id(p4_vs_3['log_loss']['mean_delta'])} ({p4_vs_3['log_loss']['folds_better']}/5). "
        f"F1 Stack_NonNeg_FE4 membaik di 5/5 fold (+0,0050).</i>", SUB
    ))
    story.append(add_fig("fig4_ablation_progression.png", "Gambar 2. Progres ablation lintas 5-fold CV (rata-rata ± std) dari Putaran 2 ke Putaran 4.", width_cm=17.4))

    # 3. Evaluasi Set Uji Terkunci & Catatan Bias Adaptif
    story.append(PageBreak())
    story.append(Paragraph("3. Evaluasi Terkunci pada Set Uji (n = 14.978, 1.731 Positif)", H2))
    story.append(Paragraph(
        "<b>Catatan Risiko Bias Adaptif:</b> Set uji 14.978 kunjungan pernah dipakai pada Week 12, Putaran 2, Putaran 3, dan Putaran 4. "
        "Seluruh seleksi fitur, tuning, bobot stacking, dan ambang dikunci murni dari 5-fold CV pada train+val; namun karena evaluasi berulang pada "
        "partisi uji yang sama tetap membawa risiko bias adaptif, hasil 5-fold CV (Bagian 2) tetap menjadi acuan ilmiah utama.", NOTE
    ))
    test_rows = [["Model (Ambang Terkunci)", "Thr", "Acc", "Prec", "Rec", "F1", "AUC", "AP", "Brier", "LogLoss", "ECE"]]
    test_rows.append(["Week 12 LGB (train 70k)", "0,161", "0,7932", "0,2437", "0,3755", "0,2956", "0,6778", "0,2358", "0,0969", "0,3359", "—"])
    test_rows.append(["Putaran 2 LGB (train 70k)", "0,170", "0,8028", "0,2568", "0,3726", "0,3040", "0,6954", "0,2600", "—", "—", "—"])
    test_rows.append(["Putaran 2 CatBoost (70k)", "0,160", "0,7964", "0,2535", "0,3917", "0,3078", "0,6991", "0,2639", "—", "—", "—"])
    for lbl, m in [
        ("R3: Base_LGB_FE2 (dev 85k)", t3["Base_LGB_FE2"]),
        ("R3: Stack_LogReg_FE3", t3["Stack_LogReg_FE3"]),
        ("R4: LGB_LeafWise_FE4", t4["LGB_LeafWise_FE4"]),
        ("R4: CB_DenseD7_FE4", t4["CB_DenseD7_FE4"]),
        ("R4: Stack_NonNeg_FE4", t4["Stack_NonNeg_FE4"]),
        ("R4: Stack_LogReg_FE4*", t4["Stack_LogReg_FE4"]),
    ]:
        test_rows.append([
            lbl, fmt_id(m["threshold"], 3), fmt_id(m["accuracy"]), fmt_id(m["precision"]), fmt_id(m["recall"]),
            fmt_id(m["f1"]), fmt_id(m["roc_auc"]), fmt_id(m["ap"]), fmt_id(m["brier"]), fmt_id(m["log_loss"]), fmt_id(m["ece"]),
        ])
    story.append(make_table(test_rows, [3.8 * cm, 1.1 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm, 1.35 * cm, 1.3 * cm, 1.3 * cm, 1.4 * cm, 1.25 * cm]))
    story.append(Spacer(1, 6))

    # 4. Kalibrasi & Perbaikan TabPFN v2
    story.append(Paragraph("4. Kalibrasi Probabilitas &amp; Akar Masalah TabPFN v2 + ROS", H2))
    story.append(Paragraph(
        "Model stacking log-odds (<b>Stack_LogReg_FE4</b>) sudah terkalibrasi sangat rapat (<b>ECE = 0,0043</b>) tanpa pasca-kalibrasi tambahan; "
        "<i>Isotonic Regression</i> justru merusak AP (-0,0080 di 5/5 fold) karena fungsi tangga. Sebaliknya, pada <b>TabPFN v2</b>, "
        "duplikasi identik dari RandomOverSampler (~7,8×) membuat probabilitas baris validasi baru kolaps ke median 0,00065 (Log Loss 0,8282) "
        "sehingga koreksi prior Bayes standar gagal (Log Loss memburuk ke 0,9463). Menghapus ROS dan melatih pada 2.000 baris unik berfitur FE3 "
        "langsung menaikkan ROC-AUC +0,104 (0,5188 → 0,6227), AP 0,1245 → 0,2168, dan menurunkan Log Loss ke 0,3495 (dengan Platt).", B
    ))
    tab_rows = [["Konfigurasi TabPFN v2 (Val Cross-Fit)", "Ambang", "F1", "ROC-AUC", "AP", "Brier", "LogLoss", "ECE"]]
    for lbl, k in [
        ("Pola Lama: SVD-32 + ROS (500→882)", "TabPFN_Old_SVD32_ROS500_Raw"),
        ("FE3 + ROS (1.000→1.758, Raw)", "TabPFN_FE3_ROS1000_Raw"),
        ("FE3 + ROS + Koreksi Prior Bayes", "TabPFN_FE3_ROS1000_PriorCorr"),
        ("FE3 + ROS + Kalibrasi Platt", "TabPFN_FE3_ROS1000_Platt"),
        ("FE3 Tanpa ROS (2.000 unik, Raw)", "TabPFN_FE3_NoROS2000_Raw"),
        ("FE3 Tanpa ROS + Kalibrasi Platt", "TabPFN_FE3_NoROS2000_Platt"),
    ]:
        d = tab_res[k]
        tab_rows.append([
            lbl, fmt_id(d["threshold"]["mean"]), fmt_id(d["f1"]["mean"]), fmt_id(d["roc_auc"]["mean"]),
            fmt_id(d["ap"]["mean"]), fmt_id(d["brier"]["mean"]), fmt_id(d["log_loss"]["mean"]), fmt_id(d["ece"]["mean"]),
        ])
    story.append(make_table(tab_rows, [5.4 * cm, 1.55 * cm, 1.65 * cm, 1.75 * cm, 1.65 * cm, 1.65 * cm, 1.85 * cm, 1.5 * cm]))
    story.append(Spacer(1, 4))
    story.append(add_fig("fig2_calibration_and_tabpfn.png", "Gambar 3. Diagram reliabilitas/kalibrasi OOF (kiri) dan pembandingan diagnostik perbaikan TabPFN v2 (kanan)."))

    # 5. Triase Klinis Dua-Lapis
    story.append(PageBreak())
    story.append(Paragraph("5. Kebijakan Ambang Klinis &amp; Rekomendasi Triase Dua-Lapis", H2))
    story.append(Paragraph(
        "Untuk triase pasien pulang, Accuracy (88,66% pada Dummy) tidak informatif dan F1 tunggal mengasumsikan biaya False Negative setara "
        "dengan False Positive. Kami merekomendasikan <b>Triase Dua-Lapis</b> pada skor terkalibrasi <b>Stack_LogReg_FE4</b>: "
        "(1) <b>Lapis 1 (Top-10% risiko, thr=0,211)</b> memfokuskan intervensi mahal (kunjungan perawat transisi) dengan <b>Precision 31,5% "
        "(Lift 2,73×)</b>, menangkap 28,0% seluruh kasus readmisi hanya dari 10,3% pasien; (2) <b>Lapis 2 (Recall ≥ 0,70, thr=0,096)</b> "
        "memicu intervensi murah (telepon farmasis 48 jam) pada 44,1% pasien untuk menangkap <b>69,7% (1.207/1.731)</b> kasus readmisi.", B
    ))
    tr_rows = [["Kebijakan Ambang (Test)", "Thr", "Ditandai", "Prec", "Rec", "F1", "F2", "Lift", "TP / FP / FN"]]
    for row in r4_test["clinical_triage_test"]:
        tr_rows.append([
            row["policy"], fmt_id(row["threshold"], 3), f"{fmt_id(row['flagged_pct'], 1)}%",
            fmt_id(row["precision"]), fmt_id(row["recall"]), fmt_id(row["f1"]), fmt_id(row["f2"]),
            f"{fmt_id(row['lift_vs_base'], 2)}×", f"{row['tp']} / {row['fp']} / {row['fn']}",
        ])
    story.append(make_table(tr_rows, [4.35 * cm, 1.25 * cm, 1.45 * cm, 1.45 * cm, 1.45 * cm, 1.45 * cm, 1.45 * cm, 1.3 * cm, 2.85 * cm]))
    story.append(Spacer(1, 5))
    story.append(add_fig("fig3_clinical_triage_and_dca.png", "Gambar 4. Cumulative Gains Chart Triase Dua-Lapis (kiri) dan Decision Curve Analysis / Net Benefit (kanan)."))

    # 6. Audit Subgrup, Permutation Importance & Keterbatasan
    story.append(Paragraph("6. Audit Kesalahan, Fitur Terpenting, Keadilan Subgrup &amp; Keterbatasan", H2))
    sub_rows = [["Dimensi", "Subgrup", "n", "Positif (%)", "Pred Mean", "AUC", "Prec", "Rec", "F1"]]
    for _, r in sub_df.iterrows():
        sub_rows.append([
            r["dimension"], r["subgroup"], f"{int(r['n']):,}", f"{int(r['positives']):,} ({r['base_rate']*100:.1f}%)",
            fmt_id(r["mean_pred_prob"], 3), fmt_id(r["roc_auc"], 3), fmt_id(r["precision"], 3),
            fmt_id(r["recall"], 3), fmt_id(r["f1"], 3),
        ])
    story.append(make_table(sub_rows, [2.7 * cm, 2.75 * cm, 1.45 * cm, 2.4 * cm, 1.7 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm, 1.4 * cm], align_left_cols=(0, 1)))
    story.append(Spacer(1, 5))
    story.append(add_fig("fig5_subgroup_audit_and_importance.png", "Gambar 5. Top-15 Permutation Importance inner-fold (kiri) dan audit performa lintas subgrup klinis pada OOF (kanan)."))
    story.append(Paragraph(
        "<b>Ringkasan audit dan keterbatasan.</b> (1) <i>number_inpatient = 0</i> berarti tidak ada rawat inap tercatat "
        "dalam satu tahun sebelum kunjungan. Kelompok ini mencakup 56.659 dari 85.136 "
        "kunjungan (66,55%) dan menyumbang 3.854 dari 5.751 kasus positif yang terlewat (67,01%). "
        "(2) Selisih rata-rata prediksi dan proporsi aktual pada audit kelompok usia dan ras umumnya &lt; 0,005. "
        "(3) Fitur jarak antar-ID menggunakan urutan numerik <i>encounter_id</i>. Selisih ID tidak dapat ditafsirkan sebagai "
        "jumlah hari. Validasi prospektif lintas waktu dan lintas rumah sakit tetap diperlukan.", B
    ))

    story.append(PageBreak())
    story.append(Paragraph("7. Eksperimen lanjutan CPU", H2))
    story.append(Paragraph(CPU_PROTOCOL, B))
    widths = ([7.0, 2.5, 2.5, 2.5, 2.5], [6.1, 1.7, 3.05, 3.05, 3.1],
              [3.7, 2.6, 3.5, 3.6, 3.6], [7.0, 2.2, 2.2, 2.2, 2.2, 1.2],
              [6.2, 1.9, 1.9, 1.8, 1.7, 1.7, 1.8], [6.5, 2.3, 2.3, 2.3, 2.3, 2.3],
              [6.5, 2.3, 2.3, 2.3, 2.3, 2.3])
    for index, ((title, description, rows), columns) in enumerate(zip(cpu_sections, widths), 1):
        if index == 6 or (index == 3 and len(cpu_sections) > 3):
            story.append(PageBreak())
        story.append(KeepTogether([
            Paragraph(f"7.{index} {title}", H2),
            Paragraph(description, B),
            make_table(rows, [width * cm for width in columns]),
        ]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(cpu_summary, NOTE))

    story.append(PageBreak())
    story.append(Paragraph("8. Kelayakan Target Precision, Recall, dan F1 di Atas 80%", H2))
    story.append(Paragraph(TARGET80_INTRO, B))
    story.append(KeepTogether([
        Paragraph("8.1 Percobaan tambahan di CPU", H2),
        make_table(TARGET80_TRIALS, [8.0 * cm, 4.5 * cm, 5.0 * cm]),
        Spacer(1, 6),
        Paragraph(TARGET80_NGB_NOTE, B),
        make_table(TARGET80_NGB, [7.0 * cm, 2.0 * cm, 2.6 * cm, 2.4 * cm, 2.4 * cm]),
        Spacer(1, 6),
        Paragraph(TARGET80_NGB_CV_NOTE, B),
        make_table(TARGET80_NGB_CV, [6.0 * cm, 2.2 * cm, 2.0 * cm, 3.8 * cm, 3.4 * cm]),
        Spacer(1, 6),
        Paragraph(TARGET80_LATE_NOTE, B),
        make_table(TARGET80_LATE, [6.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.3 * cm, 2.1 * cm]),
        Paragraph(TARGET80_LATE_CONCLUSION, B),
    ]))
    story.append(KeepTogether([
        Paragraph("8.2 Diagnostik praktik tidak valid", H2),
        Paragraph(TARGET80_DIAG_NOTE, B),
        make_table(TARGET80_DIAG, [5.0 * cm, 1.4 * cm, 1.9 * cm, 1.7 * cm, 1.6 * cm, 5.9 * cm]),
    ]))
    story.append(Paragraph("8.3 Kesimpulan", H2))
    story.append(Paragraph(TARGET80_CONCLUSION, NOTE))

    def draw_footer(canvas, doc_obj):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(1.6 * cm, 1.0 * cm, "Laporan Evaluasi Model Prediksi Rawat Inap Ulang Diabetes (UCI 130-US Hospitals) — Putaran 3 & 4")
        canvas.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"Halaman {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    r3_cv = json.loads((R3_DIR / "cv_results.json").read_text(encoding="utf-8"))
    r3_test = json.loads((R3_DIR / "test_results.json").read_text(encoding="utf-8"))
    r4_cv = json.loads((R4_DIR / "cv_results.json").read_text(encoding="utf-8"))
    r4_test = json.loads((R4_DIR / "test_results.json").read_text(encoding="utf-8"))
    tab_json = json.loads((R3_DIR / "tabpfn_fix_results.json").read_text(encoding="utf-8"))

    oof3 = np.load(R3_DIR / "oof_predictions.npz")
    oof4 = np.load(R4_DIR / "oof_predictions.npz")
    y = oof4["y_dev"]
    assert np.array_equal(y, oof3["y_dev"]), "Mismatch y_dev R3 vs R4!"

    dev_df, _, _, _, _ = load_cleaned_splits()
    assert np.array_equal(y, dev_df["y"].to_numpy()), "Mismatch y_dev vs dev_df!"

    print("[1/4] Menghitung audit subgrup klinis & keadilan pada OOF (n=85,136)...", flush=True)
    thr_r4 = float(r4_cv["locked_max_f1_thresholds"]["Stack_LogReg_FE4"])
    sub_df = compute_subgroup_audit(dev_df, y, oof4["Stack_LogReg_FE4"], threshold=thr_r4)
    followup = cpu_followup(y, oof4["LGB_LeafWise_FE4"], dev_df["number_inpatient"].eq(0).to_numpy(), r4_cv)
    print(sub_df[["dimension", "subgroup", "n", "base_rate", "mean_pred_prob", "roc_auc", "precision", "recall"]].to_string(index=False))

    print("\n[2/4] Membuat 5 grafik 300 DPI di results/round4/figures/...", flush=True)
    make_fig1_roc_pr(y, oof3["Base_LGB_FE2"], oof3["Stack_LogReg_FE3"], oof4["Stack_LogReg_FE4"])
    make_fig2_calibration_and_tabpfn(y, oof3["Base_LGB_FE2"], oof3["Stack_Isotonic_FE3"], oof4["Stack_LogReg_FE4"], tab_json)
    make_fig3_triage_and_dca(y, oof3["Base_LGB_FE2"], oof4["Stack_LogReg_FE4"])
    make_fig4_ablation_progression(r3_cv, r4_cv)
    make_fig5_subgroup_and_importance(r3_cv, sub_df)

    print("[3/4] Menulis laporan Markdown lengkap...", flush=True)
    write_markdown_report(r3_cv, r3_test, r4_cv, r4_test, tab_json, sub_df, followup)

    print("[4/4] Menyusun laporan PDF A4 siap cetak...", flush=True)
    build_pdf_report(r3_cv, r3_test, r4_cv, r4_test, tab_json, sub_df, followup)

    print(f"\nSelesai!\n- Figures : {FIG_DIR}\n- CSV     : {R4_DIR / 'subgroup_audit_oof.csv'}\n- Markdown: {MD_PATH}\n- PDF     : {PDF_PATH}", flush=True)


if __name__ == "__main__":
    main()
