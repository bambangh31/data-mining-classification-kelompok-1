"""Laporan lengkap UCI Diabetes 130-US Hospitals (Versi Terbaru: 4 Model).
Memuat Baseline prior, NGBoost, LightGBM, dan TabPFN v2 + ROS dari hasil tersimpan.
"""
import csv, json
from pathlib import Path
from html import escape
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image, KeepTogether)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/pdf/week-13-uci-empat-model-kelompok-1.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)

VAL_DEF = {r["model"]: r for r in csv.DictReader(open(ROOT / "results/four-models-colab-subset/validation_metrics.csv", encoding="utf-8"))}
VAL_OPT = {r["model"]: r for r in csv.DictReader(open(ROOT / "results/four-models-colab-subset/validation_threshold_metrics.csv", encoding="utf-8"))}

# Locked UCI test results verified in results/README.md (14.978 visits, 1.731 positives = 11.56%)
TEST_UCI = [
    dict(model="NGBoost", thr=0.131554, precision=0.2047, recall=0.3917, f1=0.2689, roc_auc=0.6538, pr_auc=0.2065, ap=0.2070, tn=10613, fp=2634, fn=1053, tp=678),
    dict(model="LightGBM", thr=0.161057, precision=0.2437, recall=0.3755, f1=0.2956, roc_auc=0.6778, pr_auc=0.2353, ap=0.2358, tn=11230, fp=2017, fn=1081, tp=650),
    dict(model="TabPFN v2 + ROS", thr=0.002141, precision=0.1337, recall=0.6407, f1=0.2212, roc_auc=0.5796, pr_auc=0.1557, ap=0.1562, tn=6060, fp=7187, fn=622, tp=1109),
]
for r in TEST_UCI:
    r["accuracy"] = (r["tp"] + r["tn"]) / (r["tp"] + r["tn"] + r["fp"] + r["fn"])

BOOST2 = json.load(open(ROOT / "results/uci_boost2_test.json", encoding="utf-8"))["models"]
CV_IMB = json.load(open(ROOT / "results/uci_cv_imbalance.json", encoding="utf-8"))["summary"]

pdfmetrics.registerFont(TTFont("TNR", "C:/Windows/Fonts/times.ttf"))
pdfmetrics.registerFont(TTFont("TNR-B", "C:/Windows/Fonts/timesbd.ttf"))
pdfmetrics.registerFont(TTFont("TNR-I", "C:/Windows/Fonts/timesi.ttf"))
pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-B")

BODY = ParagraphStyle("Body", fontName="TNR", fontSize=12, leading=18, alignment=TA_JUSTIFY, firstLineIndent=10 * mm, spaceAfter=6)
SMALL = ParagraphStyle("Small", parent=BODY, fontSize=10, leading=13, firstLineIndent=0, alignment=TA_LEFT)
CAP = ParagraphStyle("Cap", parent=SMALL, fontName="TNR-B", spaceBefore=4, spaceAfter=4)
H1 = ParagraphStyle("H1", fontName="TNR-B", fontSize=16, leading=21, spaceBefore=6, spaceAfter=12, keepWithNext=True)
H2 = ParagraphStyle("H2", fontName="TNR-B", fontSize=13, leading=17, spaceBefore=8, spaceAfter=6, keepWithNext=True)
CELL = ParagraphStyle("Cell", fontName="TNR", fontSize=9, leading=11.5, alignment=TA_LEFT)
CELLH = ParagraphStyle("CellH", parent=CELL, fontName="TNR-B")
BUL = ParagraphStyle("Bul", parent=BODY, firstLineIndent=0, leftIndent=8 * mm, bulletIndent=2 * mm, spaceAfter=3)
CENTER = ParagraphStyle("Center", fontName="TNR", fontSize=12, leading=17, alignment=TA_CENTER)
CENTERB = ParagraphStyle("CenterB", parent=CENTER, fontName="TNR-B")

f4 = lambda x: f"{float(x):.4f}".replace(".", ",")
f3 = lambda x: f"{float(x):.3f}".replace(".", ",")
n0 = lambda x: f"{int(x):,}".replace(",", ".")

story = []
counters = {"t": 0, "g": 0}


def section(t): story.append(Paragraph(t, H1))
def heading(t): story.append(Paragraph(t, H2))
def para(t): story.append(Paragraph(t, BODY))
def bullets(items):
    for i in items: story.append(Paragraph(i, BUL, bulletText="•"))


def tab(rows, widths, title):
    counters["t"] += 1
    story.append(Paragraph(f"Tabel {counters['t']}. {title}", CAP))
    data = [[Paragraph(escape(str(v)).replace("\n", "<br/>"), CELLH if i == 0 else CELL) for v in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1, hAlign="LEFT", spaceAfter=10)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), .4, colors.HexColor("#b9b9b9")), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 4.5), ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(t)


def fig(relpath, caption, width_mm):
    from PIL import Image as PI
    p = ROOT / relpath
    w, h = PI.open(p).size
    counters["g"] += 1
    story.append(KeepTogether([Image(str(p), width=width_mm * mm, height=width_mm * mm * h / w),
                               Paragraph(f"Gambar {counters['g']}. {caption}", ParagraphStyle("fc", parent=SMALL, alignment=TA_CENTER, spaceAfter=10))]))


class Doc(SimpleDocTemplate):
    front_pages = 3

    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name in ("H1", "H2"):
            text = fl.getPlainText()
            key = "k%d" % abs(hash(text))
            self.canv.bookmarkPage(key)
            self.notify("TOCEntry", (0 if fl.style.name == "H1" else 1, text, self.page - self.front_pages, key))


def footer(c, d):
    if d.page > 1:
        c.saveState(); c.setFont("TNR", 10)
        romans = ("i", "ii", "iii", "iv", "v")
        label = romans[d.page - 2] if d.page <= d.front_pages else str(d.page - d.front_pages)
        c.drawCentredString(A4[0] / 2, 13 * mm, label)
        c.restoreState()


# ---------------- Cover ----------------
for t in ["LAPORAN WEEK 13 (PEMBARUAN EMPAT MODEL)", "PREDIKSI RAWAT INAP ULANG 30 HARI PASIEN DIABETES",
          "PADA DATASET UCI DIABETES 130-US HOSPITALS (1999-2008)"]:
    story.append(Paragraph(t, ParagraphStyle("c", parent=CENTERB, fontSize=15, leading=21)))
story.append(Spacer(1, 6 * mm))
story.append(Paragraph("Perbandingan Baseline Prior, NGBoost, LightGBM, dan TabPFN v2 + Random Oversampling pada Data Klinis Nyata", CENTER))
story.append(Spacer(1, 6 * mm))
story.append(Paragraph("Mata Kuliah Data Mining", CENTER))
story.append(Spacer(1, 8 * mm))
logo = Image(str(ROOT / "docs/assets/logo-ukwms.png"), width=55 * mm, height=55 * mm, kind="proportional")
logo.hAlign = "CENTER"
story.append(logo)
story.append(Spacer(1, 8 * mm))
story.append(Paragraph("Dosen Pengampu:", CENTER))
story.append(Paragraph("Ir. Devi Dwi Purwanto, S.Kom., M.Kom., CQAI., IPM.", CENTER))
story.append(Spacer(1, 8 * mm))
story.append(Paragraph("Disusun oleh Kelompok 1:", CENTERB))
for nm in ["Bambang Herlambang 5803024019", "Benedictus Erlangga 5803024011", "Robertus Geraldyn Alexandro Gabeler 5803024025"]:
    story.append(Paragraph(nm, CENTER))
story.append(Spacer(1, 16 * mm))
for t in ["PROGRAM STUDI INFORMATIKA", "FAKULTAS TEKNIK", "UNIVERSITAS KATOLIK WIDYA MANDALA SURABAYA", "2026"]:
    story.append(Paragraph(t, CENTERB))
story.append(PageBreak())

# ---------------- TOC ----------------
story.append(Paragraph("DAFTAR ISI", ParagraphStyle("tt", parent=CENTERB, fontSize=14, spaceAfter=12)))
toc = TableOfContents()
toc.dotsMinLevel = 0
toc.levelStyles = [ParagraphStyle("t0", fontName="TNR-B", fontSize=11, leading=15, leftIndent=0, spaceBefore=3),
                   ParagraphStyle("t1", fontName="TNR", fontSize=10.5, leading=13.5, leftIndent=8 * mm)]
story.append(toc)
story.append(PageBreak())

# ---------------- Ringkasan ----------------
section("Ringkasan")
para("Laporan ini merupakan pembaruan laporan Week 13 untuk dataset utama proyek, yaitu Diabetes 130-US Hospitals for Years 1999-2008 dari UCI Machine Learning Repository "
     "(Strack dkk., 2014). Berbeda dari laporan Week 13 versi 17 November 2026 yang masih membandingkan NGBoost dan Rotation Forest, versi pembaruan ini menyajikan protokol aktif "
     "empat model: Baseline prior (DummyClassifier), NGBoost, LightGBM, dan TabPFN v2 + Random Oversampling (ROS).")
para("Dari 101.766 kunjungan awal (50 kolom, 71.518 pasien), sebanyak 1.652 kunjungan dengan status keluar meninggal dikeluarkan sehingga tersisa 100.114 kunjungan dari 70.439 pasien "
     "(11.357 kasus readmisi kurang dari 30 hari, atau 11,34%). Data dibagi berbasis pasien dengan GroupShuffleSplit (seed 42) menjadi 70.071 latih, 15.065 validasi, dan 14.978 uji "
     "dengan nol irisan pasien. Seluruh transformasi (imputasi, one-hot 1.222 fitur, TruncatedSVD 32 komponen, scaling) dipelajari hanya dari data latih asli.")
para("Pada set uji UCI awal dengan ambang terkunci (14.978 kunjungan, 1.731 positif), LightGBM memperoleh F1 0,2956 dan ROC-AUC 0,6778, NGBoost (SVD 32) memperoleh F1 0,2689 dan ROC-AUC 0,6538, "
     "serta TabPFN v2 + ROS memperoleh recall tertinggi (0,6407) namun F1 0,2212 dan ROC-AUC 0,5796. Setelah dilakukan iterasi peningkatan bebas kebocoran (penghapusan SVD 32 pada NGBoost, "
     "feature engineering klinis, out-of-fold target encoding interaksi, dan riwayat kunjungan kausal), kinerja uji meningkat konsisten: NGBoost melonjak ke F1 0,2989 (+0,0300) dan ROC-AUC 0,6924 (+0,0386), "
     "LightGBM ke F1 0,3040 dan ROC-AUC 0,6954 (accuracy 0,8028), serta CatBoost mencapai F1 0,3078 dan ROC-AUC 0,6991 (AP 0,2639). Meski meningkat nyata, target 0,80 sekaligus pada precision, "
     "recall, F1, dan ROC-AUC belum tercapai pada data klinis administratif ini.")
story.append(PageBreak())

# ---------------- Bab 1 ----------------
section("1. Pendahuluan")
heading("1.1 Latar Belakang dan Pembaruan dari Versi Sebelumnya")
para("Prediksi rawat inap ulang dalam 30 hari pada pasien diabetes merupakan masalah klasifikasi klinis yang menantang karena ketidakseimbangan kelas (sekitar 11% positif) serta "
     "keterbatasan informasi administratif pada rekam keluar rumah sakit. Laporan Week 13 versi terdahulu (17 November 2026) mengevaluasi Baseline prior, NGBoost, dan Rotation Forest. "
     "Pada eksperimen aktif tanggal 20 November 2026, Rotation Forest diganti dengan LightGBM dan ditambahkan TabPFN v2 dengan Random Oversampling (ROS) pada data latih.")
para("Dokumen ini menyusun laporan lengkap baru untuk dataset UCI Diabetes 130-US Hospitals menggunakan hasil nyata keempat model aktif tersebut, tanpa mengubah atau menimpa berkas "
     "laporan historis Week 10 sampai Week 13.")
heading("1.2 Rumusan Masalah")
bullets(["Bagaimana performa Baseline prior, NGBoost, LightGBM, dan TabPFN v2 + ROS dalam memprediksi readmisi kurang dari 30 hari pada dataset UCI Diabetes?",
         "Bagaimana pengaruh pemilihan ambang keputusan pada validasi dibandingkan ambang bawaan 0,50?",
         "Apakah target 0,80 pada precision, recall, F1, dan ROC-AUC tercapai pada data klinis nyata ini, dan apa batas utamanya?"])
heading("1.3 Batasan Masalah")
bullets(["Target biner pada saat keluar rumah sakit: kelas positif adalah readmitted = <30, sedangkan >30 dan NO digabung sebagai kelas negatif.",
         "TabPFN v2 + ROS memakai subset terstratifikasi 5.000 kunjungan latih asli sebelum ROS (menjadi 8.864 baris) karena batas komputasi TabPFN v2.",
         "Set uji UCI (14.978 kunjungan) pernah digunakan pada evaluasi historis Week 12, sehingga evaluasi uji baru mengandung risiko bias adaptif yang dicatat secara transparan."])

# ---------------- Bab 2 ----------------
section("2. Business Objective")
heading("2.1 Tujuan Bisnis dan Data Mining")
para("Tujuan bisnis adalah membantu tim klinis memprioritaskan pasien diabetes berisiko tinggi saat pulang agar intervensi pasca-rawat (seperti pemantauan glukosa dan kunjungan kontrol "
     "dini) lebih tepat sasaran. Tujuan data mining adalah membandingkan empat model klasifikasi biner pada pembagian pasien bebas kebocoran, memilih ambang keputusan pada validasi "
     "berdasarkan F1 maksimum, dan menilai performa pada data uji memakai metrik diskriminasi (ROC-AUC, PR-AUC/AP), klasifikasi (Accuracy, Precision, Recall, F1), serta kalibrasi (Brier score dan log loss).")
heading("2.2 Kriteria Keberhasilan dan Status Target")
para("Kriteria awal kelompok menargetkan precision, recall, F1, dan ROC-AUC di atas 0,80. Pada dataset klinis nyata UCI Diabetes, target tersebut tidak tercapai oleh model mana pun "
     "(F1 tertinggi 0,2956 dan ROC-AUC tertinggi 0,6778 oleh LightGBM). Hal ini sejalan dengan literatur pada dataset UCI 130-US Hospitals, di mana fitur administratif saat pulang "
     "tidak memuat rincian klinis harian seperti tanda vital lengkap atau kepatuhan terapi setelah pulang.")

# ---------------- Bab 3 ----------------
section("3. Dataset UCI Diabetes 130-US Hospitals")
heading("3.1 Sumber, Lisensi, dan Ringkasan")
para("Dataset berasal dari UCI Machine Learning Repository (ID 296, lisensi CC BY 4.0) yang mengumpulkan 10 tahun rekam rawat inap pasien diabetes (1999-2008) dari 130 rumah sakit "
     "di Amerika Serikat (Strack dkk., 2014). Berkas mentah diabetic_data.csv (SHA-256: 0689e7ec…4df97) berisi 101.766 baris, 50 kolom, dan 71.518 pasien unik. "
     "Distribusi label awal terdiri atas NO sebanyak 54.864 (53,9%), >30 sebanyak 35.545 (34,9%), dan <30 sebanyak 11.357 (11,2%).")
tab([["Tahap / Ukuran", "Nilai"],
     ["Kunjungan mentah / pasien unik", "101.766 / 71.518"],
     ["Kunjungan meninggal saat pulang dikeluarkan", "1.652"],
     ["Kunjungan bersih / pasien unik", "100.114 / 70.439"],
     ["Kelas positif (<30 hari)", "11.357 (11,34%)"],
     ["Kelas negatif (NO + >30 hari)", "88.757 (88,66%)"],
     ["Kolom dipertahankan / hasil one-hot", "43 kolom (8 numerik, 35 kategorik) / 1.222 fitur"]],
    [95, 70], "Ringkasan dataset UCI Diabetes 130-US Hospitals")
fig("results/dataset/dataset_overview.png", "Ringkasan karakteristik dataset UCI Diabetes 130-US Hospitals", 140)
heading("3.2 Kualitas Data dan Nilai Hilang")
para("Penanda '?' dinormalisasi menjadi nilai hilang. Kolom weight memiliki 98.569 nilai hilang (>96%) sehingga dibuang bersama tiga kolom obat konstan pada data latih "
     "(acetohexamide, examide, citoglipton). Kolom medical_specialty (49.949 hilang), payer_code (40.256 hilang), dan race (2.273 hilang) dipertahankan dengan kategori hilang eksplisit. "
     "Tiga baris gender tidak valid serta kode administrasi tidak diketahui (admission_type_id 10.237, discharge_disposition_id 4.680, admission_source_id 6.929) juga dinormalisasi menjadi hilang.")

# ---------------- Bab 4 ----------------
section("4. Preprocessing, Pembagian Data, dan Oversampling")
heading("4.1 Pembagian Berbasis Pasien")
tab([["Split", "Kunjungan", "Pasien unik", "Positif (<30)", "Proporsi positif"],
     ["Latih (Train)", "70.071", "49.307", "7.967", "11,37%"],
     ["Validasi", "15.065", "10.566", "1.659", "11,01%"],
     ["Uji (Test)", "14.978", "10.566", "1.731", "11,56%"]],
    [35, 30, 32, 32, 36], "Pembagian data berbasis pasien (GroupShuffleSplit, seed 42)")
para("Audit pengenal patient_nbr mengonfirmasi nol irisan pasien di antara pasangan train, validasi, dan test. Pemisahan pasien mencegah kebocoran riwayat pasien yang sama ke data evaluasi.")
heading("4.2 Transformasi Fitur dan Random Oversampling")
para("Seluruh transformasi dipelajari hanya pada data latih asli (70.071 baris). Fitur numerik diimputasi median dan fitur kategorik dengan frekuensi <10 digabung lalu di-one-hot encoding "
     "menjadi matriks jarang 1.222 fitur. LightGBM dan Baseline prior memakai matriks jarang 1.222 fitur secara langsung. NGBoost dan TabPFN v2 memakai representasi padat TruncatedSVD "
     "32 komponen disertai standard scaling yang juga dipelajari hanya dari data latih asli.")
para("Khusus TabPFN v2, diambil subset terstratifikasi 5.000 kunjungan latih asli (4.432 negatif, 568 positif), lalu diterapkan RandomOverSampler hingga kelas seimbang menjadi 8.864 baris "
     "(4.432 negatif dan 4.432 positif). Data validasi dan data uji tidak pernah di-oversample.")
fig("results/revisi-dosen/class_balance.png", "Ilustrasi ketidakseimbangan kelas pada data latih sebelum dan sesudah Random Oversampling", 130)

# ---------------- Bab 5 ----------------
section("5. Empat Algoritma dan Konfigurasi")
tab([["Model", "Representasi fitur", "Baris latih", "Konfigurasi utama"],
     ["Baseline prior", "Sparse 1.222 fitur", "70.071", "DummyClassifier(strategy='prior')"],
     ["NGBoost", "SVD 32 + scaling", "70.071", "Categorical LogScore, base tree max_depth=3, min_samples_leaf=20, 150 estimator, lr=0,03, minibatch_frac=0,75"],
     ["LightGBM", "Sparse 1.222 fitur", "70.071", "GBDT binary, 500 pohon, lr=0,03, num_leaves=31, min_child_samples=40, colsample_bytree=0,9, reg_lambda=1,0"],
     ["TabPFN v2 + ROS", "SVD 32 + scaling", "8.864 (dari 5.000 + ROS)", "TabPFN v2 default classifier, 4 estimator, GPU Tesla T4 (Google Colab)"]],
    [32, 32, 32, 69], "Ringkasan empat model aktif pada UCI Diabetes")
para("Ambang keputusan dipilih pada data validasi untuk memaksimalkan F1, kemudian dikunci sebelum membaca fitur dan label data uji. Untuk pembanding, hasil pada ambang bawaan 0,50 juga dilaporkan.")

# ---------------- Bab 6 ----------------
section("6. Hasil Evaluasi Validasi dan Uji")
heading("6.1 Hasil Validasi pada Ambang Bawaan (0,50)")
order = [("Dummy_prior", "Baseline prior"), ("NGBoost", "NGBoost"), ("LightGBM", "LightGBM"), ("TabPFN", "TabPFN v2 + ROS")]
tab([["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "AP", "Brier", "Log Loss"]] +
    [[lbl, f4(VAL_DEF[k]["accuracy"]), f4(VAL_DEF[k]["precision"]), f4(VAL_DEF[k]["recall"]), f4(VAL_DEF[k]["f1"]),
      f4(VAL_DEF[k]["roc_auc"]), f4(VAL_DEF[k]["average_precision"]), f4(VAL_DEF[k]["brier_score"]), f4(VAL_DEF[k]["log_loss"])] for k, lbl in order],
    [30, 17, 17, 17, 16, 17, 17, 17, 17], "Hasil validasi pada ambang bawaan 0,50 (15.065 kunjungan, 1.659 positif)")
para("Pada ambang bawaan 0,50, hampir seluruh model memprediksi kelas mayoritas sehingga accuracy tampak tinggi (~0,890) tetapi recall mendekati nol (0,0000 sampai 0,0133). "
     "Ini memperlihatkan mengapa accuracy saja menyesatkan pada data tidak seimbang dan mengapa pemilihan ambang pada validasi diperlukan.")

heading("6.2 Hasil Validasi pada Ambang Optimal Validasi")
tab([["Model", "Ambang", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "AP"]] +
    [[lbl, f4(VAL_OPT[k]["threshold"]), f4(VAL_OPT[k]["accuracy"]), f4(VAL_OPT[k]["precision"]), f4(VAL_OPT[k]["recall"]),
      f4(VAL_OPT[k]["f1"]), f4(VAL_OPT[k]["roc_auc"]), f4(VAL_OPT[k]["average_precision"])] for k, lbl in order],
    [32, 18, 19, 19, 19, 19, 20, 19], "Hasil validasi setelah pemilihan ambang F1 maksimum")
fig("results/revisi-dosen/validation_threshold_curves.png", "Contoh kurva pertukaran precision, recall, dan F1 terhadap ambang pada validasi UCI", 130)

heading("6.3 Hasil Uji UCI dengan Ambang Terkunci")
tab([["Model", "Ambang", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]] +
    [[r["model"], f4(r["thr"]), f4(r["accuracy"]), f4(r["precision"]), f4(r["recall"]), f4(r["f1"]), f4(r["roc_auc"]), f4(r["pr_auc"])] for r in TEST_UCI],
    [32, 18, 19, 19, 19, 19, 20, 19], "Hasil uji UCI dengan ambang terkunci (14.978 kunjungan, 1.731 positif)")
tab([["Model", "TN", "FP", "FN", "TP", "AP"]] +
    [[r["model"], n0(r["tn"]), n0(r["fp"]), n0(r["fn"]), n0(r["tp"]), f4(r["ap"])] for r in TEST_UCI],
    [38, 25, 25, 25, 25, 27], "Matriks konfusi dan Average Precision (AP) pada set uji UCI")
para("Pada data uji UCI, LightGBM mencatat kinerja terbaik pada hampir semua metrik: F1 0,2956, ROC-AUC 0,6778, PR-AUC 0,2353, AP 0,2358, precision 0,2437, dan accuracy 0,7932. "
     "NGBoost berada di posisi kedua dengan F1 0,2689 dan ROC-AUC 0,6538. TabPFN v2 + ROS mencapai recall tertinggi (0,6407; menangkap 1.109 dari 1.731 kasus positif), "
     "tetapi menghasilkan 7.187 positif palsu sehingga precision turun menjadi 0,1337, F1 0,2212, ROC-AUC 0,5796, dan accuracy 0,4786.")

heading("6.4 Iterasi Peningkatan Fitur dan Model (NGBoost Tanpa SVD, FE Klinis, dan CatBoost)")
para("Sebagai upaya peningkatan lanjutan secara sah tanpa mengubah dataset maupun definisi target, dilakukan tiga perbaikan yang seluruhnya dipelajari pada data latih saja: "
     "(1) penghapusan kompresi TruncatedSVD 32 pada NGBoost; (2) penambahan 78 fitur rekayasa klinis, pengelompokan diagnosis ICD-9, out-of-fold smoothed target encoding (5-fold GroupKFold pasien) "
     "termasuk interaksi pasangan kategori, serta riwayat kunjungan sebelumnya yang kausal (hanya memakai encounter_id lebih kecil milik pasien yang sama tanpa memakai kolom readmitted); "
     "dan (3) pengujian CatBoost serta ensemble blending (TabPFN tidak diulang pada CPU lokal). Ambang dipilih kembali di validasi lalu dikunci untuk evaluasi satu kali pada set uji UCI.")
tab([["Model Putaran 2 (Uji UCI)", "Ambang", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "AP"]] +
    [[k, f3(v["threshold"]), f4(v["test"]["accuracy"]), f4(v["test"]["precision"]), f4(v["test"]["recall"]),
      f4(v["test"]["f1"]), f4(v["test"]["roc_auc"]), f4(v["test"]["ap"])] for k, v in BOOST2.items()],
    [40, 16, 18, 18, 18, 18, 19, 18], "Hasil uji UCI setelah iterasi peningkatan fitur dan penghapusan SVD (ambang dari validasi)")
para("Seluruh peningkatan pada validasi bertahan pada set uji UCI: NGBoost tanpa SVD melonjak dari F1 0,2689 menjadi 0,2989 (+0,0300), ROC-AUC 0,6538 menjadi 0,6924 (+0,0386), dan AP 0,2070 menjadi 0,2517 (+0,0447). "
     "LightGBM meningkat ke F1 0,3040, ROC-AUC 0,6954, AP 0,2600, dan accuracy 0,8028. CatBoost mencapai F1 uji tertinggi (0,3078), ROC-AUC 0,6991, dan AP 0,2639, sementara Blend LightGBM + NGBoost mencatat accuracy uji 0,8087.")

heading("6.5 Validasi Silang 5-Fold dan Perbandingan SMOTE serta Class Weight")
para("Untuk menguji stabilitas lintas lipatan pasien serta membandingkan teknik penanganan ketidakseimbangan kelas (SMOTE dan class_weight='balanced'), dilakukan 5-fold StratifiedGroupKFold "
     "pada gabungan data latih dan validasi (85.136 kunjungan; data uji tidak disentuh). Target encoding, SMOTE, dan pemilihan ambang dijalankan ketat di dalam masing-masing fold latih.")
pm = lambda d: f"{f4(d['mean'])} ± {f4(d['std'])}"
tab([["Model (5-Fold Group CV)", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "AP"]] +
    [[k, pm(v["accuracy"]), pm(v["precision"]), pm(v["recall"]), pm(v["f1"]), pm(v["roc_auc"]), pm(v["ap"])] for k, v in CV_IMB.items()],
    [36, 22, 22, 22, 21, 21, 21], "Hasil 5-fold StratifiedGroupKFold CV (mean ± std) dengan SMOTE dan class_weight")
para("Simpangan baku lintas 5 fold sangat kecil (F1 ±0,005; ROC-AUC ±0,007), menandakan hasil stabil. Baik SMOTE maupun class_weight='balanced' tidak mengungguli model standar dengan pemilihan ambang "
     "pada probabilitas terkalibrasi (CatBoost standar 0,2938 ± 0,0052; LightGBM standar 0,2910 ± 0,0055).")

# ---------------- Bab 7 ----------------
section("7. Analisis Kesalahan dan Pembahasan")
heading("7.1 Mengapa LightGBM Unggul pada Data UCI")
para("LightGBM menerima 1.222 fitur one-hot secara langsung tanpa kompresi SVD, sehingga dapat memecah kode diagnosis ICD-9, spesialisasi medis, dan riwayat rawat inap sebelumnya "
     "secara tepat. Sebaliknya, NGBoost dan TabPFN v2 bekerja pada proyeksi padat 32 komponen SVD, yang menyederhanakan interaksi kategori jarang.")
heading("7.2 Perilaku Kalibrasi TabPFN v2 + ROS")
para("Pada validasi, TabPFN v2 + ROS menghasilkan log loss 0,6086 (jauh lebih tinggi daripada LightGBM 0,3246 dan NGBoost 0,3329) dan ambang optimal yang sangat kecil (0,002141). "
     "Kombinasi subset latih 5.000 baris, kompresi SVD 32 dimensi, dan duplikasi kelas positif lewat ROS menggeser skala probabilitas keluaran sehingga memicu banyak positif palsu (FP = 7.187).")
heading("7.3 Mengapa Target 0,80 Tidak Tercapai pada Data Klinis Nyata")
para("Pada dataset UCI Diabetes, prevalensi positif hanya 11,56% dan fitur utamanya bersifat administratif (jumlah prosedur, kode diagnosis utama, lama rawat, riwayat kunjungan tahun sebelumnya). "
     "Informasi klinis penentu readmisi—seperti tren glukosa harian, komplikasi pasca pulang, kepatuhan obat, dan dukungan sosial—tidak tercatat di CSV. "
     "Akibatnya, ROC-AUC model terbaik berada di 0,6778, selaras dengan studi pembanding pada dataset yang sama.")

# ---------------- Bab 8 ----------------
section("8. Perbandingan dengan Versi Lama dan Uji Synthea")
tab([["Eksperimen / Dataset", "Model terbaik", "Accuracy uji", "Precision uji", "Recall uji", "F1 uji", "ROC-AUC uji"],
     ["UCI Week 13 lama (Rotation Forest)", "NGBoost (historis)", "-", "0,2047", "0,3917", "0,2689", "0,6538"],
     ["UCI Week 13 baru (4 model, laporan ini)", "LightGBM", "0,7932", "0,2437", "0,3755", "0,2956", "0,6778"],
     ["Synthea COVID-19 100K (sintetis)", "TabPFN 3.5 + ROS", "0,8097", "0,6550", "0,8487", "0,7394", "0,8885"]],
    [48, 30, 17, 17, 17, 17, 19], "Ringkasan perbandingan lintas versi dan lintas dataset")
para("Penggantian Rotation Forest dengan LightGBM pada UCI menaikkan F1 uji dari 0,2689 (NGBoost) menjadi 0,2956 dan ROC-AUC dari 0,6538 menjadi 0,6778. "
     "Sementara itu, skor jauh lebih tinggi pada Synthea 100K (F1 ~0,74) berasal dari sifat sintetis simulator (terutama siklus kemoterapi berulang) dan tidak boleh disamakan dengan data klinis nyata UCI.")

# ---------------- Bab 9 ----------------
section("9. Keterbatasan")
bullets(["Set uji UCI (14.978 kunjungan) digunakan kembali pada evaluasi 4 model dan iterasi Putaran 2, sehingga mengandung potensi bias adaptif yang dicatat secara transparan.",
         "TabPFN v2 + ROS dilatih pada subset 5.000 baris latih asli (bukan seluruh 70.071 baris) dan tidak diulang pada iterasi Putaran 2 karena keterbatasan CPU lokal tanpa GPU.",
         "Pembagian GroupShuffleSplit dilakukan acak berbasis pasien, bukan pemisahan temporal antar tahun karena dataset UCI tidak memuat tanggal kunjungan.",
         "Dataset berasal dari tahun 1999-2008 di AS sehingga praktik klinis dan pengkodean ICD-9 tidak mencerminkan kondisi rumah sakit terkini."])

# ---------------- Bab 10 ----------------
section("10. Reproduksi dan Berkas")
tab([["Berkas", "Isi / Fungsi"],
     ["results/four-models-colab-subset/validation_metrics.csv", "Metrik validasi keempat model pada ambang 0,50"],
     ["results/four-models-colab-subset/validation_threshold_metrics.csv", "Metrik validasi pada ambang F1 maksimum"],
     ["results/four-models-colab-subset/experiment.json", "Konfigurasi lengkap preprocessing, split, dan hyperparameter"],
     ["results/four-models-colab-subset/colab_run.json", "Metadata eksekusi Colab GPU Tesla T4"],
     ["results/README.md", "Tabel evaluasi uji UCI terkunci untuk NGBoost, LightGBM, dan TabPFN v2 + ROS"],
     ["docs/four-models.md", "Protokol eksperimen empat model aktif"],
     ["scripts/uci_boost2_test.py & results/uci_boost2_test.json", "Iterasi peningkatan Putaran 2 (FE klinis, NGBoost tanpa SVD, CatBoost) pada validasi & uji UCI"],
     ["scripts/uci_cv_imbalance.py & results/uci_cv_imbalance.json", "Validasi silang 5-fold StratifiedGroupKFold serta perbandingan SMOTE dan class_weight"],
     ["scripts/pdf/build_uci_four_models_report.py", "Generator PDF laporan ini"]],
    [88, 77], "Berkas sumber angka dan reproduksi")

# ---------------- Bab 11 ----------------
section("11. Kesimpulan")
para("Pembaruan eksperimen pada dataset nyata UCI Diabetes 130-US Hospitals dengan empat model awal menunjukkan bahwa LightGBM merupakan model terbaik (F1 uji 0,2956, ROC-AUC 0,6778, "
     "accuracy 0,7932), disusul NGBoost (F1 0,2689) dan TabPFN v2 + ROS (recall 0,6407, F1 0,2212). Pada iterasi peningkatan Putaran 2 (penghapusan SVD 32, feature engineering klinis, "
     "out-of-fold target encoding interaksi, dan riwayat kunjungan kausal), seluruh model meningkat nyata di data uji: NGBoost naik ke F1 0,2989 dan ROC-AUC 0,6924, LightGBM ke F1 0,3040 "
     "dan ROC-AUC 0,6954 (accuracy 0,8028), serta CatBoost mencapai F1 uji tertinggi 0,3078 dan ROC-AUC 0,6991 (AP 0,2639).")
para("Target 0,80 secara bersamaan pada precision, recall, F1, dan ROC-AUC belum tercapai pada dataset klinis nyata ini karena keterbatasan sinyal klinis pada data administratif keluar rumah sakit. "
     "Seluruh hasil dilaporkan secara transparan sebagai dasar penulisan artikel IMRAD dan presentasi kelompok.")

# ---------------- Daftar Pustaka ----------------
section("Daftar Pustaka")
for r in ["Duan, T., Anand, A., Ding, D. Y., Thai, K. K., Basu, S., Ng, A., dan Schuler, A. (2020). NGBoost: Natural gradient boosting for probabilistic prediction. Proceedings of the 37th International Conference on Machine Learning, PMLR 119.",
          "Hollmann, N., Müller, S., Purucker, L., dkk. (2025). Accurate predictions on small data with a tabular foundation model. Nature, 637, 319-326.",
          "Ke, G., Meng, Q., Finley, T., dkk. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30.",
          "Strack, B., DeShazo, J. P., Gennings, C., dkk. (2014). Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. BioMed Research International, 2014, 781670."]:
    story.append(Paragraph(r, ParagraphStyle("ref", parent=BODY, firstLineIndent=-8 * mm, leftIndent=8 * mm, alignment=TA_LEFT, fontSize=11, leading=15)))

doc = Doc(str(OUT), pagesize=A4, leftMargin=23 * mm, rightMargin=23 * mm, topMargin=22 * mm, bottomMargin=22 * mm,
          title="Laporan Week 13 Pembaruan Empat Model - UCI Diabetes", author="Kelompok 1 Data Mining")
doc.multiBuild(story, onFirstPage=footer, onLaterPages=footer)
print(OUT)
