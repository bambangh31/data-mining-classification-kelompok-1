"""Laporan lengkap uji Synthea COVID-19 100K (format mengikuti laporan Week 13)."""
import json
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
RES = ROOT / "results/synthea-readmission"
OUT = ROOT / "output/pdf/laporan-lengkap-synthea-covid19-100k.pdf"
OUT.parent.mkdir(parents=True, exist_ok=True)
M = json.load(open(RES / "synthea100k-history-features-test.json"))["models"]
A = json.load(open(RES / "report_assets.json"))

pdfmetrics.registerFont(TTFont("TNR", "C:/Windows/Fonts/times.ttf"))
pdfmetrics.registerFont(TTFont("TNR-B", "C:/Windows/Fonts/timesbd.ttf"))
pdfmetrics.registerFont(TTFont("TNR-I", "C:/Windows/Fonts/timesi.ttf"))
pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-B")

BODY = ParagraphStyle("Body", fontName="TNR", fontSize=12, leading=18, alignment=TA_JUSTIFY, firstLineIndent=10 * mm, spaceAfter=6)
SMALL = ParagraphStyle("Small", parent=BODY, fontSize=10, leading=13, firstLineIndent=0, alignment=TA_LEFT)
CAP = ParagraphStyle("Cap", parent=SMALL, fontName="TNR-B", spaceBefore=4, spaceAfter=4)
H1 = ParagraphStyle("H1", fontName="TNR-B", fontSize=16, leading=21, spaceBefore=6, spaceAfter=12, keepWithNext=True)
H2 = ParagraphStyle("H2", fontName="TNR-B", fontSize=13, leading=17, spaceBefore=8, spaceAfter=6, keepWithNext=True)
CELL = ParagraphStyle("Cell", fontName="TNR", fontSize=9.5, leading=12, alignment=TA_LEFT)
CELLH = ParagraphStyle("CellH", parent=CELL, fontName="TNR-B")
BUL = ParagraphStyle("Bul", parent=BODY, firstLineIndent=0, leftIndent=8 * mm, bulletIndent=2 * mm, spaceAfter=3)
CENTER = ParagraphStyle("Center", fontName="TNR", fontSize=12, leading=17, alignment=TA_CENTER)
CENTERB = ParagraphStyle("CenterB", parent=CENTER, fontName="TNR-B")

f4 = lambda x: f"{x:.4f}".replace(".", ",")
f3 = lambda x: f"{x:.3f}".replace(".", ",")
pct = lambda x: f"{x * 100:.1f}".replace(".", ",") + "%"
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
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(t)


def fig(name, caption, width_mm):
    from PIL import Image as PI
    w, h = PI.open(RES / "figures" / name).size
    counters["g"] += 1
    story.append(KeepTogether([Image(str(RES / "figures" / name), width=width_mm * mm, height=width_mm * mm * h / w),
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


# ---------------- cover ----------------
for t, st, sp in [("LAPORAN UJI WEEK 13", CENTERB, 0), ("PREDIKSI RAWAT INAP ULANG 30 HARI PASIEN DIABETES", CENTERB, 0),
                  ("PADA DATASET SINTETIS SYNTHEA COVID-19 100K", CENTERB, 0)]:
    story.append(Paragraph(t, ParagraphStyle("c", parent=st, fontSize=15, leading=21)))
story.append(Spacer(1, 6 * mm))
story.append(Paragraph("Perbandingan LightGBM, NGBoost dan TabPFN 3.5, dengan dan tanpa Random Oversampling, serta Analisis Batas Skor F1", CENTER))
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

# ---------------- content ----------------
lg, ng, tp, lr, nr = M["LightGBM"], M["NGBoost"], M["TabPFN 3.5 + ROS"], M["LightGBM + ROS"], M["NGBoost + ROS"]
C = A["cohort"]
section("Ringkasan")
para(f"Laporan ini menyajikan uji prediksi rawat inap ulang dalam 30 hari pada pasien diabetes memakai dataset sintetis publik Synthea COVID-19 100K. "
     f"Dari data mentah dibangun kohort {n0(C['episodes'])} episode rawat inap milik {n0(C['patients'])} pasien, dengan {n0(C['positives'])} episode positif "
     f"({pct(C['positive_rate'])}) dari {C['positive_patients']} pasien. Pemisahan data dilakukan per pasien dengan proporsi 60/20/20, ambang keputusan dipilih pada data validasi, "
     f"dan data uji dibuka tanpa penyetelan lanjutan.")
para(f"Tiga algoritma dibandingkan: LightGBM, NGBoost dan TabPFN 3.5, masing-masing dalam varian tanpa dan dengan random oversampling (ROS). "
     f"Pada data uji, accuracy berkisar {f4(min(v['test']['accuracy'] for v in M.values()))} sampai {f4(max(v['test']['accuracy'] for v in M.values()))}, "
     f"F1 berkisar {f4(min(v['test']['f1'] for v in M.values()))} sampai {f4(max(v['test']['f1'] for v in M.values()))}, recall sekitar 0,84 sampai 0,85, "
     f"dan precision sekitar 0,65. ROC-AUC seluruh model berada pada 0,886 sampai 0,890. Perbedaan antar model dan antara varian dengan dan tanpa ROS tidak bermakna.")
para("Target 0,80 untuk precision, recall dan F1 sekaligus tidak tercapai. Recall sudah melampaui 0,80, tetapi precision tertahan. Analisis pada bab 7 dan 8 menunjukkan "
     "dua penyebab: (1) pada validasi, nilai tertinggi dari min(precision, recall) hanya 0,630 untuk semua ambang, dan precision 0,80 hanya dicapai dengan recall 0,324; "
     "(2) model sebagian besar mempelajari satu pola, yaitu siklus kemoterapi/radioterapi, sehingga kemampuan membedakan di dalam kelompok kemoterapi rendah (AUC 0,645) "
     "dan pada pasien tanpa kemoterapi recall hanya 4,4%. Hasil ini berasal dari data simulasi dan tidak dapat digeneralisasi ke rumah sakit nyata.")
story.append(PageBreak())

section("1. Pendahuluan")
heading("1.1 Latar Belakang")
para("Rawat inap ulang dalam 30 hari adalah indikator mutu layanan yang banyak dipakai, dan prediksinya menjadi contoh klasik penerapan data mining pada data klinis. "
     "Proyek kelompok ini sebelumnya memakai dataset Diabetes 130-US Hospitals dari UCI (Strack dkk., 2014) sebagai dataset utama. Pada dataset tersebut, "
     "skor F1 pada kelas readmisi kurang dari 30 hari rendah (sekitar 0,25 pada validasi), sehingga muncul pertanyaan apakah skor lebih tinggi dapat dicapai pada data lain.")
para("Synthea (Walonoski dkk., 2018) adalah simulator pasien sintetis yang menghasilkan rekam medis lengkap tanpa risiko privasi. Rilis COVID-19 (Walonoski dkk., 2020) memuat "
     "100.000 pasien sintetis dalam format CSV. Laporan ini menguji apakah model yang sama dapat memprediksi readmisi pasien diabetes pada data tersebut, dan menjelaskan hasilnya secara jujur, "
     "termasuk ketika target skor tidak tercapai.")
heading("1.2 Rumusan Masalah")
bullets(["Seberapa baik LightGBM, NGBoost dan TabPFN 3.5 memprediksi rawat inap ulang 30 hari pada pasien diabetes di Synthea COVID-19 100K?",
         "Apakah random oversampling pada data latih memperbaiki precision, recall atau F1?",
         "Apakah target 0,80 untuk precision, recall dan F1 dapat dicapai dengan evaluasi yang valid, dan jika tidak, apa penyebabnya?"])
heading("1.3 Batasan Masalah")
bullets(["Target biner: ada atau tidak ada rawat inap baru dalam 30 hari setelah pulang.",
         "Unit analisis adalah episode rawat inap; fitur hanya memakai informasi yang tersedia sebelum pasien pulang.",
         "Satu pembagian pasien tetap (seed 2026), tanpa validasi silang dan tanpa interval kepercayaan.",
         "Data bersifat sintetis. Tidak ada klaim tentang efektivitas klinis atau penerapan di rumah sakit."])

section("2. Business Objective")
heading("2.1 Tujuan Bisnis dan Kriteria Keberhasilan")
para("Tujuan bisnis adalah mengenali pasien diabetes yang berisiko dirawat kembali sehingga tindak lanjut pasca pulang dapat diprioritaskan. Dalam konteks ini, recall menunjukkan "
     "berapa banyak pasien berisiko yang tertangkap, sedangkan precision menunjukkan seberapa efisien sumber daya tindak lanjut dipakai. Kriteria keberhasilan yang ditetapkan kelompok "
     "adalah precision, recall dan F1 masing-masing minimal 0,80 pada data uji.")
heading("2.2 Tujuan Data Mining")
para("Membangun dan membandingkan tiga model klasifikasi biner, memilih ambang keputusan pada validasi, dan melaporkan precision, recall, F1 dan ROC-AUC pada data uji pasien terpisah. "
     "Perbandingan juga mencakup efek oversampling pada data latih.")
heading("2.3 Status Target")
para("Target 0,80 untuk ketiga metrik tidak tercapai. Pada seluruh model, F1 uji berada pada kisaran 0,73 sampai 0,74. Bab 7 dan 8 menjelaskan bahwa hasil ini bukan akibat satu pilihan model "
     "yang kurang tepat, melainkan batas informasi pada data dan sifat pola yang dipelajari model.")

section("3. Dataset")
heading("3.1 Sumber dan Lisensi")
para("Dataset adalah Synthea COVID-19 100K (CSV), diunduh dari halaman unduhan SyntheticMass (https://synthetichealth.github.io/downloads.html). Arsip berukuran sekitar 537 MB "
     "dan memuat 124.150 pasien dengan 3.188.675 encounter. Menurut situs sumber, data bebas dari pembatasan biaya, privasi dan keamanan untuk keperluan akademik dan penelitian, dengan permintaan "
     "mengutip Walonoski dkk. (2018) dan Walonoski dkk. (2020).")
heading("3.2 Struktur Data")
tab([["Tabel", "Isi", "Dipakai untuk"],
     ["patients.csv", "Demografi, tanggal lahir dan meninggal, biaya kesehatan", "Usia, jenis kelamin, ras, etnis, status marital, pengecualian kematian"],
     ["encounters.csv", "Kunjungan (kelas, waktu, alasan, deskripsi, payer)", "Episode rawat inap, label readmisi, alasan masuk"],
     ["conditions.csv", "Diagnosis dengan tanggal mulai dan selesai", "Onset diabetes, kondisi aktif saat pulang"],
     ["medications.csv", "Obat dengan tanggal mulai dan selesai", "Jumlah dan jenis obat aktif saat pulang"],
     ["procedures.csv", "Prosedur per encounter", "Prosedur selama rawat (termasuk kemoterapi)"],
     ["careplans.csv", "Rencana perawatan dengan tanggal mulai/selesai", "Uji tambahan validasi (status aktif/selesai saat pulang)"],
     ["observations.csv", "Lab dan tanda vital (2,4 GB)", "Uji tambahan validasi (jumlah & 30 nilai numerik terakhir)"]], [32, 66, 66], "Tabel sumber yang digunakan")
heading("3.3 Sifat Sintetis")
para("Seluruh rekam dibangkitkan oleh model aturan dan peluang, bukan berasal dari pasien nyata. Pola readmisi mengikuti modul penyakit dalam simulator, misalnya jadwal siklus pengobatan kanker. "
     "Akibatnya skor yang diperoleh mencerminkan seberapa baik model menangkap aturan simulator, bukan kemampuan prediksi klinis pada populasi nyata.")

section("4. Karakteristik Data dan Kohort")
heading("4.1 Pembangunan Kohort")
para("Pasien diabetes ditentukan dari diagnosis yang mengandung kata diabetes, dengan prediabetes dan diabetes gestasional dikeluarkan; terdapat 8.555 pasien. Seluruh encounter berkelas inpatient "
     "milik pasien tersebut dikumpulkan, dan stay yang berjarak 24 jam atau kurang digabung menjadi satu episode, sehingga diperoleh 11.633 episode. Label positif diberikan bila ada rawat inap baru "
     "dalam 30 hari setelah pulang.")
tab([["Pengecualian", "Jumlah episode"], ["Meninggal pada saat pulang", "1.201"], ["Meninggal dalam 30 hari tanpa readmisi", "1.572"],
     ["Masa tindak lanjut terpotong akhir data", "36"], ["Rawat inap sebelum diagnosis diabetes", "1.256"],
     ["Total episode dikeluarkan (kategori saling tumpang tindih)", "2.863"], ["Episode akhir", "8.770"]], [110, 40], "Pengecualian episode")
heading("4.2 Statistik Kohort")
cs = C
tab([["Ukuran", "Nilai"], ["Episode / pasien", f"{n0(cs['episodes'])} / {n0(cs['patients'])}"],
     ["Episode positif / pasien positif", f"{n0(cs['positives'])} ({pct(cs['positive_rate'])}) / {cs['positive_patients']}"],
     ["Episode per pasien (rata-rata, median, maksimum)", f"{cs['episodes_per_patient']['mean']:.2f}; {cs['episodes_per_patient']['50%']:.0f}; {cs['episodes_per_patient']['max']:.0f}".replace(".", ",")],
     ["Usia (rata-rata, median)", f"{cs['age']['mean']:.1f}; {cs['age']['50%']:.1f}".replace(".", ",")],
     ["Lama rawat hari (median, kuartil 3)", f"{cs['los_days']['50%']:.2f}; {cs['los_days']['75%']:.2f}".replace(".", ",")],
     ["Jenis kelamin laki-laki / perempuan", f"{n0(cs['gender']['M'])} / {n0(cs['gender']['F'])}"],
     ["Jumlah fitur", f"{cs['n_features_final']} sebelum one-hot"]], [95, 70], "Ringkasan kohort")
fig("cohort.png", "Distribusi jumlah episode per pasien dan lama rawat", 130)
para("Distribusi sangat miring: median pasien hanya memiliki satu episode, tetapi sebagian kecil pasien memiliki puluhan episode (maksimum 59). Pasien dengan banyak episode inilah yang "
     "menyumbang sebagian besar episode positif; hanya 404 dari 2.812 pasien yang pernah memiliki episode positif.")
heading("4.3 Label menurut Kelompok")
tab([["Kelompok", "Episode", "Laju positif"]] + [[f"Rawat inap sebelumnya: {k}", n0(v["n"]), pct(v["positive_rate"])] for k, v in A["rate_by_prior"].items()] +
    [["Kemoterapi/radioterapi saat rawat: tidak", n0(A["rate_by_chemo"]["0"]["n"]), pct(A["rate_by_chemo"]["0"]["positive_rate"])],
     ["Kemoterapi/radioterapi saat rawat: ya", n0(A["rate_by_chemo"]["1"]["n"]), pct(A["rate_by_chemo"]["1"]["positive_rate"])]],
    [95, 35, 35], "Laju readmisi menurut riwayat rawat inap dan kemoterapi")
para("Laju readmisi naik tajam menurut jumlah rawat inap sebelumnya, dari 4,1% pada episode pertama menjadi 59,9% pada pasien dengan delapan rawat inap atau lebih. Episode dengan kemoterapi/radioterapi "
     "memiliki laju readmisi 65,1%, dibandingkan 6,6% tanpa kemoterapi. Perbedaan sebesar ini menunjukkan bahwa label sangat dipengaruhi oleh jadwal pengobatan yang berulang.")
heading("4.4 Kualitas Data")
para("Alasan masuk (REASONDESCRIPTION) kosong pada 4.328 episode dan diperlakukan sebagai kategori tersendiri. Lama rawat memiliki nilai ekstrem (maksimum lebih dari 21.000 hari) akibat penggabungan stay "
     "pada pasien dengan catatan rawat inap berjangka panjang di simulator; median hanya sekitar 1,08 hari. Nilai ekstrem dipertahankan karena model berbasis pohon tahan terhadap skala, dan keberadaannya dicatat sebagai keterbatasan.")

section("5. Preprocessing dan Fitur")
heading("5.1 Fitur")
para("Seluruh fitur dihitung dari informasi sebelum waktu pulang. Kelompok fitur: (a) demografi dan administrasi (usia, jenis kelamin, ras, etnis, status marital, biaya kesehatan dalam skala logaritma); "
     "(b) karakteristik episode (lama rawat, jumlah encounter digabung, indikator ICU, alasan masuk, deskripsi, hari dan bulan masuk); (c) riwayat rawat inap (jumlah rawat sebelumnya, hari sejak pulang sebelumnya, "
     "jumlah rawat dalam 90 hari, lama sejak diagnosis diabetes); (d) kondisi aktif saat pulang (jumlah dan 60 kondisi tersering); (e) obat aktif saat pulang (jumlah dan 25 obat tersering); "
     "(f) prosedur selama rawat (jumlah dan 25 prosedur tersering); serta (g) riwayat jarak antarrawat inap dan kemoterapi (jarak sebelumnya dan sebelum itu, rata-rata dan simpangan riwayat jarak, rasio jarak, "
     "rangkaian jarak pendek, kemoterapi sekarang, kemoterapi sebelumnya, jumlah kemoterapi terdahulu, total hari rawat terdahulu, dan lama pengamatan pasien).")
heading("5.2 Pembagian Data")
tab([["Split", "Episode", "Positif", "Penggunaan"], ["Latih (60% pasien)", "5.234", "1.555", "Melatih model"],
     ["Validasi (20%)", "1.728", "491", "Memilih ambang dan membandingkan konfigurasi"], ["Uji (20%)", "1.808", "575", "Evaluasi akhir"]],
    [40, 30, 30, 65], "Pembagian per pasien (seed 2026)")
para("Pasien diacak lalu dibagi, sehingga seluruh episode satu pasien berada pada satu split dan tidak ada kebocoran antar pasien. Pembagian per pasien penting karena pasien dengan banyak episode akan "
     "membuat skor terlalu tinggi bila episodenya tersebar di data latih dan uji.")
heading("5.3 Imputasi, Encoding dan Oversampling")
para("LightGBM menerima fitur kategorik secara langsung. Untuk NGBoost dan TabPFN, fitur kategorik di-one-hot encoding dan nilai hilang diisi median yang dipelajari hanya dari data latih. "
     "Random oversampling (ROS) menduplikasi baris positif secara acak pada data latih sampai kedua kelas seimbang, sehingga data latih bertambah dari 5.234 menjadi 7.358 baris. "
     "Data validasi dan uji tidak pernah di-oversample.")

section("6. Algoritma")
heading("6.1 LightGBM")
para("LightGBM (Ke dkk., 2017) adalah gradient boosting pada pohon keputusan dengan pertumbuhan leaf-wise dan histogram. Konfigurasi: 400 pohon, learning rate 0,03, 7 daun, minimum 50 sampel per daun, "
     "colsample 0,5, regularisasi L2 sebesar 10. Konfigurasi dipilih dari empat kandidat pada validasi.")
heading("6.2 NGBoost")
para("NGBoost (Duan dkk., 2020) memakai natural gradient boosting untuk memprediksi distribusi probabilistik. Untuk klasifikasi biner dipakai distribusi Bernoulli dengan 300 estimator dan learning rate 0,03.")
heading("6.3 TabPFN 3.5")
para("TabPFN (Hollmann dkk., 2025) adalah model fondasi untuk data tabular berukuran kecil yang melakukan inferensi in-context tanpa pelatihan ulang per dataset. Versi yang dijalankan adalah TabPFN 3.5 pada "
     "GPU T4 di Google Colab, dengan data latih hasil ROS. Versi ini berbeda dari TabPFN v2 pada eksperimen sebelumnya, sehingga hasilnya diberi label 3.5.")
heading("6.4 Pemilihan Ambang")
para("Ambang keputusan dipilih dengan memaksimalkan F1 pada data validasi dari 181 kandidat antara 0,05 dan 0,95, lalu dipakai tanpa perubahan pada data uji. Dengan cara ini data uji tidak dipakai untuk memilih ambang.")

section("7. Hasil")
heading("7.1 Hasil pada Validasi dan Uji")
names = [("LightGBM", lg), ("NGBoost", ng), ("LightGBM + ROS", lr), ("NGBoost + ROS", nr), ("TabPFN 3.5 + ROS", tp)]
tab([["Model", "Ambang", "Accuracy", "Precision", "Recall", "F1"]] + [[n, f3(v["threshold"]), f4(v["val"]["accuracy"]), f4(v["val"]["precision"]), f4(v["val"]["recall"]), f4(v["val"]["f1"])] for n, v in names],
    [43, 22, 25, 25, 25, 25], "Hasil validasi")
tab([["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]] + [[n, f4(v["test"]["accuracy"]), f4(v["test"]["precision"]), f4(v["test"]["recall"]), f4(v["test"]["f1"]), f4(v["test_auc"])] for n, v in names],
    [43, 24, 24, 24, 24, 26], "Hasil uji (ambang dari validasi)")
para("Kelima konfigurasi menghasilkan skor yang hampir identik. Accuracy uji berada pada kisaran 0,8053 sampai 0,8108 (di atas 0,80), namun pada data tidak seimbang (29,9% positif) "
     "accuracy turut dipengaruhi oleh kelas mayoritas negatif. Selisih F1 uji terbesar antar konfigurasi hanya 0,006 (0,7337 sampai 0,7394), jauh lebih kecil daripada ketidakpastian akibat 575 episode positif "
     "dari hanya sejumlah terbatas pasien. Perbedaan ini tidak boleh ditafsirkan sebagai keunggulan satu model.")
heading("7.2 Pengaruh Oversampling")
para("ROS mengubah F1 uji LightGBM dari 0,7337 menjadi 0,7353 dan NGBoost dari 0,7383 menjadi 0,7389. Perubahan di bawah 0,002 ini tidak bermakna. Karena ambang sudah disetel pada validasi, "
     "penyeimbangan kelas pada data latih hampir tidak menambah informasi. Data uji dibuka dua kali, untuk varian tanpa ROS lalu varian ROS yang direncanakan sebelumnya; tidak ada penyetelan setelah melihat hasil uji.")
heading("7.3 Mengapa Target 0,80 Tidak Tercapai")
vt = A["val_threshold_table"]
tab([["Ambang", "Precision", "Recall", "F1"]] + [[f3(r["threshold"]), f4(r["precision"]), f4(r["recall"]), f4(r["f1"])] for r in vt],
    [35, 35, 35, 35], "Pertukaran precision dan recall pada validasi (LightGBM)")
fig("threshold_curves.png", "Precision, recall dan F1 terhadap ambang pada validasi; garis merah adalah target 0,80", 120)
para(f"Pada validasi, nilai tertinggi dari min(precision, recall) untuk seluruh ambang hanya {f3(A['val_best_min_precision_recall'])}. Ketika precision mencapai 0,80 atau lebih, "
     f"recall maksimum hanya {f3(A['val_recall_when_precision_ge_0.8'])}. Artinya, kedua metrik tidak dapat berada di atas 0,80 pada ambang mana pun untuk model ini, sehingga yang diperlukan adalah "
     "model dengan daya pemisah yang jauh lebih tinggi, bukan penyetelan ambang. ROC-AUC yang konsisten sekitar 0,89 pada semua model menunjukkan bahwa batas tersebut berasal dari informasi pada data.")
fig("roc.png", "Kurva ROC LightGBM pada validasi dan uji", 90)

heading("7.4 Uji Fitur Tambahan pada Validasi")
para("Untuk menguji apakah batas F1 sekitar 0,74 dapat dilewati dengan sinyal klinis yang belum dipakai, ditambahkan 79 fitur sebelum pulang dari tiga sumber: "
     "(a) careplans.csv (status aktif atau selesai pada hari pulang, durasi sejak mulai, 20 jenis rencana aktif dan 10 jenis selesai tersering); "
     "(b) riwayat kunjungan non-inpatient pada encounters.csv (jumlah kunjungan outpatient, ambulatory, emergency, wellness, dan urgentcare dalam 30/90/365 hari, "
     "jarak dari kunjungan terakhir, dan biaya klaim 90 hari); serta (c) observations.csv (1.369.405 baris milik pasien kohort; jumlah observasi selama rawat dan 30 hari, "
     "serta nilai terakhir 30 observasi numerik tersering dalam 90 hari sebelum pulang). Evaluasi dibatasi pada data validasi saja; data uji tidak disentuh.")
tab([["Varian fitur (LightGBM, validasi)", "ROC-AUC", "Precision", "Recall", "F1", "Maks min(P, R)"],
     ["Baseline (146 fitur laporan ini)", "0,8876", "0,6198", "0,9063", "0,7361", "0,6298"],
     ["+ Careplans (29 fitur)", "0,8876", "0,6223", "0,8961", "0,7346", "0,6289"],
     ["+ Kunjungan non-inpatient (18 fitur)", "0,8879", "0,6220", "0,8982", "0,7350", "0,6325"],
     ["+ Observations lab & vital (32 fitur)", "0,8862", "0,6206", "0,9063", "0,7368", "0,6240"],
     ["+ Semua fitur tambahan (79 fitur)", "0,8846", "0,6192", "0,9043", "0,7351", "0,6231"]],
    [55, 21, 22, 21, 21, 25], "Hasil uji fitur tambahan pada validasi (data uji tidak disentuh)")
para("Tidak ada satu pun kelompok fitur tambahan yang menaikkan ROC-AUC di atas 0,888, F1 di atas 0,737, atau nilai maksimum min(precision, recall) di atas 0,633. "
     "Hasil ini memperkuat kesimpulan bahwa batas kinerja berasal dari struktur label pada simulator Synthea, bukan dari kurangnya tabel fitur.")

section("8. Analisis Model")
heading("8.1 Fitur Paling Berpengaruh")
fig("importance.png", "Dua belas fitur dengan gain tertinggi pada LightGBM", 125)
para("Dua fitur teratas adalah penanda kemoterapi/radioterapi pada rawat inap sekarang, disusul kemoterapi pada rawat sebelumnya, kondisi kanker paru, jarak dari pulang sebelumnya dan jumlah kemoterapi terdahulu. "
     "Model karenanya terutama mengenali pasien yang berada dalam siklus pengobatan kanker yang menyebabkan rawat inap berulang secara teratur dalam simulator.")
heading("8.2 Kinerja per Subkelompok pada Data Uji")
sg = A["subgroups_test"]
tab([["Subkelompok", "Episode", "Positif", "Precision", "Recall", "AUC"]] +
    [[k, n0(v["n"]), n0(v["positives"]), f3(v["precision"]), f3(v["recall"]), f3(v["auc"]) if v["auc"] else "-"] for k, v in sg.items()],
    [50, 22, 22, 25, 22, 22], "Kinerja LightGBM pada subkelompok (ambang validasi)")
para("Hasil per subkelompok memperlihatkan keterbatasan penting. Pada episode dengan kemoterapi, recall 0,992 dan precision 0,654 hanya sedikit di atas laju positif kelompok tersebut (65,5%), dan AUC di dalam kelompok "
     "hanya 0,645: model hampir memprediksi semua episode kemoterapi sebagai positif. Pada episode tanpa kemoterapi, recall hanya 0,044 sehingga 86 dari 90 kasus positif terlewat, walaupun AUC 0,853 menunjukkan "
     "peringkat risiko masih informatif. Skor agregat F1 sekitar 0,73 karena itu terutama berasal dari pola kemoterapi, bukan dari kemampuan membedakan risiko secara merata.")
para("Pada rawat inap pertama pasien, ada 22 kasus positif dari 563 episode. Recall 0,273 dengan precision 1,000 (AUC 0,920) menunjukkan bahwa kasus tersebut sulit ditangkap pada ambang yang dipilih dari data keseluruhan. "
     "Jumlah kasusnya kecil sehingga angka ini hanya deskriptif.")
heading("8.3 Matriks Konfusi")
cm = A["lgbm"]["test_confusion"]
tab([["", "Prediksi negatif", "Prediksi positif"], ["Aktual negatif", n0(cm["tn"]), n0(cm["fp"])], ["Aktual positif", n0(cm["fn"]), n0(cm["tp"])]],
    [45, 45, 45], "Matriks konfusi LightGBM pada data uji")
para("Dari 575 kasus positif, 485 terdeteksi dan 90 terlewat; di sisi lain 262 episode negatif diprediksi positif, yang menjelaskan precision 0,649.")

section("9. Perbandingan dengan Uji Sebelumnya")
tab([["Uji", "Kohort", "F1 terbaik", "Catatan"],
     ["Synthea COVID-19 10K", "828 episode, 291 pasien", "0,6609 (TabPFN v2 + ROS)", "Lima fold per pasien; sangat sedikit pasien positif (34)"],
     ["Synthea 100K, fitur jarak dan alasan masuk", "8.853 episode, 2.817 pasien", "0,6941 (LightGBM)", "Holdout 564 pasien"],
     ["Synthea 100K, laporan ini", "8.770 episode, 2.812 pasien", f"{f4(max(v['test']['f1'] for v in M.values()))} (TabPFN 3.5 + ROS)", "Kohort dibangun ulang; fitur riwayat dan kemoterapi"]],
    [45, 42, 40, 40], "Perbandingan dengan uji Synthea sebelumnya")
para("Kenaikan dari sekitar 0,69 menjadi 0,74 berasal dari penambahan fitur kondisi, obat, prosedur dan riwayat kemoterapi. Namun kohort dibangun ulang dengan split baru, sehingga perbandingan ini bersifat indikatif, "
     "bukan perbandingan terkontrol. Karena pembentukan kohort dan split berbeda, angka tidak seharusnya dibaca sebagai peningkatan murni dari fitur.")

section("10. Keterbatasan")
bullets(["Data sintetis; pola readmisi berasal dari aturan simulator, terutama siklus pengobatan kanker. Hasil tidak dapat digeneralisasi ke data nyata.",
         "Satu pembagian pasien tanpa validasi silang atau interval kepercayaan; selisih antar model terlalu kecil untuk disimpulkan.",
         "Hanya 404 pasien yang memiliki episode positif, dan pasien dengan banyak episode mendominasi jumlah positif sehingga ukuran efektif sampel jauh lebih kecil dari 8.770.",
         "Uji tambahan fitur careplans.csv, kunjungan non-inpatient, dan observations.csv pada validasi tidak menaikkan F1 maupun AUC, sehingga tidak dipakai untuk membuka ulang data uji.",
         "Data uji dibuka dua kali (varian tanpa ROS dan varian ROS); tidak ada penyetelan setelah melihat hasil uji.",
         "TabPFN yang dipakai adalah versi 3.5 yang dijalankan di Google Colab, bukan v2.",
         "Lama rawat memiliki nilai ekstrem akibat penggabungan stay pada data simulasi.",
         "Kohort tidak disaring pada pasien COVID-19; banyak readmisi berasal dari pengobatan kanker."])

section("11. Reproduksi dan Berkas")
tab([["Berkas", "Fungsi"],
     ["scripts/synthea_build_cohort.py", "Membangun kohort dan fitur dari data mentah"],
     ["scripts/synthea_common.py, synthea_explore2.py", "Split pasien, fungsi metrik, fitur riwayat"],
     ["scripts/synthea_final.py, synthea_ros_variants.py", "Evaluasi LightGBM dan NGBoost (tanpa dan dengan ROS)"],
     ["notebooks/06_synthea_tabpfn_colab.ipynb", "Evaluasi TabPFN 3.5 + ROS di Colab GPU"],
     ["scripts/synthea_report_assets.py", "Statistik kohort, kurva dan analisis subkelompok"],
     ["scripts/synthea_val_extra_features.py", "Uji fitur tambahan careplans, non-inpatient, dan observations pada validasi"],
     ["results/synthea-readmission/synthea100k-history-features-test.json", "Hasil validasi dan uji seluruh model"],
     ["results/synthea-readmission/report_assets.json", "Angka pendukung laporan"],
     ["data/processed/synthea100k_cohort.csv", "Kohort hasil olahan"]], [85, 80], "Berkas hasil dan skrip")

section("12. Kesimpulan")
para(f"Pada kohort pasien diabetes di Synthea COVID-19 100K, LightGBM, NGBoost dan TabPFN 3.5 memperoleh accuracy uji sekitar 0,805 sampai 0,811, F1 uji sekitar 0,73 sampai 0,74 "
     "dengan recall sekitar 0,85 dan precision sekitar 0,65. Oversampling tidak menunjukkan keuntungan yang bermakna. Target 0,80 untuk precision, recall dan F1 sekaligus tidak tercapai, "
     "dan analisis ambang pada validasi menunjukkan bahwa precision dan recall tidak dapat sama-sama melewati 0,80 pada ambang mana pun untuk model ini.")
para("Hasil lebih lanjut menunjukkan bahwa skor terutama ditentukan oleh satu pola dalam simulator, yaitu siklus kemoterapi/radioterapi, bukan oleh pembedaan risiko yang merata. "
     "Uji tambahan fitur careplans, kunjungan non-inpatient, dan observations (lab serta tanda vital) pada validasi juga tidak mengubah batas F1 (~0,74). Untuk menguji kemampuan prediksi yang "
     "lebih bermakna, langkah lanjutan yang disarankan adalah menyaring kohort pasien COVID-19 atau definisi target yang lebih spesifik, menggunakan validasi silang per pasien, dan mengevaluasi pada data nyata.")

section("Daftar Pustaka")
for r in ["Duan, T., Anand, A., Ding, D. Y., Thai, K. K., Basu, S., Ng, A., dan Schuler, A. (2020). NGBoost: Natural gradient boosting for probabilistic prediction. Proceedings of the 37th International Conference on Machine Learning, PMLR 119.",
          "Hollmann, N., Müller, S., Purucker, L., dkk. (2025). Accurate predictions on small data with a tabular foundation model. Nature, 637, 319-326.",
          "Ke, G., Meng, Q., Finley, T., dkk. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30.",
          "Strack, B., DeShazo, J. P., Gennings, C., dkk. (2014). Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. BioMed Research International, 2014, 781670.",
          "Walonoski, J., Kramer, M., Nichols, J., dkk. (2018). Synthea: An approach, method, and software mechanism for generating synthetic patients and the synthetic electronic health care record. Journal of the American Medical Informatics Association, 25(3), 230-238. https://doi.org/10.1093/jamia/ocx079",
          "Walonoski, J., Klaus, S., Granger, E., dkk. (2020). Synthea novel coronavirus (COVID-19) model and synthetic data set. Intelligence-Based Medicine, 1, 100007. https://doi.org/10.1016/j.ibmed.2020.100007"]:
    story.append(Paragraph(r, ParagraphStyle("ref", parent=BODY, firstLineIndent=-8 * mm, leftIndent=8 * mm, alignment=TA_LEFT, fontSize=11, leading=15)))

doc = Doc(str(OUT), pagesize=A4, leftMargin=23 * mm, rightMargin=23 * mm, topMargin=22 * mm, bottomMargin=22 * mm,
          title="Laporan Uji Synthea COVID-19 100K", author="Kelompok 1 Data Mining")
doc.multiBuild(story, onFirstPage=footer, onLaterPages=footer)
print(OUT)
