import json
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

o = json.load(open("results/synthea-readmission/synthea100k-history-features-test.json"))
ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=17, spaceAfter=8)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=10, spaceAfter=4)
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14)
f = lambda x: f"{x:.4f}".replace(".", ",")

def table(rows, widths):
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2d3e63")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), .4, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9), ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f4f8")])]))
    return t

S = []
S.append(Paragraph("Laporan Uji Prediksi Rawat Inap Ulang Pasien Diabetes pada Synthea COVID-19 100K", H1))
S.append(Paragraph("Model: LightGBM, NGBoost, dan TabPFN 3.5, masing-masing tanpa dan dengan random oversampling (ROS). Tanggal: 24 November 2026.", B))

S.append(Paragraph("1. Ringkasan", H2))
S.append(Paragraph("Hasil uji menunjukkan F1 sekitar 0,74 untuk ketiga model, naik dari sekitar 0,69 pada uji sebelumnya. "
    "Recall sudah di atas 0,80, tetapi precision tertahan di sekitar 0,65. Target 0,80 untuk semua metrik <b>belum tercapai</b> "
    "pada dataset publik ini dengan evaluasi yang valid.", B))

S.append(Paragraph("2. Data dan kohort", H2))
sp = o["split"]
S.append(Paragraph("Sumber: Synthea COVID-19 100K (CSV), dataset sintetis publik. Unit analisis adalah episode rawat inap pasien diabetes (stay yang berdekatan "
    "dalam 24 jam digabung). Label positif: ada rawat inap baru dalam 30 hari setelah pulang. Episode dikeluarkan bila pasien meninggal saat pulang atau "
    "dalam 30 hari tanpa readmisi, bila masa tindak lanjut terpotong, atau bila diabetes belum terdiagnosis. Hasilnya 8.770 episode dari 2.812 pasien "
    "dengan 2.621 episode positif dari 404 pasien.", B))
S.append(Spacer(1, 6))
S.append(table([["Split", "Episode", "Positif"]] + [[k, str(sp[k][0]), str(sp[k][1])] for k in ("train", "val", "test")], [4 * cm, 4 * cm, 4 * cm]))
S.append(Paragraph("Pemisahan dilakukan per pasien (60/20/20, seed 2026), sehingga tidak ada pasien yang muncul di dua split.", B))

S.append(Paragraph("3. Fitur", H2))
S.append(Paragraph("Semua fitur diketahui sebelum pasien pulang: usia, jenis kelamin, ras, lama rawat, alasan masuk, jumlah rawat inap sebelumnya, jarak dari pulang sebelumnya, "
    "riwayat jarak antarrawat inap (rata-rata, simpangan, rasio, rangkaian jarak pendek), kondisi aktif, obat aktif, prosedur selama rawat (termasuk kemoterapi), "
    "dan riwayat kemoterapi sebelumnya.", B))

S.append(Paragraph("4. Hasil pada data uji", H2))
rows = [["Model", "Precision", "Recall", "F1", "ROC-AUC", "Ambang"]]
for k, v in o["models"].items():
    t = v["test"]
    rows.append([k, f(t["precision"]), f(t["recall"]), f(t["f1"]), f(v["test_auc"]), f(v["threshold"])])
S.append(table(rows, [4.2 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.4 * cm]))
S.append(Spacer(1, 6))
S.append(Paragraph("Ambang dipilih untuk memaksimalkan F1 pada data validasi. Data uji dibuka satu kali. Hasil validasi: " +
    "; ".join(f"{k} F1 {f(v['val']['f1'])}" for k, v in o["models"].items()) + ".", B))

S.append(Paragraph("ROS diterapkan hanya pada data latih (kelas positif diduplikasi acak hingga seimbang, 5.234 menjadi 7.358 baris). Data validasi dan uji tidak diubah. LightGBM dan NGBoost diuji tanpa dan dengan ROS; TabPFN hanya dengan ROS. Selisih F1 akibat ROS di bawah 0,002.", B))
S.append(Paragraph("5. Interpretasi", H2))
S.append(Paragraph("Ketiga model memberi ROC-AUC hampir sama (0,886 sampai 0,888), sehingga batas atas tampaknya ditentukan oleh informasi pada data, bukan pemilihan model. "
    "Fitur paling berpengaruh adalah kemoterapi/radioterapi, kondisi kanker paru, jarak dari pulang sebelumnya, dan lama sejak diagnosis diabetes. "
    "Menaikkan recall menurunkan precision; keduanya sulit melewati 0,80 bersamaan tanpa kebocoran data.", B))

S.append(Paragraph("6. Keterbatasan", H2))
for t in ["Data sintetis; hasil tidak dapat disamakan dengan data klinis nyata.",
          "Kohort dibangun ulang dari data mentah, sehingga angkanya mirip tetapi tidak identik dengan uji 100K sebelumnya (ukuran uji berbeda, split baru).",
          "TabPFN yang dipakai versi 3.5 (bukan v2), dijalankan di Google Colab GPU T4; split dan fitur sama dengan model lain.",
          "Evaluasi pada episode pertama tiap pasien tidak diulang pada uji ini.",
          "Data uji dibuka dua kali (varian tanpa ROS, lalu varian ROS yang sudah direncanakan sebelumnya); tidak ada penyetelan setelah melihat hasil uji.",
          "Satu split tetap, tanpa interval kepercayaan; selisih F1 antar model dan varian (0,734 sampai 0,739) terlalu kecil untuk dinyatakan berbeda."]:
    S.append(Paragraph("• " + t, B))

S.append(Paragraph("7. Berkas", H2))
S.append(Paragraph("Hasil: results/synthea-readmission/synthea100k-history-features-test.json. Skrip: scripts/synthea_build_cohort.py, scripts/synthea_final.py, "
    "notebooks/06_synthea_tabpfn_colab.ipynb. Sumber data: https://synthetichealth.github.io/downloads.html", B))

out = Path("output/pdf/laporan-uji-synthea-covid19-100k-fitur-riwayat.pdf")
out.parent.mkdir(parents=True, exist_ok=True)
SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm).build(S)
print(out)

