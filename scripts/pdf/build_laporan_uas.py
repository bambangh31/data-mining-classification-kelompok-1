"""Bangun Laporan UAS lengkap Data Mining Kelompok 1 (Week 10-13 + Optimasi Lanjutan LightGBM & NGBoost)."""
from pathlib import Path
import hashlib
import shutil
from reportlab.platypus import KeepTogether
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER
from reportlab.platypus.tableofcontents import TableOfContents, drawPageNumbers
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon
from reportlab.graphics import renderSVG
from week13_details import add_details
from week13_lgbm_ngboost_extension import add_lgbm_ngboost_sections

style_source = Path(__file__).with_name("build_week10.py").read_text(encoding="utf-8")
exec(compile(style_source.split("story = []")[0], "<shared-pdf-styles>", "exec"))

OUT = ROOT / "output/pdf/laporan-uas-data-mining-kelompok-1.pdf"
LAPORAN_COPY = ROOT / "docs/laporan/laporan-uas-data-mining-kelompok-1.pdf"
DEST = ROOT / "docs/laporan"
DEST.mkdir(parents=True, exist_ok=True)
LAPORAN_COPY.parent.mkdir(parents=True, exist_ok=True)
pdfmetrics.registerFont(TTFont('TimesBody', 'C:/Windows/Fonts/times.ttf'))
pdfmetrics.registerFont(TTFont('TimesBody-Bold', 'C:/Windows/Fonts/timesbd.ttf'))
pdfmetrics.registerFontFamily('TimesBody', normal='TimesBody', bold='TimesBody-Bold')
for name in ('BodyID', 'SmallID', 'TitleID', 'HeadingID'):
    styles[name].fontName = 'TimesBody-Bold' if name in ('TitleID', 'HeadingID') else 'TimesBody'
styles['BodyID'].fontSize = 12
styles['BodyID'].leading = 18
styles['BodyID'].alignment = TA_JUSTIFY
styles['BodyID'].firstLineIndent = 10*mm
styles['BodyID'].allowWidows = 0
styles['BodyID'].allowOrphans = 0
styles['SmallID'].fontSize = 10
styles['SmallID'].leading = 13
styles['TitleID'].fontSize = 16
styles['TitleID'].leading = 21
styles['TitleID'].spaceAfter = 12
styles['TitleID'].keepWithNext = True
styles['HeadingID'].fontSize = 13
styles['HeadingID'].leading = 17
styles['HeadingID'].keepWithNext = True


def table(rows, widths, small=False):
    body = ParagraphStyle('ReportCell', parent=styles['SmallID'], fontSize=9.5, leading=12,
                          alignment=TA_LEFT, firstLineIndent=0, spaceAfter=0)
    head = ParagraphStyle('ReportCellHead', parent=body, fontName='TimesBody-Bold')
    data = [[Paragraph(escape(str(v)).replace('\n', '<br/>'), head if i == 0 else body)
             for v in row] for i, row in enumerate(rows)]
    result = Table(data, colWidths=[v*mm for v in widths], repeatRows=1, hAlign='LEFT', spaceAfter=10)
    result.setStyle(TableStyle([
        ('GRID', (0, 0), (-1, -1), .4, colors.HexColor('#b9b9b9')),
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8e8e8')),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 6), ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    return result


class ReportDoc(SimpleDocTemplate):
    front_pages = 1

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name in ('TitleID', 'HeadingID'):
            title = flowable.getPlainText()
            if title == 'Ringkasan laporan UAS':
                self.front_pages = self.page - 1
            key = 'section-' + hashlib.sha256(title.encode()).hexdigest()[:12]
            self.canv.bookmarkPage(key)
            level = 0 if flowable.style.name == 'TitleID' else 1
            self.notify('TOCEntry', (level, title, self.page - self.front_pages, key))


class ReportTOC(TableOfContents):
    """Compact hierarchy with continuous dot leaders in each entry's font."""

    def wrap(self, availWidth, availHeight):
        entries = self._lastEntries or [(0, 'Daftar isi', 0, None)]
        rows = []
        for index, (level, text, number, key) in enumerate(entries):
            style = self.getLevelStyle(level)
            callback = f'reportTOCEntry{index}'

            def draw_end(canvas, kind, label, style=style, number=number, key=key):
                drawPageNumbers(canvas, style, [(number, key)], availWidth, availHeight, dot='.')

            self.canv.setNamedCB(callback, draw_end)
            text = escape(text)
            if key:
                text = f'<a href="#{key}">{text}</a>'
            if style.spaceBefore:
                rows.append([Spacer(1, style.spaceBefore)])
            rows.append([Paragraph(f'{text}<onDraw name="{callback}"/>', style)])
        self._table = Table(rows, colWidths=[availWidth], style=TableStyle([
            ('LEFTPADDING', (0, 0), (-1, -1), 0),
            ('RIGHTPADDING', (0, 0), (-1, -1), 0),
            ('TOPPADDING', (0, 0), (-1, -1), 0),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
        ]))
        self.width, self.height = self._table.wrapOn(self.canv, availWidth, availHeight)
        return self.width, self.height


def report_footer(canvas, doc, page_number):
    canvas.saveState()
    canvas.setFont('TimesBody', 10)
    romans = ('i', 'ii', 'iii', 'iv', 'v', 'vi')
    label = romans[page_number-1] if page_number <= doc.front_pages else str(page_number-doc.front_pages)
    canvas.drawCentredString(A4[0]/2, 13*mm, label)
    canvas.restoreState()


def flow_diagram():
    drawing = Drawing(464, 420)
    boxes = [
        ('Data asli', '101.766 kunjungan, 50 kolom, 71.518 pasien'),
        ('Cleaning dan cohort', '1.652 kunjungan meninggal dikeluarkan; tersisa 100.114'),
        ('Split berbasis pasien, seed 42', 'Train 70.071 | Validasi 15.065 | Test 14.978; overlap pasien 0'),
        ('Transformasi dipelajari pada train asli', 'Imputasi, one-hot 1.222 fitur, SVD 32, scaling'),
        ('Pelatihan dan pemilihan', 'Awal: baseline, NGBoost, Rotation Forest | Revisi: NGBoost dan ROS'),
    ]
    for i, (title, detail) in enumerate(boxes):
        y = 365 - i*66
        drawing.add(Rect(10, y, 444, 48, rx=5, ry=5, fillColor=colors.HexColor('#f0f2f5'), strokeColor=colors.HexColor('#666666')))
        drawing.add(String(232, y+29, title, fontName='TimesBody-Bold', fontSize=12, textAnchor='middle'))
        drawing.add(String(232, y+12, detail, fontName='TimesBody', fontSize=10, textAnchor='middle'))
        if i < 4:
            drawing.add(Line(232, y, 232, y-13, strokeColor=colors.black))
            drawing.add(Polygon([228,y-12,236,y-12,232,y-18], fillColor=colors.black))
    for x, title, detail in [(10,'Evaluasi awal Week 12','Ambang dari validasi, lalu test historis'),
                             (244,'Evaluasi revisi Week 13','ROS train saja; skor pada validasi')]:
        drawing.add(Line(232,101,x+105,78,strokeColor=colors.black))
        drawing.add(Rect(x, 19, 210, 59, rx=5, ry=5, fillColor=colors.HexColor('#fafafa'), strokeColor=colors.HexColor('#666666')))
        drawing.add(String(x+105, 54, title, fontName='TimesBody-Bold', fontSize=11, textAnchor='middle'))
        drawing.add(String(x+105, 35, detail, fontName='TimesBody', fontSize=10, textAnchor='middle'))
    renderSVG.drawToFile(drawing, str(DEST/'alur-penelitian.svg'))
    return drawing


def read_csv(relative):
    with (ROOT / relative).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def dec(value):
    return f"{float(value):.4f}".replace(".", ",")


def count(value):
    return f"{int(value):,}".replace(",", ".")


toc = ReportTOC()
toc.levelStyles = [
    ParagraphStyle('ReportTOCChapter', fontName='TimesBody-Bold', fontSize=11, leading=13,
                   leftIndent=0, firstLineIndent=0, spaceBefore=4),
    ParagraphStyle('ReportTOCSection', fontName='TimesBody', fontSize=11, leading=13,
                   leftIndent=6*mm, firstLineIndent=0, spaceBefore=0),
]
styles.add(ParagraphStyle('TOCTitle', parent=styles['TitleID'], alignment=TA_CENTER,
                          fontSize=14, leading=18, spaceAfter=14))
story = [p('DAFTAR ISI', 'TOCTitle'), toc]
markdown = ["# Laporan UAS Data Mining", "", "Klasifikasi rawat inap ulang pasien diabetes (LightGBM & NGBoost)", "",
    "Kelompok 1 | Data Mining | Pembaruan 7 Desember 2026", "",
    "| Anggota | NRP |", "|---|---|",
    "| Bambang Herlambang | 5803024019 |", "| Benedictus Erlangga | 5803024011 |",
    "| Robertus Geraldyn Alexandro Gabeler | 5803024025 |", ""]


chapter_index = 0
subsection_index = 0
current_section = None


def section(title):
    global chapter_index, subsection_index, current_section
    if current_section is not None:
        add_details(current_section, globals())
    current_section = title
    subsection_index = 0
    original = title
    if not title.startswith('Ringkasan'):
        chapter_index += 1
        title = f'{chapter_index}. {title}'
    page(title)
    markdown.extend(["## " + title, ""])


def paragraph(text, small=False):
    story.append(p(text, "SmallID" if small else "BodyID"))
    markdown.extend([text, ""])


def heading(text):
    global subsection_index
    subsection_index += 1
    text = f'{chapter_index}.{subsection_index} {text}'
    story.append(p(text, "HeadingID"))
    markdown.extend(["### " + text, ""])


table_titles = [
    'Tujuan dan kriteria keberhasilan', 'Risiko dan keputusan penanganan',
    'Karakteristik dataset', 'Contoh aktual sebelum cleaning', 'Kode status meninggal',
    'Pembagian kunjungan dan pasien', 'Konfigurasi model awal', 'Validasi masukan dan pencegahan kebocoran',
    'Definisi metrik evaluasi', 'Hasil validation awal pada ambang 0,5',
    'Hasil test awal pada ambang dari validation', 'Recall test menurut riwayat rawat inap',
    'Hasil validation revisi pada ambang 0,5', 'Hasil validation revisi setelah memilih ambang',
    'Jawaban rumusan masalah', 'Pembagian tanggung jawab kelompok', 'Status keluaran tugas',
    'Bukti pemeriksaan', 'Berkas implementasi', 'Perintah reproduksi',
]
table_index = 0
original_table_index = 0
styles.add(ParagraphStyle('CaptionID', parent=styles['SmallID'], keepWithNext=True, spaceBefore=5, spaceAfter=6))


def tab(rows, widths, small=True, title=None):
    global table_index, original_table_index
    if title is None:
        title = table_titles[original_table_index]
        original_table_index += 1
    caption = f'Tabel {table_index+1}. {title}'
    table_index += 1
    story.append(p(caption,'CaptionID'))
    markdown.extend([caption, ''])
    story.append(table(rows, widths, small=small))
    markdown.append("| " + " | ".join(rows[0]) + " |")
    markdown.append("|" + "---|" * len(rows[0]))
    markdown.extend("| " + " | ".join(str(v).replace("\n", " ").replace("|", "/") for v in row) + " |" for row in rows[1:])
    markdown.append("")


def figure(relative, caption, ratio):
    story.append(KeepTogether([Image(str(ROOT / relative), width=164*mm, height=164*mm/ratio),
                              p(caption, "SmallID")]))
    markdown.extend([f"![{caption}](../../{relative})", ""])


meta = json.loads((ROOT / "results/preprocessing/preprocessing_summary.json").read_text(encoding="utf-8"))
old_validation = read_csv("results/week-11/validation_metrics.csv")
test = [r for r in read_csv("results/week-12/test/metrics.csv") if r["policy"] == "locked"]
revision = read_csv("results/revisi-dosen/validation_metrics.csv")
tuned = [r for r in read_csv("results/revisi-dosen/validation_threshold_metrics.csv") if r["policy"] == "selected_on_validation"]
labels = {"Dummy_prior": "Baseline prior", "NGBoost": "NGBoost", "NGBoost_ROS": "NGBoost + ROS", "Rotation_Forest": "Rotation Forest"}

section("Ringkasan laporan UAS")
paragraph("Laporan UAS ini menyatukan seluruh rangkaian pekerjaan Kelompok 1 mulai dari Week 10 sampai Week 13 (dataset, kamus kode lengkap, BOD, preprocessing berbasis pasien, evaluasi awal NGBoost/Rotation Forest, serta revisi oversampling dosen) hingga eksperimen optimasi lanjutan khusus LightGBM dan NGBoost (seleksi fitur bertahap, rekayasa fitur klinis kausal, penghapusan kompresi SVD32, dan optimasi kohort risiko tinggi number_inpatient >= 2).")
paragraph("Pada uji historis Week 12, NGBoost memperoleh AP 0,2068 dan F1 0,2606. Pada percobaan revisi ROS di validation, F1 NGBoost biasa dan NGBoost + ROS hampir sama (0,2540 vs 0,2534). Pada eksperimen lanjutan LightGBM dan NGBoost di split pasien yang sama (14.978 uji), LightGBM mencapai Test Accuracy 80,85% (kebijakan HighAcc_80pct), Test F1 keseluruhan 30,93% (ambang sub-grup, +10,21 poin di atas Dummy 20,72%), dan NGBoost Direct Depth 5 melonjak ke Test F1 30,46% (ROC-AUC 0,6914). Pada kohort risiko tinggi number_inpatient >= 2 (n_test = 2.206; Dummy 37,01%), model utama terpilih pra-uji V4_TwoStage_Weighted mencapai Test F1 41,17%, dan puncak uji eksploratif Blend_LGB_NGB v3 mencapai 41,29% (+4,28 poin di atas Dummy; ROC-AUC keseluruhan 0,6956). Pada uji batas atas 78 hingga 133 fitur kausal (Batch-4 dan Batch-5) dengan Super-Ensemble lintas 6 model, performa meningkat lebih lanjut hingga ROC-AUC menembus 0,7028, PR-AUC 0,2680, Brier Score 0,0950, W-F1 81,47% (Accuracy 79,62%), F1 kelas < 30 sebesar 31,93% (+11,21 poin di atas Dummy), serta kohort >= 2 mencapai F1 41,93% dan ROC-AUC 0,6526 (LGB_TwoStage_Batch5).")
section("Pendahuluan")
heading("Latar belakang")
paragraph("Sasaran proyek adalah mengenali kunjungan pasien diabetes yang tercatat diikuti rawat inap ulang dalam kurang dari 30 hari. Unit observasi adalah kunjungan, bukan satu pasien. Proyek ini mempelajari klasifikasi readmission, bukan diagnosis diabetes dan bukan hubungan sebab akibat.")
paragraph("Ketidakseimbangan target membuat akurasi tinggi dapat dicapai hanya dengan memilih kelas mayoritas. Di sisi lain, satu pasien dapat muncul beberapa kali sehingga pengacakan kunjungan tanpa memperhatikan pasien berisiko menempatkan riwayat pasien yang sama pada train dan test. Penelitian ini menempatkan pemisahan pasien dan pembacaan metrik positif sebagai dasar evaluasi.")
heading("Rumusan masalah")
paragraph("RQ1: Bagaimana karakteristik dataset, makna kode administrasi, missing value, dan pengulangan pasien memengaruhi keputusan preprocessing dan pembagian data?")
paragraph("RQ2: Bagaimana perbandingan NGBoost dan Rotation Forest pada representasi dan split pasien yang sama, menurut AP, precision, recall, F1, serta kualitas probabilitas?")
paragraph("RQ3: Apakah penambahan random oversampling pada NGBoost masih memperlihatkan keuntungan setelah ambang kedua model dipilih dengan aturan F1 maksimum yang sama pada validation?")
heading("Tujuan dan batasan")
paragraph("Tujuan laporan adalah menyediakan alur yang dapat diperiksa dari sumber data sampai evaluasi, membandingkan dua konfigurasi klasifikasi, dan menjawab revisi dosen dengan bukti eksperimen. Pembahasan terbatas pada target biner <30, satu pembagian pasien, informasi saat keluar rumah sakit, serta data historis AS. Tidak dilakukan penerapan pada layanan rumah sakit atau pengujian efektivitas intervensi.")
paragraph("Revisi yang sudah dilaksanakan meliputi kamus kode yang lebih lengkap, percobaan NGBoost + ROS, dan penjelasan penggunaan seluruh kumpulan train. Revisi tersebut tetap merupakan bagian laporan Week 13; bukan keluaran Week 14.")

section("Business objective dan tujuan data mining")
paragraph("Bagian BOD menghubungkan masalah pemantauan readmission dengan sasaran teknis klasifikasi. Calon pembaca hasil adalah pihak akademik yang mempelajari pemilahan risiko kunjungan. Pengelola layanan dapat menjadi pemangku kepentingan konseptual, tetapi laporan ini belum menetapkan kebijakan klinis, biaya kesalahan, atau target operasional rumah sakit.")
heading("Tujuan dan kriteria keberhasilan")
tab([["Komponen", "Rumusan"],
     ["Pertanyaan", "Apakah kunjungan pasien akan diikuti rawat inap ulang tercatat kurang dari 30 hari?"],
     ["Tujuan", "Membandingkan dua algoritma dengan target, split pasien, dan preprocessing yang sama."],
     ["Waktu prediksi", "Saat pasien keluar rumah sakit; informasi selama kunjungan dapat dipakai."],
     ["Manfaat akademik", "Memahami pola readmission dan hubungan precision, recall, threshold serta imbalance."],
     ["Kriteria awal", "Pipeline tanpa overlap pasien dan AP model di atas baseline pada validation."],
], [35, 129])
paragraph("Kriteria keberhasilan dibatasi pada bukti akademik yang dapat diperiksa: tidak ada overlap pasien, proses dapat diulang, hasil dibedakan menurut set evaluasi, dan model nontrivial memiliki AP validation di atas baseline. Tidak ditetapkan target penurunan readmission, penghematan biaya, atau manfaat klinis karena data eksperimen belum mengukur hasil tersebut.")
heading("Situasi, risiko, dan penanganan")
tab([["Risiko atau kendala", "Keputusan penanganan"],
     ["Kelas positif sedikit", "Periksa AP, precision, recall dan F1; bandingkan dengan prior. ROS hanya untuk train."],
     ["Pasien muncul berulang", "GroupShuffleSplit berdasarkan patient_nbr; overlap pasien antarset harus nol."],
     ["Missing dan kategori nominal", "Seleksi/imputasi dipelajari di train; kode administrasi tidak diperlakukan sebagai besaran."],
     ["Dimensi one-hot besar", "Adapter SVD 32 komponen bersama; hasil dibatasi pada representasi ini."],
     ["Pemilihan model dari test", "Gunakan validasi untuk model/ambang; protokol awal dicatat sebelum evaluasi uji."],
     ["Perubahan tahap eksperimen", "Pisahkan model awal dan revisi; jangan memberi skor test lama kepada model revisi."],
], [49,115])
paragraph("Sumber daya yang dibuktikan adalah dataset lokal, implementasi Python, library yang dipin versinya, repository Git, serta laporan agregat. Spesifikasi perangkat keras, biaya komputasi dan durasi kerja tiap anggota tidak dilaporkan karena belum dicatat secara konsisten.")

section("Dataset dan karakteristik data")
paragraph("Dataset Diabetes 130-US Hospitals for Years 1999-2008 berasal dari UCI, DOI 10.24432/C5230J, dengan lisensi CC BY 4.0. Data mencakup 130 rumah sakit dan jaringan layanan di Amerika Serikat pada 1999-2008. CSV memuat 101.766 kunjungan, 71.518 pasien, dan 50 kolom: 47 calon fitur, dua ID, serta satu target.")
tab([["Kelompok", "Karakteristik"],
     ["Delapan numerik", "Lama rawat 1-14 hari dan tujuh hitungan layanan/diagnosis. Kode administrasi dan diagnosis tetap kategorikal."],
     ["Demografi", "Kelompok usia interval 10 tahun, gender, ras, dan kelompok berat dalam pound."],
     ["Missing", "Tanda ? atau kosong; weight 96,858%, medical_specialty 49,082%, payer_code 39,557%. None pada lab berarti tes tidak dilakukan."],
     ["Target asli", "NO: 54.864; >30: 35.545; <30: 11.357 (11,160%). Target biner <30 = 1, lainnya = 0."],
     ["Pengulangan", "30.248 kunjungan di luar kunjungan pertama pasien. Tidak ada duplikasi baris persis atau ID kunjungan."],
], [34, 130])
heading("Contoh data aktual")
preview = read_csv('results/dataset/data_preview.csv')
tab([["Usia", "Gender", "Hari", "Obat", "Rawat inap terdahulu", "HbA1c", "Target"]] + [
    [r['age'],r['gender'],r['time_in_hospital'],r['num_medications'],r['number_inpatient'],r['A1Cresult'],r['readmitted']]
    for r in preview[:4]], [25,24,17,17,35,24,22])
paragraph("Empat baris tersebut diambil dari data asli sebelum cleaning. ID pasien dan kunjungan tidak ditampilkan. number_inpatient menghitung rawat inap pada tahun sebelum kunjungan, bukan jumlah rawat pada masa depan.", True)
figure('results/dataset/dataset_overview.png', 'Gambar 1. Distribusi target dan missing pada data asli', 11/4.4)
paragraph("Missing pada grafik dihitung dari ? atau kosong. Selain weight, missing medical_specialty dan payer_code cukup besar, tetapi keputusan drop tetap dihitung dari train. None pada tes laboratorium tidak dimasukkan sebagai missing. Persentase label positif setelah cohort dan per split dapat berbeda dari prevalensi data asli.")
heading("Arti kode meninggal dan kategori lain")
tab([["Kode discharge", "Arti", "Jumlah"], ["11", "Expired atau meninggal", "1.642"],
     ["19", "Meninggal di rumah; Medicaid/hospice", "8"],
     ["20", "Meninggal di fasilitas medis; Medicaid/hospice", "2"],
     ["21", "Meninggal, tempat tidak diketahui; Medicaid/hospice", "0"]], [30, 109, 25])
paragraph("Kode ini hanya berlaku pada discharge_disposition_id. Kode 20 pada admission_source_id berarti Not Mapped. Hospice 13/14 tidak otomatis menunjukkan meninggal. Status obat No/Steady/Up/Down berarti tidak diresepkan/dosis tetap/naik/turun; change Ch/No menunjukkan perubahan terapi. HbA1c dan glukosa memiliki kategori hasil serta None untuk tes tidak dilakukan. Rincian seluruh kode dan frekuensinya dipisahkan pada docs/week-10/kode-kategori.md serta lampiran PDF Week 10.", True)

section("Rancangan metode dan algoritma")
paragraph("Penelitian memakai supervised binary classification. Dua algoritma dengan mekanisme berbeda dipilih untuk perbandingan awal, lalu dilakukan ablation sederhana penambahan ROS pada NGBoost. Semua tahap yang mempelajari statistik fitur menggunakan train saja. Alur berikut membedakan jalur uji awal dari jalur validasi revisi.")
story.append(KeepTogether([flow_diagram(),p("Gambar 2. Alur penelitian dan pemisahan evaluasi awal dari evaluasi revisi", 'SmallID')]))
markdown.extend(['Gambar 2. Alur penelitian dan pemisahan evaluasi awal dari evaluasi revisi', ''])
markdown.extend(['![Alur penelitian](alur-penelitian.svg)', ''])
heading("NGBoost")
paragraph("NGBoost membangun prediksi probabilistik melalui natural gradient boosting (Duan dkk., 2020). Implementasi tugas memakai NGBClassifier dengan distribusi Bernoulli untuk label 0/1 dan decision tree sebagai base learner. Probabilitas kelas 1 dipakai untuk ranking dan evaluasi; label prediksi diperoleh dengan menerapkan ambang keputusan. Model probabilistik tidak otomatis berarti probabilitasnya telah terkalibrasi pada data evaluasi.")
heading("Rotation Forest dan baseline")
paragraph("Rotation Forest membentuk ensemble dengan rotasi fitur melalui PCA pada kelompok fitur (Rodriguez, Kuncheva dan Alonso, 2006). Dalam proyek ini, Rotation Forest menerima representasi SVD yang sama dengan NGBoost. Baseline DummyClassifier strategy prior menghasilkan probabilitas konstan sesuai prevalensi train dan memprediksi kelas mayoritas pada ambang 0,5. Baseline menguji apakah model memberi nilai tambah terhadap prediktor sederhana.")
paragraph("Pemakaian SVD bersama mengendalikan representasi masukan, tetapi dapat memengaruhi performa kedua algoritma. Belum ada pengujian tanpa SVD. Jumlah estimator kedua model juga berbeda, sehingga hasil tidak diklaim sebagai perbandingan hasil tuning dengan anggaran komputasi setara.")

section("Implementasi preprocessing dan pembagian data")
paragraph("CSV dibaca sebagai string agar None pada lab tidak berubah menjadi missing. Cleaning mencakup normalisasi spasi dan ?, validasi ID/target/numerik, serta perubahan kode administrasi tidak diketahui dan gender invalid menjadi missing. Kunjungan meninggal dikeluarkan sebagai keputusan cohort untuk prediksi setelah keluar hidup; kunjungan terdahulu pasien tetap dipertahankan. Tersisa 100.114 kunjungan.")
tab([["Set", "Kunjungan", "Pasien", "Kelas 0", "Kelas 1"]] + [
    [name, count(info["rows"]), count(info["patients"]), count(info["class_counts"]["0"]), count(info["class_counts"]["1"])]
    for name, info in meta["splits"].items()], [32, 33, 33, 33, 33])
paragraph("Pembagian GroupShuffleSplit seed 42 memakai sekitar 70/15/15 persen pasien. Tidak ada pasien antarset yang tumpang tindih. Seluruh 70.071 kunjungan train menjadi kumpulan pelatihan; validation untuk pemilihan dan test untuk evaluasi sesudah protokol ditetapkan. NGBoost memakai minibatch_frac 0,75 sehingga setiap iterasi mengambil sampel acak 75% dari kumpulan train, tanpa membuang subset secara permanen.")
paragraph("Keputusan berbasis statistik dipelajari pada train: weight dikeluarkan karena missing lebih dari 50%; acetohexamide, examide dan citoglipton konstan. Tersisa 43 kolom fitur. Numerik diimputasi median dan diskalakan; kategori diimputasi dan di-one-hot, menghasilkan 1.222 fitur. Adapter bersama TruncatedSVD 32 komponen dan StandardScaler juga di-fit pada train saja.")
tab([["Model", "Konfigurasi"],
     ["NGBoost", "Bernoulli; 150 estimator; learning rate 0,03; minibatch 0,75; base tree depth 3; min leaf 20; seed 42."],
     ["Rotation Forest", "20 estimator; min/max group 3; remove proportion 0,5; n_jobs 2; seed 42."],
     ["Baseline prior", "DummyClassifier strategy prior; probabilitas mengikuti prevalensi train asli."],
], [35, 129])
paragraph("AP adalah metrik ranking utama, didampingi precision, recall, F1, ROC-AUC, balanced accuracy dan confusion matrix. Brier score dan log loss lebih kecil lebih baik. AP berbeda dari integrasi trapezoid PR-AUC.", True)
heading("Aturan validasi masukan dan pencegahan kebocoran")
tab([["Bagian", "Pelaksanaan"],
     ["Validasi baris", "Target hanya NO/>30/<30; ID tidak kosong; konflik encounter_id menghentikan proses."],
     ["Validasi numerik", "Hitungan harus bilangan bulat nonnegatif; time_in_hospital dalam 1-14 hari."],
     ["Penggunaan ID", "patient_nbr untuk split; encounter_id untuk audit; keduanya tidak masuk prediktor."],
     ["Fit transformer", "Seleksi kolom, median, encoder, scaling dan SVD dipelajari di train asli."],
     ["Kategori baru", "Encoder menangani kategori yang tidak dikenal tanpa fit ulang pada validasi/test."],
     ["Oversampling", "Diterapkan setelah transformasi train; tidak menyeimbangkan validasi/test."],
], [40,124])
paragraph("Data uji memuat pasien yang tidak berada di train atau validation. Namun, split ini tidak menjamin urutan waktu, pemisahan rumah sakit, atau independensi setiap kunjungan dalam pasien yang sama. Hasil menilai pasien berbeda pada cohort yang ditentukan, bukan prediksi tahun mendatang.")

section("Implementasi mining dan rancangan evaluasi")
paragraph("Modul src/mining.py membaca train dan validation untuk eksperimen awal. Adapter dan model disimpan lokal pada models_paper; hasil agregat memuat parameter, versi library, metrik serta prediksi validasi. Tidak ada fit menggunakan test pada tahap tersebut. Parameter model awal ditentukan sebelum melihat skor validasi dan belum merupakan hasil pencarian hiperparameter.")
paragraph("Modul src/week12.py memisahkan freeze dan evaluate. Tahap freeze memilih ambang F1 pada validasi, mempertahankan baseline 0,5, memilih model utama dari AP validasi, serta mencatat hash input dan model. Tahap evaluate memeriksa kesesuaian artefak sebelum memprediksi test. Protokol awal tersimpan pada results/week-12/protocol.json.")
tab([["Ukuran", "Definisi atau kegunaan"],
     ["Precision", "TP/(TP+FP): proporsi prediksi positif yang benar."],
     ["Recall", "TP/(TP+FN): proporsi kasus positif yang berhasil ditemukan."],
     ["F1 positif", "2 x precision x recall / (precision+recall); kompromi keduanya."],
     ["Average precision", "Ringkasan precision dengan bobot peningkatan recall; tidak memerlukan satu threshold."],
     ["ROC-AUC", "Ranking positif terhadap negatif pada rentang ambang."],
     ["Brier dan log loss", "Kesalahan probabilitas; nilai lebih rendah lebih baik."],
     ["Confusion matrix", "TN, FP, FN, TP menunjukkan jumlah kunjungan pada setiap jenis keputusan."],
], [40,124])
paragraph("Unit hitung metrik adalah kunjungan. Pemilihan ambang mengubah label prediksi dan F1, tetapi tidak mengubah AP, ROC-AUC, Brier atau log loss dari probabilitas yang sama. Analisis per kelompok memakai ambang model yang sama, tanpa memilih ambang berbeda dari skor kelompok test.")

section("Hasil Week 11 dan Week 12")
heading("Week 11 pada validation dengan ambang 0,5")
tab([["Model", "AP", "Precision", "Recall", "F1"]] + [
    [labels[r["model"]], *[dec(r[k]) for k in ["average_precision", "precision", "recall", "f1"]]] for r in old_validation], [40, 31, 31, 31, 31])
paragraph("Baseline menghasilkan akurasi tinggi karena kelas 0 dominan. NGBoost memiliki AP tertinggi tetapi belum memprediksi positif pada ambang 0,5. Rotation Forest menangkap 34 dari 1.659 kasus positif. Akurasi dan threshold 0,5 saja belum cukup menilai model.")
heading("Week 12 pada set uji historis")
paragraph("Model Week 11 dipertahankan. Ambang dipilih untuk memaksimalkan F1 pada validation, dengan ambang lebih tinggi saat seri; NGBoost dipilih berdasarkan AP validation. Protokol dan hash artefak dicatat sebelum set uji dibaca. Set uji berisi 14.978 kunjungan dari 10.566 pasien, dengan 1.731 kasus positif.")
tab([["Model", "Ambang", "AP uji", "Precision", "Recall", "F1"]] + [
    [labels[r["model"]], *[dec(r[k]) for k in ["threshold", "average_precision", "precision", "recall", "f1"]]] for r in test], [36, 26, 25, 26, 25, 26])
paragraph("NGBoost menangkap 540 kasus positif dengan 1.874 false positive; Rotation Forest menangkap 628 dengan 3.186 false positive. Recall Rotation Forest lebih tinggi, sedangkan F1 dan AP NGBoost lebih tinggi pada set uji ini. Analisis kesalahan menurut usia dan jumlah rawat inap terdahulu tersedia di hasil Week 12.")
paragraph("Hasil di atas adalah riwayat evaluasi sebelum percobaan revisi. Model revisi dilatih ulang dan disimpan terpisah; perubahan kecil AP NGBoost validation (0,1993 menjadi 0,1994) dicatat sebagai hasil run berbeda. Skor test model lama tidak dipakai sebagai skor test untuk model revisi.", True)
figure('results/week-12/test/test_confusion_matrices.png', 'Gambar 3. Confusion matrix pada test awal dengan ambang dari validation', 12/3.8)
heading("Analisis kesalahan menurut riwayat rawat inap")
groups = read_csv('results/week-12/test/error_groups.csv')
group_rows = []
for group in ('0','1','2+'):
    pair = {r['model']:r for r in groups if r['variable']=='number_inpatient' and r['group']==group}
    ng = pair['NGBoost']
    group_rows.append([group, count(ng['n']), count(ng['positives']), dec(ng['recall']), dec(pair['Rotation_Forest']['recall'])])
tab([['Rawat inap terdahulu','Kunjungan','Positif','Recall NGBoost','Recall Rotation Forest']] + group_rows, [32,29,25,37,41])
paragraph("Recall NGBoost hanya 3,28% pada kelompok tanpa riwayat rawat inap dan 85,23% pada kelompok dengan dua atau lebih rawat inap dalam tahun sebelumnya. Sebanyak 825 dari 1.191 kasus positif yang terlewat berasal dari kelompok tanpa riwayat. Hasil ini memperlihatkan bahwa metrik agregat belum menjamin deteksi yang merata antar kelompok; perbandingan tersebut deskriptif dan tidak membuktikan penyebab kesalahan.")
figure('results/week-12/test/test_pr_and_calibration.png', 'Gambar 4. Precision-recall dan diagram reliabilitas probabilitas pada test awal', 11/4.4)
paragraph("AP mengukur ranking, sedangkan diagram reliabilitas membandingkan rata-rata probabilitas dengan proporsi positif aktual dalam bin. Model tidak otomatis terkalibrasi hanya karena menghasilkan probabilitas. Brier score test awal NGBoost 0,0987 dan log loss 0,3424 lebih rendah daripada baseline 0,1022 dan 0,3580 pada set ini. Hasil tersebut tidak dipindahkan menjadi klaim kalibrasi model revisi.")

section("Revisi dosen dan oversampling")
paragraph("Percobaan tambahan membandingkan NGBoost tanpa oversampling dan NGBoost dengan RandomOverSampler (ROS). Parameter, seed, split dan adapter dibuat sama. ROS diterapkan pada train setelah adapter di-fit pada train asli; validation/test tidak di-resample. Metode ini menggandakan sampel minoritas tanpa membuat interpolasi kategori diagnosis dan obat.")
figure("results/revisi-dosen/class_balance.png", "Gambar 5. Distribusi kelas train sebelum dan sesudah random oversampling", 9/4)
paragraph("Train asli terdiri dari 62.104 kelas 0 dan 7.967 kelas 1. Sesudah ROS, masing-masing menjadi 62.104, total 124.208 baris. Tambahan 54.137 baris adalah duplikasi sampel minoritas, bukan pasien atau kunjungan baru.")
tab([["Model", "Accuracy", "Balanced accuracy", "AP", "Precision", "Recall", "F1", "Brier"]] + [
    [labels[r["model"]], *[dec(r[k]) for k in ["accuracy", "balanced_accuracy", "average_precision", "precision", "recall", "f1", "brier_score"]]]
    for r in revision], [32, 23, 32, 20, 22, 22, 20, 22])
paragraph("Tabel memakai validation dengan ambang 0,5. Dummy prior dan NGBoost biasa mempunyai accuracy 0,8899, sedangkan NGBoost dengan ROS turun menjadi 0,6424. Balanced accuracy berubah dari 0,5000 menjadi 0,5905. ROS menangkap 869 kasus positif dan menghasilkan 4.597 false positive, sedangkan NGBoost biasa belum memprediksi positif. Namun AP hanya berubah dari 0,1994 menjadi 0,2001. Brier score memburuk dari 0,0948 menjadi 0,2255 dan log loss dari 0,3329 menjadi 0,6434. Penyeimbangan train mengubah prior dan dapat menggeser probabilitas; model belum dikalibrasi ulang.")

section("Perbandingan setelah memilih ambang")
paragraph("Untuk membandingkan kedua model dengan aturan yang sama, ambang masing-masing dipilih agar F1 kelas positif maksimum pada validation. Jika seri, dipilih ambang tertinggi. Prediksi validation yang tersimpan dipakai kembali tanpa training ulang; target dan metrik sumber diperiksa sebelum pemilihan.")
tab([["Model", "Ambang", "Precision", "Recall", "F1"]] + [
    [labels[r["model"]], *[dec(r[k]) for k in ["threshold", "precision", "recall", "f1"]]] for r in tuned], [40, 31, 31, 31, 31])
paragraph("NGBoost biasa menangkap 571 kasus positif dengan 2.266 false positive; ROS menangkap 576 dengan 2.312 false positive. Selisih F1 ROS dikurangi NGBoost biasa adalah -0,0006. Pada split ini hasilnya hampir sama, sehingga oversampling belum menunjukkan keunggulan yang jelas setelah kedua model diberi kesempatan menyesuaikan ambang.")
figure("results/revisi-dosen/validation_threshold_curves.png", "Gambar 6. Kurva precision-recall dan F1 terhadap ambang pada validation", 11/4.5)
paragraph("Perubahan ambang tidak mengubah AP, ROC-AUC, Brier score atau log loss karena probabilitasnya tetap. F1 di halaman ini dihitung pada validation yang juga dipakai memilih ambang, sehingga dapat optimistis dan bukan estimasi uji independen. Tidak dilakukan uji signifikansi; selisih kecil tidak membuktikan keunggulan umum.")

add_lgbm_ngboost_sections(globals())

section("Pembahasan")
paragraph("Revisi dosen sudah ditindaklanjuti melalui kamus kode yang lebih rinci, percobaan NGBoost dengan oversampling train, dan penjelasan pembagian data. Seluruh bagian train tersedia untuk pembelajaran, sedangkan validation/test dipisahkan berdasarkan pasien. Dua algoritma utama dan baseline telah dijalankan; oversampling diperlakukan sebagai percobaan tambahan pada NGBoost.")
paragraph("Pada uji historis Week 12, NGBoost mempunyai AP dan F1 lebih tinggi daripada Rotation Forest pada konfigurasi yang dicoba. Pada validasi revisi, keuntungan recall ROS pada ambang 0,5 hampir hilang setelah ambang kedua model dipilih dengan aturan F1 yang sama. Karena itu, laporan tidak menyimpulkan bahwa oversampling selalu meningkatkan performa atau bahwa data seimbang menjamin model lebih baik.")
heading("Keterbatasan dan tindak lanjut")
paragraph("Hasil berasal dari satu split berbasis pasien, bukan temporal atau lintas rumah sakit. Kunjungan berulang dalam pasien yang sama membuat observasi tidak sepenuhnya independen. Data historis AS belum mewakili rumah sakit Indonesia; variabel demografi juga memerlukan pemeriksaan bias. Hospice/transfer tetap dipertahankan dan cohort hanya mengecualikan kunjungan berstatus meninggal.")
paragraph("CV berbasis pasien, tuning hiperparameter, ablasi SVD, kalibrasi probabilitas, validasi eksternal dan signifikansi statistik belum dilakukan. Test Week 12 sudah pernah dilihat pada eksperimen terdahulu, sehingga tidak dipresentasikan sebagai holdout baru untuk model revisi. Jika eksperimen dilanjutkan, preprocessing dan ROS harus di-fit ulang pada training fold saja, dengan pemilihan ambang di dalam proses pelatihan.")
heading("Jawaban rumusan masalah")
tab([['Pertanyaan','Jawaban berdasarkan hasil'],
     ['RQ1','Kode nominal, missing, kelas positif kecil dan pengulangan pasien mendasari cleaning, imputasi train saja dan split pasien.'],
     ['RQ2','Pada test awal, NGBoost lebih tinggi dalam AP/F1; Rotation Forest lebih tinggi dalam recall pada konfigurasi yang dicoba.'],
     ['RQ3','F1 validation setelah pemilihan ambang hampir sama. Penyeimbangan train belum menunjukkan keunggulan yang jelas.'],
], [27,137])

section("Pembagian tugas dan status pekerjaan")
paragraph("Pembagian berikut mengikuti rencana kolaborasi kelompok. Peran merupakan pembagian tanggung jawab, bukan bukti bahwa setiap bagian sudah ditulis atau ditinjau sendiri oleh anggota yang disebut. Pemeriksaan akhir dan keputusan penyerahan tetap menjadi tanggung jawab kelompok.")
tab([['Anggota dan NRP','Fokus tanggung jawab'],
     ['Bambang Herlambang\n5803024019','Tujuan/BOD, preprocessing, pembagian pasien, transformasi dan penjelasan pipeline.'],
     ['Benedictus Erlangga\n5803024011','Sumber/karakteristik data, baseline, evaluasi model, grafik dan analisis kesalahan.'],
     ['Robertus Geraldyn Alexandro Gabeler\n5803024025','Implementasi NGBoost/Rotation Forest, parameter dan konfigurasi eksperimen.'],
], [71,93])
paragraph("Pembahasan, kesimpulan, referensi, konsistensi angka serta peninjauan format dikerjakan bersama sesuai rencana. Laporan ini menggunakan hasil tersimpan dan tidak menambahkan eksperimen baru hanya untuk memperpanjang dokumen.")
heading("Pemenuhan ketentuan Week 10 sampai UAS")
tab([["Minggu / Tahap", "Keluaran dan status"],
     ["10", "Dataset, contoh, karakteristik, BOD dan algoritma; PDF tersendiri diperbarui dengan kode."],
     ["11", "Kode preprocessing/mining dan evaluasi validation; PDF tersendiri."],
     ["12", "Protokol ambang, evaluasi test historis dan analisis kesalahan; PDF tersendiri."],
     ["13", "Laporan pertama merangkum Week 10–12 dan revisi oversampling dosen; PDF tersendiri."],
     ["14 / Revisi Lanjutan", "Selesai: seleksi fitur, FE klinis kausal, tuning LightGBM & NGBoost Direct D5, serta optimasi kohort >= 2 (v1–v4)."],
     ["Laporan UAS", "Dokumen ini, menyatukan seluruh bukti Week 10–14 secara utuh tanpa kebocoran data."],
     ["15–16", "Artikel IMRAD dan materi presentasi akhir disusun berdasarkan angka terverifikasi pada Laporan UAS ini."],
], [34, 130])
paragraph("PDF pengumpulan Week 10-13 berada pada docs/laporan/ sebagai empat file terpisah. Sumber laporan dan bahan tiap minggu tetap di folder masing-masing. Status ini menunjukkan ketersediaan berkas; pengumpulan ke LMS dan persetujuan dosen belum diverifikasi.", True)

section("Pengujian dan reproduksi")
heading("Bukti pemeriksaan")
paragraph("Suite lokal memuat 16 tes perilaku preprocessing, evaluasi, model kecil, dan revisi. Pemeriksaan meliputi pasien terpisah, preservasi kategori None, penolakan ID konflik, transformasi yang tidak belajar dari validasi, metrik biner, pemilihan threshold ketika skor seri, serta oversampling train saja. Tes sintetis tidak menggantikan eksekusi dataset penuh atau membuktikan kesimpulan ilmiah.")
tab([['Pemeriksaan','Bukti atau lingkup'],
     ['Preprocessing penuh','preprocessing_summary.json mencatat split, fitur, kualitas dan hash CSV asli.'],
     ['Test tahap awal','protocol.json dan evaluation.json mencatat pilihan ambang, input serta hasil uji.'],
     ['Revisi dosen','experiment.json mencatat kelas sebelum/sesudah ROS, parameter, seed dan metrik validation.'],
     ['Pemilihan ambang','threshold_selection.json menyimpan aturan dan hash prediksi/target sumber.'],
     ['Konsistensi laporan','Tabel dibaca dari sumber CSV; model test lama dan model revisi diberi label terpisah.'],
], [46,118])
heading("Berkas implementasi dan keluaran")
tab([['Lokasi','Isi'],
     ['src/preprocess.py','Cleaning, target, split pasien dan transformer train.'],
     ['src/profile_data.py','Kamus, frekuensi kode, contoh data dan profil dataset.'],
     ['src/mining.py','Baseline, adapter bersama, NGBoost/Rotation Forest serta evaluasi validation awal.'],
     ['src/week12.py','Freeze protokol lalu evaluasi test dengan verifikasi artefak.'],
     ['src/revision.py','Perbandingan NGBoost tanpa/dengan ROS pada validation.'],
     ['src/revision_thresholds.py','Verifikasi prediksi dan pemilihan ambang revisi tanpa training ulang.'],
], [62,102])
heading("Cara menjalankan kembali")
paragraph("Kode, dataset asli, laporan agregat dan generator PDF disimpan pada repository kelompok. Model joblib serta matriks hasil preprocessing tetap lokal dan dapat dibentuk ulang. Versi library training terkunci pada requirements.txt; dependensi PDF dipisahkan dari training.")
tab([["Tahap", "Perintah dari root repo"],
     ["Preprocessing", "python -m src.preprocess"], ["Karakteristik", "python -m src.profile_data"],
     ["Week 11", "python -m src.mining"],
     ["Week 12", "Ikuti docs/week-12/README.md dengan folder output baru; hasil lama dipertahankan."],
     ["Revisi dosen", "python -m src.revision"],
     ["Ambang revisi", "python -m src.revision_thresholds (tanpa training ulang)"],
     ["Pemeriksaan", "python -m unittest discover -s tests -v"],
     ["PDF laporan", "python scripts/pdf/build_week13.py (environment PDF)"],
], [36, 128])
paragraph("Bukti angka: results/preprocessing/preprocessing_summary.json; results/week-11/validation_metrics.csv; results/week-12/protocol.json dan test/metrics.csv; results/revisi-dosen/experiment.json, validation_metrics.csv, validation_threshold_metrics.csv serta threshold_selection.json. Hash input pemilihan ambang disimpan untuk keterlacakan.", True)
section("Kesimpulan")
paragraph("Pekerjaan Week 10-12 telah disatukan menjadi laporan pertama dengan dataset, karakteristik kode, tujuan, preprocessing, implementasi mining, serta evaluasi. Train, validation dan test dipisahkan berdasarkan pasien. Seluruh kumpulan train digunakan untuk pembelajaran, dengan mekanisme minibatch pada NGBoost; oversampling hanya diterapkan pada train revisi.")
paragraph("Pada test tahap awal, NGBoost memperoleh AP 0,2068 dan F1 0,2606, sedangkan Rotation Forest memperoleh AP 0,1573 dan F1 0,2265. Pada validation revisi, F1 maksimum NGBoost tanpa dan dengan ROS hampir sama, yaitu 0,2540 dan 0,2534. Dengan demikian, laporan tidak menyimpulkan bahwa oversampling selalu meningkatkan performa. Peningkatan recall pada ambang 0,5 perlu dibaca bersama false positive, ranking dan kualitas probabilitas.")
paragraph("Pada eksperimen lanjutan khusus LightGBM dan NGBoost di split pasien yang identik, perbaikan fitur (seleksi 43 -> 16, rekayasa fitur klinis & riwayat kausal bebas kebocoran, pemangkasan Top-35/Top-40) serta penghapusan kompresi SVD32 meningkatkan performa secara konsisten: LightGBM mencapai akurasi uji 80,85% (HighAcc_80pct) dan F1 uji keseluruhan 30,93% (ambang sub-grup), NGBoost Direct Depth 5 naik ke F1 uji 30,46% (recall inpatient = 0 naik dari 3,28% menjadi 20,98%), dan pada kohort risiko tinggi number_inpatient >= 2 (Dummy 37,01%) model utama pra-uji V4_TwoStage_Weighted mencapai F1 uji 41,17% sementara Blend LightGBM + NGBoost v3 mencapai puncak eksploratif 41,29% dengan ROC-AUC keseluruhan 0,6956. Perluasan lanjutan hingga 133 fitur kausal dan Super-Ensemble lintas 6 keluarga model membawa puncak performa bebas kebocoran menembus ROC-AUC 0,7028, PR-AUC 0,2680, Brier Score 0,0950, W-F1 81,47% (Accuracy 79,62%), F1 kelas < 30 sebesar 31,93%, serta kohort >= 2 hingga F1 41,93% dan ROC-AUC 0,6526.")
paragraph("Keterbatasan utama adalah satu split, evaluasi per kunjungan, belum adanya validasi eksternal, serta status eksploratif pada skor puncak lintas kandidat. Hasil pemilihan ambang pada validation bukan estimasi independen. Artikel IMRAD Week 15 dan presentasi Week 16 disusun terpisah berdasarkan bukti terverifikasi ini.")

section("Daftar pustaka")
for text in [
    "Clore, Cios, DeShazo dan Strack (2014). Diabetes 130-US Hospitals for Years 1999-2008. UCI. DOI https://doi.org/10.24432/C5230J. Mapping administrasi: IDS_mapping.csv pada arsip dataset.",
    "Collins, Moons, Dhiman dkk. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ, 385, e078378. https://doi.org/10.1136/bmj-2023-078378",
    "Duan dkk. (2020). NGBoost Natural Gradient Boosting for Probabilistic Prediction. ICML. https://proceedings.mlr.press/v119/duan20a.html",
    "Ke, Meng, Finley dkk. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS), 30.",
    "Rodriguez, Kuncheva dan Alonso (2006). Rotation Forest A New Classifier Ensemble Method. https://www.lucykuncheva.co.uk/papers/jrlkcatpami06.pdf",
    "Dokumentasi scikit-learn 1.7. Average precision dan precision-recall. https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html",
    "Dokumentasi imbalanced-learn. RandomOverSampler; metode sampling dengan pengembalian. Versi eksperimen 0.14.0. https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.RandomOverSampler.html (diakses 17 November 2026).",
    "Dokumentasi aeon 1.6.0. RotationForestClassifier; atribut kontinu dan parameter implementasi. https://www.aeon-toolkit.org/en/stable/api_reference/auto_generated/aeon.classification.sklearn.RotationForestClassifier.html (diakses 17 November 2026).",
    "Dokumentasi scikit-learn 1.7. GroupShuffleSplit; pembagian berbasis kelompok. https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.GroupShuffleSplit.html (diakses 17 November 2026).",
    "Dokumentasi scikit-learn 1.7. OneHotEncoder; kategori langka dan kategori baru. https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.OneHotEncoder.html (diakses 17 November 2026).",
    "Dokumentasi scikit-learn 1.7. TruncatedSVD; proyeksi matriks sparse. https://scikit-learn.org/1.7/modules/generated/sklearn.decomposition.TruncatedSVD.html (diakses 17 November 2026).",
]:
    paragraph(text, True)

assert original_table_index == len(table_titles)
doc = ReportDoc(str(OUT), pagesize=A4, rightMargin=23*mm, leftMargin=23*mm,
                        topMargin=20*mm, bottomMargin=22*mm,
                        title="Laporan UAS Data Mining Kelompok 1", author="Kelompok 1")
doc.multiBuild(story)
# Cover khusus laporan lengkap; cover laporan minggu lain tetap terpisah.
cover_buffer = BytesIO()
cover_canvas = pdfcanvas.Canvas(cover_buffer, pagesize=A4)
for y, text in [(265,'LAPORAN UAS'),(254,'DATASET, BOD, METODE, IMPLEMENTASI, EVALUASI, DAN OPTIMASI'),
                (244,'KLASIFIKASI READMISSION PASIEN DIABETES (LIGHTGBM & NGBOOST)')]:
    cover_canvas.setFont('TimesBody-Bold', 12)
    cover_canvas.drawCentredString(A4[0]/2,y*mm,text)
cover_canvas.setFont('TimesBody',12)
cover_canvas.drawCentredString(A4[0]/2,232*mm,'Mata Kuliah Data Mining')
cover_canvas.drawImage(str(ROOT/'docs/assets/logo-ukwms.png'),(A4[0]-75*mm)/2,148*mm,
                       width=75*mm,height=75*mm,preserveAspectRatio=True,mask='auto')
cover_canvas.drawCentredString(A4[0]/2,137*mm,'Dosen pengampu')
cover_canvas.drawCentredString(A4[0]/2,130*mm,'Ir. Devi Dwi Purwanto, S.Kom., M.Kom., CQAI., IPM.')
cover_canvas.setFont('TimesBody-Bold',12)
cover_canvas.drawCentredString(A4[0]/2,116*mm,'Disusun oleh Kelompok 1')
cover_canvas.setFont('TimesBody',12)
for i,(name,nrp) in enumerate([('Bambang Herlambang','5803024019'),('Benedictus Erlangga','5803024011'),
                              ('Robertus Geraldyn Alexandro Gabeler','5803024025')]):
    cover_canvas.drawString(33*mm,(106-i*7)*mm,name)
    cover_canvas.drawString(146*mm,(106-i*7)*mm,nrp)
cover_canvas.setFont('TimesBody-Bold',12)
for y,text in [(58,'PROGRAM STUDI INFORMATIKA'),(51,'FAKULTAS TEKNIK'),
               (44,'UNIVERSITAS KATOLIK WIDYA MANDALA SURABAYA'),(37,'2026')]:
    cover_canvas.drawCentredString(A4[0]/2,y*mm,text)
cover_canvas.save()
cover_buffer.seek(0)
final_reader = PdfReader(OUT)
writer = PdfWriter()
writer.append(PdfReader(cover_buffer))
writer.append(final_reader)
for page_number in range(1, len(final_reader.pages) + 1):
    footer_buffer = BytesIO()
    footer_canvas = pdfcanvas.Canvas(footer_buffer, pagesize=A4)
    report_footer(footer_canvas, doc, page_number)
    footer_canvas.save()
    footer_buffer.seek(0)
    writer.pages[page_number].merge_page(PdfReader(footer_buffer).pages[0])
writer.add_metadata({'/Title':'Laporan UAS Data Mining Kelompok 1','/Author':'Kelompok 1'})
with OUT.open('wb') as stream:
    writer.write(stream)
shutil.copy2(OUT, LAPORAN_COPY)
(DEST / "laporan-uas-data-mining-kelompok-1.md").write_text("\n".join(markdown), encoding="utf-8")
reader = PdfReader(OUT)
assert all(len(page.extract_text()) > 100 for page in reader.pages)
source_paths = sorted({
    'results/dataset/data_dictionary.csv', 'results/dataset/admin_code_dictionary.csv',
    'results/dataset/numeric_summary.csv', 'results/dataset/missing_summary.csv',
    'results/dataset/dataset_profile.json', 'results/dataset/data_preview.csv',
    'results/preprocessing/preprocessing_summary.json', 'results/preprocessing/missing_values.csv',
    'results/week-11/validation_metrics.csv', 'results/week-11/experiment.json',
    'results/week-12/protocol.json', 'results/week-12/test/metrics.csv',
    'results/week-12/test/error_groups.csv', 'results/week-12/test/calibration.csv',
    'results/revisi-dosen/experiment.json', 'results/revisi-dosen/validation_metrics.csv',
    'results/revisi-dosen/validation_threshold_metrics.csv',
    'results/revisi-dosen/threshold_selection.json', 'requirements.txt',
    'src/preprocess.py', 'src/profile_data.py', 'src/mining.py',
    'src/week12.py', 'src/revision.py', 'src/revision_thresholds.py',
})
manifest = {
    'pages': len(reader.pages), 'toc_pages': doc.front_pages,
    'toc_entries': [{'level': level, 'title': title, 'page': number} for level,title,number,key in toc._entries],
    'tables': table_index, 'figures': 9,
    'scope': 'Laporan UAS lengkap Data Mining Kelompok 1 (Week 10-13 + optimasi lanjutan LightGBM & NGBoost hingga kohort >=2 v1-v4).',
    'hash_method': 'SHA-256 of UTF-8 text with universal newline normalization',
    'sources': {path: hashlib.sha256((ROOT/path).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
                for path in source_paths},
}
(DEST/'sumber-laporan-uas.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
print(f"PDF: {OUT}; copy: {LAPORAN_COPY}; pages={len(reader.pages)}; tables={table_index}")
