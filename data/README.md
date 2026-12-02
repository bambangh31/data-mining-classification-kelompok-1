# Dataset

Dataset dipilih: **Diabetes 130-US Hospitals for Years 1999-2008**.
ZIP diberikan pengguna pada 3 November 2026; waktu unduh asli tidak diketahui.
Sumber: [UCI](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008).
Pembuat: Clore, Cios, DeShazo, dan Strack (2014), DOI `10.24432/C5230J`, CC BY 4.0.
Arsip berisi `diabetic_data.csv` dan `IDS_mapping.csv`.

CSV aktual memiliki 101.766 baris, 50 kolom dan 71.518 pasien. Satu baris adalah
kunjungan rawat inap. Angka 47 fitur pada UCI tidak termasuk dua ID dan target.
Target asli `readmitted`: `NO`, `>30`, `<30`; default pipeline `<30=1`, lainnya 0.
Sumber dan lisensi wajib diatribusikan jika membagikan ulang.

Data asli sekarang disertakan di GitHub: `raw/diabetic_data.csv` (19.159.383 byte,
sekitar 19,16 MB) dan `raw/IDS_mapping.csv` (2.547 byte). Setelah clone dan
instalasi dependensi, jalankan `python -m src.preprocess` tanpa mengunduh ulang.
Keduanya memakai Git biasa; Git LFS tidak diperlukan untuk ukuran ini.
Hasil terolah, matriks dan model tetap lokal serta diabaikan Git.

Untuk memperoleh ulang dari sumber, jalankan
`python -m src.preprocess --input "lokasi.zip"` dengan ZIP UCI. Pipeline
menyalin file asli tanpa mengubah isi byte. `.gitattributes` menonaktifkan
konversi line ending untuk kedua CSV agar hash sumber tetap sama:
`0689e7ec031237dc63031b938805c48377748761a3b26acab621567afa24df97`
untuk diabetic_data.csv. Lihat [panduan preprocessing](../docs/preprocessing.md).

Salinan CSV identik juga tersedia di [Kaggle](https://www.kaggle.com/datasets/brandao/diabetes).
Pemeriksaan kesamaannya ada di [analisis sumber](../docs/kaggle-dataset-review.md).

Catatan dataset yang dilengkapi bersama kelompok:

- Nama, pembuat, dan tautan sumber asli.
- Tanggal pengambilan, versi, dan cara mengunduhnya.
- Izin penggunaan dan pembagian ulang.
- Jumlah baris/kolom, unit observasi, target, dan distribusi kelas.
- Kamus kolom, tipe data, satuan, dan keterbatasan.

`raw/` menyimpan data asli; `processed/` menyimpan hasil preprocessing.
Untuk data besar atau yang tidak boleh dibagikan ulang, sertakan tautan dan
petunjuk pengambilan alih-alih mengunggah berkasnya. Tentukan penggunaan
Git LFS setelah ukuran dataset diketahui.

## Sumber tambahan untuk rawat inap ulang kurang dari 30 hari

### Hospital Admissions Data Hero DMC Heart Institute

Dataset dari unit kardiologi di India memuat penanda diabetes (`DM`), tanggal
masuk dan pulang, serta hasil lab numerik seperti glukosa dan kreatinin.
Nomor `MRD No.` dipakai sementara untuk menautkan kunjungan. Kamus data
menyebutnya *Admission Number*, dan sejumlah nomor berulang memiliki umur
atau jenis kelamin yang tidak konsisten. Identitas di balik satu nomor belum
dikonfirmasi oleh penyedia. Data dipakai dalam pilot terpisah dengan keluaran
agregat. [Data Kaggle](https://www.kaggle.com/datasets/ashishsahani/hospital-admissions-data) ·
[Artikel sumber](https://www.mdpi.com/2075-4418/12/2/241)

Pilot menghapus duplikasi baris yang hanya berbeda pada nomor urut. Format
tanggal masuk diselaraskan dengan kolom bulan-tahun. Tanggal pulang harus
konsisten dengan lama rawat yang menghitung kedua tanggal kalender. Kelompok
MRD yang punya konflik demografi, tanggal tak valid, kunjungan bertumpang
tindih atau kunjungan setelah kematian dikeluarkan. Label sementara positif
berarti ada kunjungan rawat inap lain di unit yang sama 1–29 hari setelah
pulang. Kepulangan yang terjadi terlalu dekat dengan akhir periode data juga
dikeluarkan. Rawat inap yang terjadi di luar cakupan data tidak teramati.
[Audit pilot](../results/hdhi-readmission-pilot/cohort.json)

### Dua kohor gagal jantung yang ditinjau

- **Zigong v1.3.** Dokumentasinya mencantumkan tindak lanjut 28 hari, 3 bulan,
  dan 6 bulan. Publikasi juga menjelaskan bahwa *time to readmission* dihitung
  dari tanggal masuk awal. Analisis lanjutan pada versi 1.3 menggunakan
  `dischargeDay`, durasi dari masuk sampai pulang, untuk menghitung jeda
  pascapulang dengan mengurangkannya dari waktu menuju rawat inap ulang.
  Sebelum memakai hasil itu sebagai label `<30`, verifikasi penanda kejadian,
  kelengkapan tindak lanjut, penanda diabetes, dan pengenal pasien pada file
  resmi. Jangan mengodekan waktu rawat inap ulang yang kosong sebagai negatif
  tanpa bukti periode observasi. Versi 1.3 mensyaratkan akun terdaftar dan
  persetujuan perjanjian penggunaan data. Arsip resmi yang diberikan pengguna
  diperiksa checksum-nya dan dibaca secara lokal. Dari 466 baris diabetes,
  462 tercatat pulang hidup dan 431 masuk pilot dengan aturan konservatif.
  Dari 431 pasien itu, 46 memiliki rawat inap ulang yang tercatat pada hari
  1–29 setelah pulang. Hasil proyek berupa keluaran agregat.
  [PhysioNet](https://physionet.org/content/heart-failure-zigong/1.3/) ·
  [Artikel data](https://www.nature.com/articles/s41597-021-00835-9) ·
  [Analisis waktu rawat inap ulang](https://academic.oup.com/eschf/article/13/5/xvag219/8766640) ·
  [Audit pilot](../results/zigong-readmission-pilot/cohort.json)
- **Yale New Haven HFrEF.** Lampiran CSV studi PLOS ONE berisi 2.154 baris,
  termasuk 652 baris dengan `Diabetes=Yes`, dengan 158 di antaranya berlabel
  `IPReadmission30days=Yes`. Ukuran CSV berbeda dari kohor analisis 2.062 rawat
  inap di artikel. CSV publik tidak menyediakan pengenal pasien atau tanggal
  kunjungan untuk memisahkan kunjungan berulang. Karena itu, audit berhenti
  pada pemeriksaan skema dan hitungan label. [Artikel sumber](https://doi.org/10.1371/journal.pone.0330188) ·
  [Lampiran CSV](https://journals.plos.org/plosone/article/file?type=supplementary&id=info:doi/10.1371/journal.pone.0330188.s004)

### Data Sampel BPJS Kesehatan

Kandidat dari Indonesia adalah Data Sampel BPJS Kesehatan **Kontekstual
Diabetes Mellitus**. Untuk menguji kesesuaiannya, minta data **FKRTL**
(pelayanan rujukan), tabel **diagnosis sekunder**, dan kamus data untuk edisi
yang diberikan. Tabel FKRTL yang didokumentasikan di penelitian terdahulu
memuat tanggal datang dan pulang, jenis pelayanan, serta diagnosis. Pastikan
edisi yang diterima mempunyai ID peserta tersamar yang konsisten antar
kunjungan dan mencakup riwayat rawat inap berikutnya berbagai diagnosis.
[Portal Data JKN](https://data.bpjs-kesehatan.go.id/) ·
[Dokumentasi riset FKRTL](https://jurnal.ugm.ac.id/ijccs/article/download/91857/38499) ·
[Deskripsi data dan cara pengajuan](https://doi.org/10.1186/s12913-025-13756-9)

Untuk membentuk target, pilih rawat inap awal dengan diagnosis diabetes.
Cari rawat inap berikutnya untuk peserta yang sama, untuk sebab apa pun.
Label positif jika jaraknya kurang dari 30 hari setelah pulang. Periksa
klaim berulang, transfer, dan kecukupan masa observasi sebelum memberi
label negatif. Jika lolos audit, evaluasi BPJS sebagai kohor terpisah dahulu
karena cakupan klaim dan definisi fitur dapat berbeda dari UCI. Belum ada
data BPJS tingkat kunjungan yang diterima atau skor model dari sumber ini.

#### Teks pengajuan untuk Portal Data JKN

> Untuk tugas Data Mining, kami ingin meneliti prediksi rawat inap ulang
> pasien diabetes dalam kurang dari 30 hari setelah pulang. Kami mengajukan
> Data Sampel Kontekstual Diabetes Mellitus, khususnya tabel FKRTL, diagnosis
> sekunder, dan kamus data. Variabel yang kami perlukan meliputi pengenal
> peserta tersamar yang konsisten antar-kunjungan, ID kunjungan, tanggal masuk
> dan pulang, jenis layanan, diagnosis primer dan sekunder, serta status dan
> tujuan pulang jika tersedia. Mohon konfirmasi apakah paket mencakup seluruh
> rawat inap lanjutan dari peserta yang sama, termasuk kunjungan dengan
> diagnosis selain diabetes, dan periode pengamatannya.

Dokumentasi FKRTL mendukung audit riwayat klaim. Ketersediaan hasil lab
numerik seperti HbA1c masih perlu dikonfirmasi. Sumber seperti INSPIRE dan
MOVER memiliki data lab, namun dokumentasi rilis yang ditinjau berfokus pada
pasien bedah dan belum menunjukkan cakupan seluruh rawat inap lanjutan yang
dibutuhkan untuk target proyek ini.
[INSPIRE](https://physionet.org/content/inspire/1.3/) ·
[MOVER](https://mover.ics.uci.edu/documentation.html)

Cadangan adalah **HCUP Nationwide Readmissions Database (NRD)**. Data ini
memiliki diagnosis, pengenal penghubung kunjungan, dan interval untuk
menghitung readmission dalam tahun pengamatan yang sama. Data tersedia
melalui pembelian dan persyaratan akses HCUP.
[Dokumentasi resmi NRD](https://hcup-us.ahrq.gov/db/nation/nrd/nrddbdocumentation.jsp)

### Audit terdahulu pada demo MIMIC-IV

MIMIC-IV memuat ID pasien, waktu masuk/pulang, dan kode diagnosis sehingga
target yang sama dapat diturunkan dari riwayat rawat inap. Tanggal di MIMIC-IV
digeser per pasien, jadi interval waktu dihitung di dalam riwayat pasien.
Versi lengkap memerlukan akses PhysioNet berizin. Sumber ini merekam satu
rumah sakit, sehingga rawat inap ulang di tempat lain bisa tidak tercatat.
[MIMIC-IV lengkap](https://physionet.org/content/mimiciv/3.1/) ·
[Syarat akses](https://mimic.mit.edu/docs/faq/how-to-get-access.html) ·
[Dokumentasi admissions](https://mimic.mit.edu/docs/iv/modules/hosp/admissions.html)

Audit pada demo publik versi 2.2 menemukan 275 rawat inap dari 100 pasien.
Setelah memilih kunjungan berkode diabetes dengan pasien pulang hidup dan
durasi rawat positif, terdapat 107 kepulangan dari 33 pasien. Di antaranya,
23 kepulangan diikuti rawat inap berikutnya dalam kurang dari 30 hari pada
sumber yang sama. Untuk pembatasan 1–14 hari kalender, jumlahnya 22 dari 91.
Audit menghitung kejadian yang teramati dan mencakup selang nol hari. Audit
belum memeriksa transfer, kelengkapan masa observasi, atau kunjungan di rumah
sakit lain. Karena itu, hasil ini dipakai untuk memeriksa pembentukan target.
[Demo PhysioNet](https://physionet.org/content/mimic-iv-demo/2.2/) ·
[Hasil audit](../results/dataset/mimic-iv-demo-readmission-audit.json)

Jika tabel versi lengkap tersedia dan penggunaannya diizinkan, tetapkan
aturan transfer dan masa observasi sebelum memberi label negatif. Sebelum
menggabungkan data latih, samakan definisi kohor, waktu prediksi, dan fitur
yang tersedia pada kedua sumber. Sisihkan data evaluasi dari sumber tambahan
agar perbedaan antar-rumah sakit dapat diukur. Demo dan dataset kuesioner
diabetes tahap awal belum dimasukkan ke data pelatihan proyek.

Untuk mengulang audit, simpan `admissions.csv.gz` dan
`diagnoses_icd.csv.gz` dari direktori `hosp` demo, lalu dari root proyek
jalankan `python -m src.mimic_readmission_audit --hosp <folder-hosp>`.
