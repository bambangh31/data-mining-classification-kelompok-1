# Data Mining — Classification Kelompok 1

Proyek mata kuliah Data Mining: preprocessing,
perbandingan algoritma klasifikasi, evaluasi,
dan artikel berbahasa Indonesia dengan struktur IMRAD.

## Anggota

| Nama | NRP |
|---|---|
| Bambang Herlambang | 5803024019 |
| Benedictus Erlangga | 5803024011 |
| Robertus Geraldyn Alexandro Gabeler | 5803024025 |

## Rencana Pengerjaan

- Week 10: dataset, karakteristik data, BOD, dan rencana algoritma.
- Week 11–12: preprocessing, klasifikasi, dan evaluasi.
- Week 13: laporan pertama.
- Week 14: percobaan tambahan jika diminta.
- Week 15: artikel bahasa Indonesia dengan struktur IMRAD.
- Week 16: presentasi.

## Dataset

**Diabetes 130-US Hospitals for Years 1999-2008**, dari
[UCI](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008).
Data asli berisi 101.766 kunjungan, 50 kolom dan 71.518 pasien.
Target awal: rawat inap ulang `<30` hari (biner); opsi tiga kelas tersedia.
Data disiapkan untuk prediksi pada saat keluar rumah sakit.
Sumber dan lisensi ada di [data/README.md](data/README.md).

## Algoritma

### Eksperimen aktif: empat model

**Seluruh train di Colab:** gunakan `notebooks/05_colab_full_train.ipynb` dengan
`output/colab-full/colab_full_project.zip`. Ini percobaan TabPFN 3.5 Fast pada
seluruh **124.208 baris sesudah ROS**, tanpa subset eksternal/internal, dengan
satu estimator. Memerlukan akses bobot/lisensi dan memori GPU yang cukup;
belum ada skor GPU baru. Paket: `python scripts/build_colab_bundle.py --full-train`.

**Jalankan di Google Colab GPU:** buka `notebooks/04_colab_gpu.ipynb` dan unggah
paket `output/colab/colab_project.zip` saat diminta notebook. Panduan dari awal:
[cara memakai Colab](docs/colab.md). Paket dapat dibuat ulang dengan
`python scripts/build_colab_bundle.py`. Konfigurasi Colab memakai subset
5.000 baris train TabPFN sebelum ROS, sementara model lain tetap memakai seluruh train.

Rotation Forest diganti dengan **LightGBM**, dan **TabPFN dengan oversampling**
ditambahkan. Susunan saat ini:

| Model | Data pelatihan | Representasi |
|---|---|---|
| Baseline prior (`Dummy_prior`) | Train asli | Fitur preprocessing |
| NGBoost | Train asli | SVD 32 komponen + scaling |
| LightGBM | Train asli | Seluruh fitur preprocessing sparse |
| TabPFN | Train setelah RandomOverSampler | SVD 32 komponen + scaling |

Metrik ranking utama **ROC-AUC**, didampingi average precision (AP), F1,
precision, recall, balanced accuracy, accuracy, Brier score dan log loss.
ROC-AUC 0,8–0,9 merupakan sasaran, bukan angka hasil yang ditentukan sebelumnya.
Accuracy saja menyesatkan pada data ini: baseline mayoritas bisa sekitar 0,88
walaupun recall positif nol. Oversampling tidak menjamin skor meningkat.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.comparison
# Perintah python -m src.mining juga menjalankan eksperimen empat model.
```

Hasil baru berada di `results/four-models/`; artefak dan prediksi di subfolder
`models/`. Runner hanya membaca train/validation, memeriksa pemisahan pasien,
dan melakukan oversampling pada train TabPFN saja. Ambang F1 dipilih pada
validation; skor setelah pemilihan ambang bukan evaluasi uji independen.
LightGBM memakai fitur penuh agar informasi kategori tidak hilang melalui SVD;
perbedaan representasi dicatat sebagai perbandingan pipeline.

TabPFN memakai checkpoint v2 dan secara default subset **500 baris train
sebelum ROS** agar berjalan pada CPU. Ketiga model lain memakai seluruh train;
hasil TabPFN ini adalah percobaan subset. Batas dapat dinaikkan sesuai GPU dan
checkpoint. TabPFN memerlukan bobot pralatih dan akses lisensi model yang sesuai.
Lihat [petunjuk empat model](docs/four-models.md) untuk checkpoint lokal,
batas CPU/GPU dan opsi subset train. Kegagalan model ditandai `failed`, tanpa
mengisi skor; eksperimen belum lengkap sampai keempat model berhasil.

### Riwayat revisi dosen: karakteristik, oversampling, dan data train

Arti kode administrasi (termasuk kode meninggal), jumlah tiap kode, dan
perlakuan cleaning tersedia di [rincian kode kategori](docs/week-10/kode-kategori.md).
Kamus seluruh kolom ada di [kamus data](docs/week-10/kamus-data.md).

Data **tidak seluruhnya dipakai untuk train**. Dari 101.766 kunjungan,
1.652 kunjungan berstatus meninggal dikeluarkan; 100.114 sisanya dibagi berdasarkan
pasien: **70.071 train, 15.065 validation, 14.978 test**. Seluruh bagian train
digunakan. Pasien yang sama tidak masuk set berbeda.

Eksperimen revisi membandingkan NGBoost tanpa oversampling dengan
**NGBoost + RandomOverSampler**, memakai parameter dan representasi fitur yang sama.
Train diseimbangkan menjadi **62.104 kelas 0 dan 62.104 kelas 1**.
Oversampling hanya pada train; validation/test tetap pada distribusi aslinya.
Hasil dan batas interpretasi ada di [laporan revisi](results/revisi-dosen/report.md).

Setelah ambang kedua model dipilih dengan aturan F1 maksimum pada validation,
F1 NGBoost biasa **0,2540** dan NGBoost + ROS **0,2534**. Hasil pada split ini
hampir sama; oversampling belum menunjukkan keunggulan yang jelas.
Lihat [perbandingan ambang](results/revisi-dosen/threshold_report.md).
Angka ini dihitung pada validation yang juga dipakai memilih ambang.
Gunakan `python -m src.revision_thresholds` untuk menghitung ulang dari prediksi
lokal tanpa training ulang.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.profile_data
.\.venv\Scripts\python.exe -m src.revision
```

### Eksperimen terdahulu (Week 11–12)

NGBoost dan Rotation Forest, dengan DummyClassifier(strategy="prior") sebagai baseline.
Week 11 membandingkan model pada set validasi. Week 12 mengunci ambang dari
validasi dan melaporkan hasil pada set uji dengan pasien terpisah.
Alasan pemilihan dan batas klaim kebaruan ada pada
[penelusuran algoritma](docs/algorithm-review.md). Hasil Logistic Regression/
Random Forest sebelumnya tersedia di results/archive/week-11-lr-rf.
Lihat [bahan week 10](docs/week-10/README.md), [hasil week 11](docs/week-11/README.md),
dan [hasil week 12](docs/week-12/README.md).

## Cara Menjalankan

Dokumen PDF: [Week 10](docs/laporan/week-10-data-mining-kelompok-1.pdf),
[Week 11](docs/laporan/week-11-data-mining-kelompok-1.pdf), dan
[Week 12](docs/laporan/week-12-data-mining-kelompok-1.pdf).
Laporan pertama: [Week 13](docs/laporan/week-13-data-mining-kelompok-1.pdf).

Keempat PDF final berada dalam **satu folder `docs/laporan/`**, dengan file
**terpisah per minggu**. Week 10 mencakup dataset, karakteristik,
BOD dan algoritma; Week 11 implementasi dan evaluasi awal; Week 12 evaluasi uji
historis; Week 13 menyatukan hasil serta revisi dosen. Lihat
[indeks pengumpulan Week 10-13](docs/laporan/README.md).
Week 14 **belum dikerjakan**; percobaan tambahan mengikuti permintaan dosen pada tahap tersebut.
Eksperimen oversampling yang tersedia merupakan revisi laporan Week 13.
[Artikel bahasa Indonesia dengan IMRAD untuk Week 15](docs/artikel/README.md)
sudah disiapkan lebih awal dari hasil yang tersedia.
Presentasi Week 16 belum dibuat. Status ini menunjukkan berkas tersedia, bukan bukti
pengumpulan di LMS atau persetujuan dosen.

Gunakan Python 3.12, dari root repo:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.preprocess
.\.venv\Scripts\python.exe -m src.profile_data
.\.venv\Scripts\python.exe -m src.comparison
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Dataset asli sudah disertakan di `data/raw/`, sehingga tidak perlu unduh ulang.
Opsi `--input "lokasi.zip"` tetap tersedia untuk ZIP asli UCI.
Lihat [panduan preprocessing](docs/preprocessing.md) dan
[hasil eksekusi](results/preprocessing/preprocessing_report.md).
Untuk mengulang evaluasi Week 12 tanpa menimpa hasil, ikuti
[langkah reproduksi](docs/week-12/README.md#reproduksi).

## Struktur Repository

```text
.
├── README.md
├── CONTRIBUTING.md
├── SECURITY.md
├── .editorconfig
├── .gitattributes
├── .python-version
├── .gitignore
├── requirements.txt
├── .github/
│   ├── ISSUE_TEMPLATE/
│   ├── workflows/
│   │   └── ci.yml
│   ├── dependabot.yml
│   └── pull_request_template.md
├── data/
│   ├── README.md
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
├── results/
│   ├── metrics/
│   └── figures/
└── docs/
    ├── project/
    ├── week-10/
    ├── laporan/
    ├── artikel/
    └── presentasi/
```

`src/preprocess.py` dan notebook preprocessing sudah tersedia. Library beserta
versi yang dipakai tercantum di `requirements.txt`. Data/artefak hasil bersifat
lokal dan dapat dibuat ulang; laporan agregat ada di `results/preprocessing/`.

Sumber dan petunjuk dataset ada di [data/README.md](data/README.md).
Data besar atau yang distribusinya dibatasi dapat disertakan melalui tautan
dan petunjuk pengambilan.

## Kontribusi

Ikuti [panduan kontribusi](CONTRIBUTING.md) untuk lingkungan Python, alur PR,
pemeriksaan, dan pencatatan eksperimen. Penanganan kredensial dan data
tercantum di [panduan keamanan](SECURITY.md).

Kalender kelas dan pembagian kontribusi ada di
[panduan kerja kelompok](docs/project/README.md). Hasil pemeriksaan
kelengkapan setup ada di [review setup](docs/project/review-setup.md).

Gunakan **Issues → New issue** untuk memilih form laporan masalah atau usulan
perubahan. Issue kosong tetap tersedia untuk catatan atau tugas lainnya.

Saat membuat pull request, isi template ringkasan perubahan dan pemeriksaan.

## Python, CI, dan Dependabot

Proyek menggunakan Python. CI memakai Python 3.12 dan berjalan saat push ke
`main`, saat pull request, atau secara manual dari tab **Actions**.

Pemeriksaan awal mencakup pemasangan `requirements.txt`, kompatibilitas
dependensi, sintaks `.py`, serta pengujian perilaku preprocessing dengan data
sintetis, termasuk pemeriksaan metrik. CI tidak menjalankan dataset penuh,
notebook, atau training model.

Dependabot memeriksa library Python di `requirements.txt` dan GitHub Actions
setiap bulan. Pembaruan diajukan melalui pull request untuk diperiksa sebelum
digabung. Pemeriksaan library mulai bermanfaat setelah dependensi ditambahkan.
