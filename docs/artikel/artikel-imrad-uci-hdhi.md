# Evaluasi Tiga Model untuk Prediksi Rawat Inap Ulang Kurang dari 30 Hari pada Pasien Diabetes

## Abstrak

Studi ini membandingkan NGBoost, LightGBM, dan TabPFN v2 untuk memprediksi
rawat inap ulang kurang dari 30 hari pada saat pasien diabetes pulang.
Random oversampling diterapkan pada data latih TabPFN. Data utama berasal dari UCI Diabetes 130-US
Hospitals. Partisi dipisah berdasarkan ID pasien dan ambang ditetapkan dari
validasi. Pada data uji, LightGBM memperoleh F1
tertinggi (0,2956), dengan precision 0,2437, recall 0,3755, dan ROC-AUC 0,6778.
TabPFN memperoleh recall tertinggi (0,6407), dengan precision 0,1337.
Pada pilot independen di unit jantung HDHI, NGBoost memperoleh F1
tertinggi sebesar 0,1450. Kedua dataset tersedia melalui unduhan langsung.
Target precision, recall, dan F1 kelas positif di atas 0,80 belum tercapai
secara bersamaan.

**Kata kunci** · diabetes, rawat inap ulang, LightGBM, NGBoost, TabPFN.

## Pendahuluan

Prediksi rawat inap ulang pada saat pulang dapat mengidentifikasi pasien
yang berpotensi memerlukan tindak lanjut lebih intensif. Data UCI Diabetes
130-US Hospitals memuat informasi demografi, diagnosis, pelayanan, pengobatan,
serta riwayat kunjungan yang dapat dipakai untuk menguji tugas tersebut.
Studi ini membandingkan tiga model klasifikasi untuk mendeteksi rawat inap
ulang kurang dari 30 hari dan melaporkan kemampuan diskriminasi serta hasil
keputusan pada ambang yang dipilih dari validasi. [Strack dkk. (2014)](https://doi.org/10.1155/2014/781670)

## Metode

**Kohor dan definisi target.** Unit analisis adalah satu kunjungan rawat inap.
Kelas positif adalah label `<30` dalam kolom `readmitted`. Label `>30`
dan `NO` dipetakan ke kelas negatif. Kunjungan yang berakhir dengan
kematian dikeluarkan. ID pasien dan ID kunjungan digunakan untuk pengelolaan
data. Prediktor adalah informasi yang tersedia saat pasien pulang.

**Pemisahan pasien dan pelatihan.** Partisi dibentuk dengan
`GroupShuffleSplit` menggunakan `patient_nbr` sebagai grup dan seed 42.
Audit mencatat nol pasien yang muncul pada dua partisi. Aturan berbasis
distribusi data, imputasi, dan encoding dipelajari dari data latih. Model
NGBoost dan TabPFN menggunakan representasi 32 komponen TruncatedSVD yang
distandardisasi dengan parameter dari data latih. NGBoost dan
LightGBM memakai seluruh data latih asli. TabPFN v2 memakai empat estimator,
dengan subset terstratifikasi 5.000 kunjungan yang diperbanyak oleh
RandomOverSampler menjadi 8.864 baris, masing-masing 4.432 per kelas.
Validasi dan test mempertahankan distribusi kelas asli. [Konfigurasi model](../../results/four-models-colab-subset/experiment.json)

| Partisi UCI | Kunjungan | Pasien unik | Kasus positif |
| --- | ---: | ---: | ---: |
| Latih | 70.071 | 49.307 | 7.967 |
| Validasi | 15.065 | 10.566 | 1.659 |
| Uji | 14.978 | 10.566 | 1.731 |

**Evaluasi.** Ambang tiap model dipilih untuk memaksimalkan F1 pada
validasi. Jika F1 sama, ambang yang lebih tinggi dipilih. Evaluasi uji memuat model tersimpan dari
eksperimen validasi Colab serta menggunakan ambang yang dikunci pada
presisi penuhnya. Metrik meliputi precision, recall dan F1 kelas positif,
ROC-AUC, luas kurva precision–recall dengan integrasi trapesium (PR-AUC),
average precision (AP), serta TN, FP, FN dan TP. Partisi uji yang sama
pernah dipakai untuk mengevaluasi NGBoost dan Rotation Forest pada Week 12.
Penggunaan ulang ini perlu dipertimbangkan saat menafsirkan hasil.
[Protokol terkunci](../../results/four-models-uci-test/frozen_protocol.json) · [Catatan Week 12](../week-12/README.md)

**Kohor pembanding HDHI.** Arsip publik Kaggle berhasil diunduh tanpa login.
Hash SHA-256 CSV admisi cocok dengan berkas yang dipakai dalam audit.
Dari 15.757 baris mentah, tersisa 14.875 baris setelah deduplikasi. Kohor
analisis terdiri atas 3.998 episode pasien diabetes dengan 234 rawat ulang
yang teramati pada hari ke-1 sampai ke-29 setelah pulang dari unit jantung.
Nomor MRD dipakai sebagai pengenal sementara untuk mengelompokkan episode.
Setiap model dilatih pada data HDHI. Evaluasi memakai lima lipatan luar
yang dikelompokkan berdasarkan MRD, dengan ambang dari validasi internal.
Precision, recall, dan F1 dihitung dari gabungan prediksi lipatan luar.
[Sumber HDHI](https://www.kaggle.com/datasets/ashishsahani/hospital-admissions-data) · [Audit kohor](../../results/hdhi-readmission-pilot/cohort.json) · [Protokol pilot](../../results/README.md#pilot-rawat-inap-ulang-hdhi)

**Replikasi eksploratif.** Untuk menelaah perbedaan dengan preprint Zarghani
(2024), LightGBM diuji dengan split 70/30 per pasien dan per kunjungan,
masing-masing dengan dan tanpa kolom pengenal sebagai fitur. Pemeriksaan
tambahan mencakup GroupKFold lima lipatan per pasien serta 200 ulangan
sampel 300 kunjungan dengan 37 kasus positif per 90 kunjungan uji. Pada
simulasi sampel kecil, proporsi positif ditetapkan untuk menguji salah
satu rekonstruksi yang mendekati metrik preprint. Ambang simulasi
ditetapkan pada 0,5. [Preprint Zarghani (2024)](https://arxiv.org/abs/2406.19980) · [Protokol replikasi](../../results/README.md#percobaan-replikasi-lightgbm-dengan-split-7030)

## Hasil

### Data uji UCI

| Model | Ambang | Precision | Recall | F1 | ROC-AUC | PR-AUC | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NGBoost | 0,131554 | 0,2047 | 0,3917 | 0,2689 | 0,6538 | 0,2065 | 0,2070 |
| LightGBM | 0,161057 | 0,2437 | 0,3755 | 0,2956 | 0,6778 | 0,2353 | 0,2358 |
| TabPFN v2 + ROS | 0,002141 | 0,1337 | 0,6407 | 0,2212 | 0,5796 | 0,1557 | 0,1562 |

Ambang pada tabel dibulatkan untuk penyajian. Inferensi uji TabPFN selesai
di Colab Tesla T4. Pada ambang yang dikunci, TabPFN mendeteksi 1.109 kasus
positif, dengan 7.187 prediksi positif keliru.
[Hasil uji](../../results/four-models-uci-test/test_metrics.csv) · [Arsip hasil validasi](../../results/four-models-colab-subset/validation_threshold_metrics.csv)

### Matriks konfusi LightGBM pada data uji

| Kelas aktual | Prediksi negatif | Prediksi positif |
| --- | ---: | ---: |
| Negatif | 11.230 (TN) | 2.017 (FP) |
| Positif | 1.081 (FN) | 650 (TP) |

LightGBM mendeteksi 650 dari 1.731 kejadian. Dari 2.667 kunjungan yang
diprediksi positif, 650 benar. F1 uji 0,2956 mendekati F1 validasi 0,2970
pada ambang yang sama.

### Perbandingan metrik UCI dan HDHI

| Model | Precision UCI | Recall UCI | F1 UCI | Precision HDHI | Recall HDHI | F1 HDHI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NGBoost | 0,2047 | 0,3917 | 0,2689 | 0,0926 | 0,3333 | 0,1450 |
| LightGBM | 0,2437 | 0,3755 | 0,2956 | 0,0810 | 0,2735 | 0,1250 |
| TabPFN v2 + ROS | 0,1337 | 0,6407 | 0,2212 | 0,0578 | 0,4060 | 0,1011 |

Data uji UCI mencakup 14.978 kunjungan dengan 1.731 kasus positif. Pilot
HDHI mencakup 3.998 episode dengan 234 kasus positif. Prevalensi positif
yang teramati masing-masing 11,56% dan 5,85%.
[Metrik uji UCI](../../results/four-models-uci-test/test_metrics.csv) · [Metrik gabungan HDHI](../../results/hdhi-readmission-pilot/oof_metrics.csv)

### Hasil replikasi eksploratif

Pada split 70/30, F1 tertinggi di kohor utama adalah 0,2908. Pada
GroupKFold, model tanpa pengenal sebagai fitur memperoleh F1 gabungan
0,2890 dan rata-rata ROC-AUC 0,6761. Dalam 200 ulangan sampel kecil,
F1 tertinggi dari kedua varian adalah 0,6400. Tidak ada ulangan
yang mencapai F1 0,80. [Hasil split 70/30](../../results/paper-lightgbm/test_metrics.csv) · [Hasil GroupKFold](../../results/paper-lightgbm-group-kfold/test_metrics.csv) · [Hasil simulasi](../../results/paper-lightgbm-small-samples/summary.csv)

## Pembahasan

LightGBM menghasilkan F1, ROC-AUC dan AP tertinggi di antara ketiga model
pada data uji UCI. Pada prevalensi 11,56%, prediksi positif
keliru pada sebagian kecil kelas negatif dapat menghasilkan cukup banyak
peringatan keliru. Angka LightGBM menunjukkan konsekuensi ini secara langsung,
dengan 2.017 prediksi positif keliru dan precision 0,2437. ROC-AUC 0,6778
menggambarkan pemeringkatan risiko, sedangkan F1 dan AP menunjukkan
keterbatasan dalam menemukan kelas positif. TabPFN mendeteksi lebih banyak
kasus positif daripada LightGBM, dengan precision lebih rendah akibat
banyaknya prediksi positif keliru. Dalam perbandingan ini, TabPFN memakai
subset latih dengan oversampling sehingga cakupan latihnya berbeda dari
NGBoost dan LightGBM.

Zarghani (2024) melaporkan F1 LightGBM sebesar 0,91 pada dataset sumber
yang sama. Preprint menjelaskan proporsi split 70/30. Jumlah kasus
positif di set uji dan cara pemisahan pasien belum dapat diverifikasi
dari rincian tersebut. Dalam replikasi kami, variasi split, penggunaan
kolom pengenal, dan simulasi sampel kecil dengan proporsi positif
sekitar 41% belum menghasilkan F1 0,91. Perbedaan skor belum dapat
diatribusikan pada satu langkah tertentu. [Pembagian data preprint](https://arxiv.org/pdf/2406.19980#page=11) · [Tabel 2 preprint](https://arxiv.org/pdf/2406.19980#page=13)

Data UCI memuat ringkasan kunjungan. Tren laboratorium menjelang pulang
dan ringkasan klinis lengkap belum tersedia dalam berkas UCI. HDHI memberi
pembanding dari rumah sakit lain dengan cakupan khusus kardiologi. Nomor
MRD belum terverifikasi secara independen sebagai pengenal pasien tetap.
Rawat inap ulang di rumah sakit lain tidak tercatat dalam label HDHI.
Perbedaan cakupan, prevalensi, dan protokol evaluasi membatasi perbandingan
angka antarkohor. Karena setiap model dilatih ulang di HDHI, hasil pilot
menggambarkan performa dalam kohor HDHI. Kemampuan model UCI saat diterapkan
langsung ke HDHI masih belum diukur.

Penggunaan ulang partisi uji UCI mengurangi kekuatan klaim konfirmatori.
Penguncian ambang dari validasi mencegah penyesuaian ambang berdasarkan hasil
uji ini. Riwayat penggunaan partisi uji pada tahap sebelumnya tetap membuka
peluang bias adaptif dalam pemilihan eksperimen. Evaluasi pada data dari
periode atau rumah sakit lain yang belum pernah ditelaah dapat menguji
generalisasi secara lebih kuat.

## Kesimpulan

LightGBM memiliki F1 uji tertinggi pada UCI, yaitu 0,2956. NGBoost
memiliki F1 tertinggi pada pilot HDHI, yaitu 0,1450. Pada kedua kohor,
target precision, recall, dan F1 di atas 0,80 belum tercapai.

## Ketersediaan data dan kode

UCI dan HDHI tersedia melalui unduhan langsung. Artikel ini menyajikan
keluaran agregat dari kedua dataset.
[Dataset UCI](https://doi.org/10.24432/C5230J) · [Unduhan HDHI](https://www.kaggle.com/api/v1/datasets/download/ashishsahani/hospital-admissions-data) · [Kode evaluasi uji UCI](../../src/evaluate_uci_test.py) · [Kode audit dan evaluasi HDHI](../../src/hdhi_readmission.py)
