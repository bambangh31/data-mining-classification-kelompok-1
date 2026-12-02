# Hasil eksperimen

- [Evaluasi uji UCI dengan ambang terkunci](#evaluasi-uji-uci-dengan-ambang-terkunci)
- `four-models-colab-subset/`: hasil empat model pada GPU Tesla T4, dengan
  TabPFN v2 + ROS memakai subset 5.000 baris train asli. Lihat tabel di bawah.
- `four-models-cpu/`: eksperimen CPU Baseline prior, NGBoost, LightGBM dan
  TabPFN v2 + ROS; TabPFN memakai subset 500 baris train asli sebelum ROS
  pada CPU, sementara model lain memakai seluruh train. Evaluasi validation.
  Lihat [protokol](../docs/four-models.md).
- `four-models/`: lokasi output default runner empat model untuk eksekusi baru.
- `dataset/`: profil asli, kamus, contoh subset data dan grafik karakteristik.
- `week-11/`: baseline prior, NGBoost/Rotation Forest, metrik diskriminasi dan kalibrasi validation.
- `revisi-dosen/`: perbandingan NGBoost sebelum/sesudah random oversampling pada train,
  metrik validation, distribusi kelas, dan jawaban pemakaian data train.
- `archive/week-11-lr-rf/`: hasil eksperimen lama LR/RF dengan pipeline berbeda; bukan perbandingan terkontrol.

- `metrics/`: tabel metrik dan konfigurasi percobaan.
- `figures/`: grafik dan confusion matrix.
- `preprocessing/`: laporan agregat, missing value dan metadata preprocessing,
  bukan skor model. Dataset/matriks berada lokal di data/processed.

Setiap hasil perlu menyebutkan versi data/kode, algoritma, parameter, dan
jenis set evaluasi (validasi, CV, atau uji final). Isi hanya dari eksekusi nyata.

## Evaluasi uji UCI dengan ambang terkunci

Ada 14.978 kunjungan uji dan 1.731 kasus positif (11,56%). Audit `patient_nbr`
menemukan nol irisan pada masing-masing pasangan train, validasi, dan test.
Ambang diperiksa dari prediksi validasi dalam arsip Colab dan disimpan sebelum
pembacaan fitur dan label uji. Model diambil dari arsip yang sama. Set uji UCI
ini pernah dipakai pada Week 12, sehingga evaluasi berisiko mengalami bias
adaptif akibat penggunaan ulang set uji.

| Model | Ambang | Precision | Recall | F1 | ROC-AUC | PR-AUC | AP | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NGBoost | 0,131554 | 0,2047 | 0,3917 | 0,2689 | 0,6538 | 0,2065 | 0,2070 | 10.613 | 2.634 | 1.053 | 678 |
| LightGBM | 0,161057 | 0,2437 | 0,3755 | 0,2956 | 0,6778 | 0,2353 | 0,2358 | 11.230 | 2.017 | 1.081 | 650 |
| TabPFN v2 + ROS | 0,002141 | 0,1337 | 0,6407 | 0,2212 | 0,5796 | 0,1557 | 0,1562 | 6.060 | 7.187 | 622 | 1.109 |

PR-AUC memakai integrasi trapesium.

Inferensi TabPFN selesai di Colab Tesla T4. CSV dari Colab memuat ambang
validasi yang sama dengan protokol terkunci. Dua baris NGBoost dan LightGBM
cocok dengan hasil sebelumnya. LightGBM unggul pada F1, ROC-AUC, dan AP.
TabPFN memiliki recall tertinggi, dengan 1.109 kasus terdeteksi dan 7.187
prediksi positif keliru. Ketiga model belum memenuhi target 0,80 pada
precision, recall, F1, dan ROC-AUC secara bersamaan.

[Notebook evaluasi TabPFN](../notebooks/06_uci_test_tabpfn.ipynb) ·
[Protokol terkunci](four-models-uci-test/frozen_protocol.json) ·
[CSV hasil uji](four-models-uci-test/test_metrics.csv) ·
[Draf artikel IMRAD](../docs/artikel/artikel-imrad-tiga-model.md).

## Pilot rawat inap ulang Zigong

Pilot mencakup 431 pasien gagal jantung dengan diabetes yang tercatat pulang
hidup dan memenuhi aturan konsistensi tindak lanjut. Ada 46 rawat inap ulang
yang tercatat pada hari 1–29 setelah pulang. Interval dihitung dengan
mengurangi `dischargeDay` dari waktu rawat inap ulang yang dihitung sejak
masuk. Kejadian dan tindak lanjut yang ambigu dikeluarkan. Nomor pasien,
variabel kematian, dan hasil tindak lanjut tidak menjadi prediktor.
[Audit kohor](zigong-readmission-pilot/cohort.json) ·
[Dokumentasi data](../data/README.md#dua-kohor-gagal-jantung-yang-ditinjau)

Lima lipatan luar dipisah menurut ID pasien. Untuk setiap lipatan, ambang
selain baseline dipilih pada bagian validasi internal. TabPFN v2 memakai
satu estimator dan RandomOverSampler pada bagian latih tiap lipatan.

| Model | Precision | Recall | F1 | Rata-rata ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Baseline prior | 0,0000 | 0,0000 | 0,0000 | 0,5000 |
| NGBoost | 0,1163 | 0,2174 | 0,1515 | 0,5220 |
| LightGBM | 0,0625 | 0,0652 | 0,0638 | 0,4976 |
| TabPFN v2 + ROS | 0,0736 | 0,3696 | 0,1227 | 0,4816 |

Pilot belum mencapai target 0,80. Hasil ini terbatas pada kohor gagal
jantung dengan diabetes di Zigong. [Metrik gabungan](zigong-readmission-pilot/oof_metrics.csv) ·
[Metrik per lipatan](zigong-readmission-pilot/fold_metrics.csv).
Ulangi secara lokal dengan `python -m src.zigong_readmission --source <ZIP-yang-diunduh-dari-PhysioNet>`.

## Pilot rawat inap ulang HDHI

Pilot Hero DMC Heart Institute mencakup 3.998 kepulangan pasien diabetes,
dengan 234 kejadian rawat inap ulang teramati dalam 1–29 hari di unit yang
sama. Nomor MRD dipakai sebagai pengenal pasien sementara. Asumsi itu belum
dikonfirmasi oleh penyedia data. Detail pemilihan kohor ada pada
[dokumentasi data](../data/README.md#hospital-admissions-data-hero-dmc-heart-institute)
dan [hasil audit](hdhi-readmission-pilot/cohort.json).

Prediksi evaluasi berasal dari lima lipatan luar yang dipisah menurut MRD.
Pada tiap lipatan, ambang model selain Baseline prior dipilih dengan
memaksimalkan F1 pada bagian validasi di dalam data pengembangan lipatan.
Semua metrik positif memakai label sementara yang dibentuk dari kunjungan
setelah pulang. Oversampling diterapkan pada subset 500 baris latih TabPFN
v2 dengan satu estimator pada CPU. Kepulangan dan pasien di luar unit ini
tidak tercakup dalam label, sehingga hasil pilot berlaku pada cakupan HDHI.

| Model | Precision | Recall | F1 | Rata-rata ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Baseline prior | 0,0000 | 0,0000 | 0,0000 | 0,5000 |
| NGBoost | 0,0926 | 0,3333 | 0,1450 | 0,6156 |
| LightGBM | 0,0810 | 0,2735 | 0,1250 | 0,5854 |
| TabPFN v2 + ROS | 0,0578 | 0,4060 | 0,1011 | 0,5423 |

NGBoost mendapat F1 dan rata-rata ROC-AUC tertinggi. Tidak ada model yang
mencapai target 0,80. Distribusi kasus dan cakupan tindak lanjut berbeda dari
UCI, sehingga angka kedua kohor tidak langsung mengukur keunggulan salah
satu dataset.

[Metrik gabungan](hdhi-readmission-pilot/oof_metrics.csv) ·
[Metrik per lipatan](hdhi-readmission-pilot/fold_metrics.csv).
Jalankan `python -m src.hdhi_readmission` untuk mengulang pilot.

## Hasil Colab 20 November 2026

Validasi ketiga model selesai. NGBoost dan LightGBM dilatih pada
70.071 baris train asli. TabPFN v2 memakai subset terstratifikasi 5.000 baris
yang menjadi 8.864 baris setelah RandomOverSampler, dengan 4.432 baris per
kelas. Validasi memakai 15.065 baris dari pasien yang terpisah dari train dan
mempertahankan distribusi kelas asli. Percobaan ini hanya mengevaluasi validasi.

| Model | Ambang | Precision | Recall | F1 | ROC-AUC | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NGBoost | 0,1316 | 0,1907 | 0,3797 | 0,2539 | 0,6415 | 0,1993 |
| LightGBM | 0,1611 | 0,2414 | 0,3858 | **0,2970** | **0,6786** | **0,2340** |
| TabPFN v2 + ROS (subset) | 0,0021 | 0,1330 | **0,6793** | 0,2225 | 0,5900 | 0,1517 |

Ambang setiap model dipilih dengan memaksimalkan F1 pada set validasi yang sama
dengan tabel, sehingga precision, recall dan F1
ini adalah hasil validasi sesudah pemilihan ambang. LightGBM memperoleh F1,
ROC-AUC dan average precision tertinggi. TabPFN menemukan 1.127 dari 1.659 kasus
positif, dengan 7.344 prediksi positif keliru. Target 0,8–0,9 belum tercapai.

Sumber hasil dari ZIP Colab yang diunduh setelah pelatihan.
[Metrik pada ambang terpilih](four-models-colab-subset/validation_threshold_metrics.csv) ·
[Metrik pada ambang 0,5](four-models-colab-subset/validation_metrics.csv) ·
[Konfigurasi eksperimen](four-models-colab-subset/experiment.json) ·
[Metadata runtime](four-models-colab-subset/colab_run.json).

## Percobaan replikasi LightGBM dengan split 70/30

Preprint Zarghani melaporkan F1 0,91 untuk LightGBM. Percobaan ini memakai
dataset UCI, split 70/30, one-hot encoding, standardisasi dari data latih,
serta parameter bawaan LightGBM. Karena rincian split dan konfigurasi
akhir kurang lengkap, percobaan memakai seed 42, target `<30` versus
`NO` atau `>30`, dan dua pembagian, yaitu per pasien dan per
kunjungan. Kedua pembagian diuji dengan dan tanpa dua kolom pengenal
yang dicantumkan dalam tabel SHAP. [Preprint Zarghani](https://arxiv.org/abs/2406.19980)

| Kohor | Split | ID sebagai fitur | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Proyek | Pasien | Tidak | 0,2052 | 0,4968 | 0,2904 | 0,6807 |
| Proyek | Pasien | Ya | 0,1983 | 0,5451 | 0,2908 | 0,6816 |
| Proyek | Kunjungan | Tidak | 0,2157 | 0,4273 | 0,2867 | 0,6741 |
| Proyek | Kunjungan | Ya | 0,2010 | 0,5018 | 0,2871 | 0,6786 |
| Baris lengkap | Pasien | Tidak | 0,2857 | 0,1290 | 0,1778 | 0,5763 |
| Baris lengkap | Pasien | Ya | 0,2222 | 0,0645 | 0,1000 | 0,5432 |
| Baris lengkap | Kunjungan | Tidak | 0,1111 | 1,0000 | 0,2000 | 0,5803 |
| Baris lengkap | Kunjungan | Ya | 0,2000 | 0,1765 | 0,1875 | 0,5547 |

Ambang dipilih dengan F1 maksimum pada validasi internal, lalu model
dilatih ulang pada bagian latih 70% sebelum diuji. CSV juga memuat
hasil pada ambang 0,5. Pada kohor proyek, pembagian per kunjungan
membuat 8.777 pasien muncul di kedua partisi. Pembagian per pasien
menghasilkan nol irisan. Uji sensitivitas untuk pembuangan baris
bernilai hilang menyisakan 1.043 baris lengkap mentah dari 101.766,
dan 1.036 kunjungan memenuhi aturan kelayakan proyek. Percobaan
ini bersifat eksploratif dan belum mereproduksi F1 0,91.
[Metrik lengkap](paper-lightgbm/test_metrics.csv) ·
[Konfigurasi](paper-lightgbm/experiment.json) ·
[Skrip](../src/paper_lightgbm.py).

Pembacaan CSV dengan pengaturan bawaan pandas, diikuti penggantian
`?` dan `dropna()`, menyisakan nol baris. Pengaturan bawaan pandas
menandai `None` di kolom hasil lab sebagai NA. Dengan
`keep_default_na=False`, penggantian `?` dan `dropna()`
menyisakan 1.043 baris, termasuk 100 kasus `<30`. Split 30% akan
menghasilkan sekitar 313 baris uji sebelum penerapan aturan
kelayakan proyek. Angka ini belum mendukung hipotesis bahwa 90
baris uji berasal dari pembuangan semua baris dengan `?` saja.

### Validasi silang berdasarkan pasien

GroupKFold lima lipatan mempertahankan nol irisan pasien antara train dan
test. Ambang tiap lipatan dipilih pada validasi internal. Precision,
recall, dan F1 dihitung dari matriks konfusi gabungan, sedangkan
ROC-AUC dirata-ratakan antar lipatan.

| Kohor | ID sebagai fitur | Precision | Recall | F1 | Rata-rata ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Proyek | Tidak | 0,2139 | 0,4451 | 0,2890 | 0,6761 |
| Proyek | Ya | 0,2308 | 0,3972 | 0,2920 | 0,6792 |
| Baris lengkap | Tidak | 0,1341 | 0,3500 | 0,1939 | 0,6564 |
| Baris lengkap | Ya | 0,1260 | 0,3300 | 0,1823 | 0,6548 |

Jalankan kembali dengan `python -m src.paper_lightgbm --group-kfold`.
[Metrik per lipatan](paper-lightgbm-group-kfold/test_metrics.csv) ·
[Konfigurasi](paper-lightgbm-group-kfold/experiment.json).

### Uji pengaruh definisi kelas positif

Pembagian, preprocessing, dan model yang sama dijalankan ulang dengan
`<30` dan `>30` digabung sebagai kelas positif. Pada kohor proyek dengan
split per pasien dan tanpa ID sebagai fitur, kedua target dievaluasi pada
30.043 kunjungan yang sama. Ambang dipilih masing-masing dari validasi.

| Target | Kasus positif uji | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rawat inap ulang <30 hari | 3.390 (11,28%) | 0,2052 | 0,4968 | 0,2904 | 0,6807 |
| Rawat inap ulang kapan saja | 14.117 (46,99%) | 0,5332 | 0,8996 | 0,6695 | 0,6996 |

F1 tertinggi dengan label gabungan adalah 0,7177 pada 311 kunjungan uji
dari subset baris lengkap, dengan ID sebagai fitur dan 16 pasien muncul
di kedua partisi. Uji ini menilai pengaruh definisi label. Definisi label
dan komposisi set uji yang menghasilkan F1 0,91 pada preprint masih belum
terverifikasi. [Metrik label gabungan](paper-lightgbm-any-readmission/test_metrics.csv) ·
[Konfigurasi](paper-lightgbm-any-readmission/experiment.json).

### Simulasi set uji kecil

Setiap ulangan mengambil 300 kunjungan secara acak dari kohor proyek,
terdiri atas 123 kasus `<30` dan 177 kasus negatif. Pembagian 70/30
terstratifikasi menghasilkan 37 positif dari 90 kunjungan uji. Kedua
varian LightGBM memakai sampel dan pembagian yang sama, parameter bawaan,
serta ambang 0,5. Pembagian ini berbasis kunjungan, sehingga pasien
dapat muncul pada kedua partisi. Proporsi positif ditetapkan untuk
simulasi dan lebih tinggi daripada proporsi asli UCI.

| Varian | Median F1 | F1 tertinggi | Median ROC-AUC | ROC-AUC tertinggi | Ulangan F1 ≥ 0,80 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tanpa ID | 0,4412 | 0,6061 | 0,5576 | 0,7318 | 0/200 |
| Dengan ID | 0,4375 | 0,6400 | 0,5561 | 0,7435 | 0/200 |

Rekonstruksi LightGBM dengan 35 TP, 5 FP, 2 FN, dan 48 TN
akan membutuhkan ROC-AUC minimal 0,8567 jika matriks tersebut
dihasilkan dengan satu ambang dari skor yang sama. Setiap TP
berada di atas ambang dan setiap TN di bawahnya, sehingga
sedikitnya 35 × 48 dari 37 × 53 pasangan positif–negatif
terurut dengan benar. Angka tersebut adalah batas dari contoh,
sementara paper tidak melaporkan ROC-AUC di Tabel 2.
[Tabel 2 paper](https://arxiv.org/pdf/2406.19980#page=13)

Jalankan kembali dengan `python -m src.paper_lightgbm_small_samples`.
[Ringkasan](paper-lightgbm-small-samples/summary.csv) ·
[Metrik per ulangan](paper-lightgbm-small-samples/trial_metrics.csv) ·
[Konfigurasi](paper-lightgbm-small-samples/experiment.json).

## Percobaan fitur tambahan saat pasien pulang

Konfigurasi LightGBM dari Colab dilatih ulang dengan split yang sama. Tiga
kelompok fitur dicoba satu per satu dan digabungkan. Kelompok riwayat mencakup
total, kombinasi dan proporsi kunjungan sebelumnya. Kelompok diagnosis mencakup
awalan kode dan kelompok numerik. Kelompok obat dan perawatan mencakup jumlah
obat diabetes aktif, perubahan dosis serta jumlah obat dan tes per hari rawat.
ID dipakai untuk mencocokkan baris dan memeriksa pemisahan pasien. Encoder
diagnosis hanya di-fit pada train.

| Fitur LightGBM | ROC-AUC | Average precision | F1 | Precision maksimum pada recall ≥ 0,80 |
| --- | ---: | ---: | ---: | ---: |
| Asli | 0,6786 | 0,2340 | **0,2970** | 0,1416 |
| Asli + riwayat kunjungan | 0,6780 | 0,2341 | 0,2910 | 0,1430 |
| Asli + pengelompokan diagnosis | **0,6796** | **0,2365** | 0,2939 | 0,1416 |
| Asli + obat dan perawatan | 0,6795 | 0,2348 | 0,2940 | **0,1438** |
| Semua fitur | 0,6788 | 0,2345 | 0,2929 | 0,1422 |

Pengelompokan diagnosis memberi kenaikan kecil pada ROC-AUC dan average
precision, sementara fitur asli tetap memberi F1 tertinggi. Seluruh angka
berasal dari validation. F1 dihitung pada ambang yang dipilih pada set yang
sama. [Metrik lengkap](discharge-features/validation_metrics.csv) ·
[Konfigurasi](discharge-features/experiment.json).

Jalankan ulang dengan `python -m src.discharge_features` dari root proyek
setelah split preprocessing dan metadata eksperimen Colab tersedia.

### Percobaan SMOTENC

Pada split proyek yang sama, LightGBM dengan fitur kategorikal native mendapat
ROC-AUC 0,6564 dan F1 0,2759 sebelum resampling. SMOTENC hanya diterapkan pada
train. Pada rasio minoritas terhadap mayoritas 0,5, ROC-AUC/F1 menjadi
0,6453/0,2606. Pada rasio 1,0, hasilnya 0,6364/0,2507. Ambang dipilih dengan
F1 maksimum pada validation. Konfigurasi one-hot LightGBM dari Colab tetap
lebih baik menurut kedua metrik. [Metrik lengkap](discharge-features/lightgbm_smotenc_validation.csv)

### Percobaan memakai tiga label asli saat pelatihan

LightGBM dilatih pada pembagian pasien dan fitur yang sama. Model multikelas
memprediksi `NO`, `>30`, dan `<30`. Model dua tahap mengalikan peluang rawat
inap ulang kapan saja dengan peluang `<30` bersyarat pada rawat inap ulang.
Semua varian dinilai pada target biner `<30` yang sama. Model dua tahap
mencapai ROC-AUC 0,6807 dan F1 0,2942. F1 LightGBM biner tetap tertinggi,
yaitu 0,2970. [Metrik lengkap](discharge-features/lightgbm_readmission_labels_validation.csv)

### Percobaan encoding risiko berdasarkan kategori

LightGBM menerima 21 fitur tambahan berupa proporsi rawat inap ulang `<30`
yang dihaluskan untuk kategori diagnosis, layanan, dan beberapa kombinasinya.
Setiap baris latih menerima encoding dari empat fold lain dalam skema lima
fold yang dikelompokkan per pasien. Encoding validation memakai train saja.
Dengan ambang F1 maksimum yang dipilih pada validation, ROC-AUC naik dari
0,6786 menjadi 0,6821 dan recall naik dari 0,3858 menjadi 0,4503. Precision
turun dari 0,2414 menjadi 0,2208, dan F1 berubah dari 0,2970 menjadi 0,2963.
Precision maksimum pada recall ≥ 0,80 adalah 0,1443 untuk varian tambahan.
[Metrik lengkap](discharge-features/lightgbm_risk_encoding_validation.csv) ·
[Konfigurasi](discharge-features/lightgbm_risk_encoding_experiment.json)

### Percobaan jaringan saraf dengan embedding kategori

Pada split pasien yang sama, jaringan saraf dengan embedding untuk fitur
kategorikal memperoleh F1 0,2677 dan ROC-AUC 0,6562. Versi berbobot kelas
mencapai recall 0,5298 dengan precision 0,1789. Gabungan prediksi kedua versi
dan LightGBM dengan bobot sama menghasilkan F1 0,2867 dan ROC-AUC 0,6768.
Ketika recall minimal 0,80, precision terbesar di antara varian ini adalah
0,1458 dari gabungan prediksi. Ambang F1 dipilih pada validation yang sama.
[Metrik lengkap](discharge-features/readmission_embeddings_validation.csv) ·
[Konfigurasi](discharge-features/readmission_embeddings_experiment.json)

## Bobot kelas dan kelayakan target pada UCI

NGBoost dan LightGBM dilatih ulang pada split proyek dengan bobot kasus
positif 2,7920 dan bobot negatif 1,0. Bobot positif dihitung sebagai akar
rasio negatif terhadap positif pada data latih. TabPFN v2 + ROS dinilai
dari prediksi validasi Colab yang tersimpan. Semua ambang diperiksa pada
15.065 kunjungan validasi. F1 pada tabel memakai ambang F1 maksimum.

| Model | Konfigurasi | F1 | ROC-AUC | Precision maksimum pada recall ≥ 0,80 |
| --- | --- | ---: | ---: | ---: |
| NGBoost | Referensi Colab | 0,2539 | 0,6415 | 0,1354 |
| NGBoost | Bobot kelas | 0,2556 | 0,6429 | 0,1349 |
| LightGBM | Referensi Colab | 0,2970 | 0,6786 | 0,1416 |
| LightGBM | Bobot kelas | 0,2914 | 0,6787 | 0,1438 |
| TabPFN v2 + ROS | Referensi Colab | 0,2225 | 0,5900 | 0,1250 |

Jumlah ambang yang memberi precision dan recall sama-sama di atas 0,80
adalah nol pada setiap konfigurasi. Eksperimen ini memakai data validasi.
[Hasil lengkap](readmission-class-weights/validation_metrics.csv) ·
[Konfigurasi](readmission-class-weights/experiment.json) ·
[Skrip](../src/readmission_class_weights.py).

## Pilot sintetis AgentDS Healthcare

Pilot ini menggunakan 1.372 kunjungan berlabel dengan diagnosis utama
`DiabetesComp` dari AgentDS Healthcare. Target memakai `readmit_30d`
sebagaimana dirilis. Tabel fitur tidak menyediakan selisih hari untuk
memeriksa batas hari ke-30. Tiga partisi dipisah menurut ID pasien,
masing-masing 951 kunjungan latih, 208 validasi, dan 213 uji.
Set uji berisi 95 kasus positif. Ambang dipilih dengan F1 maksimum
pada validasi. TabPFN v2 memakai satu estimator pada CPU dan subset
terstratifikasi 500 kunjungan latih, menjadi 584 baris setelah ROS.

| Model | Precision | Recall | F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| NGBoost | 0,5306 | 0,8211 | 0,6446 | 0,6629 |
| LightGBM | 0,4659 | 0,8632 | 0,6052 | 0,6256 |
| TabPFN v2 + ROS | 0,5851 | 0,5789 | 0,5820 | 0,6266 |

Tidak ada model yang melampaui 0,80 pada keempat metrik. Pilot
mengukur performa dalam kohor sintetis AgentDS.
[Dokumentasi AgentDS](https://agentds.org/domains/healthcare) ·
[Metrik uji](agentds-readmission/test_metrics.csv) ·
[Konfigurasi](agentds-readmission/experiment.json).

Jalankan ulang dengan `python -m src.agentds_readmission`.

Pada pemeriksaan fitur catatan pulang sintetis, NGBoost dibandingkan
pada 208 kunjungan validasi yang sama. TF-IDF unigram dan bigram
serta reduksi SVD 16 komponen dipelajari dari data latih. Ambang
dipilih dengan F1 maksimum di validasi untuk kedua varian.
Penambahan catatan pulang mengubah F1 validasi dari 0,6696 ke
0,6494 dan ROC-AUC dari 0,7175 ke 0,6848. Pemeriksaan ini hanya
menggunakan bagian latih dan validasi.

## Uji dataset alternatif Early Stage Diabetes Risk Prediction

Dataset UCI ini memakai jawaban kuesioner dari satu rumah sakit di Sylhet,
Bangladesh, dengan tujuan memprediksi label positif/negatif diabetes tahap
awal. CSV resmi memiliki 520 baris dan 16 fitur. Setelah 269 baris identik
dikeluarkan, tersisa 251 profil unik, dengan 173 positif dan 78 negatif.
[Sumber dataset dan lisensi CC BY 4.0](https://archive.ics.uci.edu/dataset/529/early)

Keempat model memakai validasi silang terstratifikasi lima fold dengan seed
42. Setiap profil muncul sekali pada bagian evaluasi. RandomOverSampler
diterapkan pada data latih TabPFN di setiap fold. Ambang 0,5 ditetapkan sebelum
evaluasi. Precision, recall, dan F1 dihitung dari gabungan prediksi bagian
evaluasi. ROC-AUC dirata-ratakan antar-fold.

| Model | Ambang | Precision | Recall | F1 | ROC-AUC rata-rata |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline prior | 0,5000 | 0,6892 | 1,0000 | 0,8160 | 0,5000 |
| NGBoost | 0,5000 | 0,9128 | 0,9075 | 0,9101 | 0,9502 |
| LightGBM | 0,5000 | 0,9086 | 0,9191 | 0,9138 | 0,9654 |
| TabPFN v2 + ROS | 0,5000 | **0,9270** | 0,9538 | **0,9402** | **0,9724** |

Baseline prior memprediksi semua profil sebagai positif karena kelas positif
dominan. NGBoost, LightGBM, dan TabPFN melewati 0,90 pada ketiga metrik.
Interpretasi terbatas pada sampel satu rumah sakit dan validasi silang internal.
CSV tidak menyediakan pengenal pasien untuk memeriksa kunjungan berulang.
Pemakaian dataset sebagai topik proyek memerlukan keputusan kelompok dan dosen
karena target berubah dari rawat inap ulang menjadi label diabetes tahap awal.

Jalankan ulang dengan `python -m src.early_diabetes`. Skrip mengambil CSV
resmi UCI bila salinan lokal belum tersedia.
[Metrik keseluruhan](early-diabetes/oof_metrics.csv) ·
[Metrik per fold](early-diabetes/fold_metrics.csv) ·
[Konfigurasi](early-diabetes/experiment.json).
