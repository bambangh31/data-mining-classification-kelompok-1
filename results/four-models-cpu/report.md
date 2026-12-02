# Perbandingan empat model

Model: Baseline prior (Dummy_prior), NGBoost, LightGBM, dan TabPFN + RandomOverSampler. Rotation Forest diganti dalam eksperimen aktif ini. Evaluasi pada validation dengan pasien terpisah; runner tidak membaca fitur/target test.

| model | status | accuracy | balanced_accuracy | roc_auc | average_precision | precision | recall | f1 |
|---|---|---|---|---|---|---|---|---|
| Dummy_prior | completed | 0.8899 | 0.5000 | 0.5000 | 0.1101 | 0.0000 | 0.0000 | 0.0000 |
| NGBoost | completed | 0.8899 | 0.5000 | 0.6415 | 0.1994 | 0.0000 | 0.0000 | 0.0000 |
| LightGBM | completed | 0.8903 | 0.5061 | 0.6786 | 0.2340 | 0.5946 | 0.0133 | 0.0259 |
| TabPFN | completed | 0.8895 | 0.4998 | 0.5507 | 0.1301 | 0.0000 | 0.0000 | 0.0000 |

Tabel memakai ambang 0,5. ROC-AUC menjadi metrik ranking utama; AP, precision, recall dan F1 tetap dilaporkan karena kelas positif jarang. Target 0,8–0,9 adalah sasaran ROC-AUC, bukan hasil yang dijamin. Accuracy tinggi baseline dapat disertai recall nol.

LightGBM dan baseline memakai seluruh fitur sparse hasil preprocessing. NGBoost dan TabPFN memakai SVD + scaling yang di-fit pada train asli. Ini membandingkan pipeline; representasi fitur berbeda sehingga bukan isolasi pengaruh algoritma saja.

TabPFN: 500 dari 70,071 baris train asli dipilih sebelum ROS; sesudah ROS menjadi 886 baris, distribusi {'0': 443, '1': 443}. Pembatasan train, jika digunakan, adalah subset terstratifikasi dengan seed tetap dan perlu dipertimbangkan saat membandingkan model yang memakai seluruh train. Validation tidak di-resample. Probabilitas setelah ROS belum dikalibrasi ulang.

Ambang F1 dipilih pada validation dan disimpan di validation_threshold_metrics.csv. Skor pada ambang terpilih memakai data yang sama dengan pemilihan sehingga optimistis, bukan estimasi uji independen. Test proyek pernah dipakai pada eksperimen historis.

Status eksperimen: **completed**. Model gagal tidak mempunyai skor.

## Ambang F1 yang dipilih pada validation

| model | threshold | precision | recall | f1 |
|---|---|---|---|---|
| Dummy_prior | 0.500000 | 0.000000 | 0.000000 | 0.000000 |
| NGBoost | 0.137382 | 0.201269 | 0.344183 | 0.254004 |
| LightGBM | 0.161057 | 0.241418 | 0.385775 | 0.296984 |
| TabPFN | 0.001370 | 0.125096 | 0.589512 | 0.206394 |

Tabel ini menggunakan validation yang juga dipakai memilih ambang; hasilnya bukan estimasi uji independen. AP dan ROC-AUC tidak berubah karena pemilihan ambang.
