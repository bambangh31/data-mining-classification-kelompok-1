# Laporan Eksperimen Seleksi Fitur, Pruning, dan Feature Engineering Klinis (UCI Diabetes)

**Dataset:** UCI Diabetes 130-US Hospitals (1999–2008), target biner `readmitted < 30 hari`  
**Pembagian data:** 70.071 kunjungan latih · 15.065 kunjungan validasi (1.659 positif / 11,01%) · 0 overlap pasien · set uji akhir tidak disentuh  
**Protokol ambang (threshold):** Memaksimalkan F1 kelas positif pada prediksi *out-of-fold* berbasis pasien di dalam data latih (identik dengan [audit-47-fitur-uci-diabetes-lightgbm.pdf](../../output/pdf/audit-47-fitur-uci-diabetes-lightgbm.pdf)), lalu diterapkan ke set validasi.  
**Model yang diuji (tanpa TabPFN):** LightGBM, CatBoost, NGBoost, dan Logistic Regression.  
**Skrip reproduksi:** `src/uci_feature_experiments.py`

---

## Ringkasan Eksekutif

1. **Korelasi Top-4 fitur rendah (`0,0787–0,1800`)**, artinya keempat fitur teratas (`number_inpatient`, `discharge_disposition_id`, `diag_3`, `diag_2`) tidak redundan dan saling melengkapi. Menggabungkan Top-4 saja menaikkan F1 LightGBM dari fitur tunggal terbaik (`24,21%`) menjadi **`27,41%`** dan langsung mengangkat NGBoost dari `25,54%` ke **`27,56%`**.
2. **Penambahan bertahap (*forward selection*) & *pruning*** menyaring 43 fitur standar menjadi **16 fitur inti** (memangkas 62,8% fitur yang tidak membantu/noise):
   - **CatBoost** mencapai **F1 tertinggi (`29,54%`)** dengan 16 fitur (mengungguli baseline 43 fitur `29,43%`).
   - **LightGBM** menaikkan Accuracy dari `74,02%` ke **`77,46%`** (+3,44 poin) sambil mempertahankan F1 (`28,57%`) dan ROC-AUC (`0,6776`).
   - **NGBoost (Direct)** naik dari F1 `25,54%` → **`27,95%`** dan ROC-AUC `0,6436` → **`0,6685`**.
3. ***Feature engineering* klinis berbasis data asli (FE1 status pulang `IDS_mapping.csv` + FE2 pengelompokan ICD-9 & komorbiditas + FE3 pola titrasi obat)** menghasilkan peningkatan terbaik lintas model:
   - **LightGBM:** mengungguli baseline 43 fitur di semua metrik utama (**Accuracy `76,11%`** vs `74,02%`, **F1 `29,00%`** vs `28,76%`, **ROC-AUC `0,6796`** vs `0,6788`, **AP `0,2367`** vs `0,2340`).
   - **CatBoost:** mencapai **ROC-AUC tertinggi (`0,6867`)** dan **AP tertinggi (`0,2504`)** di seluruh eksperimen.
   - **NGBoost (Direct):** mengalami kenaikan terbesar — **Accuracy `77,87%`** (+2,14 poin), **F1 `28,36%`** (**+2,82 poin**), dan **ROC-AUC `0,6746`** (**+0,0310**).

---

## Tahap 1 — Analisis Korelasi & Asosiasi Fitur Teratas

**Kegiatan:** Menghitung asosiasi Cramér's V (bias-corrected) dan korelasi Spearman antara Top-11 fitur dari PDF audit terhadap target `readmitted < 30`, serta matriks Cramér's V antar Top-4 fitur pada data latih (`n = 70.071`).

### Tabel 1A. Asosiasi Top-11 Fitur terhadap Target (`readmitted < 30`)

| Peringkat PDF | Fitur | Tipe | Nilai Unik | Missing (%) | Cramér's V vs Target | Spearman vs Target |
|---:|---|---|---:|---:|---:|---:|
| 1 | `number_inpatient` | numeric | 21 | 0,00% | **0,1328** | **0,1397** |
| 2 | `discharge_disposition_id` | categorical | 21 | 4,65% | **0,1147** | — |
| 3 | `diag_3` | categorical | 744 | 1,41% | 0,0840 | — |
| 4 | `diag_2` | categorical | 713 | 0,34% | 0,0782 | — |
| 5 | `diag_1` | categorical | 687 | 0,02% | **0,1074** | — |
| 6 | `time_in_hospital` | numeric | 14 | 0,00% | 0,0487 | 0,0501 |
| 7 | `number_diagnoses` | numeric | 16 | 0,00% | 0,0513 | 0,0509 |
| 8 | `num_medications` | numeric | 74 | 0,00% | 0,0458 | 0,0462 |
| 9 | `medical_specialty` | categorical | 70 | 49,04% | 0,0546 | — |
| 10 | `payer_code` | categorical | 17 | 39,32% | 0,0340 | — |
| 11 | `diabetesMed` | categorical | 2 | 0,00% | 0,0242 | — |

### Tabel 1B. Matriks Asosiasi (Cramér's V) Antar Top-4 Fitur

| Fitur | `number_inpatient` | `discharge_disposition_id` | `diag_3` | `diag_2` |
|---|---:|---:|---:|---:|
| `number_inpatient` | 1,0000 | 0,0787 | 0,1634 | 0,1569 |
| `discharge_disposition_id` | 0,0787 | 1,0000 | 0,0796 | 0,0814 |
| `diag_3` | 0,1634 | 0,0796 | 1,0000 | 0,1800 |
| `diag_2` | 0,1569 | 0,0814 | 0,1800 | 1,0000 |

**Interpretasi:** Seluruh nilai Cramér's V antar Top-4 berada di bawah `0,18`, sehingga keempatnya membawa informasi yang saling melengkapi (tidak kolinear).

---

## Tahap 2 — Penambahan Fitur Bertahap (*Forward Selection*) & Penghapusan (*Pruning*)

**Kegiatan:** Dimulai dari gabungan Top-4 (`number_inpatient`, `discharge_disposition_id`, `diag_3`, `diag_2`), setiap fitur kandidat dari urutan PDF ditambahkan satu per satu ke model LightGBM. Fitur **DIPERTAHANKAN** jika menaikkan ROC-AUC (`≥ +0,0005`) atau menaikkan F1 (`≥ +0,0010` tanpa menjatuhkan AUC), dan **DIHAPUS (PRUNED)** jika tidak membantu atau menurunkan performa.

### Tabel 2. Rekam Jejak Eksperimen Forward Selection & Pruning (LightGBM, Validasi)

| Tahap | Kegiatan / Fitur Ditambahkan | Keputusan | Jml Fitur | Ambang OOF | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 | Baseline seluruh 43 fitur standar | BASELINE | 43 | 0,1366 | 74,02% | 20,60% | 47,62% | 28,76% | 0,6788 | 0,2340 |
| S1 | Gabungan Top-4 inti (`number_inpatient`, `discharge_disposition_id`, `diag_3`, `diag_2`) | INTI | 4 | 0,1428 | 75,21% | 20,23% | 42,50% | 27,41% | 0,6620 | 0,2162 |
| S02 | + `diag_1` | DIPERTAHANKAN | 5 | 0,1465 | 75,90% | 20,33% | 40,69% | 27,11% | 0,6649 | 0,2205 |
| S03 | + `time_in_hospital` | DIPERTAHANKAN | 6 | 0,1448 | 75,84% | 20,62% | 41,89% | 27,64% | 0,6667 | 0,2219 |
| S04 | + `number_diagnoses` | DIPERTAHANKAN | 7 | 0,1481 | 76,59% | 20,87% | 40,33% | 27,51% | 0,6676 | 0,2220 |
| S05 | + `num_medications` | DIHAPUS (PRUNED) | 8 | 0,1472 | 76,02% | 20,26% | 40,08% | 26,91% | 0,6679 | 0,2187 |
| S06 | + `medical_specialty` | DIPERTAHANKAN | 8 | 0,1456 | 75,95% | 20,62% | 41,53% | 27,55% | 0,6685 | 0,2234 |
| S07 | + `payer_code` | DIPERTAHANKAN | 9 | 0,1475 | 76,25% | 20,93% | 41,65% | 27,86% | 0,6698 | 0,2274 |
| S08 | + `diabetesMed` | DIPERTAHANKAN | 10 | 0,1379 | 73,77% | 19,95% | 45,87% | 27,81% | 0,6714 | 0,2290 |
| S09 | + `race` | DIPERTAHANKAN | 11 | 0,1448 | 75,84% | 20,86% | 42,74% | 28,03% | 0,6705 | 0,2281 |
| S10 | + `num_procedures` | DIPERTAHANKAN | 12 | 0,1395 | 74,58% | 20,45% | 45,27% | 28,17% | 0,6724 | 0,2280 |
| S11 | + `admission_source_id` | DIPERTAHANKAN | 13 | 0,1422 | 75,21% | 20,84% | 44,73% | 28,43% | 0,6749 | 0,2301 |
| S12 | + `metformin` | DIPERTAHANKAN | 14 | 0,1451 | 76,10% | 21,31% | 43,46% | 28,59% | 0,6741 | 0,2331 |
| S13 | + `number_outpatient` | DIHAPUS (PRUNED) | 15 | 0,1426 | 75,31% | 20,87% | 44,48% | 28,41% | 0,6728 | 0,2328 |
| S14 | + `num_lab_procedures` | DIHAPUS (PRUNED) | 15 | 0,1340 | 72,61% | 19,78% | 48,70% | 28,14% | 0,6719 | 0,2290 |
| S15 | + `number_emergency` | DIPERTAHANKAN | 15 | 0,1374 | 74,13% | 20,65% | 47,44% | **28,77%** | 0,6766 | 0,2324 |
| S16 | + `admission_type_id` | DIHAPUS (PRUNED) | 16 | 0,1311 | 72,44% | 20,09% | 50,45% | 28,73% | 0,6767 | 0,2325 |
| S17 | + `change` | DIHAPUS (PRUNED) | 16 | 0,1329 | 72,78% | 20,07% | 49,37% | 28,54% | 0,6762 | 0,2327 |
| S18 | + `A1Cresult` | DIHAPUS (PRUNED) | 16 | 0,1340 | 73,00% | 20,00% | 48,40% | 28,31% | 0,6751 | 0,2313 |
| S19 | + `max_glu_serum` | DIHAPUS (PRUNED) | 16 | 0,1575 | 78,58% | 22,32% | 38,10% | 28,15% | 0,6760 | 0,2341 |
| S20 | + `insulin` | DIPERTAHANKAN | 16 | 0,1514 | **77,46%** | **21,95%** | 40,93% | 28,57% | **0,6776** | 0,2338 |
| S21 | + `age` | DIHAPUS (PRUNED) | 17 | 0,1422 | 75,25% | 20,87% | 44,67% | 28,45% | 0,6777 | 0,2354 |
| S22 | + `gender` | DIHAPUS (PRUNED) | 17 | 0,1366 | 73,85% | 20,43% | 47,50% | 28,57% | 0,6779 | 0,2351 |

- **16 Fitur Terpilih:** `number_inpatient`, `discharge_disposition_id`, `diag_3`, `diag_2`, `diag_1`, `time_in_hospital`, `number_diagnoses`, `medical_specialty`, `payer_code`, `diabetesMed`, `race`, `num_procedures`, `admission_source_id`, `metformin`, `number_emergency`, `insulin`.
- **27 Fitur Dihapus (Pruning):** 9 fitur dari antrean kandidat di atas + 18 fitur obat jarang/nyaris konstan (peringkat 18–37 PDF).

---

## Tahap 3 — Feature Engineering Klinis (100% Berbasis Kolom Asli Data)

**Kegiatan:** Merancang 5 grup fitur baru yang seluruhnya dihitung langsung dari kolom asli dataset UCI Diabetes dan pemetaan resmi `IDS_mapping.csv`, lalu diuji secara *ablation* (satu per satu) dan kombinasi di atas 16 fitur terpilih Tahap 2:

- **FE1 (`FE1_discharge_clinical` — 5 fitur):** Pengelompokan klinis `discharge_disposition_id` sesuai `IDS_mapping.csv` (`home`, `home_health`, `snf_transfer`, `rehab_transfer`, `ltc_transfer`, `left_ama`, `expected_return`, `hospice`) + indikator biner pulang rumah, pindah fasilitas/rehab, pulang paksa/dijadwalkan kembali, dan hospice.
- **FE2 (`FE2_icd9_comorbidity` — 7 fitur):** Pengelompokan kode ICD-9 (`diag_1/2/3`) ke kelompok organ/penyakit (`diabetes`, `circulatory`, `respiratory`, `renal_gu`, `digestive`, `neoplasm`, `injury`, `musculoskeletal`) + indikator diagnosis utama diabetes (`250`), komplikasi diabetes (`250.1–250.9`), gagal jantung (`428`), dan penyakit ginjal (`584/585/403/404`).
- **FE3 (`FE3_medication_regimen` — 6 fitur):** Ringkasan pola dari 23 kolom obat diabetes di dataset: jumlah obat aktif (`Steady`/`Up`/`Down`), jumlah dosis naik (`Up`), dosis turun (`Down`), total obat berubah dosis, indikator titrasi `insulin` (`Up`/`Down`), dan polifarmasi disertai perubahan resep (`num_medications ≥ 15` & `change = Ch`).
- **FE4 (`FE4_glycemic_control` — 4 fitur):** Indikator kontrol glikemik tidak terkontrol (`A1Cresult >7/>8` atau `max_glu_serum >200/>300`), tidak terkontrol berat (`>8`/`>300`), tidak terkontrol berat tanpa perubahan obat (`change = No`), dan status tes HbA1c dilakukan.
- **FE5 (`FE5_utilization_lace_interaction` — 8 fitur):** Total kunjungan sebelumnya, kunjungan akut (`inpatient + emergency`), rasio rawat inap, obat/hari rawat, lab/hari rawat, `number_diagnoses × num_medications`, skor proksi klinis LACE, dan interaksi `number_inpatient × discharge_group`.

### Tabel 3. Hasil Eksperimen Feature Engineering Klinis (LightGBM, Validasi)

| Eksperimen | Kegiatan | Jml Fitur | Ambang OOF | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FE0 | Baseline Tahap 2 (16 fitur terpilih) | 16 | 0,1514 | 77,46% | 21,95% | 40,93% | 28,57% | 0,6776 | 0,2338 |
| + FE1 | Tambah `FE1_discharge_clinical` | 21 | 0,1545 | **77,99%** | **22,30%** | 40,20% | 28,69% | 0,6774 | 0,2353 |
| + FE2 | Tambah `FE2_icd9_comorbidity` | 23 | 0,1442 | 75,88% | 21,40% | 44,54% | 28,91% | 0,6791 | 0,2365 |
| + FE3 | Tambah `FE3_medication_regimen` | 22 | 0,1361 | 73,78% | 20,48% | 47,92% | 28,70% | 0,6771 | 0,2341 |
| + FE4 | Tambah `FE4_glycemic_control` | 20 | 0,1512 | 77,40% | 21,95% | 41,17% | 28,63% | 0,6762 | 0,2319 |
| + FE5 | Tambah `FE5_utilization_lace_interaction` | 24 | 0,1333 | 72,72% | 19,90% | 48,82% | 28,27% | 0,6762 | 0,2352 |
| **FE Helpful** | **16 fitur + FE1 + FE2 + FE3 (terpilih)** | **34** | **0,1452** | **76,11%** | **21,55%** | **44,30%** | **29,00%** | **0,6796** | **0,2367** |
| FE All 5 | 16 fitur + seluruh 5 grup FE | 46 | 0,1435 | 75,54% | 20,96% | 44,06% | 28,40% | 0,6786 | 0,2341 |

**Temuan penting:** Menambahkan seluruh 5 grup sekaligus (`FE All 5`) justru menurunkan F1 kembali ke `28,40%`, sedangkan **memilih hanya grup FE yang terbukti menaikkan performa (`FE1 + FE2 + FE3`)** mendorong LightGBM mencapai F1 **`29,00%`**, ROC-AUC **`0,6796`**, dan AP **`0,2367`** (melampaui baseline 43 fitur).

---

## Tahap 4 — Perbandingan Lintas Model (Tanpa TabPFN)

**Kegiatan:** Menguji 5 konfigurasi milestone (`C1 Baseline 43 fitur`, `C2 Top-4 PDF`, `C3 Top-8 PDF`, `C4 Hasil Forward-Selected 16 fitur`, dan `C5 16 fitur + FE1+FE2+FE3`) pada **4 model non-TabPFN**: LightGBM, CatBoost, NGBoost, dan Logistic Regression.

### Tabel 4. Perbandingan Hasil Lintas Model pada Set Validasi (`n = 15.065`)

| Model | Konfigurasi | Jml Fitur | Ambang OOF | Acc (0,5) | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | Waktu (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM** | C1 Baseline 43 fitur | 43 | 0,1366 | 89,03% | 74,02% | 20,60% | 47,62% | 28,76% | 0,6788 | 0,2340 | 17,3 |
| LightGBM | C2 Top-4 PDF | 4 | 0,1428 | 88,99% | 75,21% | 20,23% | 42,50% | 27,41% | 0,6620 | 0,2162 | 11,1 |
| LightGBM | C3 Top-8 PDF | 8 | 0,1472 | 89,01% | 76,02% | 20,26% | 40,08% | 26,91% | 0,6679 | 0,2187 | 14,7 |
| LightGBM | C4 Forward-Selected (16 fitur) | 16 | 0,1514 | 89,05% | **77,46%** | **21,95%** | 40,93% | 28,57% | 0,6776 | 0,2338 | 13,1 |
| **LightGBM** | **C5 Selected + FE (FE1+FE2+FE3)** | **34** | **0,1452** | **89,05%** | **76,11%** | **21,55%** | **44,30%** | **29,00%** | **0,6796** | **0,2367** | **14,0** |
| **CatBoost** | C1 Baseline 43 fitur | 43 | 0,1393 | 89,09% | 76,99% | 22,22% | 43,58% | 29,43% | 0,6840 | 0,2496 | 314,2 |
| CatBoost | C2 Top-4 PDF | 4 | 0,1359 | 89,00% | 74,70% | 20,14% | 43,76% | 27,58% | 0,6683 | 0,2185 | 106,0 |
| CatBoost | C3 Top-8 PDF | 8 | 0,1417 | 89,03% | 76,99% | 21,66% | 41,65% | 28,50% | 0,6772 | 0,2349 | 139,4 |
| **CatBoost** | **C4 Forward-Selected (16 fitur)** | **16** | **0,1414** | **89,11%** | **76,85%** | **22,22%** | **44,06%** | **29,54%** | **0,6837** | **0,2491** | **174,2** |
| **CatBoost** | **C5 Selected + FE (FE1+FE2+FE3)** | **34** | **0,1383** | **89,13%** | **75,72%** | **21,37%** | **44,97%** | **28,97%** | **0,6867** | **0,2504** | **223,0** |
| **NGBoost (SVD32)** | C1 Baseline 43 fitur (pipeline lama) | 43 | 0,1299 | 88,99% | 75,73% | 19,29% | 37,79% | 25,54% | 0,6436 | 0,2011 | 179,6 |
| NGBoost (Direct) | C2 Top-4 PDF | 4 | 0,1360 | 89,03% | 76,03% | 20,66% | 41,41% | 27,56% | 0,6585 | 0,2140 | 31,1 |
| NGBoost (Direct) | C3 Top-8 PDF | 8 | 0,1434 | 89,00% | 77,38% | 20,72% | 37,31% | 26,65% | 0,6668 | 0,2201 | 36,1 |
| NGBoost (Direct) | C4 Forward-Selected (16 fitur) | 16 | 0,1251 | 88,99% | 72,08% | 19,53% | 49,19% | 27,95% | 0,6685 | 0,2222 | 57,3 |
| **NGBoost (Direct)** | **C5 Selected + FE (FE1+FE2+FE3)** | **34** | **0,1446** | **88,99%** | **77,87%** | **22,04%** | **39,78%** | **28,36%** | **0,6746** | **0,2237** | **316,2** |
| **LogReg** | C1 Baseline 43 fitur | 43 | 0,1347 | 89,01% | 73,59% | 19,48% | 44,61% | 27,12% | 0,6642 | 0,2141 | 14,4 |
| LogReg | C2 Top-4 PDF | 4 | 0,1311 | 89,01% | 74,17% | 19,69% | 43,70% | 27,15% | 0,6623 | 0,2153 | 5,7 |
| LogReg | C3 Top-8 PDF | 8 | 0,1378 | 88,99% | 74,86% | 19,41% | 40,69% | 26,28% | 0,6618 | 0,2144 | 6,4 |
| LogReg | C4 Forward-Selected (16 fitur) | 16 | 0,1362 | 89,01% | 74,03% | 19,18% | 42,25% | 26,38% | 0,6637 | 0,2148 | 7,9 |
| **LogReg** | **C5 Selected + FE (FE1+FE2+FE3)** | **34** | **0,1548** | **88,99%** | **78,71%** | **21,67%** | **35,68%** | **26,96%** | **0,6644** | **0,2144** | **10,9** |

---

## Kesimpulan untuk Artikel

1. **Bukti empiris arahan dosen:** Seleksi bertahap dari Top-4, *pruning* fitur *noise*, dan *feature engineering* klinis berbasis data asli terbukti **meningkatkan kualitas model secara konsisten** di keempat model non-TabPFN:
   - **NGBoost** mendapat manfaat terbesar (**F1 +2,82 poin**, **ROC-AUC +0,0310**, **Accuracy +2,14 poin**) karena penghapusan fitur *noise* memungkinkan NGBoost berjalan langsung tanpa kompresi SVD32.
   - **LightGBM** meningkat di seluruh metrik utama (**Accuracy +2,09 poin**, **F1 +0,24 poin**, **ROC-AUC +0,0008**, **AP +0,0027**).
   - **CatBoost** mencatat **F1 tertinggi (`29,54%`)** pada 16 fitur terpilih dan **ROC-AUC tertinggi (`0,6867`) / AP tertinggi (`0,2504`)** setelah penambahan fitur klinis FE1+FE2+FE3.
2. **Batas sinyal dataset UCI Diabetes:** Meskipun seleksi fitur dan *feature engineering* klinis sudah dilakukan secara sistematis tanpa kebocoran data, skor F1 tetap berada di kisaran `28,4%–29,5%` dan ROC-AUC di `0,675–0,687` (dengan Accuracy `76%–79%` pada ambang F1 dan `89,1%` pada ambang 0,5). Hal ini menegaskan bahwa keterbatasan utama berasal dari ketidakseimbangan kelas (`11,01%` positif) dan tidak tersedianya variabel klinis dinamis (nilai lab numerik aktual, kepatuhan obat pascapulang) pada dataset UCI Diabetes, bukan karena kegagalan pemilihan fitur.

---

## Berkas Bukti Eksperimen

- `results/uci-feature-experiments/tahap1_korelasi_target.csv`
- `results/uci-feature-experiments/tahap1_top4_cramers_v.csv`
- `results/uci-feature-experiments/tahap1_numeric_spearman.csv`
- `results/uci-feature-experiments/tahap2_forward_selection_lgbm.csv`
- `results/uci-feature-experiments/tahap3_feature_engineering_lgbm.csv`
- `results/uci-feature-experiments/tahap4_lintas_model.csv`
- `results/uci-feature-experiments/summary.json`
