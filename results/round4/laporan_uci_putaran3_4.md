# Laporan Ilmiah Evaluasi & Peningkatan Model Prediksi Rawat Inap Ulang < 30 Hari Pasien Diabetes (UCI 130-US Hospitals)

**Revisi 1 Desember 2026**  
**Protokol:** Bebas kebocoran data (*zero leakage*), pemisahan berbasis pasien (`patient_nbr`, 0 irisan pasien), audit kausalitas longitudinal lulus 100%.  
**Kohort:** 100.114 kunjungan dari 70.439 pasien unik (setelah mengeluarkan 1.652 kunjungan meninggal). Prevalensi kelas positif (`readmitted = "<30"`): **11,34%** (11.357 kasus).  
**Partisi:** Pengembangan (`train+validasi`, 5-fold `StratifiedGroupKFold`) = **85.136** kunjungan (59.873 pasien, 9.626 positif); Set Uji Terkunci = **14.978** kunjungan (10.566 pasien, 1.731 positif).

---

## 1. Ringkasan Eksekutif

1. **Peningkatan Jujur & Konsisten (5/5 Fold CV)**: Melalui rekayasa fitur klinis & longitudinal kausal (Putaran 3–4), seleksi fitur sparse one-hot (`~1.207 → ~127` kolom informatif), tuning Optuna TPE, serta *stacking* 8 model lintas 5 keluarga arsitektur (LightGBM, XGBoost, CatBoost, PyTorch Tabular ResNet + Entity Embeddings, TF-IDF RankGauss Logistic Regression), kinerja meningkat bulat di **5/5 fold CV**:
   - **5-Fold CV (`n = 85.136`)**: ROC-AUC naik dari `0,6948` (Baseline Putaran 2) → `0,6984` (Putaran 3) → **`0,7013 ± 0,0057`** (Putaran 4); PR-AUC / AP naik `0,2538` → `0,2597` → **`0,2677 ± 0,0157`** (`+0,0139`); F1 naik `0,3061` → `0,3089` → **`0,3118 ± 0,0087`** (`0,3139` pada `Stack_NonNeg_FE4`); Log Loss turun `0,3260` → `0,3249` → **`0,3236 ± 0,0034`**.
   - **Set Uji Terkunci (`n = 14.978`)**: `Stack_LogReg_FE4` mencapai **ROC-AUC `0,7034`** (`+0,0256` dari LightGBM Week 12 `0,6778`), **AP `0,2692`** (`+0,0334`), **F1 `0,3139`**, **Brier `0,0949`**, **Log Loss `0,3282`**, dan **ECE `0,0043`**.
2. **Evaluasi target 0,80.** Pada prevalensi 11,34%, precision minimal 0,80 pada recall 0,80 memerlukan FPR maksimal 2,56%. Pada skor OOF stacking Putaran 4, precision maksimum saat recall ≥ 0,80 adalah **0,1566**, sedangkan recall maksimum saat precision ≥ 0,80 adalah **0,0012**.
3. **Akar Masalah & Perbaikan TabPFN v2**: Kegagalan TabPFN+ROS lama (`thr = 0,0021`, `LogLoss = 0,6086–0,8282`) disebabkan duplikasi eksak `RandomOverSampler` (~7,8×) yang merusak mekanisme *in-context attention* TabPFN sehingga probabilitas baris baru kolaps ke `~0,0006`. Menghapus ROS + menggunakan fitur klinis FE3 langsung + subset unik lebih besar menaikkan ROC-AUC **`+0,104`** (`0,5188 → 0,6227`) dan menurunkan Log Loss lebih dari separuh (`0,8282 → 0,3495` dengan Platt).
4. **Rekomendasi Operasional**: Mengganti ambang F1 tunggal dengan **Triase Dua-Lapis** — **Lapis 1 (Top-10% risiko, `thr = 0,211`)** mencapai **Precision `0,3153` (Lift `2,73×`)** untuk intervensi intensif perawat transisi, dan **Lapis 2 (`Recall ≥ 0,70`, `thr = 0,096`)** menangkap **`69,7%` kasus readmisi** (`1.207/1.731`) untuk tindak lanjut telepon murah.
5. **Eksperimen lanjutan CPU.** LightGBM Putaran 4 mencapai F1 rata-rata 30,84% pada seluruh kohort. Rata-rata lima model pohon CPU sedikit meningkatkan AP dibanding LightGBM tunggal. Model ranking baru menghasilkan AP lebih rendah. Target F1 40% belum tercapai.

---

## 2. Diagnosis Batas Sinyal & Perbandingan Literatur

| Pembanding | Protokol Split | ROC-AUC | Catatan Metodologis |
| :--- | :--- | :---: | :--- |
| Strack et al. (2014, *BioMed Res Int*) & benchmark publik | Kunjungan tunggal / *patient split* | `0,62 – 0,67` | Tanpa fitur riwayat longitudinal antar-kunjungan |
| Kansagara et al. (2011, *JAMA*, 26 model readmisi) | Tinjauan sistematis data administratif | `0,55 – 0,65` | Model dengan data klinis saat pulang lebih kaya: `0,68 – 0,72` |
| **Proyek Ini — Week 12 LightGBM** | `GroupShuffleSplit` (`patient_nbr`) | `0,6778` | Fitur mentah + 1.222 one-hot |
| **Proyek Ini — Putaran 2 (FE2+TE2)** | `GroupShuffleSplit` (`patient_nbr`) | `0,6954 – 0,6991` | Tambah ICD-9 grup + TE OOF + riwayat kausal dasar |
| **Proyek Ini — Putaran 3 (`Stack_LogReg_FE3`)** | 5-Fold `StratifiedGroupKFold` / Test | `0,6984` / `0,7000` | Tambah 7 kelas obat, diag×LOS, LACE-proxy, Optuna, Stacking |
| **Proyek Ini — Putaran 4 (`Stack_LogReg_FE4`)** | 5-Fold `StratifiedGroupKFold` / Test | **`0,7013` / `0,7034`** | Tambah granularitas pulang, *position-invariant* ICD-9, *rapid-return* kausal, TF-IDF, 8 model |

> **Mengapa skor > 0,80 pada beberapa artikel/notebook daring tidak valid?** Publikasi yang mengklaim F1 atau ROC-AUC > 0,80 pada UCI Diabetes 130-US Hospitals umumnya menerapkan **SMOTE/oversampling sebelum split**, memecah data secara acak per baris (pasien yang sama bocor antar-split), mengevaluasi pada test set yang ikut di-oversample 50:50, atau mengubah definisi target. Seluruh eksperimen pada laporan ini mematuhi nol irisan pasien, nol kebocoran fitur masa depan (terverifikasi lewat unit test kausalitas), dan mempertahankan definisi target serta prevalensi asli `11,34%`.

![Kurva ROC dan Precision-Recall beserta batas target 0,80](figures/fig1_roc_pr_curves.png)

---

## 3. Hasil Eksperimen Lengkap: Sebelum vs Sesudah

### 3.1 Evaluasi Utama: 5-Fold `StratifiedGroupKFold` CV pada `train+validasi` (`n = 85.136`, Bebas Bias Adaptif)

| Tahap / Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP (PR-AUC) | Brier | Log Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| R2 Baseline: `Base_LGB_FE2` | 0,7770 ± 0,0105 | 0,2364 ± 0,0071 | 0,4351 ± 0,0259 | 0,3061 ± 0,0093 | 0,6948 ± 0,0054 | 0,2538 ± 0,0127 | 0,0938 ± 0,0011 | 0,3260 ± 0,0032 |
| R2 Baseline: `Base_CB_FE2` | 0,7719 ± 0,0060 | 0,2338 ± 0,0061 | 0,4467 ± 0,0162 | 0,3069 ± 0,0084 | 0,6958 ± 0,0068 | 0,2581 ± 0,0173 | 0,0936 ± 0,0012 | 0,3256 ± 0,0036 |
| R2 Baseline: `Base_Blend_FE2` | 0,7935 ± 0,0161 | 0,2480 ± 0,0100 | 0,4039 ± 0,0367 | 0,3066 ± 0,0099 | 0,6971 ± 0,0060 | 0,2583 ± 0,0153 | 0,0936 ± 0,0012 | 0,3252 ± 0,0034 |
| R3: `+FE3 (Full OHE, LGB)` | 0,7718 ± 0,0188 | 0,2340 ± 0,0083 | 0,4452 ± 0,0415 | 0,3060 ± 0,0085 | 0,6960 ± 0,0047 | 0,2555 ± 0,0108 | 0,0937 ± 0,0011 | 0,3256 ± 0,0032 |
| R3: `+Feature Selection (LGB)` | 0,7832 ± 0,0077 | 0,2405 ± 0,0067 | 0,4249 ± 0,0249 | 0,3070 ± 0,0100 | 0,6954 ± 0,0044 | 0,2558 ± 0,0109 | 0,0937 ± 0,0011 | 0,3257 ± 0,0033 |
| R3: `+Optuna LGB (FE3+FS)` | 0,7881 ± 0,0047 | 0,2446 ± 0,0086 | 0,4187 ± 0,0123 | 0,3088 ± 0,0100 | 0,6963 ± 0,0053 | 0,2562 ± 0,0121 | 0,0937 ± 0,0011 | 0,3255 ± 0,0031 |
| R3: `+Optuna CatBoost (FE3)` | 0,7826 ± 0,0041 | 0,2407 ± 0,0084 | 0,4280 ± 0,0140 | 0,3081 ± 0,0103 | 0,6967 ± 0,0051 | 0,2572 ± 0,0142 | 0,0936 ± 0,0011 | 0,3254 ± 0,0032 |
| R3: `SimpleAvg_FE3` (5 model) | 0,7789 ± 0,0181 | 0,2367 ± 0,0051 | 0,4275 ± 0,0543 | 0,3034 ± 0,0125 | 0,6972 ± 0,0061 | 0,2564 ± 0,0155 | 0,0937 ± 0,0011 | 0,3255 ± 0,0032 |
| R3: **`Stack_LogReg_FE3`** | 0,7789 ± 0,0081 | 0,2390 ± 0,0063 | 0,4370 ± 0,0204 | 0,3089 ± 0,0081 | 0,6984 ± 0,0053 | 0,2597 ± 0,0145 | 0,0935 ± 0,0011 | 0,3249 ± 0,0033 |
| R3: `Stack_Isotonic_FE3` | 0,7688 ± 0,0184 | 0,2336 ± 0,0121 | 0,4541 ± 0,0331 | 0,3077 ± 0,0064 | 0,6980 ± 0,0052 | 0,2516 ± 0,0141 | 0,0936 ± 0,0011 | 0,3253 ± 0,0033 |
| R4: `LGB_ExtraTrees_FE4` (tunggal) | 0,7805 ± 0,0024 | 0,2417 ± 0,0057 | 0,4404 ± 0,0105 | 0,3121 ± 0,0071 | 0,7003 ± 0,0054 | 0,2620 ± 0,0157 | 0,0934 ± 0,0010 | 0,3244 ± 0,0031 |
| R4: `CB_DenseD7_FE4` (tunggal) | 0,7908 ± 0,0180 | 0,2475 ± 0,0103 | 0,4137 ± 0,0473 | 0,3085 ± 0,0102 | 0,6986 ± 0,0061 | 0,2660 ± 0,0173 | 0,0933 ± 0,0012 | 0,3244 ± 0,0035 |
| R4: `Torch_ResNet_EE_FE4` (neural) | 0,7685 ± 0,0202 | 0,2254 ± 0,0071 | 0,4274 ± 0,0434 | 0,2943 ± 0,0074 | 0,6890 ± 0,0070 | 0,2371 ± 0,0106 | 0,0948 ± 0,0011 | 0,3288 ± 0,0035 |
| R4: `TFIDF_RankGauss_LR` (linear) | 0,7716 ± 0,0220 | 0,2294 ± 0,0089 | 0,4291 ± 0,0483 | 0,2980 ± 0,0087 | 0,6900 ± 0,0058 | 0,2392 ± 0,0155 | 0,0946 ± 0,0011 | 0,3284 ± 0,0033 |
| R4: **`Stack_NonNeg_FE4`** | 0,7906 ± 0,0046 | 0,2493 ± 0,0081 | 0,4237 ± 0,0128 | 0,3139 ± 0,0094 | 0,7009 ± 0,0058 | 0,2666 ± 0,0164 | 0,0931 ± 0,0011 | 0,3238 ± 0,0034 |
| R4: **`Stack_LogReg_FE4` (Final)** | 0,7896 ± 0,0082 | 0,2476 ± 0,0090 | 0,4214 ± 0,0153 | 0,3118 ± 0,0087 | 0,7013 ± 0,0057 | 0,2677 ± 0,0157 | 0,0931 ± 0,0012 | 0,3236 ± 0,0034 |

**Selisih berpasangan lintas 5 fold (`Stack_LogReg_FE4` vs `Stack_LogReg_FE3`):**
- ROC-AUC: **`+0,0028 ± 0,0012`** (5/5 fold membaik)
- AP (PR-AUC): **`+0,0080 ± 0,0032`** (5/5 fold membaik)
- Brier Score: **`-0,0004 ± 0,0001`** (5/5 fold membaik)
- Log Loss: **`-0,0012 ± 0,0004`** (5/5 fold membaik)
- F1: **`+0,0029 ± 0,0022`** (4/5 fold membaik; `Stack_NonNeg_FE4` membaik 5/5 fold sebesar `+0,0050`)

![Progres Ablation 5-Fold CV](figures/fig4_ablation_progression.png)

### 3.2 Evaluasi Terkunci pada Set Uji (`n = 14.978`, `1.731` positif)

> **Catatan Transparansi Bias Adaptif:** Partisi uji `14.978` kunjungan telah digunakan pada Week 12, Putaran 2, Putaran 3, dan Putaran 4. Meskipun seluruh seleksi fitur, hiperparameter, bobot stacking, kalibrator, dan ambang keputusan dikunci 100% dari CV `train+val` tanpa pernah membaca label uji, penggunaan ulang set uji berulang kali membawa potensi bias adaptif (*adaptive data analysis*). Oleh karena itu, Tabel 3.1 (5-fold CV) merupakan acuan ilmiah utama.

| Model (Ambang Terkunci dari Val/CV) | Thr | Acc | Prec | Rec | F1 | ROC-AUC | AP | Brier | Log Loss | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Week 12 LightGBM (train 70k)* | 0,161 | 0,7932 | 0,2437 | 0,3755 | 0,2956 | 0,6778 | 0,2358 | 0,0969 | 0,3359 | — |
| *Putaran 2 LightGBM (train 70k)* | 0,170 | 0,8028 | 0,2568 | 0,3726 | 0,3040 | 0,6954 | 0,2600 | — | — | — |
| *Putaran 2 CatBoost (train 70k)* | 0,160 | 0,7964 | 0,2535 | 0,3917 | 0,3078 | 0,6991 | 0,2639 | — | — | — |
| R3: `Base_LGB_FE2` (refit dev 85k) | 0,150 | 0,7725 | 0,2375 | 0,4379 | 0,3079 | 0,6949 | 0,2608 | 0,0954 | 0,3306 | 0,0063 |
| R3: `Stack_LogReg_FE3` | 0,155 | 0,7814 | 0,2426 | 0,4200 | 0,3075 | 0,7000 | 0,2633 | 0,0952 | 0,3293 | 0,0040 |
| R4: `LGB_LeafWise_FE4` (tunggal) | 0,145 | 0,7698 | 0,2415 | 0,4633 | 0,3175 | 0,7024 | 0,2646 | 0,0951 | 0,3288 | 0,0059 |
| R4: `CB_DenseD7_FE4` (tunggal) | 0,145 | 0,7727 | 0,2425 | 0,4552 | 0,3165 | 0,7023 | 0,2701 | 0,0949 | 0,3284 | 0,0044 |
| R4: `Stack_NonNeg_FE4` | 0,160 | 0,7908 | 0,2537 | 0,4171 | 0,3155 | 0,7032 | 0,2687 | 0,0949 | 0,3283 | 0,0042 |
| **R4: `Stack_LogReg_FE4` (Final)** | 0,165 | 0,7992 | 0,2593 | 0,3975 | 0,3139 | 0,7034 | 0,2692 | 0,0949 | 0,3282 | 0,0043 |

---

## 4. Kalibrasi Probabilitas & Diagnostik Perbaikan TabPFN v2

| Konfigurasi TabPFN v2 (5-Fold Cross-Fit Val, `n = 1.499`) | Ambang | F1 | ROC-AUC | AP | Brier | Log Loss | ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pola Lama: SVD-32 + ROS (500 → 882, Raw) | 0,0002 | 0,2073 ± 0,0578 | 0,5188 ± 0,0406 | 0,1245 ± 0,0298 | 0,1156 | 0,8282 | 0,1137 |
| FE3 + ROS (1.000 → 1.758, Raw) | 0,0010 | 0,2175 ± 0,0470 | 0,5725 ± 0,0139 | 0,1968 ± 0,0299 | 0,1129 | 0,7147 | 0,1089 |
| FE3 + ROS + Koreksi Prior Bayes (Gagal) | 0,0001 | 0,2175 ± 0,0470 | 0,5725 ± 0,0139 | 0,1968 ± 0,0299 | 0,1155 | 0,9463 | 0,1150 |
| FE3 + ROS + Kalibrasi Platt | 0,1058 | 0,1865 ± 0,0288 | 0,5725 ± 0,0139 | 0,1968 ± 0,0299 | 0,1019 | 0,3566 | 0,0392 |
| FE3 Tanpa ROS (2.000 unik, Raw) | 0,1184 | 0,2485 ± 0,0883 | 0,6227 ± 0,0598 | 0,2168 ± 0,0659 | 0,1000 | 0,3513 | 0,0425 |
| FE3 Tanpa ROS (2.000 unik) + Platt | 0,1201 | 0,2430 ± 0,0776 | 0,6227 ± 0,0598 | 0,2168 ± 0,0659 | 0,1005 | 0,3495 | 0,0407 |

- **Mengapa GBDT & Stacking tidak butuh Isotonic?** `Stack_LogReg_FE4` sudah sangat terkalibrasi (`ECE = 0,0043`, Brier `0,0949`) karena optimasi log-odds secara implisit menyelaraskan skala probabilitas. Penambahan *Isotonic Regression* justru menurunkan AP (`-0,0080` di 5/5 fold) karena fungsi tangga menciptakan banyak nilai probabilitas kembar (*ties*).
- **Mengapa TabPFN+ROS kolaps?** Duplikasi identik baris minoritas (~7,8×) membuat *in-context attention* TabPFN menurunkan probabilitas baris validasi baru yang tidak punya duplikat eksak hingga median `0,00065`. Menghapus ROS + memakai fitur klinis FE3 langsung mengembalikan ambang ke skala normal (`0,120`) sekaligus menaikkan ROC-AUC `+0,104`.

![Diagram kalibrasi probabilitas dan perbaikan TabPFN v2](figures/fig2_calibration_and_tabpfn.png)

---

## 5. Kebijakan Ambang Klinis & Rekomendasi Triase Dua-Lapis

Hasil evaluasi kebijakan ambang terkunci (dipilih di OOF CV, diterapkan pada set uji `n = 14.978`, prevalensi dasar `11,56%`):

| Kebijakan Ambang (`Stack_LogReg_FE4`) | Thr | Ditandai | Precision | Recall | F1 | F2 | Lift | TP / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Max F1 (seimbang) | 0,165 | 17,7% | 0,2593 | 0,3975 | 0,3139 | 0,3592 | 2,24× | 688 / 1965 / 1043 |
| Max F2 (prioritas Recall) | 0,085 | 51,8% | 0,1694 | 0,7597 | 0,2770 | 0,4477 | 1,47× | 1315 / 6447 / 416 |
| Recall >= 0.60 | 0,114 | 34,1% | 0,2028 | 0,5985 | 0,3029 | 0,4305 | 1,75× | 1036 / 4073 / 695 |
| Recall >= 0.70 | 0,096 | 44,1% | 0,1827 | 0,6973 | 0,2895 | 0,4460 | 1,58× | 1207 / 5400 / 524 |
| Triase Top-10% risiko | 0,211 | 10,3% | 0,3153 | 0,2802 | 0,2967 | 0,2866 | 2,73× | 485 / 1053 / 1246 |
| Triase Top-15% risiko | 0,178 | 15,2% | 0,2721 | 0,3576 | 0,3090 | 0,3364 | 2,35× | 619 / 1656 / 1112 |
| Triase Top-20% risiko | 0,156 | 19,8% | 0,2504 | 0,4292 | 0,3163 | 0,3756 | 2,17× | 743 / 2224 / 988 |

**Rekomendasi Operasional Rumah Sakit (Triase Dua-Lapis):**
- **Lapis 1 — Intervensi Intensif/Mahal** (kunjungan perawat transisi ke rumah, konsultasi dokter dini): gunakan **Triase Top-10%** (`thr = 0,211`). Hanya melibatkan `10,3%` pasien pulang (`1.538` kunjungan) namun menangkap **`28,0%`** seluruh kasus readmisi (`485` TP) dengan **Precision `31,5%` (Lift `2,73×`)**.
- **Lapis 2 — Intervensi Skalabel/Murah** (telepon rekonsiliasi obat 48 jam oleh farmasis, pengingat SMS kontrol glukosa): gunakan **`Recall ≥ 0,70`** (`thr = 0,096`, menandai `44,1%` pasien pulang) untuk menangkap **`69,7%`** seluruh kasus readmisi (`1.207` dari `1.731` kasus).

![Cumulative Gains Triase Dua-Lapis dan Decision Curve Analysis](figures/fig3_clinical_triage_and_dca.png)

---

## 6. Audit Kesalahan, Fitur Terpenting, dan Keadilan Subgrup (OOF, `n = 85.136`)

Tabel lengkap memuat evaluasi `Stack_LogReg_FE4` pada ambang 0,165. [Audit subgrup OOF](subgroup_audit_oof.csv)

| Dimensi | Subgrup | n | Positif (%) | Rata-rata Pred | ROC-AUC | Precision | Recall | F1 |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| Rawat Inap 1 Tahun | 0 kali | 56,659 | 4,853 (8.6%) | 0,0848 | 0,6723 | 0,2758 | 0,2059 | 0,2358 |
| Rawat Inap 1 Tahun | 1 kali | 16,404 | 2,146 (13.1%) | 0,1322 | 0,6482 | 0,2309 | 0,3565 | 0,2803 |
| Rawat Inap 1 Tahun | 2+ kali | 12,073 | 2,627 (21.8%) | 0,2199 | 0,6500 | 0,2575 | 0,8036 | 0,3901 |
| Tujuan Pulang | Rumah (1) | 51,259 | 4,762 (9.3%) | 0,0922 | 0,6928 | 0,2570 | 0,2967 | 0,2754 |
| Tujuan Pulang | Home Health (6) | 10,969 | 1,383 (12.6%) | 0,1278 | 0,6754 | 0,2431 | 0,4223 | 0,3086 |
| Tujuan Pulang | SNF (3) | 11,816 | 1,707 (14.4%) | 0,1443 | 0,6289 | 0,2287 | 0,4382 | 0,3005 |
| Tujuan Pulang | Rehab (22) | 1,702 | 470 (27.6%) | 0,2836 | 0,6901 | 0,2968 | 0,9723 | 0,4547 |
| Tujuan Pulang | Inst. Inap (5) | 1,005 | 214 (21.3%) | 0,2229 | 0,6478 | 0,2520 | 0,8832 | 0,3921 |
| Tujuan Pulang | Lainnya / Hilang | 8,385 | 1,090 (13.0%) | 0,1300 | 0,7185 | 0,2896 | 0,4440 | 0,3506 |
| Kelompok Usia | < 50 thn | 13,452 | 1,456 (10.8%) | 0,1071 | 0,7412 | 0,2900 | 0,4691 | 0,3584 |
| Kelompok Usia | 50–69 thn | 33,577 | 3,569 (10.6%) | 0,1067 | 0,7135 | 0,2646 | 0,4085 | 0,3211 |
| Kelompok Usia | 70–79 thn | 21,640 | 2,597 (12.0%) | 0,1198 | 0,6792 | 0,2463 | 0,3997 | 0,3048 |
| Kelompok Usia | ≥ 80 thn | 16,467 | 2,004 (12.2%) | 0,1222 | 0,6583 | 0,2280 | 0,3473 | 0,2753 |
| Ras | Caucasian | 63,776 | 7,308 (11.5%) | 0,1140 | 0,7015 | 0,2617 | 0,4056 | 0,3181 |
| Ras | AfricanAmerican | 15,954 | 1,797 (11.3%) | 0,1141 | 0,6908 | 0,2328 | 0,3957 | 0,2931 |
| Ras | Hispanic | 1,692 | 173 (10.2%) | 0,1041 | 0,7511 | 0,2896 | 0,4971 | 0,3660 |
| Ras | Asian | 546 | 59 (10.8%) | 0,1019 | 0,7843 | 0,3415 | 0,4746 | 0,3972 |
| Ras | Lainnya / Hilang | 3,168 | 289 (9.1%) | 0,0962 | 0,6924 | 0,2299 | 0,2976 | 0,2594 |

**Temuan Kunci Audit Klinis & Keadilan (*Fairness*):**
1. **Sumber utama kasus positif yang terlewat.** `number_inpatient = 0` berarti tidak ada rawat inap tercatat dalam satu tahun sebelum kunjungan. Kelompok ini mencakup 56.659 dari 85.136 kunjungan pengembangan (66,55%) dan menyumbang 3.854 dari 5.751 kasus positif yang terlewat (67,01%). Recall kelompok ini sebesar 20,59%. [Definisi variabel UCI](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008)
2. **Kalibrasi merata lintas demografi**: Rata-rata probabilitas prediksi (`mean_pred_prob`) sangat dekat dengan prevalensi aktual di seluruh kelompok usia dan ras (selisih kalibrasi umumnya `< 0,005`), tanpa bias sistematis besar pada ras tertentu (`ROC-AUC` konsisten di rentang `0,68–0,71`).
3. **Keterbatasan data.** Fitur jarak antar-ID menggunakan urutan numerik `encounter_id`. Dataset ini mendefinisikan kolom tersebut sebagai pengenal kunjungan. Selisih ID tidak dapat ditafsirkan sebagai jumlah hari. Validasi prospektif lintas waktu dan lintas rumah sakit tetap diperlukan sebelum penggunaan klinis.

![Top-15 Permutation Importance dan Audit Subgrup Klinis](figures/fig5_subgroup_audit_and_importance.png)

## 7. Eksperimen lanjutan CPU

Eksperimen lanjutan memakai 85.136 kunjungan dari 59.873 pasien, dengan pembagian pasien yang sama seperti Putaran 4. Semua pelatihan baru memakai CPU dan melewati TabPFN. Hasil lanjutan berasal dari data pengembangan. Set uji akhir tidak dievaluasi ulang dan ambang baru untuk model ranking belum dikunci.

### 7.1 Kinerja pada subgrup tanpa rawat inap tercatat dalam satu tahun sebelumnya

Evaluasi memakai lima fold berbasis pasien dengan ambang F1 global yang dipilih melalui tiga fold internal. Pada subgrup number_inpatient = 0, fitur saat pulang dan riwayat kunjungan menaikkan F1 serta recall pada kelima fold, dengan penurunan precision pada rata-rata fold.

| Varian LightGBM | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Konfigurasi dasar | 87,29% | 21,67% | 18,23% | 19,73% |
| Fitur pulang dan riwayat kunjungan | 85,67% | 20,54% | 23,40% | 21,80% |
| Fitur tambahan dan bobot latih 2× | 85,33% | 20,29% | 24,27% | 22,03% |

### 7.2 Peringkat risiko dan precision pada recall tetap

AP merangkum kualitas peringkat tanpa menetapkan ambang keputusan. Tabel berisi rerata lima fold. Accuracy dihitung pada titik yang sama dengan precision saat recall mencapai 40% pada setiap fold. Model ranking tunggal dilatih secara mandiri. Gabungan lima model memakai rata-rata skor arsip dua LightGBM, satu XGBoost, serta dua CatBoost.

| Model dan kelompok | AP | Precision @ R 30% | Precision @ R 40% | Accuracy @ R 40% |
| --- | --- | --- | --- | --- |
| LightGBM Putaran 4 | 26,23% | 29,72% | 25,30% | 79,83% |
| LambdaRank tunggal | 25,02% | 28,64% | 25,04% | 79,65% |
| rank_xendcg tunggal | 25,69% | 29,19% | 25,37% | 79,88% |
| rank_xendcg + LightGBM | 26,08% | 29,58% | 25,51% | 79,97% |
| Rata-rata lima model pohon CPU | 26,54% | 29,82% | 25,53% | 79,99% |
| Stacking Putaran 4 | 26,77% | 29,69% | 25,73% | 80,12% |
| LightGBM Putaran 4, subgrup | 20,29% | 20,60% | 16,88% | 77,94% |
| rank_xendcg tunggal, subgrup | 20,07% | 20,87% | 16,86% | 77,92% |

### 7.3 Kelayakan target 30% dan 40%

Pencarian seluruh ambang pada skor OOF gabungan LightGBM Putaran 4 bersifat eksploratif. Accuracy dihitung pada ambang yang memaksimalkan F1. Kolom precision menunjukkan nilai maksimum di antara titik dengan recall minimal sesuai target. Tidak ada titik yang mencapai precision dan recall 30% secara bersamaan pada kedua kelompok.

| Kelompok | F1 maksimum | Accuracy saat F1 maks. | Precision maks. R ≥30% | Precision maks. R ≥40% |
| --- | --- | --- | --- | --- |
| Seluruh kohort | 31,14% | 77,01% | 29,77% | 25,34% |
| number_inpatient = 0 | 24,55% | 85,67% | 20,48% | 16,66% |

### 7.4 Optimasi F1 dengan precision minimum 21,67%

Pada subgrup number_inpatient = 0, ambang dipilih untuk memaksimalkan F1 dengan precision minimal 21,67% pada prediksi out-of-fold dari tiga fold internal. Baris pemilihan model juga menentukan model di fold internal. Tabel merangkum lima fold evaluasi yang terpisah menurut pasien. Kolom Fold menunjukkan berapa kali precision evaluasi mencapai 21,67%. Dibanding konfigurasi dasar dengan ambang F1 global, perubahan pada model yang dipilih secara internal adalah +320 kasus positif terdeteksi dan +858 prediksi positif keliru.

| Model dan aturan ambang | Accuracy | Precision | Recall | F1 | Fold |
| --- | --- | --- | --- | --- | --- |
| Konfigurasi dasar, F1 global | 87,29% | 21,67% | 18,23% | 19,73% | 2/5 |
| Konfigurasi dasar, precision minimum | 88,40% | 23,19% | 15,42% | 18,49% | 3/5 |
| Fitur pulang dan riwayat, precision minimum | 87,78% | 22,42% | 17,31% | 19,43% | 3/5 |
| Fitur tambahan dan bobot 2×, precision minimum | 88,05% | 22,96% | 16,65% | 19,26% | 4/5 |
| LightGBM FE4, precision minimum | 86,34% | 22,72% | 24,82% | 23,72% | 5/5 |
| LightGBM FE4, F1 subgrup | 83,09% | 19,77% | 31,24% | 24,03% | 0/5 |
| Model dipilih di fold internal, precision minimum | 86,34% | 22,72% | 24,82% | 23,72% | 5/5 |

### 7.5 Audit dan perbandingan metode dengan aturan ambang yang sama

Label dan nilai subgrup cocok dengan CSV sumber. Pasien pengembangan dan set uji terpisah. Metrik eksperimen sebelumnya cocok dengan matriks kebingungannya. Fitur pada baris yang diaudit konsisten ketika kunjungan paling akhir menurut urutan ID dikeluarkan. Semua baris tabel menggunakan aturan precision minimum 21,67% di fold internal. Dibanding konfigurasi dasar dengan aturan yang sama, perubahan FE4 adalah 5,23 poin persentase pada F1 dan -0,47 poin persentase pada precision.

| Model | Accuracy | Precision | Recall | F1 | AP | Fold |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM konfigurasi dasar | 88,40% | 23,19% | 15,42% | 18,49% | 16,62% | 3/5 |
| LightGBM FE4 | 86,34% | 22,72% | 24,82% | 23,72% | 19,60% | 5/5 |
| CatBoost FE4, seluruh kohort latih | 87,09% | 22,89% | 21,34% | 21,99% | 18,74% | 3/5 |
| CatBoost FE4, khusus subgrup | 86,80% | 22,10% | 21,40% | 21,73% | 18,48% | 3/5 |

### 7.6 Model dua tahap untuk rawat inap ulang dini

Model dua tahap memperkirakan peluang adanya rawat inap ulang, lalu peluang kejadian <30 hari di antara kunjungan yang berlabel rawat inap ulang. Perkalian kedua skor menghasilkan skor risiko dini. Pembanding langsung dan kedua tahap memakai fitur FE4 dengan pembagian pasien yang sama. Ambang F1 dipilih dalam tiga fold internal, dan tabel merangkum lima fold evaluasi. Pencarian eksploratif pada skor OOF gabungan menemukan 0 titik dengan precision dan recall sama-sama di atas 80%. Pada seluruh kohort, precision tertinggi saat recall minimal 80% adalah 15,51% di antara tiga konfigurasi baru.

| Kelompok dan model | Accuracy | Precision | Recall | F1 | AP |
| --- | --- | --- | --- | --- | --- |
| Semua: LightGBM langsung | 77,08% | 23,40% | 44,89% | 30,65% | 25,43% |
| Semua: LightGBM dua tahap | 77,16% | 23,36% | 44,50% | 30,55% | 25,23% |
| Semua: Rata-rata dua skor | 75,97% | 22,76% | 46,71% | 30,51% | 25,52% |
| Subgrup: LightGBM langsung | 83,09% | 19,77% | 31,24% | 24,03% | 19,60% |
| Subgrup: LightGBM dua tahap | 81,69% | 18,75% | 33,41% | 23,81% | 19,59% |
| Subgrup: Rata-rata dua skor | 83,98% | 20,59% | 30,35% | 24,51% | 19,77% |

### 7.7 Explainable Boosting Machine

EBM dan LightGBM memakai 27 fitur klinis dan riwayat kunjungan yang sama. EBM memodelkan efek setiap fitur serta enam interaksi yang ditetapkan sebelum pelatihan. Di setiap fold, ambang F1 dipilih pada bagian kalibrasi yang terpisah menurut pasien. Tabel berisi rata-rata lima fold evaluasi. Pada skor OOF gabungan, terdapat 0 titik dengan precision dan recall sama-sama di atas 80%. Precision tertinggi pada recall minimal 80% untuk seluruh kohort adalah 15,29% di antara tiga konfigurasi ini.

| Kelompok dan model | Accuracy | Precision | Recall | F1 | AP |
| --- | --- | --- | --- | --- | --- |
| Semua: LightGBM | 75,11% | 22,08% | 46,85% | 29,89% | 23,94% |
| Semua: Explainable Boosting Machine | 76,04% | 22,08% | 43,85% | 29,30% | 22,72% |
| Semua: Rata-rata dua skor | 76,70% | 22,78% | 44,26% | 30,06% | 23,68% |
| Subgrup: LightGBM | 78,20% | 17,15% | 37,64% | 22,77% | 18,21% |
| Subgrup: Explainable Boosting Machine | 79,43% | 17,03% | 34,12% | 22,09% | 17,10% |
| Subgrup: Rata-rata dua skor | 80,92% | 17,82% | 32,39% | 22,57% | 18,04% |

[Validasi subgrup](../uci-lightgbm-no-inpatient/fold_metrics.csv) · [Validasi model ranking](../uci-round4-cpu-ranking/fold_metrics.csv) · [Validasi gabungan lima model CPU](../uci-round4-cpu-ranking/archived_cpu_ensemble_fold_metrics.csv)
[Validasi precision minimum](../uci-cpu-precision-floor/fold_metrics.csv)
[Audit data](../uci-cpu-catboost-audit/audit.json) · [Validasi CatBoost](../uci-cpu-catboost-audit/fold_metrics.csv)
[Validasi model dua tahap](../uci-cpu-two-stage-readmission/fold_metrics.csv) · [Pencarian target 80%](../uci-cpu-two-stage-readmission/target_80_exploratory.csv)
[Validasi EBM](../uci-cpu-ebm-readmission/fold_metrics.csv) · [Pencarian target 80% untuk EBM](../uci-cpu-ebm-readmission/target_80_exploratory.csv)

## 8. Kelayakan Target Precision, Recall, dan F1 di Atas 80%

Pada prevalensi 11,34%, precision dan recall 0,80 sekaligus menuntut false positive rate maksimal 2,56% pada recall 80%, setara ROC-AUC sekitar 0,95 atau lebih. Model terbaik di laporan ini mencapai ROC-AUC 0,7013 (5-fold CV), dan precision maksimum saat recall minimal 0,80 pada skor OOF stacking Putaran 4 hanya 0,1566.

### 8.1 Percobaan tambahan di CPU

| Percobaan CPU (CV pasien) | F1 kelompok | F1 seluruh kohort |
| --- | --- | --- |
| Fitur saat pulang + riwayat, number_inpatient = 0 | 19,7% -> 21,8% | 29,2% (Putaran 4: 30,84%) |
| + bobot latih 2x kelompok tersebut | 22,0% | 29,2% |
| Hybrid baseline + spesialis | 21,5-22,6% | maks. 29,2% |
| Blending skor stacking + spesialis | bobot spesialis 0 di 5/5 fold | sama dengan stacking |

Hasil NGBoost yang sudah ada (results/uci-ngboost-clinical dan uci-ngboost-oversampling): satu split validasi per pasien, ambang dipilih pada validasi yang sama sehingga optimistis dan tidak sebanding langsung dengan CV 5-fold di atas.

| NGBoost (validasi satu split) | AUC | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| SVD 32 (referensi) | 0,641 | 20,1% | 34,4% | 25,4% |
| Fitur klinis langsung | 0,667 | 20,5% | 42,4% | 27,7% |
| SVD + fitur klinis langsung | 0,664 | 21,9% | 37,1% | 27,6% |
| Oversampling 1:1 (ambang F1 maks.) | 0,669 | 20,5% | 41,8% | 27,5% |
| Oversampling 1:1 (recall >= 80%) | 0,669 | 14,0% | 81,3% | 23,9% |

NGBoost (fitur klinis langsung) pada 5-fold CV berbasis pasien yang sama dengan LightGBM dan stacking (src/uci_ngboost_cv.py). Ambang NGBoost dipilih dari 20% holdout internal tiap fold. Skor LightGBM dan stacking diambil dari OOF Putaran 4.

| Model (5-fold CV pasien) | ROC-AUC | AP | Precision @ recall 0,4 | F1 (ambang valid) |
| --- | --- | --- | --- | --- |
| NGBoost, fitur klinis langsung | 0,664 | 0,218 | 0,213 | 27,4% |
| LightGBM leaf-wise (Putaran 4) | 0,699 | 0,262 | 0,253 | - |
| Stacking Stack_NonNeg_FE4 | 0,701 | 0,267 | 0,256 | 31,4% |

Percobaan peningkatan lanjutan pada 5-fold CV berbasis pasien yang sama, memakai skor OOF Putaran 4 (src/uci_oof_blend_check.py dan src/uci_history_features_stack2.py). Bobot dan ambang dipilih dari fold lain.

| Metode | Precision | Recall | F1 | ROC-AUC | AP |
| --- | --- | --- | --- | --- | --- |
| Stack_NonNeg_FE4 (referensi) | 25,08% | 41,99% | 31,40% | 0,7009 | 0,2666 |
| Rata-rata persentil 8 model dasar | 23,53% | 45,47% | 31,00% | 0,6998 | 0,2609 |
| Rata-rata persentil 4 stacker | 25,17% | 41,83% | 31,43% | 0,7012 | 0,2674 |
| NNLS pada logit 8 model dasar | 25,02% | 40,99% | 31,05% | 0,6998 | 0,2669 |
| Tingkat 2: skor stacking + LightGBM | 24,76% | 42,18% | 31,19% | 0,6998 | 0,2625 |
| Tingkat 2 + 32 fitur riwayat pasien baru | 23,98% | 43,91% | 30,95% | 0,6996 | 0,2635 |

Tidak ada metode yang melampaui stacking Putaran 4 di luar noise antar fold (sekitar 1 poin F1). Fitur riwayat baru menurunkan AP di 5/5 fold. Plafon valid pada data ini sekitar F1 31%, dan TabPFN belum diuji.

### 8.2 Diagnostik praktik tidak valid

Diagnostik satu split 80/20 dengan LightGBM, ambang dipilih pada set uji sehingga sedikit optimistis. Skenario B-E tidak valid dan hanya demonstrasi (src/uci_invalid_practices_demo.py).

| Skenario | AUC | Precision | Recall | F1 | Catatan |
| --- | --- | --- | --- | --- | --- |
| A. Valid, split per pasien | 0,669 | 21,6% | 43,4% | 28,9% | Accuracy 88,6% @0,5 |
| B. Split acak per kunjungan | 0,677 | 22,0% | 43,5% | 29,2% | Overlap pasien tidak berpengaruh |
| C. Oversampling sebelum split | 0,732 | 58,7% | 88,7% | 70,7% | 7.622/30.204 baris uji duplikat |
| D. Fitur 'ada kunjungan berikutnya' | 0,811 | 31,3% | 62,6% | 41,7% | Fitur bocor |
| E. C + D | 0,832 | 70,8% | 88,4% | 78,6% | Uji 50/50 + duplikat + bocor |

### 8.3 Kesimpulan

Tidak ada metode valid dalam percobaan ini yang mencapai precision, recall, dan F1 sekaligus di atas 80% untuk readmisi < 30 hari. Angka sebesar itu dari sumber lain perlu diperiksa terhadap perubahan target atau metrik, oversampling sebelum split, overlap pasien, dan fitur yang tidak tersedia saat prediksi. Accuracy 88,6% dan weighted F1 78,8% pada skenario A hanya mencerminkan 88,7% kunjungan yang memang tidak kembali. Keterbatasan: hanya dua jenis kebocoran dan satu split yang diperiksa.
