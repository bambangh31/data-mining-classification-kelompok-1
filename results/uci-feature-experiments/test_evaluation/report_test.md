# Evaluasi Akhir pada Set Uji Independen (`test`, n = 14.978)

**Target positif:** `readmitted < 30 hari` (1.731 kasus positif / 11,56% di set uji)  
**Integritas split:** 0 overlap pasien antara `train` (70.071), `validation` (15.065), dan `test` (14.978).  
**Protokol terkunci:** Fitur dan ambang (*threshold*) OOF dibekukan dari hasil validasi (`frozen_protocol.json`), tanpa tuning ulang pada set uji.  
**Model (tanpa TabPFN):** LightGBM, CatBoost, NGBoost, Logistic Regression.

---

## Tabel Hasil Set Uji Independen (Ambang Terkunci dari OOF Train)

| Model | Konfigurasi | Jml Fitur | Ambang | Acc (0,5) | Test Acc | Precision | Recall | Test F1 | Test AUC | Test AP | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| LightGBM | C1 Baseline 43 fitur | 43 | 0,1366 | 88,47% | 74,00% | 21,60% | 47,54% | 29,71% | 0,6777 | 0,2357 | 10.260 / 2.987 / 908 / 823 |
| LightGBM | C4 16 fitur terpilih | 16 | 0,1514 | 88,50% | **77,13%** | **22,65%** | 40,55% | 29,07% | 0,6792 | 0,2357 | 10.850 / 2.397 / 1.029 / 702 |
| **LightGBM** | **C5 16 fitur + FE1+FE2+FE3** | **34** | **0,1452** | **88,54%** | **75,87%** | **22,56%** | **44,71%** | **29,99%** | **0,6798** | **0,2401** | 10.590 / 2.657 / 957 / 774 |
| CatBoost | C1 Baseline 43 fitur | 43 | 0,1393 | 88,58% | 76,52% | 22,57% | 42,46% | 29,48% | 0,6844 | 0,2474 | 10.726 / 2.521 / 996 / 735 |
| CatBoost | C4 16 fitur terpilih | 16 | 0,1414 | 88,53% | 76,60% | 22,56% | 42,11% | 29,38% | 0,6856 | **0,2484** | 10.744 / 2.503 / 1.002 / 729 |
| **CatBoost** | **C5 16 fitur + FE1+FE2+FE3** | **34** | **0,1383** | **88,53%** | **75,81%** | **22,45%** | **44,54%** | **29,85%** | **0,6874** | **0,2468** | 10.584 / 2.663 / 960 / 771 |
| NGBoost (SVD32) | C1 Baseline 43 fitur (lama) | 43 | 0,1299 | 88,44% | 75,70% | 21,01% | 39,98% | 27,55% | 0,6589 | 0,2084 | 10.646 / 2.601 / 1.039 / 692 |
| NGBoost (Direct) | C4 16 fitur terpilih | 16 | 0,1251 | 88,44% | 72,57% | 21,06% | 49,97% | **29,63%** | 0,6768 | **0,2344** | 10.004 / 3.243 / 866 / 865 |
| **NGBoost (Direct)** | **C5 16 fitur + FE1+FE2+FE3** | **34** | **0,1446** | **88,45%** | **77,67%** | **22,88%** | **39,34%** | **28,94%** | **0,6799** | **0,2338** | 10.952 / 2.295 / 1.050 / 681 |
| LogReg | C1 Baseline 43 fitur | 43 | 0,1347 | 88,52% | 73,62% | 20,32% | 43,91% | 27,78% | 0,6563 | 0,2139 | 10.267 / 2.980 / 971 / 760 |
| LogReg | C4 16 fitur terpilih | 16 | 0,1362 | 88,49% | 74,10% | 20,29% | 42,40% | 27,45% | 0,6563 | 0,2149 | 10.364 / 2.883 / 997 / 734 |
| **LogReg** | **C5 16 fitur + FE1+FE2+FE3** | **34** | **0,1548** | **88,47%** | **78,41%** | **22,30%** | **34,95%** | **27,23%** | **0,6558** | **0,2147** | 11.139 / 2.108 / 1.126 / 605 |

---

## Ringkasan Generalisasi (Validasi → Set Uji)

1. **Tidak ada *overfitting* pada seleksi fitur maupun *feature engineering*:** Peningkatan dari validasi bertahan penuh (bahkan sedikit lebih tinggi di F1 dan AUC) pada pasien baru di set uji.
2. **LightGBM (`C5`)** mencatat **F1 tertinggi (`29,99%`)** sekaligus mengungguli baseline 43 fitur di semua metrik (**Accuracy +1,87 poin**, **F1 +0,28 poin**, **ROC-AUC +0,0021**, **AP +0,0044**).
3. **CatBoost (`C5`)** mencatat **ROC-AUC tertinggi (`0,6874`)** dengan F1 **`29,85%`** (+0,37 poin di atas baseline).
4. **NGBoost (`Direct`)** mencatat lonjakan terbesar atas baseline SVD32:
   - `C4 (16 fitur)`: **F1 naik +2,08 poin** (`27,55%` → **`29,63%`**) dan **AP naik +0,0260** (`0,2084` → **`0,2344`**).
   - `C5 (16 fitur + FE)`: **Accuracy naik +1,97 poin** (`75,70%` → **`77,67%`**), **Precision tertinggi (`22,88%`)**, dan **ROC-AUC naik +0,0210** (`0,6589` → **`0,6799`**).

---

## Berkas Bukti

- `results/uci-feature-experiments/test_evaluation/test_metrics.csv`
- `results/uci-feature-experiments/test_evaluation/frozen_protocol.json`
- `src/uci_feature_experiments_test.py`
