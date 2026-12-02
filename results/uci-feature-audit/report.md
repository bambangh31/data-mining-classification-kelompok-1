# Evaluasi per fitur UCI Diabetes

Kelas positif 1 berarti rawat inap ulang dalam kurang dari 30 hari. LightGBM dilatih terpisah untuk setiap kolom asli (47 fitur). Semua kategori hasil one-hot dari satu kolom tetap menjadi bagian dari fitur yang sama. ID pasien, ID kunjungan, target, dan fitur turunan berada di luar cakupan evaluasi ini.

Model memakai 70,071 kunjungan latih dan dinilai pada 15,065 kunjungan validasi, dengan 1,659 kasus positif. Pasien dipisahkan antara kedua set. Ambang tiap model dipilih dengan memaksimalkan F1 dari prediksi out-of-fold pada tiga fold latih berbasis pasien. Setelah itu model dilatih ulang pada seluruh data latih dan dinilai dengan ambang tersebut pada validasi. Set uji akhir tidak digunakan.

Baseline selalu memprediksi kelas 0. Baris **Semua fitur standar** memakai 43 fitur yang lolos preprocessing standar. Kolom bertanda † biasanya dikeluarkan oleh preprocessing, tetapi diuji secara individual di sini.

F1 tertinggi untuk satu fitur adalah **24.21%** pada `number_inpatient`. Precision tertinggi adalah **16.07%** pada `number_inpatient` dengan recall **49.13%**. Hasil menunjukkan kemampuan prediksi kolom ketika dipakai sendiri. Ambang F1 dapat memilih semua kunjungan sebagai positif pada fitur dengan sinyal lemah.

Precision, recall, dan F1 dihitung untuk kelas positif. Confusion matrix disusun sebagai `[[TN, FP], [FN, TP]]` dengan baris aktual dan kolom prediksi.

| Fitur | Ambang | Accuracy | Precision | Recall | F1 | Confusion matrix |
|---|---:|---:|---:|---:|---:|---|
| Baseline selalu 0 | 0.50000 | 88.99% | 0.00% | 0.00% | 0.00% | `[[13406, 0], [1659, 0]]` |
| Semua fitur standar | 0.13695 | 74.05% | 20.56% | 47.38% | 28.68% | `[[10369, 3037], [873, 786]]` |
| number_inpatient | 0.13247 | 66.13% | 16.07% | 49.13% | 24.21% | `[[9148, 4258], [844, 815]]` |
| discharge_disposition_id | 0.11264 | 61.81% | 14.47% | 50.27% | 22.47% | `[[8477, 4929], [825, 834]]` |
| diag_3 | 0.10729 | 48.09% | 13.05% | 65.58% | 21.77% | `[[6157, 7249], [571, 1088]]` |
| diag_2 | 0.10300 | 39.44% | 12.50% | 74.98% | 21.43% | `[[4698, 8708], [415, 1244]]` |
| diag_1 | 0.11803 | 64.19% | 13.88% | 43.28% | 21.02% | `[[8952, 4454], [941, 718]]` |
| time_in_hospital | 0.10286 | 37.63% | 11.96% | 73.30% | 20.56% | `[[4453, 8953], [443, 1216]]` |
| number_diagnoses | 0.10887 | 36.23% | 11.88% | 74.62% | 20.49% | `[[4220, 9186], [421, 1238]]` |
| num_medications | 0.09989 | 28.54% | 11.65% | 83.42% | 20.45% | `[[2915, 10491], [275, 1384]]` |
| medical_specialty | 0.09133 | 19.60% | 11.44% | 93.49% | 20.39% | `[[1401, 12005], [108, 1551]]` |
| payer_code | 0.09665 | 19.30% | 11.21% | 91.44% | 19.97% | `[[1390, 12016], [142, 1517]]` |
| diabetesMed | 0.11529 | 29.52% | 11.39% | 79.69% | 19.94% | `[[3125, 10281], [337, 1322]]` |
| race | 0.09804 | 12.84% | 11.09% | 98.49% | 19.93% | `[[300, 13106], [25, 1634]]` |
| num_procedures | 0.10639 | 17.60% | 11.15% | 93.01% | 19.91% | `[[1109, 12297], [116, 1543]]` |
| admission_source_id | 0.10143 | 15.47% | 11.10% | 95.30% | 19.89% | `[[750, 12656], [78, 1581]]` |
| metformin | 0.11278 | 26.04% | 11.27% | 83.18% | 19.85% | `[[2543, 10863], [279, 1380]]` |
| number_outpatient | 0.05210 | 11.08% | 11.02% | 100.00% | 19.85% | `[[10, 13396], [0, 1659]]` |
| num_lab_procedures | 0.09444 | 21.28% | 11.18% | 88.49% | 19.84% | `[[1738, 11668], [191, 1468]]` |
| acetohexamide † | 0.11086 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| admission_type_id | 0.10048 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| change | 0.10478 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| citoglipton † | 0.11086 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| examide † | 0.11086 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| gender | 0.11045 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| glimepiride | 0.09977 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| glimepiride-pioglitazone | 0.11086 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| glipizide | 0.10854 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| glipizide-metformin | 0.11086 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| max_glu_serum | 0.11037 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| metformin-pioglitazone | 0.11086 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| metformin-rosiglitazone | 0.11086 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| miglitol | 0.11086 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| nateglinide | 0.09255 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| number_emergency | 0.10026 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| pioglitazone | 0.10000 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| tolazamide | 0.11086 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| tolbutamide | 0.11086 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| troglitazone | 0.11086 | 11.01% | 11.01% | 100.00% | 19.84% | `[[0, 13406], [0, 1659]]` |
| repaglinide | 0.11048 | 11.07% | 11.01% | 99.94% | 19.84% | `[[9, 13397], [1, 1658]]` |
| chlorpropamide | 0.11087 | 11.09% | 11.01% | 99.88% | 19.83% | `[[14, 13392], [2, 1657]]` |
| glyburide | 0.10309 | 11.51% | 11.02% | 99.40% | 19.83% | `[[85, 13321], [10, 1649]]` |
| weight † | 0.09954 | 11.50% | 11.01% | 99.40% | 19.83% | `[[84, 13322], [10, 1649]]` |
| acarbose | 0.11095 | 11.23% | 11.01% | 99.70% | 19.83% | `[[38, 13368], [5, 1654]]` |
| rosiglitazone | 0.08488 | 11.05% | 11.01% | 99.88% | 19.83% | `[[8, 13398], [2, 1657]]` |
| glyburide-metformin | 0.11098 | 11.48% | 10.99% | 99.10% | 19.78% | `[[86, 13320], [15, 1644]]` |
| A1Cresult | 0.11372 | 24.96% | 11.19% | 83.79% | 19.74% | `[[2370, 11036], [269, 1390]]` |
| insulin | 0.11225 | 47.78% | 11.76% | 57.56% | 19.54% | `[[6243, 7163], [704, 955]]` |
| age | 0.10393 | 33.34% | 11.24% | 73.30% | 19.49% | `[[3806, 9600], [443, 1216]]` |

[Gambar semua confusion matrix](confusion_matrices.png) · [Data hasil dan parameter](metrics.json)
