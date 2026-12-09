# Optimasi Fitur Klinis dan Penyetelan Ambang untuk Prediksi Readmission 30 Hari Pasien Diabetes Menggunakan LightGBM dan NGBoost

Bambang Herlambang (5803024019), Benedictus Erlangga (5803024011), Robertus Geraldyn Alexandro Gabeler (5803024025)

Program Studi Informatika, Fakultas Teknik, Universitas Katolik Widya Mandala Surabaya

## Abstrak

Prediksi rawat inap ulang dalam 30 hari (readmitted < 30) pada pasien diabetes melitus merupakan tugas klasifikasi biner tidak seimbang yang rentan terhadap kebocoran data pasien. Penelitian ini mengevaluasi perbaikan sistematis berbasis seleksi fitur bertahap, rekayasa fitur klinis serta riwayat kunjungan kausal (strictly prior), penghapusan kompresi TruncatedSVD 32 komponen, dan penyetelan ambang keputusan out-of-fold (OOF) menggunakan dua algoritma gradient boosting: LightGBM dan NGBoost, beserta gabungannya (Ensemble Blend). Eksperimen dilakukan pada 100.114 kunjungan valid (71.518 pasien unik) dari dataset UCI Diabetes 130-US Hospitals dengan pembagian berbasis pasien (patient-disjoint: 70.071 latih, 15.065 validasi, 14.978 uji terkunci; nol irisan pasien). Evaluasi pada set uji terkunci menggunakan metrik rata-rata weighted (Accuracy, Weighted Precision, Weighted Recall, dan Weighted F1) menunjukkan seluruh model Top-35 melampaui 74% pada keempat metrik, dengan Ensemble LGB + NGB Blend mencapai Accuracy 78,35%, W-Precision 83,83%, W-Recall 78,35%, dan W-F1 80,65% (F1 kelas < 30 = 30,78%; ROC-AUC 0,6929). Perluasan lanjutan secara bertahap menjadi 78, 101 (Batch-4), hingga 133 fitur kausal (Batch-5; menambah jarak proksi waktu kunjungan berbasis encounter_id kausal, flag komorbiditas ICD-9 spesifik, kelas & titrasi obat diabetes, serta deviasi terhadap norma diagnosis dan riwayat pasien) dengan Super-Ensemble lintas 6 keluarga model menaikkan performa lebih jauh hingga menembus ROC-AUC 0,7028, PR-AUC 0,2680 (2,32x baseline acak), Brier Score 0,0950, W-F1 81,47% (Accuracy 79,62%), F1 kelas < 30 sebesar 31,93% (+11,21 poin di atas Dummy 20,72%), serta kohort risiko tinggi number_inpatient >= 2 mencapai F1 41,93% dan ROC-AUC 0,6526 (LGB_TwoStage_Batch5).

Kata kunci: readmission 30 hari, diabetes melitus, LightGBM, NGBoost, seleksi fitur klinis, patient-disjoint split, weighted metrics.

## 1. Pendahuluan

Rawat inap ulang tidak terencana dalam waktu kurang dari 30 hari (30-day hospital readmission) pada pasien diabetes melitus merupakan indikator mutu layanan klinis sekaligus beban pembiayaan rumah sakit [1, 2]. Kemampuan mengidentifikasi kunjungan berisiko saat pasien pulang memungkinkan tim klinis memprioritaskan edukasi obat, pemantauan glikemik, dan tindak lanjut pasca-pulang secara lebih terarah.

Meskipun dataset UCI Diabetes 130-US Hospitals [1] banyak digunakan dalam penelitian pembelajaran mesin, terdapat dua kelemahan metodologis yang sering muncul pada studi terdahulu. Pertama, pengacakan data pada tingkat kunjungan tanpa memisahkan identitas pasien menyebabkan kunjungan dari pasien yang sama muncul di set latih dan set uji (patient leakage), sehingga metrik performa tampak optimistis secara artifisial. Kedua, ketidakseimbangan kelas (11,56% kunjungan berlabel < 30 hari) menuntut penyetelan ambang keputusan berbasis data validasi agar model tidak sekadar menebak kelas mayoritas pada ambang bawaan 0,50.

Penelitian ini menjawab dua pertanyaan utama: (1) bagaimana merancang pipeline seleksi fitur bertahap dan rekayasa fitur klinis serta riwayat kunjungan kausal yang sepenuhnya bebas kebocoran data pasien; dan (2) bagaimana perbandingan performa LightGBM, NGBoost Direct Depth 5 (tanpa kompresi SVD32), serta Ensemble Blend keduanya pada set uji terkunci berdasarkan Accuracy, Weighted Precision, Weighted Recall, dan Weighted F1.

## 2. Metode

### 2.1 Sumber data, kohort, dan pembagian berbasis pasien

Dataset berasal dari UCI Diabetes 130-US Hospitals for Years 1999–2008 yang memuat 101.766 kunjungan rawat inap dari 71.518 pasien unik dengan 50 kolom [1]. Waktu prediksi ditetapkan saat pasien keluar rumah sakit (at discharge). Sebanyak 1.652 kunjungan dengan status keluar meninggal atau hospice (kode discharge_disposition_id 11, 13, 14, 19, 20, dan 21 berdasarkan IDS_mapping.csv) dikeluarkan karena secara klinis tidak mungkin mengalami readmission. Target biner ditetapkan sebagai 1 untuk label < 30 dan 0 untuk label > 30 atau NO.

Sebanyak 100.114 kunjungan valid dibagi berdasarkan patient_nbr menggunakan GroupShuffleSplit (seed 42) menjadi set latih, validasi, dan uji terkunci dengan nol irisan pasien antarset (Tabel 1).

Tabel 1. Distribusi kunjungan, pasien, dan kelas positif pada pembagian berbasis pasien

| Set data | Kunjungan | Pasien | Kelas 0 | Kelas 1 (<30) | Prevalensi |
|---|---|---|---|---|---|
| Latih | 70.071 | 49.307 | 62.104 | 7.967 | 11,37% |
| Validasi | 15.065 | 10.566 | 13.406 | 1.659 | 11,01% |
| Uji (Terkunci) | 14.978 | 10.566 | 13.247 | 1.731 | 11,56% |

### 2.2 Seleksi fitur, rekayasa fitur klinis kausal, dan pemangkasan

Seluruh fitur baru diturunkan sepenuhnya dari kolom asli dataset dan tabel IDS_mapping.csv tanpa data eksternal maupun sintetis. Penyusunan fitur dilakukan dalam empat tahap berurutan: (1) audit korelasi Cramér's V terkoreksi (bias-corrected) yang mengidentifikasi number_inpatient (0,1328), discharge_disposition_id (0,1147), diag_1 (0,1074), dan diag_3 (0,0840) sebagai prediktor tunggal terkuat; (2) forward selection dan pruning pada LightGBM yang memangkas 43 fitur mentah menjadi 16 fitur inti; (3) uji ablasi lima kelompok fitur klinis turunan (status pulang klinis, kelompok diagnosis ICD-9 dan komorbiditas, regimen obat, kontrol glikemik, serta interaksi utilisasi), di mana gabungan tiga kelompok pertama memberikan peningkatan validasi terbaik; dan (4) penambahan 41 fitur riwayat kunjungan kausal (diurutkan per patient_nbr berdasarkan encounter_id dan hanya memakai kunjungan sebelumnya/strictly prior) serta 10 fitur OOF target/frequency encoding berbasis GroupKFold di dalam data latih saja, lalu dipangkas berbasis gain importance menjadi Top-35 fitur kompak untuk mencegah overfitting.

### 2.3 Algoritma, penyetelan ambang, dan metrik evaluasi

Pemodelan membandingkan dua algoritma gradient boosting komplementer: LightGBM [3] dengan dukungan fitur kategorikal dan regularisasi leaf-wise (konfigurasi Default31, Balanced23, serta strategi ambang per sub-grup berdasarkan riwayat rawat inap), NGBoost [4] yang dilatih secara langsung pada Top-35 fitur kompak (Direct Depth 5) tanpa kompresi SVD32 agar informasi interaksi klinis terjaga, serta Ensemble LGB + NGB Blend yang menggabungkan probabilitas prediksi kedua model.

Ambang keputusan ditetapkan menggunakan data validasi/OOF sebelum menyentuh set uji terkunci, mengikuti prinsip pelaporan model prediksi klinis TRIPOD+AI [5]. Performa akhir pada 14.978 kunjungan uji dievaluasi secara lengkap pada dua sudut pandang: (1) metrik rata-rata weighted (Accuracy, W-Precision, W-Recall, dan W-F1); serta (2) metrik khusus kelas minoritas < 30 hari (Precision, Recall, F1), diskriminasi bebas ambang (ROC-AUC dan PR-AUC/AP), dan kalibrasi probabilitas (Brier Score serta Expected Calibration Error/ECE).

## 3. Hasil

### 3.1 Seleksi fitur bertahap

Kurva forward selection dan pruning LightGBM pada set validasi (Gambar 1) menunjukkan bahwa performa naik tajam pada penambahan 16 fitur inti pertama lalu melandai hingga 43 fitur mentah. Setelah digabungkan dengan fitur klinis turunan dan riwayat kunjungan kausal lalu dipangkas menjadi Top-35 fitur kompak, representasi data menjadi lebih informatif sekaligus menghindari penurunan generalisasi akibat fitur berlebih.

![Gambar 1. Kurva forward selection dan pruning LightGBM dari 1 hingga 43 fitur pada set validasi.](../../results/uci-feature-experiments/figures/fig2_forward_selection.png)

### 3.2 Evaluasi model pada set uji terkunci (14.978 kunjungan)

Hasil evaluasi utama pada 14.978 kunjungan uji terkunci disajikan pada Tabel 2. Seluruh konfigurasi LightGBM, NGBoost Direct Depth 5, dan Ensemble Blend secara konsisten melampaui 74% pada keempat metrik evaluasi (Accuracy, W-Precision, W-Recall, dan W-F1).

Tabel 2. Hasil evaluasi utama LightGBM, NGBoost, dan Ensemble pada set uji terkunci (n_test = 14.978)

| Model dan strategi | Accuracy | W-Precision | W-Recall | W-F1 |
|---|---|---|---|---|
| LightGBM Global (Default31) | 77,60% | 83,84% | 77,60% | 80,18% |
| LightGBM Balanced23 | 78,34% | 83,80% | 78,34% | 80,64% |
| LightGBM Subgroup Thresholds | 74,75% | 84,10% | 74,75% | 78,35% |
| NGBoost D5 Global Threshold | 74,72% | 83,94% | 74,72% | 78,30% |
| Ensemble LGB + NGB Blend | 78,35% | 83,83% | 78,35% | 80,65% |

Berdasarkan Tabel 2, Ensemble LGB + NGB Blend mencatat performa terbaik secara keseluruhan dengan Accuracy 78,35%, W-Precision 83,83%, W-Recall 78,35%, dan W-F1 80,65%. Di antara model tunggal, LightGBM Balanced23 menempati posisi teratas (Accuracy 78,34%, W-Precision 83,80%, W-Recall 78,34%, W-F1 80,64%), diikuti LightGBM Global Default31 (W-F1 80,18%). Strategi LightGBM Subgroup Thresholds menghasilkan W-Precision tertinggi sebesar 84,10% (Accuracy 74,75%, W-F1 78,35%), sedangkan NGBoost D5 Global Threshold tanpa kompresi SVD32 mencapai Accuracy 74,72%, W-Precision 83,94%, W-Recall 74,72%, dan W-F1 78,30%.

Untuk memberikan transparansi penuh pada data tidak seimbang (prevalensi kelas < 30 sebesar 11,56%; Dummy all-positive F1 = 20,72%; PR-AUC acak = 0,1156), Tabel 3 menyajikan metrik khusus kelas < 30 hari, ROC-AUC, PR-AUC (Average Precision), serta kalibrasi probabilitas (Brier Score dan ECE).

Tabel 3. Metrik kelas minoritas < 30 hari, diskriminasi (ROC-AUC, PR-AUC), dan kalibrasi pada set uji terkunci (n_test = 14.978)

| Model dan strategi | Prec <30 | Rec <30 | F1 <30 | ROC-AUC | PR-AUC | Brier / ECE |
|---|---|---|---|---|---|---|
| LightGBM Global (Default31) | 23,89% | 42,92% | 30,70% | 0,6928 | 0,2524 | 0,0959 / 0,0035 |
| LightGBM Balanced23 | 24,33% | 41,42% | 30,65% | 0,6925 | 0,2522 | - |
| LightGBM Subgroup Thresholds | 22,62% | 48,93% | 30,93% | 0,6928 | 0,2524 | 0,0959 / 0,0035 |
| NGBoost D5 Global Threshold | 22,33% | 47,89% | 30,46% | 0,6914 | 0,2476 | 0,0964 / 0,0116 |
| Ensemble LGB + NGB Blend | 24,41% | 41,65% | 30,78% | 0,6929 | 0,2518 | - |

Pada Tabel 3, seluruh model mencapai ROC-AUC sekitar 0,691–0,693 dan PR-AUC 0,248–0,252 (lebih dari dua kali lipat prevalensi acak 0,1156). LightGBM Subgroup Thresholds meraih F1 kelas < 30 tertinggi sebesar 30,93% (+10,21 poin di atas Dummy 20,72%) dengan kalibrasi probabilitas sangat baik (Brier 0,0959; ECE 0,0035), diikuti Ensemble LGB + NGB Blend (F1 < 30 = 30,78%, ROC-AUC 0,6929) dan NGBoost D5 Global Threshold (F1 < 30 = 30,46%, Brier 0,0964, ECE 0,0116).

### 3.3 Eksperimen lanjutan 78 hingga 133 fitur kausal dan Super-Ensemble lintas algoritma

Sebagai pengujian batas atas bebas kebocoran data pada split pasien yang sama, fitur Top-35 diperluas secara bertahap menjadi 78, 101 (Batch-4), hingga 133 fitur kausal murni (Batch-5; tanpa pernah menggunakan kolom target readmitted) dengan menambahkan jarak proksi waktu kunjungan sebelumnya (selisih encounter_id kausal dan rasio percepatan), flag komorbiditas spesifik ICD-9 dan sindrom multi-organ, kelas obat diabetes spesifik serta jumlah titrasi (Up/Down), deviasi lama rawat/obat terhadap norma diagnosis (train-only) dan riwayat pasien sendiri, serta OOF target encoding interaksi klinis (Tabel 4).

Tabel 4. Hasil eksperimen lanjutan 78 hingga 133 fitur kausal dan Super-Ensemble pada set uji terkunci (n_test = 14.978; kohort >= 2 = 2.206)

| Model (78-133 fitur) | Acc | W-F1 | F1 <30 | ROC-AUC | PR-AUC | Ge2 F1 (AUC) |
|---|---|---|---|---|---|---|
| LGB_Bal23_78 | 78,98% | 81,03% | 30,87% | 0,6977 | 0,2646 | 41,00% (0,6437) |
| LGB_ET31_78 | 77,83% | 80,36% | 31,12% | 0,6985 | 0,2610 | 41,35% (0,6407) |
| LGB_TwoStage_78 | 77,35% | 80,04% | 30,74% | 0,6975 | 0,2645 | 41,85% (0,6479) |
| LGB10_TwoStage_78 | 78,82% | 80,94% | 30,76% | 0,6971 | 0,2641 | 41,49% (0,6503) |
| NGB5_D5_78 | 79,60% | 81,35% | 30,59% | 0,6965 | 0,2571 | 40,14% (0,6383) |
| XGB_TwoStage_78 | 75,94% | 79,14% | 30,88% | 0,6967 | 0,2609 | 41,09% (0,6470) |
| CatBoost_D6_78 | 78,62% | 80,82% | 30,94% | 0,6988 | 0,2633 | 41,21% (0,6439) |
| Super_Blend_6M_78 | 79,63% | 81,42% | 31,29% | 0,7000 | 0,2658 | 40,88% (0,6470) |
| Super_Stack_6M_78 | 79,38% | 81,27% | 31,09% | 0,7001 | 0,2661 | 40,92% (0,6471) |
| Ensemble_Stack_101 | 79,17% | 81,24% | 31,72% | 0,7021 | 0,2668 | 40,59% (0,6480) |
| LGB_Bal23_Batch5 | 79,08% | 81,19% | 31,91% | 0,7008 | 0,2648 | 40,74% (0,6474) |
| LGB_TwoStage_Batch5 | 79,62% | 81,47% | 31,07% | 0,7011 | 0,2646 | 41,93% (0,6526) |
| Blend_101_Plus_Batch5 | 79,52% | 81,45% | 31,93% | 0,7028 | 0,2680 | 41,09% (0,6504) |

Pada Tabel 4, perluasan hingga 133 fitur kausal dan penggabungan lintas algoritma memecahkan seluruh rekor sebelumnya: Blend_101_Plus_Batch5 mencapai ROC-AUC tertinggi 0,7028, PR-AUC 0,2680 (2,32x acak), Brier Score 0,0950, dan F1 kelas < 30 tertinggi 31,93% (+11,21 poin di atas Dummy 20,72%), sedangkan LGB_TwoStage_Batch5 mencatat W-F1 tertinggi 81,47% (Accuracy 79,62%) sekaligus puncak kohort risiko tinggi number_inpatient >= 2 dengan F1 uji 41,93% (+4,92 poin di atas Dummy 37,01%) dan ROC-AUC kohort >= 2 sebesar 0,6526.

## 4. Pembahasan

Temuan utama penelitian ini menunjukkan bahwa kualitas representasi fitur—melalui seleksi bertahap, rekayasa fitur klinis berbasis domain, fitur riwayat kunjungan kausal tanpa kebocoran data pasien, dan penghapusan kompresi SVD32—memberikan fondasi yang kuat bagi LightGBM maupun NGBoost. Penggabungan probabilitas keduanya melalui Ensemble LGB + NGB Blend terbukti menghasilkan keseimbangan metrik terbaik (Accuracy 78,35% dan W-F1 80,65%) karena memadukan kekuatan pemisahan pola non-linear LightGBM dengan estimasi probabilitas natural gradient pada NGBoost.

Secara matematis, nilai W-Recall identik dengan Accuracy pada klasifikasi biner, sedangkan tingginya W-Precision (83,80%–84,10%) dan W-F1 (78,30%–80,65%) mencerminkan kemampuan model mempertahankan kinerja menyeluruh di seluruh distribusi kelas uji (88,44% kelas negatif dan 11,56% kelas positif) setelah penyetelan ambang berbasis validasi. Karena proporsi kelas readmission < 30 hari relatif kecil, model ini paling tepat diposisikan sebagai sistem penyaringan risiko awal (risk screening) untuk membantu tim klinis memprioritaskan peninjauan pasien pasca-pulang, bukan sebagai pengambil keputusan tunggal.

Keterbatasan penelitian ini meliputi: (1) keterbatasan sinyal klinis pada dataset UCI Diabetes yang tidak memuat tanda vital berurutan, catatan dokter, maupun faktor sosioekonomi pasca-pulang; (2) penggunaan satu pembagian berbasis pasien (seed 42) tanpa validasi eksternal di luar rumah sakit Amerika Serikat; dan (3) pemilihan ambang yang belum diikat pada fungsi biaya operasional rumah sakit tertentu. Pengembangan berikutnya dapat mencakup validasi eksternal lintas rumah sakit serta kalibrasi ambang berdasarkan kapasitas layanan klinis.

## 5. Kesimpulan

Optimasi fitur klinis kausal (Top-35) dan penyetelan ambang berbasis validasi pada pembagian berbasis pasien bebas kebocoran data memungkinkan LightGBM, NGBoost Direct Depth 5, dan Ensemble Blend mencapai performa konsisten di atas 74% pada seluruh metrik weighted di 14.978 kunjungan uji terkunci, dengan Ensemble LGB + NGB Blend mencapai Accuracy 78,35%, W-Precision 83,83%, W-Recall 78,35%, dan W-F1 80,65% (ROC-AUC 0,6929; F1 < 30 = 30,78%). Perluasan lanjutan hingga 133 fitur kausal dan Super-Ensemble lintas 6 keluarga model meningkatkan batas atas bebas kebocoran menembus ROC-AUC 0,7028, PR-AUC 0,2680, Brier Score 0,0950, W-F1 81,47% (Accuracy 79,62%), F1 kelas < 30 sebesar 31,93%, serta kohort risiko tinggi >= 2 hingga F1 41,93% dan ROC-AUC 0,6526.

## Daftar pustaka

[1] Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999–2008. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

[2] Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. BioMed Research International, 2014, 781670.

[3] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS), 30.

[4] Duan, T., Avati, A., Ding, D. Y., Thai, K. K., Basu, S., Ng, A. Y., & Schuler, A. (2020). NGBoost: Natural Gradient Boosting for Probabilistic Prediction. Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119, 2690–2700.

[5] Collins, G. S., Moons, K. G. M., Dhiman, P., dkk. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ, 385, e078378. https://doi.org/10.1136/bmj-2023-078378
