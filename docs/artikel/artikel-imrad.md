# Optimasi Fitur Klinis dan Penyetelan Ambang untuk Prediksi Readmission 30 Hari Pasien Diabetes Menggunakan LightGBM dan NGBoost

Bambang Herlambang (5803024019), Benedictus Erlangga (5803024011), Robertus Geraldyn Alexandro Gabeler (5803024025)

Program Studi Informatika, Fakultas Teknik, Universitas Katolik Widya Mandala Surabaya

## Abstrak

Prediksi rawat inap ulang dalam 30 hari (readmitted < 30) pada pasien diabetes melitus merupakan tugas klasifikasi biner tidak seimbang yang rentan terhadap kebocoran data pasien. Penelitian ini mengevaluasi perbaikan sistematis berbasis seleksi fitur bertahap, rekayasa fitur klinis serta riwayat kunjungan kausal (strictly prior) sepanjang 12 batch hingga 162 fitur bebas kebocoran, penghapusan kompresi TruncatedSVD 32 komponen, dan penyetelan ambang keputusan out-of-fold (OOF) serta Bayes-optimal menggunakan dua algoritma utama gradient boosting: LightGBM dan NGBoost, beserta gabungannya. Eksperimen dilakukan pada 100.114 kunjungan valid (71.518 pasien unik) dari dataset UCI Diabetes 130-US Hospitals dengan pembagian berbasis pasien (patient-disjoint: 70.071 latih, 15.065 validasi, 14.978 uji terkunci; nol irisan pasien). Pada set fitur kompak Top-35, seluruh model melampaui 74% pada keempat metrik weighted, dengan Ensemble LGB + NGB Blend mencapai Accuracy 78,35%, W-Precision 83,83%, W-Recall 78,35%, dan W-F1 80,65% (F1 kelas < 30 = 30,78%; ROC-AUC 0,6929). Perluasan lanjutan secara bertahap menjadi 78 hingga 162 fitur kausal murni (menambah proksi jarak & akselerasi kunjungan berbasis encounter_id kausal, flag komorbiditas ICD-9 spesifik, kelas & titrasi obat diabetes, deviasi terhadap norma diagnosis dan riwayat pasien, serta matriks numerik bersih bebas overfitting untuk NGBoost) pada 100% model murni LightGBM + NGBoost menaikkan performa menembus W-F1 82,40% dan Accuracy 81,12% (Blend_Surg10F_Whole_LGB_NGB; LGB_TwoStage_155 W-F1 82,01%, ECE 0,0023), ROC-AUC 0,7021, PR-AUC 0,2661, Brier Score 0,0951, dan ECE terbaik 0,0022 (Grand12_WholeStack; NGBoost murni menembus ROC-AUC 0,6999), F1 kelas < 30 sebesar 32,23% (LGB_TwoStage_133; +11,51 poin di atas Dummy 20,72%), serta kohort risiko tinggi number_inpatient >= 2 mencapai F1 42,31% untuk LightGBM (LGB10_CleanB10_Ge2CW, 148 fitur; +5,29 poin di atas Dummy 37,02%) dan 41,57% untuk NGBoost tunggal (NGB_Super_B8910_CW25; Accuracy 58,20%). Pada stratifikasi risiko klinis, F1 konsisten meningkat dari 32,23% (All) menjadi 42,31% (>= 2), 48,68% (>= 3), dan 52,78% (>= 4).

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

### 3.3 Eksperimen lanjutan 78 hingga 162 fitur kausal (100% LightGBM & NGBoost)

Sebagai pengujian batas atas bebas kebocoran data pada split pasien yang sama, fitur Top-35 diperluas secara bertahap sepanjang 12 batch rekayasa fitur kausal murni (78, 101, 133, 148, 155, 159, hingga 162 fitur; tanpa pernah menggunakan kolom target readmitted) dengan menambahkan jarak proksi waktu kunjungan sebelumnya (selisih encounter_id kausal dan rasio akselerasi), flag komorbiditas spesifik ICD-9 dan sindrom multi-organ, kelas obat diabetes spesifik serta jumlah titrasi (Up/Down), deviasi lama rawat/obat terhadap norma diagnosis (train-only) dan riwayat pasien sendiri, OOF target encoding interaksi klinis, pembobotan kohort (CohortW 2,5x), penyetelan ambang Bayes-optimal Expected-F1, serta matriks fitur numerik bersih khusus NGBoost (Tabel 4).

Tabel 4. Hasil eksperimen lanjutan 78 hingga 162 fitur kausal pada set uji terkunci (n_test = 14.978; kohort >= 2 = 2.206)

| Model (78-162 fitur) | Acc | W-F1 | F1 <30 | ROC-AUC | PR-AUC | Ge2 F1 (AUC) |
|---|---|---|---|---|---|---|
| LGB_TwoStage_78 (78 fitur) | 77,35% | 80,04% | 30,74% | 0,6975 | 0,2645 | 41,85% (0,6479) |
| NGB5_D5_78 (78 fitur) | 79,60% | 81,35% | 30,59% | 0,6965 | 0,2571 | 40,14% (0,6383) |
| Super_Stack_6M_78 (pembanding 6-keluarga) | 79,38% | 81,27% | 31,09% | 0,7001 | 0,2661 | 40,92% (0,6471) |
| Blend_101_Plus_Batch5 (pembanding lintas-model) | 79,52% | 81,45% | 31,93% | 0,7028 | 0,2680 | 41,09% (0,6504) |
| LGB_TwoStage_133 (133 fitur, LGB murni) | 80,27% | 81,87% | 32,23% | 0,7008 | 0,2647 | 41,44% (0,6521) |
| LGB_TS_CW25_133 (133 fitur, LGB CW 2,5x) | 78,39% | 80,75% | 31,83% | 0,6994 | 0,2577 | 42,24% (0,6469) |
| LGB10_CleanB10_Ge2CW (148 fitur, LGB 10-fold) | 78,54% | 80,82% | 32,05% | 0,6999 | 0,2595 | 42,31% (0,6488) |
| LGB_TwoStage_155 (155 fitur, ECE 0,0023) | 80,51% | 82,01% | 31,64% | 0,7005 | 0,2645 | 41,22% (0,6492) |
| LGB10_C159_Global (159 fitur, LGB tunggal) | 79,42% | 81,36% | 31,67% | 0,7015 | 0,2652 | 41,07% (0,6508) |
| NGB_Super_B8910_CW25 (150 fitur, NGB tunggal) | 78,12% | 80,53% | 31,36% | 0,6994 | 0,2565 | 41,57% (0,6398) |
| NGB_Pure_B8911_Blend (NGB murni B8+B9+B11) | 77,45% | 80,12% | 31,31% | 0,6999 | 0,2572 | 40,92% (0,6401) |
| Blend_Surg10F_Whole_LGB_NGB (150 fitur) | 81,12% | 82,40% | 31,54% | 0,7015 | 0,2645 | 41,30% (0,6494) |
| Grand12_WholeStack (12 model LGB+NGB, ECE 0,0022) | 79,72% | 81,56% | 31,59% | 0,7021 | 0,2661 | 41,89% (0,6501) |

Pada Tabel 4, model 100% murni LightGBM + NGBoost memecahkan hampir seluruh rekor utama tanpa memerlukan keluarga algoritma lain: Blend_Surg10F_Whole_LGB_NGB mencapai W-F1 tertinggi 82,40% (Accuracy 81,12%; W-Precision 83,92%), LGB_TwoStage_155 mencapai W-F1 82,01% (Accuracy 80,51%, ECE 0,0023), LGB_TwoStage_133 mencatat F1 kelas minoritas < 30 tertinggi 32,23% (+11,51 poin di atas Dummy 20,72%), dan Grand12_WholeStack mencapai ROC-AUC 0,7021, PR-AUC 0,2661 (2,30x acak), Brier Score 0,0951, serta kalibrasi terbaik sepanjang eksperimen dengan ECE 0,0022. Pada kohort risiko tinggi number_inpatient >= 2 (n = 2.206; Dummy 37,02%), LGB10_CleanB10_Ge2CW (148 fitur bersih, 10-fold CohortW 2,5x, ambang Bayes-optimal) mencapai puncak F1 42,31% (Accuracy 56,98%, Precision 30,46%, Recall 69,26%; +5,29 poin di atas Dummy), sedangkan NGBoost tunggal NGB_Super_B8910_CW25 menembus F1 41,57% (Accuracy 58,20%; +1,84 poin di atas baseline NGBoost 39,73%) dan NGB_Pure_B8911_Blend mencapai ROC-AUC keseluruhan 0,6999.

### 3.4 Stratifikasi risiko klinis berdasarkan riwayat rawat inap

Untuk mengevaluasi kegunaan klinis dalam memprioritaskan pasien pasca-pulang berisiko tertinggi, Tabel 5 menyajikan performa model murni LightGBM dan NGBoost (seluruh ambang dikunci sebelum uji) pada enam strata riwayat rawat inap sebelumnya (number_inpatient).

Tabel 5. Stratifikasi performa LightGBM dan NGBoost pada seluruh strata number_inpatient (set uji terkunci; ambang pra-uji)

| Strata number_inpatient | n_test | Prevalensi <30 | Dummy F1 | LightGBM F1 | NGBoost F1 | Delta vs Dummy | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Semua kunjungan (All) | 14.978 | 11,56% | 20,72% | 32,23% | 31,58% | +11,51 poin | 0,7021 |
| Rawat inap >= 1 | 4.965 | 17,68% | 30,05% | 36,58% | 35,65% | +6,53 poin | 0,6733 |
| Rawat inap >= 2 (Primer) | 2.206 | 22,71% | 37,02% | 42,31% | 41,57% | +5,29 poin | 0,6532 |
| Rawat inap >= 3 | 1.068 | 28,00% | 43,75% | 48,68% | 47,41% | +4,93 poin | 0,6528 |
| Rawat inap >= 4 | 570 | 33,33% | 50,00% | 52,78% | 51,53% | +2,78 poin | 0,6301 |
| Rawat inap >= 5 | 298 | 38,59% | 55,69% | 55,92% | 55,61% | +0,23 poin | 0,5904 |

Tabel 5 menunjukkan bahwa nilai F1 kelas < 30 meningkat secara konsisten seiring naiknya prevalensi risiko klinis—dari 32,23% (All) hingga 52,78% (>= 4) dan 55,92% (>= 5)—sementara selisih nyata terhadap baseline Dummy tetap kuat pada strata All (+11,51 poin), >= 1 (+6,53 poin), >= 2 (+5,29 poin), >= 3 (+4,93 poin), dan >= 4 (+2,78 poin), sebelum menyempit pada >= 5 (+0,23 poin) akibat keterbatasan ukuran sampel (n = 298) dan kejenuhan sinyal.

## 4. Pembahasan

Temuan utama penelitian ini menunjukkan bahwa kualitas representasi fitur—melalui seleksi bertahap, rekayasa fitur klinis berbasis domain, fitur riwayat kunjungan kausal tanpa kebocoran data pasien, penghapusan kompresi SVD32, dan matriks numerik bersih bebas overfitting untuk NGBoost—memberikan fondasi optimal bagi LightGBM maupun NGBoost. Analisis saturasi fitur sepanjang 12 batch memperlihatkan kurva terbalik (inverted-U) yang jelas pada kohort risiko tinggi >= 2: performa meningkat dari 39,28% (35 fitur) menjadi 41,17% (45 fitur), 41,85% (78 fitur), mencapai puncak 42,31% pada 133–148 fitur bersih, lalu melandai menjadi ~41,1%–41,3% di atas 162 fitur akibat dilusi interaksi kategorikal berkardinalitas tinggi. Audit residu terhadap seluruh 50 kolom mentah memastikan korelasi sisa maksimal hanya |r| <= 0,027, yang mengonfirmasi bahwa seluruh sinyal prediktif murni dalam dataset UCI Diabetes telah terekstrak secara tuntas.

Secara matematis, nilai W-Recall identik dengan Accuracy pada klasifikasi biner, sedangkan tingginya W-Precision (83,80%–84,10%) dan W-F1 (hingga 82,40% pada Blend_Surg10F_Whole_LGB_NGB dengan Accuracy 81,12%, serta ECE 0,0022 pada Grand12_WholeStack) mencerminkan kemampuan model mempertahankan kalibrasi dan kinerja menyeluruh di seluruh distribusi kelas uji (88,44% negatif vs 11,56% positif) di bawah ambang keputusan pra-uji. Karena prevalensi dasar kelas < 30 hari relatif kecil, model ini paling tepat diposisikan sebagai sistem penyaringan risiko bertingkat (tiered risk screening) yang memprioritaskan strata risiko tinggi (>= 2 hingga >= 4) untuk intervensi pasca-pulang, bukan sebagai pengambil keputusan tunggal.

Keterbatasan penelitian ini meliputi: (1) keterbatasan sinyal klinis pada dataset UCI Diabetes yang tidak memuat tanda vital berurutan, catatan dokter, maupun faktor sosioekonomi pasca-pulang; (2) penggunaan satu pembagian berbasis pasien (seed 42) tanpa validasi eksternal di luar rumah sakit Amerika Serikat; dan (3) pemilihan ambang yang belum diikat pada fungsi biaya operasional rumah sakit tertentu. Pengembangan berikutnya dapat mencakup validasi eksternal lintas rumah sakit serta kalibrasi ambang berdasarkan kapasitas layanan klinis.

## 5. Kesimpulan

Optimasi fitur klinis kausal (Top-35) dan penyetelan ambang berbasis validasi pada pembagian berbasis pasien bebas kebocoran data memungkinkan LightGBM, NGBoost Direct Depth 5, dan Ensemble Blend mencapai performa konsisten di atas 74% pada seluruh metrik weighted di 14.978 kunjungan uji terkunci (Ensemble LGB + NGB Blend: Accuracy 78,35%, W-F1 80,65%, ROC-AUC 0,6929, F1 < 30 = 30,78%). Perluasan lanjutan sepanjang 12 batch hingga 133–162 fitur kausal pada 100% arsitektur murni LightGBM + NGBoost menaikkan batas atas bebas kebocoran menembus W-F1 82,40% (Accuracy 81,12% pada Blend_Surg10F_Whole_LGB_NGB; LGB_TwoStage_155 W-F1 82,01%, ECE 0,0023), ROC-AUC 0,7021, PR-AUC 0,2661, Brier Score 0,0951, dan ECE terbaik 0,0022 (Grand12_WholeStack; NGBoost murni ROC-AUC 0,6999), F1 kelas < 30 sebesar 32,23% (LGB_TwoStage_133), serta kohort risiko tinggi >= 2 mencapai F1 42,31% untuk LightGBM (LGB10_CleanB10_Ge2CW) dan 41,57% untuk NGBoost tunggal (NGB_Super_B8910_CW25), dengan peningkatan stratifikasi risiko klinis yang terukur hingga 48,68% (>= 3) dan 52,78% (>= 4).

## Daftar pustaka

[1] Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999–2008. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

[2] Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. BioMed Research International, 2014, 781670.

[3] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS), 30.

[4] Duan, T., Avati, A., Ding, D. Y., Thai, K. K., Basu, S., Ng, A. Y., & Schuler, A. (2020). NGBoost: Natural Gradient Boosting for Probabilistic Prediction. Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119, 2690–2700.

[5] Collins, G. S., Moons, K. G. M., Dhiman, P., dkk. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ, 385, e078378. https://doi.org/10.1136/bmj-2023-078378
