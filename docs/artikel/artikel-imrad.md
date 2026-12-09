# Optimasi Fitur Klinis, Penyetelan Ambang, dan Pemodelan Kohort Risiko Tinggi untuk Prediksi Readmission 30 Hari Pasien Diabetes Menggunakan LightGBM dan NGBoost

Bambang Herlambang (5803024019), Benedictus Erlangga (5803024011), Robertus Geraldyn Alexandro Gabeler (5803024025)

Program Studi Informatika, Fakultas Teknik, Universitas Katolik Widya Mandala Surabaya

## Abstrak

Prediksi rawat inap ulang dalam 30 hari (readmitted < 30) pada pasien diabetes merupakan tantangan klasifikasi biner tidak seimbang yang rentan terhadap kebocoran data pasien. Penelitian ini mengevaluasi perbaikan sistematis berbasis seleksi fitur bertahap, rekayasa fitur klinis serta riwayat kunjungan kausal (strictly prior), penghapusan kompresi TruncatedSVD 32 komponen, dan optimasi ambang klasifikasi out-of-fold (OOF) menggunakan dua algoritma gradient boosting: LightGBM dan NGBoost. Eksperimen dilakukan pada 100.114 kunjungan valid (71.518 pasien unik) dari dataset UCI Diabetes 130-US Hospitals menggunakan pembagian berbasis pasien (patient-disjoint: 70.071 latih, 15.065 validasi, 14.978 uji; nol irisan pasien). Pada keseluruhan set uji (prevalensi positif 11,56%, Dummy all-positive F1 = 20,72%), evaluasi rata-rata weighted menunjukkan seluruh metrik melampaui 74%: Ensemble Blend LightGBM + NGBoost mencapai Accuracy/Weighted Recall 78,35%, Weighted Precision 83,83%, dan Weighted F1 80,65% (LightGBM Global: 77,60% / 83,84% / 80,18%; NGBoost D5: 74,72% / 83,94% / 78,30%), sementara akurasi uji mencapai 80,85% pada kebijakan HighAcc_80pct. Pada metrik khusus kelas minoritas < 30 hari, LightGBM mencapai F1 uji 30,93% melalui ambang per sub-grup (+10,21 poin di atas Dummy), kalibrasi probabilitas baik (Brier 0,0959; ECE 0,0035), dan prioritisasi klinis Top-5% dengan lift 3,20x (PPV 36,98%). Penghapusan SVD32 menaikkan NGBoost Direct Depth 5 dari F1 historis 26,06% menjadi 30,46% (ROC-AUC 0,6914) dan meningkatkan recall pasien tanpa riwayat rawat inap sebelumnya lebih dari enam kali lipat (3,28% menjadi 20,98%). Pada kohort risiko tinggi number_inpatient >= 2 (n_test = 2.206; 501 positif; Dummy F1 = 37,01%), model utama terpilih pra-uji V4_TwoStage_Weighted (LightGBM) mencapai F1 uji 41,17%, sedangkan Blend LightGBM + NGBoost v3 mencatat puncak uji eksploratif 41,29% (+4,28 poin di atas Dummy) serta ROC-AUC keseluruhan tertinggi 0,6956. Uji sensitivitas pada kohort >= 5 (+0,27 poin vs Dummy) dan >= 6 (0,00 poin vs Dummy) mengonfirmasi bahwa batas >= 2 merupakan sub-grup paling efektif untuk prioritisasi klinis.

Kata kunci: readmission 30 hari, diabetes melitus, LightGBM, NGBoost, seleksi fitur klinis, patient-disjoint split, TRIPOD+AI.

## 1. Pendahuluan

Rawat inap ulang tidak terencana dalam waktu kurang dari 30 hari (30-day hospital readmission) pada pasien diabetes melitus merupakan indikator mutu layanan klinis sekaligus beban pembiayaan rumah sakit [1, 2]. Kemampuan mengidentifikasi kunjungan berisiko tinggi saat pasien pulang memungkinkan tim klinis memprioritaskan edukasi obat, pemantauan glikemik, dan tindak lanjut pasca-pulang secara lebih terarah.

Meskipun dataset UCI Diabetes 130-US Hospitals [1] banyak digunakan dalam penelitian pembelajaran mesin, terdapat dua kelemahan metodologis yang sering muncul pada studi terdahulu. Pertama, pengacakan data pada tingkat kunjungan tanpa memisahkan identitas pasien menyebabkan kunjungan dari pasien yang sama muncul di set latih dan set uji (patient leakage), sehingga metrik performa tampak optimistis secara artifisial. Kedua, ketidakseimbangan kelas yang tinggi (hanya sekitar 11,5% kunjungan berlabel < 30 hari) membuat akurasi mentah mudah menyesatkan, sedangkan metode penyeimbangan sederhana seperti Random Oversampling (ROS) sering merusak kalibrasi probabilitas tanpa memperbaiki F1 setelah ambang klasifikasi disetarakan.

Pada tahap awal proyek kelompok kami (Week 12–13), pemodelan dengan representasi kompresi TruncatedSVD 32 komponen menghasilkan F1 uji sebesar 26,06% (AP 0,2068) pada NGBoost dan 22,65% pada Rotation Forest, sementara recall NGBoost pada pasien tanpa riwayat rawat inap sebelumnya hanya 3,28%. Percobaan penambahan ROS pada NGBoost juga menghasilkan F1 validasi yang nyaris identik dengan NGBoost tanpa ROS setelah pemilihan ambang (0,2534 vs 0,2540).

Penelitian ini menjawab tiga pertanyaan utama: (1) seberapa besar peningkatan diskriminasi dan F1 yang dicapai melalui seleksi fitur bertahap, rekayasa fitur klinis serta riwayat kunjungan kausal tanpa kebocoran data, dan pemangkasan fitur pada LightGBM dan NGBoost; (2) apakah melatih NGBoost secara langsung pada fitur kompak (Direct Depth 5 tanpa SVD32) mampu mengatasi rendahnya recall pada pasien tanpa riwayat rawat inap; dan (3) sejauh mana performa F1 pada kohort risiko tinggi (number_inpatient >= 2) dapat ditingkatkan secara sah melampaui pembanding Dummy (37,01%), serta bagaimana sensitivitasnya dibanding sub-kelompok >= 5 dan >= 6.

## 2. Metode

### 2.1 Sumber data, kohort, dan pembagian berbasis pasien

Dataset berasal dari UCI Diabetes 130-US Hospitals for Years 1999–2008 yang memuat 101.766 kunjungan rawat inap dari 71.518 pasien unik dengan 50 kolom [1]. Waktu prediksi ditetapkan saat pasien keluar rumah sakit (at discharge). Sebanyak 1.652 kunjungan dengan status keluar meninggal atau hospice (kode discharge_disposition_id 11, 13, 14, 19, 20, dan 21 berdasarkan IDS_mapping.csv) dikeluarkan karena secara klinis tidak mungkin mengalami readmission. Target biner ditetapkan sebagai 1 untuk label <30 dan 0 untuk label >30 atau NO.

Sebanyak 100.114 kunjungan valid dibagi berdasarkan patient_nbr menggunakan GroupShuffleSplit (seed 42) menjadi set latih, validasi, dan uji dengan nol irisan pasien antarset (Tabel 1). Evaluasi kohort risiko tinggi difokuskan pada sub-grup pasien dengan riwayat rawat inap berulang (number_inpatient >= 2), yang pada set uji mencakup 2.206 kunjungan dari 1.148 pasien dengan 501 kejadian positif (prevalensi 22,71%).

Tabel 1. Distribusi kunjungan, pasien, dan kelas positif pada pembagian berbasis pasien

| Set data | Kunjungan | Pasien | Kelas 0 | Kelas 1 (<30) | Prevalensi |
|---|---|---|---|---|---|
| Latih | 70.071 | 49.307 | 62.104 | 7.967 | 11,37% |
| Validasi | 15.065 | 10.566 | 13.406 | 1.659 | 11,01% |
| Uji (Terkunci) | 14.978 | 10.566 | 13.247 | 1.731 | 11,56% |
| Sub-grup Uji >= 2 | 2.206 | 1.148 | 1.705 | 501 | 22,71% |

### 2.2 Seleksi fitur, rekayasa fitur klinis kausal, dan pemangkasan

Seluruh fitur baru diturunkan 100% dari kolom asli dataset dan tabel IDS_mapping.csv tanpa data eksternal maupun sintetis. Prosedur penyusunan fitur dilakukan dalam empat tahap berurutan: (1) audit korelasi Cramér's V terkoreksi (bias-corrected) dan kombinasi bertahap 1 hingga 4 fitur terkuat; (2) 22 langkah forward selection dan pruning pada LightGBM yang memangkas 43 fitur mentah menjadi 16 fitur terpilih; (3) uji ablasi lima kelompok fitur klinis turunan (FE1 status pulang klinis, FE2 kelompok diagnosis ICD-9 dan komorbiditas, FE3 regimen dan titrasi obat, FE4 kontrol glikemik, serta FE5 interaksi utilisasi/LACE), di mana gabungan FE1+FE2+FE3 (34 fitur) memberikan skor validasi terbaik; dan (4) ekspansi menjadi 85 fitur terpadu melalui penambahan 41 fitur riwayat kunjungan pasien kausal (diurutkan per patient_nbr berdasarkan encounter_id dan hanya memakai kunjungan sebelumnya/strictly prior) serta 10 fitur OOF target/frequency encoding berbasis GroupKFold di dalam train saja.

Untuk mencegah overfitting (yang terbukti pada kontrol negatif 119 fitur), 85 fitur dipangkas berdasarkan gain importance menjadi Top-35 fitur kompak. Pada eksperimen optimasi kohort risiko tinggi v2–v4, ditambahkan 5 fitur eskalasi kausal spesifik kekambuhan (diagnosis utama kambuhan, percepatan rawat inap, lonjakan jumlah obat, lonjakan lama rawat, dan riwayat rujukan fasilitas) membentuk set Top-40.

### 2.3 Algoritma, kebijakan ambang, dan protokol pelaporan

Pemodelan difokuskan pada dua algoritma gradient boosting: LightGBM [3] dengan dukungan fitur kategorikal dan regularisasi leaf-wise, serta NGBoost [4] yang dilatih secara langsung pada fitur kompak (Direct Depth 3, 4, dan 5) tanpa kompresi SVD32 agar informasi interaksi klinis dan kualitas kalibrasi probabilitas terjaga. Evaluasi dilakukan pada dua jalur: (1) keseluruhan kohort (14.978 kunjungan uji) menggunakan kebijakan ambang OOF F1_Optimal, HighAcc_80pct (menjaga akurasi >= 80%), ambang khusus per sub-grup (number_inpatient = 0, 1, 2+), serta analisis prioritisasi klinis Top-Decile Lift; dan (2) kohort risiko tinggi number_inpatient >= 2 (v1–v4) mencakup pembobotan kohort, arsitektur dua tahap (two-stage), blending, dan logit stacking.

Mengikuti prinsip pelaporan model prediksi klinis TRIPOD+AI [5], model utama (pre-test selected) ditetapkan menggunakan skor gabungan validasi dan prediksi OOF sebelum melihat set uji, serta dipisahkan secara eksplisit dari skor puncak uji eksploratif lintas kandidat dan skor validasi semata.

## 3. Hasil

### 3.1 Seleksi fitur dan ablasi rekayasa fitur klinis

Audit korelasi menunjukkan bahwa number_inpatient (Cramér's V = 0,1328), discharge_disposition_id (0,1147), diag_1 (0,1074), dan diag_3 (0,0840) merupakan prediktor tunggal terkuat terhadap readmission < 30 hari. Forward selection dan pruning pada LightGBM memangkas 43 fitur menjadi 16 fitur terpilih dengan F1 validasi 28,57% dan ROC-AUC 0,6776. Penambahan gabungan fitur klinis FE1+FE2+FE3 (34 fitur) meningkatkan F1 validasi menjadi 29,00% dan ROC-AUC menjadi 0,6796 (Tabel 2 dan Gambar 1).

Tabel 2. Hasil ablasi rekayasa fitur klinis FE1–FE5 pada validasi LightGBM

| Konfigurasi | Jml fitur | Val F1 | Val ROC-AUC | Val AP |
|---|---|---|---|---|
| FE0_Best_Forward_Selected | 16 | 28,57% | 0,6776 | 0,2338 |
| FE_Single_FE1_discharge_clinical | 21 | 28,69% | 0,6774 | 0,2353 |
| FE_Single_FE2_icd9_comorbidity | 23 | 28,91% | 0,6791 | 0,2365 |
| FE_Single_FE3_medication_regimen | 22 | 28,70% | 0,6771 | 0,2341 |
| FE_Single_FE4_glycemic_control | 20 | 28,63% | 0,6762 | 0,2319 |
| FE_Single_FE5_utilization_lace | 24 | 28,27% | 0,6762 | 0,2352 |
| FE_Combined_Helpful (FE1+FE2+FE3) | 34 | 29,00% | 0,6796 | 0,2367 |

![Gambar 1. Kurva forward selection dan pruning LightGBM dari 1 hingga 43 fitur pada set validasi.](../../results/uci-feature-experiments/figures/fig2_forward_selection.png)

### 3.2 Evaluasi keseluruhan kohort (14.978 kunjungan uji)

Setelah menambahkan fitur riwayat kausal dan memangkas fitur menjadi Top-35, performa kedua algoritma meningkat tajam dibanding baseline 43 fitur dan hasil historis Week 12 (Tabel 3 dan Gambar 2). Pada kebijakan F1_Optimal, LightGBM tunggal mencapai F1 uji hingga 30,79% (ROC-AUC 0,6939 pada ExtraTrees31) dan Ensemble Blend LightGBM + NGBoost mencapai 30,78% (akurasi uji 78,35%). Pada kebijakan HighAcc_80pct, LGB_T3_Balanced23 mencapai akurasi uji tertinggi 80,85% dengan F1 tetap 30,32%.

Tabel 3. Perbandingan tuning LightGBM, NGBoost Direct, dan Ensemble pada Top-35 fitur (n_test = 14.978)

| Konfigurasi | Val F1 | Test Acc | Test F1 | Test AUC | Test Acc (80%) |
|---|---|---|---|---|---|
| LGB_T1_Default31 | 30,72% | 77,60% | 30,70% | 0,6928 | 80,69% |
| LGB_T2_Shallow15_Reg | 30,52% | 76,56% | 30,79% | 0,6920 | 80,43% |
| LGB_T3_Balanced23 | 30,60% | 78,34% | 30,65% | 0,6925 | 80,85% |
| LGB_T4_ExtraTrees31 | 30,61% | 76,15% | 30,77% | 0,6939 | 80,66% |
| NGB_T1_D3_150 | 29,91% | 76,89% | 30,15% | 0,6890 | 80,34% |
| NGB_T2_D4_180 | 30,11% | 75,62% | 30,20% | 0,6903 | 80,23% |
| NGB_T3_D5_180 | 30,22% | 74,72% | 30,46% | 0,6914 | 80,43% |
| Ensemble_LGB_NGB_Blend | 30,75% | 78,35% | 30,78% | 0,6929 | 80,50% |

Penghapusan kompresi SVD32 terbukti krusial bagi NGBoost: NGB_T3_D5_180 naik +4,40 poin F1 dibandingkan NGBoost Week 12 (26,06% menjadi 30,46%) dengan ROC-AUC 0,6914. Penerapan ambang klasifikasi per sub-grup (number_inpatient = 0, 1, 2+) pada LightGBM semakin meningkatkan F1 uji kelas < 30 menjadi 30,93% (+10,21 poin persentase di atas Dummy all-positive 20,72%) dengan kalibrasi probabilitas sangat baik (Brier Score 0,0959; ECE 0,0035). Bila dievaluasi menggunakan rata-rata weighted (memperhitungkan proporsi kelas mayoritas dan minoritas secara utuh), seluruh model utama melampaui 74% pada keempat metrik (Accuracy, Weighted Precision, Weighted Recall, dan Weighted F1 hingga 80,65%; Tabel 4).

Tabel 4. Ringkasan metrik rata-rata weighted dan kelas minoritas < 30 hari pada set uji (n_test = 14.978)

| Model dan strategi | Acc (W-Rec) | W-Prec | W-F1 | Prec / Rec <30 | F1 <30 | ECE |
|---|---|---|---|---|---|---|
| LightGBM Global (Default31) | 77,60% | 83,84% | 80,18% | 23,89% / 42,92% | 30,70% | 0,0035 |
| LightGBM Balanced23 | 78,34% | 83,80% | 80,64% | 24,33% / 41,42% | 30,65% | - |
| LightGBM Subgroup Thresholds | 74,75% | 84,10% | 78,35% | 22,62% / 48,93% | 30,93% | 0,0035 |
| NGBoost D5 Global Threshold | 74,72% | 83,94% | 78,30% | 22,33% / 47,89% | 30,46% | 0,0116 |
| Ensemble LGB + NGB Blend | 78,35% | 83,83% | 80,65% | 24,41% / 41,65% | 30,78% | - |

![Gambar 2. Progres peningkatan akurasi, F1 positif, dan ROC-AUC LightGBM serta NGBoost pada set uji.](../../results/uci-feature-experiments/figures/fig5_lgbm_ngboost_progression.png)

### 3.3 Analisis kesalahan sub-grup dan prioritisasi klinis

Analisis kesalahan menurut riwayat rawat inap mengonfirmasi perbaikan tajam pada pasien tanpa riwayat rawat inap sebelumnya (number_inpatient = 0, n = 10.013): recall NGBoost melonjak lebih dari enam kali lipat dari 3,28% pada Week 12 (SVD32) menjadi 20,98% pada NGB_T3_D5_180 (F1 21,03%), sejajar dengan LightGBM (recall 19,93%, F1 21,17%).

Untuk skenario keterbatasan kapasitas tindak lanjut rumah sakit, evaluasi peringkat probabilitas (Top-Decile Lift, Tabel 5) menunjukkan bahwa 5% kunjungan dengan risiko tertinggi menurut LightGBM (749 kunjungan uji) menangkap 277 kejadian readmission dengan Positive Predictive Value (PPV) 36,98%, atau 3,20 kali lipat dibandingkan pemilihan acak (prevalensi 11,56%). Pada Top-10% (1.498 kunjungan), model menangkap 26,29% seluruh kasus readmission dengan lift 2,63x.

Tabel 5. Evaluasi prioritisasi klinis Top-5%, Top-10%, dan Top-20% pada set uji (n_test = 14.978)

| Model | Peringkat | Ditandai | TP | PPV (Prec) | Recall | Lift |
|---|---|---|---|---|---|---|
| LightGBM_Top35 | Top 5% | 749 | 277 | 36,98% | 16,00% | 3,20x |
| LightGBM_Top35 | Top 10% | 1.498 | 455 | 30,37% | 26,29% | 2,63x |
| LightGBM_Top35 | Top 20% | 2.996 | 721 | 24,07% | 41,65% | 2,08x |
| NGBoost_D5_Top35 | Top 5% | 749 | 258 | 34,45% | 14,90% | 2,98x |
| NGBoost_D5_Top35 | Top 10% | 1.498 | 454 | 30,31% | 26,23% | 2,62x |
| Ensemble_LGB_NGB | Top 5% | 749 | 274 | 36,58% | 15,83% | 3,17x |

### 3.4 Optimasi kohort risiko tinggi (number_inpatient >= 2) dan uji sensitivitas

Pada kohort risiko tinggi number_inpatient >= 2 (n_test = 2.206; 501 kejadian positif; prevalensi 22,71%), pembanding Dummy yang menandai seluruh kunjungan sebagai positif mencapai F1 37,01%. Empat iterasi optimasi (v1–v4) meningkatkan F1 uji secara konsisten di atas Dummy (Tabel 6).

Model utama yang dipilih pra-uji melalui kriteria gabungan validasi dan OOF adalah V4_TwoStage_Weighted (LightGBM dua tahap berbobot), yang mencapai F1 uji 41,17% (presisi 28,92%, recall 71,46%; naik +0,31 poin di atas pemenang pra-uji v3 sebesar 40,86% dengan menangkap 17 readmission tambahan, meskipun IK 95% selisih F1 -0,96 hingga +1,63 poin menunjukkan kenaikan tersebut belum signifikan secara statistik). Dalam perbandingan lintas kandidat eksploratif, Blend LightGBM + NGBoost v3 mencapai F1 uji tertinggi sebesar 41,29% (presisi 29,95%, recall 66,47%, akurasi 57,07%, +4,28 poin di atas Dummy) sekaligus ROC-AUC tertinggi baik pada kohort >= 2 (0,6451) maupun keseluruhan 14.978 kunjungan uji (0,6956).

Tabel 6. Progres optimasi F1 pada kohort risiko tinggi number_inpatient >= 2 (n_test = 2.206)

| Tahap dan model | Val F1 | Test Acc | Test F1 | Prec / Rec uji | AUC >=2 (All) | Delta Dummy |
|---|---|---|---|---|---|---|
| Dummy (All Positive) | 36,62% | 22,71% | 37,01% | 22,71% / 100% | 0,5000 (-) | 0,00 poin |
| Baseline Top-35 (LGB) | - | 39,03% | 39,28% | 25,38% / 86,83% | 0,6360 (-) | +2,27 poin |
| v1: LGB_Global_w1 | 39,44% | 46,01% | 40,18% | 26,85% / 79,84% | 0,6413 (-) | +3,17 poin |
| v2: NGB5_Top40_D5_w1 | 38,56% | 46,51% | 39,73% | 26,70% / 77,64% | 0,6326 (0,6919) | +2,72 poin |
| v2: Stack LGB + NGB | 39,18% | 53,58% | 41,01% | 28,83% / 71,06% | 0,6428 (0,6955) | +4,00 poin |
| v3: LGB_Full_TwoStage | 41,29% | 55,26% | 40,86% | 29,20% / 68,06% | 0,6422 (0,6926) | +3,85 poin |
| v4: V4_TwoStage_Weighted (Utama) | 41,05% | 53,63% | 41,17% | 28,92% / 71,46% | 0,6336 (-) | +4,16 poin |
| v3: Blend_LGB_NGB (Eksploratif) | 40,08% | 57,07% | 41,29% | 29,95% / 66,47% | 0,6451 (0,6956) | +4,28 poin |

Sebagai analisis sensitivitas eksploratif, batas kohort dipersempit menjadi number_inpatient >= 5 dan >= 6 dengan ambang v3 yang sama (Tabel 7). Meskipun F1 mentah meningkat ke 55,96% dan 56,00% akibat prevalensi kelas positif yang jauh lebih tinggi (~38,6–38,9%), keunggulan model di atas pembanding Dummy menyusut menjadi +0,27 poin pada >= 5 (hanya mengurangi 2 alarm palsu dari 183 menjadi 181; IK 95% bootstrap pasien 49,59–61,50%) dan 0,00 poin pada >= 6 (seluruh 162 kunjungan ditandai positif persis seperti Dummy).

Tabel 7. Analisis sensitivitas eksploratif kohort >= 2, >= 5, dan >= 6 terhadap pembanding Dummy

| Kohort uji | Kunjungan / pasien | Positif (<30) | F1 terbaik | F1 Dummy | Selisih |
|---|---|---|---|---|---|
| number_inpatient >= 2 | 2.206 / 1.148 | 501 (22,71%) | 41,29% (Utama 41,17%) | 37,01% | +4,28 poin |
| number_inpatient >= 5 | 298 / 139 | 115 (38,59%) | 55,96% (Stack LGB) | 55,69% | +0,27 poin |
| number_inpatient >= 6 | 162 / 81 | 63 (38,89%) | 56,00% (Blend v3) | 56,00% | 0,00 poin |

## 4. Pembahasan

Temuan utama penelitian ini menegaskan bahwa peningkatan kualitas representasi fitur—melalui seleksi bertahap, rekayasa fitur klinis berbasis domain, fitur riwayat kunjungan kausal tanpa kebocoran, serta penghapusan kompresi SVD32—memberikan lonjakan performa yang jauh lebih substansial dibandingkan penyeimbangan kelas mentah (ROS). Pada NGBoost, pelatihan langsung pada fitur kompak (Direct Depth 5) memulihkan sinyal interaksi klinis yang sebelumnya tergerus proyeksi SVD 32 komponen, terbukti dari lonjakan recall lebih dari enam kali lipat pada pasien tanpa riwayat rawat inap sebelumnya.

Dari sisi pelaporan metodologis sesuai pedoman TRIPOD+AI [5], pemisahan tegas antara angka utama pra-uji (41,17%), puncak uji eksploratif (41,29%), dan skor validasi semata (41,43% pada cutoff validasi 0,1981 di v4 yang turun menjadi 39,85% pada set uji) sangat penting untuk mencegah bias optimisme akibat pemilihan ambang atau kandidat setelah melihat hasil uji. Demikian pula, perbandingan terhadap pembanding Dummy pada kohort yang sama mencegah salah tafsir pada sub-kelompok sempit (>= 5 dan >= 6), di mana angka F1 mentah 56% ternyata tidak lagi memberi manfaat pemilahan operasional.

Keterbatasan penelitian ini meliputi: (1) batas sinyal intrinsik dataset UCI Diabetes yang tidak mencatat tanda vital berurutan, catatan dokter, maupun faktor sosioekonomi pasca-pulang sehingga ROC-AUC keseluruhan berada pada kisaran ~0,69–0,70; (2) penggunaan satu pembagian berbasis pasien (seed 42) tanpa validasi eksternal pada rumah sakit di luar AS; dan (3) evaluasi beberapa iterasi kohort >= 2 pada set uji yang sama sehingga skor puncak 41,29% tetap diposisikan sebagai hasil eksploratif. Untuk penerapan klinis nyata, diperlukan validasi prospektif, penyesuaian ambang berdasarkan kapasitas layanan, dan pengujian lintas rumah sakit.

## 5. Kesimpulan

Optimasi fitur klinis kausal dan pemodelan khusus LightGBM serta NGBoost pada pembagian berbasis pasien bebas kebocoran secara konsisten meningkatkan performa prediksi readmission 30 hari pasien diabetes. Pada keseluruhan 14.978 kunjungan uji, LightGBM mencapai akurasi uji 80,85% (HighAcc_80pct), F1 uji 30,93% (+10,21 poin di atas Dummy), kalibrasi probabilitas kuat (ECE 0,0035), dan Top-5% clinical lift 3,20x, sedangkan NGBoost Direct Depth 5 meningkat ke F1 uji 30,46% dan ROC-AUC 0,6914. Pada kohort risiko tinggi number_inpatient >= 2, model utama pra-uji V4_TwoStage_Weighted mencapai F1 uji 41,17%, dan Blend LightGBM + NGBoost v3 mencapai puncak eksploratif 41,29% (+4,28 poin di atas Dummy 37,01%) serta ROC-AUC keseluruhan tertinggi 0,6956.

## Daftar pustaka

[1] Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999–2008. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

[2] Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. BioMed Research International, 2014, 781670.

[3] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS), 30.

[4] Duan, T., Avati, A., Ding, D. Y., Thai, K. K., Basu, S., Ng, A. Y., & Schuler, A. (2020). NGBoost: Natural Gradient Boosting for Probabilistic Prediction. Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119, 2690–2700.

[5] Collins, G. S., Moons, K. G. M., Dhiman, P., dkk. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ, 385, e078378. https://doi.org/10.1136/bmj-2023-078378
