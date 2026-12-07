# Naskah Presentasi UAS & Antisipasi Pertanyaan Dosen (Week 16)

**Kelompok 1 — Data Mining (UKWMS 2026)**
- **Bambang Herlambang (5803024019):** Slide 1, 2, 3, 10 (Masalah, BOD, Dataset & Anti-Leakage, Kesimpulan)
- **Robertus Geraldyn Alexandro Gabeler (5803024025):** Slide 4, 5, 8 (Seleksi Fitur, FE Klinis, Arsitektur LightGBM/NGBoost, Optimasi Kohort >= 2)
- **Benedictus Erlangga (5803024011):** Slide 6, 7, 9 (Hasil Whole-Cohort, Error Analysis, Top-5% Lift, TRIPOD+AI & Sensitivitas >= 5 / >= 6)
- **Semua Anggota:** Slide 11 (Sesi Tanya Jawab / Q&A Dosen)

**Estimasi durasi total:** 10–12 menit (~1 menit per slide) + 5 menit sesi tanya jawab.

---

## Poin Bicara per Slide

### Slide 1 — Pembukaan *(Bambang, ~30 detik)*
- Salam pembuka kepada Ibu/Bapak Dosen dan rekan-rekan.
- Perkenalkan Kelompok 1 dan judul presentasi: *Optimasi Fitur Klinis, Penyetelan Ambang, dan Kohort Risiko Tinggi untuk Prediksi Readmission 30 Hari Pasien Diabetes Menggunakan LightGBM dan NGBoost*.

### Slide 2 — Latar Belakang & Rumusan Masalah *(Bambang, ~1 menit)*
- Fokus kita adalah prediksi rawat inap ulang **kurang dari 30 hari** saat pasien pulang (*at discharge*).
- Tekankan 2 masalah klasik di dataset UCI Diabetes: prevalensi positif sangat kecil (**11,56%**) dan pasien muncul berulang sehingga split acak menyebabkan *patient leakage*.
- Ingatkan konteks dari Week 12–13: NGBoost SVD32 hanya dapat F1 **26,06%** dengan recall pasien baru (*inpatient = 0*) hanya **3,28%**, dan percobaan ROS tidak menaikkan F1 setelah ambang disetarakan (**25,34%** vs **25,40%**).
- Sampaikan 3 rumusan masalah revisi (RQ1 fitur, RQ2 penghapusan SVD32, RQ3 kohort risiko tinggi `>= 2`).

### Slide 3 — Dataset, Split Pasien & Anti-Leakage *(Bambang, ~1 menit)*
- Dari 101.766 kunjungan (71.518 pasien), 1.652 kunjungan meninggal/hospice dibuang → tersisa **100.114 kunjungan valid**.
- Dibagi dengan `GroupShuffleSplit` berbasis `patient_nbr`: Train **70.071**, Validation **15.065**, Test **14.978**, **0 overlap pasien**.
- Tegaskan 3 pagar anti-leakage: fitur riwayat kausal di-shift (*strictly prior*), OOF target encoding hanya dari train, dan ambang ditetapkan sebelum menyentuh test.

### Slide 4 — Seleksi Fitur & Rekayasa Fitur Klinis *(Robertus, ~1 menit)*
- Tunjukkan kurva *forward selection* (`fig2`): dari 43 fitur asli dipangkas menjadi **16 fitur inti** (Val F1 28,57%, AUC 0,6776).
- Uji ablasi 5 grup fitur klinis (FE1–FE5): kombinasi **FE1 + FE2 + FE3** (status pulang, kelompok ICD-9/komorbiditas, regimen obat) menaikkan Val F1 ke **29,00%** (34 fitur).
- Ditambah 41 fitur riwayat kausal + 10 OOF → 85 fitur, lalu dipangkas berbasis *gain importance* menjadi **Top-35** (terbukti mencegah *overfitting* dibanding kontrol negatif 119 fitur) dan **Top-40** (+5 fitur eskalasi kekambuhan untuk kohort `>= 2`).

### Slide 5 — Arsitektur LightGBM & NGBoost Direct D5 *(Robertus, ~1 menit)*
- Jelaskan dua kebijakan ambang OOF pada LightGBM: `F1_Optimal` dan `HighAcc_80pct` (akurasi ≥ 80%), serta ambang per sub-grup (`0,137 / 0,123 / 0,167`).
- Jelaskan terobosan utama pada NGBoost: **menghapus kompresi SVD32** dan melatih NGBoost langsung (*Direct Depth 5*) pada fitur kompak Top-35. Hasilnya F1 naik **+4,40 poin** dari 26,06% → **30,46%** dan ROC-AUC naik ke **0,6914**.

### Slide 6 — Hasil Whole-Cohort (14.978 Uji) *(Benedictus, ~1 menit)*
- Sorot 4 KPI utama di bagian atas:
  1. Test Accuracy tertinggi **80,85%** (`LGB_T3_Balanced23`, `HighAcc_80pct`).
  2. Test F1 keseluruhan tertinggi **30,93%** (LightGBM ambang sub-grup, **+10,21 poin** di atas Dummy 20,72%).
  3. NGBoost Direct D5 **30,46%** (+4,40 poin dari Week 12).
  4. Test ROC-AUC tertinggi **0,6956** (Blend LightGBM + NGBoost v3).

### Slide 7 — Error Analysis Sub-Grup & Clinical Top-5% Lift *(Benedictus, ~1 menit)*
- Tunjukkan perbaikan kritis pada pasien tanpa riwayat rawat inap (`number_inpatient = 0`): recall NGBoost melonjak **>6× lipat** dari **3,28% → 20,98%**.
- Jelaskan nilai praktis bagi rumah sakit lewat tabel **Top-Decile Lift**: cukup meninjau **5% pasien berisiko tertinggi** (749 kunjungan), rumah sakit sudah menangkap **277 kasus readmission** dengan PPV **36,98%** (**lift 3,20×** dibanding acak 11,56%), dan kalibrasi probabilitas sangat baik (ECE **0,0035**).

### Slide 8 — Optimasi Kohort Risiko Tinggi (`number_inpatient >= 2`) *(Robertus, ~1 menit)*
- Di kohort `>= 2` (2.206 uji, 501 positif, prevalensi 22,71%), pembanding Dummy menghasilkan F1 **37,01%**.
- Jelaskan progres v1 → v4: v1 (`40,18%`) → v2 Stacking (`41,01%`, AUC keseluruhan `0,6955`) → v4 `V4_TwoStage_Weighted` (**41,17%**, model utama pra-uji, LightGBM) → v3 `Blend_LGB_NGB` (**41,29%**, puncak uji eksploratif, gabungan LightGBM + NGBoost, **+4,28 poin** di atas Dummy).

### Slide 9 — Integritas Ilmiah (TRIPOD+AI) & Sensitivitas `>= 5` / `>= 6` *(Benedictus, ~1 menit)*
- Tekankan kedisiplinan pelaporan jurnal sesuai pedoman **TRIPOD+AI**:
  - **41,17%** adalah angka utama (dipilih pra-uji).
  - **41,29%** adalah puncak eksploratif lintas kandidat.
  - **41,43%** adalah skor validasi semata (turun ke **39,85%** di test) sehingga **tidak boleh** diklaim sebagai rekor uji.
- Jelaskan hasil uji sensitivitas `>= 5` dan `>= 6`: meski F1 mentah 55,96%–56,00%, Dummy juga 55,69%–56,00% (selisih hanya +0,27 poin dan 0,00 poin). Jadi `>= 2` tetap batas kohort paling bermakna.

### Slide 10 — Kesimpulan & Keterbatasan *(Bambang, ~1 menit)*
- Rangkum 4 kesimpulan utama dan sampaikan 3 keterbatasan secara jujur (batas sinyal intrinsik dataset UCI tanpa tanda vital/catatan dokter, satu split data AS, dan perlunya validasi eksternal).

---

## Panduan Detail Q&A Tambahan (Jika Dosen Menanyakan Lebih Dalam)

1. **"Kenapa tidak pakai SMOTE / oversampling saja biar F1 tinggi?"**
   - Sudah kami buktikan di revisi Week 13 (ROS) dan eksperimen `history_smotenc`: setelah ambang klasifikasi disetarakan pada validasi, oversampling **tidak menaikkan F1** (malah merusak kalibrasi Brier Score dari 0,0948 menjadi 0,2255). Penyetelan ambang OOF + rekayasa fitur kausal jauh lebih efektif dan menjaga kalibrasi (ECE 0,0035).
2. **"Kenapa LightGBM & NGBoost, tidak pakai Deep Learning atau TabPFN?"**
   - Fokus UAS kami selaraskan pada dua keluarga gradient boosting komplementer (LightGBM untuk kecepatan/regularisasi leaf-wise dan NGBoost untuk estimasi probabilitas natural gradient) agar seluruh ablasi fitur, pruning, dan optimasi kohort `>= 2` dapat dibandingkan secara mendalam dan terukur pada CPU tanpa kebocoran data.
3. **"Bagaimana memastikan tidak ada kebocoran data saat membuat fitur riwayat pasien?"**
   - Pertama, pembagian data dilakukan di tingkat `patient_nbr` (`GroupShuffleSplit`, 0 overlap pasien antara train/val/test). Kedua, untuk pasien yang punya beberapa kunjungan dalam satu set, kunjungan diurutkan berdasarkan `encounter_id` dan fitur riwayat dihitung secara kausal ketat (*shifted / strictly prior*) sehingga tidak pernah melihat kunjungan di masa depan.
