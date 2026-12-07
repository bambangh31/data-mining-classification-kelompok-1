# Eksperimen Fitur Riwayat Kausal Pasien (Causal Patient History)

Evaluasi terkontrol sebelum vs sesudah penambahan fitur riwayat kausal pasien pada set validasi (15.065 kunjungan, 1.659 positif `<30` hari, 0 irisan pasien dengan 70.071 kunjungan latih; set uji tidak disentuh).

Seluruh fitur riwayat dihitung **hanya dari kunjungan sebelumnya (`< t`, urutan `encounter_id`) milik pasien yang sama**, hanya memakai kolom prediktor (tanpa menyentuh target `readmitted`), dan dihitung terpisah pada train dan validation. Verifikasi kausalitas otomatis memastikan perubahan nilai pada kunjungan terakhir pasien tidak mengubah fitur riwayat kunjungan sebelumnya.

Jumlah fitur riwayat kausal baru: **41** fitur.

## Perbandingan Metrik Validasi (Sebelum vs Sesudah)

| Model | Konfigurasi | Fitur | Kolom | ROC-AUC | AP | F1 | Precision | Recall | Brier | AUC 1st | AUC Repeat | Waktu (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | sebelum_baseline_43fitur | 43 | 1222 | 0.6786 | 0.2340 | 0.2970 | 0.2414 | 0.3858 | 0.0927 | 0.6592 | 0.6357 | 1.4 |
| LightGBM | sesudah_43fitur_plus_riwayat | 84 | 1332 | 0.6874 | 0.2469 | 0.3067 | 0.2349 | 0.4418 | 0.0921 | 0.6626 | 0.6571 | 2.2 |
| LightGBM | sesudah_43fitur_combo_plus_riwayat | 91 | 1385 | 0.6847 | 0.2461 | 0.3027 | 0.2493 | 0.3852 | 0.0921 | 0.6583 | 0.6546 | 2.4 |
| LightGBM | sesudah_native_cat_combo_riwayat | 95 | 95 | 0.6672 | 0.2177 | 0.2853 | 0.2074 | 0.4569 | 0.0940 | 0.6444 | 0.6334 | 2.8 |
| NGBoost | sebelum_room1_pruning_combo | 22 | 169 | 0.6696 | 0.2209 | 0.2836 | 0.1956 | 0.5160 | 0.0937 | 0.6489 | 0.6217 | 41.7 |
| NGBoost | sesudah_pruning_combo_plus_riwayat | 63 | 272 | 0.6764 | 0.2259 | 0.2910 | 0.2147 | 0.4515 | 0.0933 | 0.6488 | 0.6479 | 60.1 |
| CatBoost | sebelum_baseline_43fitur_native | 47 | 47 | 0.6877 | 0.2538 | 0.3001 | 0.2323 | 0.4237 | 0.0918 | 0.6713 | 0.6373 | 116.4 |
| CatBoost | sesudah_43fitur_plus_riwayat | 88 | 88 | 0.6937 | 0.2578 | 0.3138 | 0.2568 | 0.4033 | 0.0915 | 0.6685 | 0.6673 | 129.0 |
| CatBoost | sesudah_43fitur_combo_plus_riwayat | 95 | 95 | 0.6932 | 0.2592 | 0.3118 | 0.2481 | 0.4195 | 0.0915 | 0.6684 | 0.6633 | 139.0 |

## Top 15 Feature Importance (CatBoost: 43 Fitur + Combo + Riwayat Kausal)

| Peringkat | Fitur | Importance (%) | Kelompok |
|---:|---|---:|---|
| 1 | `inpatient_x_discharge` | 10.60 | kombinasi_klinis |
| 2 | `discharge_disposition_id` | 8.00 | fitur_asli |
| 3 | `diag_1` | 5.03 | fitur_asli |
| 4 | `hist_delta_number_inpatient` | 3.31 | riwayat_kausal |
| 5 | `payer_code` | 3.15 | fitur_asli |
| 6 | `acute_visits` | 3.06 | kombinasi_klinis |
| 7 | `diag_3` | 2.95 | fitur_asli |
| 8 | `diag_2` | 2.48 | fitur_asli |
| 9 | `number_inpatient` | 2.48 | fitur_asli |
| 10 | `hist_cummean_number_diagnoses` | 2.25 | riwayat_kausal |
| 11 | `medical_specialty` | 2.15 | fitur_asli |
| 12 | `meds_per_day` | 2.07 | kombinasi_klinis |
| 13 | `age` | 2.00 | fitur_asli |
| 14 | `num_lab_procedures` | 1.92 | fitur_asli |
| 15 | `hist_delta_number_emergency` | 1.83 | riwayat_kausal |
