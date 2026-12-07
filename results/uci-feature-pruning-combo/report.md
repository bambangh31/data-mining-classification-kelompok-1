# Eksperimen Hapus Fitur (Pruning) + Gabung 2 Fitur: LightGBM & NGBoost

Evaluasi terkontrol pada set validasi (15.065 kunjungan, 1.659 positif `<30` hari, pasien terpisah dari 70.071 kunjungan latih). Ambang F1 dipilih pada validasi untuk perbandingan deskriptif yang konsisten dengan eksperimen empat model.

| Model | Konfigurasi | Fitur Asli | Kolom Terkode | ROC-AUC | AP | F1 | Precision | Recall | Brier | Waktu (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | sebelum_baseline_43fitur | 43 | 1222 | 0.6786 | 0.2340 | 0.2970 | 0.2414 | 0.3858 | 0.0927 | 2.0 |
| LightGBM | sesudah_pruning_top15 | 15 | 1132 | 0.6749 | 0.2291 | 0.2838 | 0.1948 | 0.5226 | 0.0931 | 1.7 |
| LightGBM | sesudah_pruning_plus_gabung | 22 | 1182 | 0.6773 | 0.2344 | 0.2888 | 0.2153 | 0.4388 | 0.0929 | 1.8 |
| LightGBM | sesudah_43fitur_plus_gabung | 50 | 1275 | 0.6784 | 0.2375 | 0.2943 | 0.2251 | 0.4250 | 0.0927 | 2.0 |
| NGBoost | sebelum_baseline_svd32 | 43 | 32 | 0.6415 | 0.1994 | 0.2540 | 0.2013 | 0.3442 | 0.0948 | 92.0 |
| NGBoost | sesudah_pruning_top15_direct | 15 | 129 | 0.6678 | 0.2222 | 0.2782 | 0.2102 | 0.4111 | 0.0937 | 29.4 |
| NGBoost | sesudah_pruning_plus_gabung_direct | 22 | 169 | 0.6696 | 0.2209 | 0.2836 | 0.1956 | 0.5160 | 0.0937 | 37.0 |
