# Mengapa Precision, Recall, dan F1 di Atas 80% Tidak Valid pada UCI Diabetes 130-US Hospitals

Target: readmisi < 30 hari. Data pengembangan: 85.136 kunjungan, prevalensi positif 11,3%.

## 1. Batas matematis

Precision = recall = 0,80 pada prevalensi 11,3% menuntut false positive rate maksimal 2,56% saat recall 80%. Itu setara ROC-AUC sekitar 0,95 atau lebih.

Hasil proyek ini jauh dari itu:

| Model | ROC-AUC | F1 (5-fold CV berbasis pasien) |
|---|---|---|
| LightGBM Putaran 2 | 0,6948 | 0,3061 |
| Stacking Putaran 4 | 0,7013 | 0,3118 (0,3139 pada `Stack_NonNeg_FE4`) |

Pada skor OOF stacking Putaran 4, precision maksimum saat recall ≥ 0,80 adalah 0,1566. Replikasi makalah arXiv 2406.19980 (`results/paper-lightgbm`) juga memberi AUC sekitar 0,68.

## 2. Percobaan peningkatan yang tidak menaikkan metrik

Semua dievaluasi dengan 5-fold CV berbasis pasien di CPU. Set uji akhir tidak dievaluasi ulang.

| Percobaan | Hasil |
|---|---|
| Fitur saat pulang + riwayat kunjungan untuk `number_inpatient = 0` | F1 kelompok itu 19,7% → 21,8%, tetapi F1 seluruh kohort 29,2% < 30,84% (Putaran 4) |
| Bobot latih 2× untuk kelompok tersebut | F1 kelompok 22,0%, seluruh kohort 29,2% |
| Hybrid (baseline + spesialis) | F1 seluruh kohort maksimal 29,2% |
| Blending skor stacking dan spesialis | Bobot spesialis terpilih = 0 di 5/5 fold |

## 3. Diagnostik: bagaimana angka tinggi bisa muncul secara tidak sah

Skrip: `src/uci_invalid_practices_demo.py`. Satu split 80/20, LightGBM, ambang dipilih pada set uji (sedikit optimistis). Skenario B sampai E tidak valid dan hanya untuk demonstrasi.

| Skenario | AUC | Precision | Recall | F1 | Catatan |
|---|---|---|---|---|---|
| A. Valid, split per pasien | 0,669 | 21,6% | 43,4% | 28,9% | Accuracy 88,6% pada ambang 0,5 |
| B. Split acak per kunjungan | 0,677 | 22,0% | 43,5% | 29,2% | Overlap pasien hampir tidak berpengaruh |
| C. Oversampling sebelum split | 0,732 | 58,7% | 88,7% | 70,7% | 7.622 dari 30.204 baris uji adalah duplikat baris latih |
| D. Fitur "ada kunjungan berikutnya" | 0,811 | 31,3% | 62,6% | 41,7% | Fitur tidak tersedia saat prediksi |
| E. C + D | 0,832 | 70,8% | 88,4% | 78,6% | Set uji 50/50 dengan duplikat dan fitur bocor |

Penjelasan:

- **Accuracy dan weighted F1** terlihat tinggi (88,6% dan 78,8% pada skenario A) karena 88,7% kunjungan memang tidak kembali. Metrik ini tidak mengukur deteksi readmisi.
- **Oversampling sebelum split** membuat baris positif yang sama muncul di train dan test, dan set uji menjadi 50/50. Model mengenali baris yang pernah dilihat, dan precision tampak naik karena prevalensi uji buatan.
- **Fitur "ada kunjungan berikutnya"** membocorkan label: pasien yang kembali dalam 30 hari pasti punya kunjungan berikutnya, sedangkan saat prediksi informasi itu belum ada.
- **Skenario E** mendekati 80% hanya karena kedua kesalahan digabung. Pada populasi asli dengan split pasien yang benar (skenario D), F1 hanya 41,7%. Tanpa kebocoran (skenario A), F1 28,9%.

## 4. Kesimpulan

Tidak ada metode valid dalam percobaan proyek ini yang mencapai precision, recall, dan F1 sekaligus di atas 80% untuk readmisi < 30 hari. Angka sebesar itu yang dilaporkan di sumber lain perlu diperiksa terhadap: perubahan target atau metrik, oversampling sebelum split, overlap pasien, dan fitur yang tidak tersedia saat prediksi.

Keterbatasan: diagnostik di bagian 3 hanya memeriksa dua jenis kebocoran dan satu split. Hasilnya menunjukkan mekanisme, bukan bukti bahwa tidak ada kebocoran lain.
