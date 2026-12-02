# Eksperimen aktif

Untuk mencoba **seluruh 124.208 baris train sesudah ROS**, gunakan
`05_colab_full_train.ipynb` dan `output/colab-full/colab_full_project.zip`.
Konfigurasi ini memakai TabPFN 3.5 Fast, membutuhkan GPU serta akses bobot
melalui akun Prior Labs. [Panduan Colab](../docs/colab.md).

Gunakan `03_four_models.ipynb` untuk Baseline prior, NGBoost, LightGBM dan
TabPFN + oversampling. Notebook Week 11 memuat reproduksi historis.
Panduan: [empat model](../docs/four-models.md).

Untuk Google Colab GPU, gunakan `04_colab_gpu.ipynb` dengan paket
`output/colab/colab_project.zip`. Notebook melatih empat model dan memakai
subset 5.000 baris train sebelum ROS untuk TabPFN. Ikuti [langkah Colab](../docs/colab.md).

# Notebook

Buat notebook ketika eksplorasi atau coding dimulai. Rencana penamaan:

1. `00_eksplorasi.ipynb` - contoh data, karakteristik, dan pemeriksaan kualitas.
2. `01_preprocessing.ipynb` - pembersihan, pembagian data, dan transformasi.
3. `02_algoritma_A.ipynb` - algoritma klasifikasi pertama.
4. `03_algoritma_B.ipynb` - algoritma klasifikasi kedua.
5. `04_evaluasi.ipynb` - baseline, metrik, perbandingan, dan analisis kesalahan.

`01_preprocessing.ipynb` sudah dibuat untuk menjalankan modul dan membaca
laporan agregat. `02_week11_mining.ipynb` menjalankan/membaca percobaan dua model
awal pada validation. Notebook lain dalam daftar usulan belum dibuat. Pilih kernel environment proyek
(instal Jupyter/ipykernel terpisah jika diperlukan).
Ganti A/B dengan nama algoritma setelah dipilih.
Cantumkan cara menjalankan dan lokasi data; hindari path absolut yang hanya
berlaku pada satu komputer.
