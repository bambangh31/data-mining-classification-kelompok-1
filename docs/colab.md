# Menjalankan empat model di Google Colab

## Percobaan terbaru: seluruh 124.208 baris setelah ROS

Gunakan **`notebooks/05_colab_full_train.ipynb`** dan paket baru
**`output/colab-full/colab_full_project.zip`**. Notebook 04 di bagian berikutnya
tetap menjadi opsi subset v2; notebook 05 adalah eksperimen seluruh train.

1. Buka [Colab](https://colab.research.google.com/) → **Upload notebook**,
   pilih `05_colab_full_train.ipynb`.
2. Pilih **Runtime → Change runtime type → GPU → Save**, lalu **Connect**.
3. Jalankan sel dari atas. Saat diminta paket, pilih **`colab_full_project.zip`**,
   bukan `colab_project.zip` dari percobaan subset.
4. Pada sel akses bobot, masuk ke [akun Prior Labs](https://ux.priorlabs.ai/account),
   baca dan terima lisensi TabPFN 3.5. Buat/ambil API key milikmu. Tambahkan
   **Colab Secrets → TABPFN_TOKEN**, aktifkan **Notebook access**; alternatifnya
   masukkan key di kolom tersembunyi yang diminta sel. Jangan kirim key ke chat
   atau menulisnya pada kode notebook.
5. Jalankan pemeriksaan data/checkpoint, lalu sel pelatihan dan tabel hasil.
   Sel terakhir mengunduh **`hasil_colab_full_train_....zip`**.

Konfigurasi: **TabPFN v3.5-fast**, **satu estimator**, seluruh 70.071 baris
train asli → **124.208 baris setelah ROS**, SVD 32 komponen, batch prediksi
validation 128. Semua kelas masing-masing 62.104 baris. Validation tetap 15.065
baris dan tidak di-resample. Baseline, NGBoost dan LightGBM menggunakan seluruh
train asli tanpa ROS. Versi checkpoint dan jumlah estimator berubah dari
eksperimen v2, sehingga hasilnya adalah perbandingan konfigurasi baru.

`SUBSAMPLE_SAMPLES=None` ditetapkan secara eksplisit. Setelah fit, runner
memeriksa `n_train_samples_`, konfigurasi sampling aktif dan indeks baris tiap
anggota ensemble. Skor tidak diterima jika baris hilang atau hanya subset yang
dipakai. Bukti berada di `experiments.TabPFN.full_train_audit` pada
`experiment.json`. Batas ukuran bawaan checkpoint tidak dinonaktifkan.

Login otomatis melalui browser dinonaktifkan; notebook tidak memakai callback
localhost. Token hanya diteruskan lewat environment proses dan cache login
runtime, tidak diekspor ke hasil. Gunakan token pengganti jika token sebelumnya
pernah tampak pada screenshot.

GPU dengan memori kecil, termasuk T4, **belum tentu cukup**. Mode hemat memori
otomatis dan satu estimator mengurangi beban, tetapi tidak menjamin seluruh
124 ribu baris muat. Jika OOM saat prediksi, batch validation dapat diperkecil;
jika OOM saat memuat checkpoint atau fit konteks train, mengecilkan batch
prediksi belum tentu membantu. Runner merekam kegagalan dan memori GPU, serta
tidak beralih ke subset/CPU secara otomatis. Hasil parsial model lain tetap bisa
diunduh.

Buat ulang paket setiap kali kode berubah:

```powershell
.\.venv\Scripts\python.exe scripts/build_colab_bundle.py --full-train
```

Pemeriksaan lokal mencakup resampling seluruh data, audit dan pengujian runner
sintetis. Pelatihan GPU 124.208 baris **belum dijalankan di Colab**; membutuhkan
runtime GPU dan akses lisensi pengguna. Skor 0,8–0,9 tetap bukan jaminan.

## Percobaan sebelumnya: subset 5.000 baris dengan TabPFN v2

Siapkan dua berkas dari repo lokal:

- `notebooks/04_colab_gpu.ipynb`: notebook yang dibuka di Colab.
- `output/colab/colab_project.zip`: paket kode dan data train/validation, sekitar 2,6 MiB.

Paket sudah dibuat. Untuk membuat ulang sesudah kode/data berubah:

```powershell
.\.venv\Scripts\python.exe scripts/build_colab_bundle.py
```

## Langkah di browser

1. Buka [Google Colab](https://colab.research.google.com/), lalu pilih
   **File → Upload notebook / Unggah notebook**. Pilih `04_colab_gpu.ipynb`.
2. Pilih **Runtime → Change runtime type / Ubah jenis runtime**,
   pilih **GPU** (T4 jika tersedia), lalu **Save / Simpan** dan **Connect / Hubungkan**.
3. Jalankan sel **1. Periksa GPU** dengan tombol ▶. Harus tertulis `CUDA: True`.
4. Jalankan sel **2. Unggah paket proyek** dan pilih `colab_project.zip` dari laptop.
5. Jalankan sel **3. Pasang library**, tunggu selesai. Instalasi memakai environment
   proyek terpisah yang berbagi PyTorch CUDA bawaan Colab; kernel tidak perlu di-restart.
6. Pada konfigurasi, biarkan `TABPFN_TRAIN_LIMIT = 5000`, kemudian jalankan sel
   **4**, **5** dan **6** berurutan. Sel pelatihan menampilkan progres validation.
7. Jalankan sel **7. Unduh hasil**. Simpan `hasil_colab_....zip` di laptop.
   Berikan ZIP hasil ke chat proyek agar angka aktual dapat dimasukkan ke laporan.

GPU dan batas waktu runtime mengikuti ketersediaan/kuota akun Colab. GPU tidak
dijamin tersedia, termasuk pada paket berbayar tertentu. Lihat
[FAQ resmi Colab](https://research.google.com/colaboratory/faq.html).

## Yang dilatih

| Model | Train | Perangkat |
|---|---|---|
| Baseline prior | Seluruh train asli | CPU |
| NGBoost | Seluruh train asli, SVD + scaling | CPU |
| LightGBM | Seluruh train asli, fitur sparse penuh | CPU |
| TabPFN v2 + ROS | Subset terstratifikasi 5.000 baris asli, lalu ROS | GPU |

Default Colab memperbesar subset TabPFN dari 500 menjadi 5.000; ini belum
pelatihan pada seluruh 70.071 baris train. Runner memeriksa kelas dan pemisahan
pasien. Split validation tetap sama dan tidak di-oversampling. Paket tidak
menyertakan matriks/target/ID test, file `.env`, model lokal atau token akun.

TabPFN tetap memakai checkpoint **v2**, empat estimator, adapter SVD 32 komponen
dan seed 42. Jumlah train setelah ROS diperiksa agar tidak melebihi batas
standar 10.000 baris v2. Model v2 tidak memakai alur login browser TabPFN 3.5
yang sebelumnya membuka callback localhost. Bobot diunduh saat pemakaian pertama.
Informasi model: [repositori resmi TabPFN](https://github.com/PriorLabs/TabPFN).

## Membaca hasil dan menangani kendala

Tabel utama di notebook berisi empat baris model, Ambang, Precision, Recall dan
F1. Ambang dipilih dengan F1 maksimum pada validation; skor pada validation yang
juga digunakan untuk memilih ambang bukan estimasi uji independen. ROC-AUC dan
average precision ditampilkan terpisah. Tidak ada skor 0,8–0,9 yang dijanjikan.

Jika muncul **CUDA out of memory**, ubah `TABPFN_TRAIN_LIMIT` menjadi `2500`,
jalankan ulang sel konfigurasi dan pelatihan. Folder hasil baru dibuat otomatis.
Jumlah data sesudah ROS tetap diperiksa sebelum training. Jangan memperkecil
validation atau mengubah split untuk mengejar skor.

Jika suatu model gagal, status dan pesan gagal disimpan, skor dibiarkan kosong,
dan ZIP hasil parsial tetap bisa diunduh. Notebook tidak beralih diam-diam ke CPU.

Unduh hasil sebelum mengakhiri sesi. File pada `/content` dapat hilang saat
runtime dihapus atau terputus. ZIP ekspor mencakup CSV, laporan Markdown,
konfigurasi/versi, prediksi validation dan model terlatih. Bobot pralatih TabPFN
disimpan pada cache runtime, bukan di dalam ZIP hasil.

Notebook telah diperiksa sintaksnya dan paket diverifikasi secara lokal.
Eksekusi GPU tetap perlu dilakukan pada runtime Colab pengguna.
