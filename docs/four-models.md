# Eksperimen aktif: Baseline prior, NGBoost, LightGBM, TabPFN

Percobaan Colab seluruh train tersedia di `notebooks/05_colab_full_train.ipynb`:
TabPFN 3.5 Fast, satu estimator, 124.208 baris sesudah ROS, dan audit tanpa
subsampling. Ini konfigurasi baru yang masih perlu dijalankan pada GPU Colab;
hasil CPU/subset lama tidak boleh dianggap hasil percobaan tersebut.
Lihat [petunjuk Colab](colab.md).

Eksperimen ini mengganti Rotation Forest dengan LightGBM dan menambah TabPFN
setelah random oversampling. Hasil Week 11–13 dan artikel yang sudah tersedia
merupakan catatan historis; angka Rotation Forest di sana bukan hasil LightGBM
atau TabPFN. Laporan hasil eksperimen terbaru dibuat oleh runner di output baru.

## Protokol

Target tetap `<30` hari; pasien train dan validation harus terpisah. Tidak ada
perubahan label, pembagian pasien atau resampling validation untuk mengejar skor.
Baseline prior dan NGBoost tetap menggunakan train asli. LightGBM juga memakai
train asli, tanpa class weighting. TabPFN menggunakan RandomOverSampler kelas
minoritas, seed 42. Duplikasi ROS bukan pasien baru.

Baseline dan LightGBM menggunakan seluruh fitur hasil preprocessing (sparse).
NGBoost dan TabPFN memakai SVD 32 komponen + StandardScaler yang di-fit pada
train asli sebelum ROS. Ini perbandingan pipeline dengan representasi berbeda.
Representasi dan parameter masing-masing dicatat di `experiment.json`.

ROC-AUC dipakai untuk membandingkan ranking; nilai 0,8–0,9 adalah sasaran yang
harus diuji. AP tetap penting karena prevalensi positif sekitar 11%. Accuracy
sekitar 0,88 bisa dicapai baseline mayoritas tanpa menangkap kasus positif.
Laporkan ROC-AUC bersama AP, recall, precision dan F1, serta Brier/log loss.
Oversampling mengubah prior train dan bisa menggeser probabilitas; runner belum
melakukan kalibrasi ulang.

Ambang awal 0,5 digunakan pada tabel utama. Model selain baseline juga memilih
ambang dengan F1 validation maksimum (ambang tertinggi jika seri). Tabel ambang
terpilih menggunakan validation yang sama, sehingga berpotensi optimistis.
Runner tidak membaca test. Test historis proyek sudah pernah dipakai, sehingga
evaluasi berikutnya tidak boleh disebut holdout yang belum pernah dilihat.

## Menjalankan

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.comparison
```

`python -m src.mining` menjadi alias CLI eksperimen baru; API `run`/`make_models`
di modul itu juga memakai empat model. Reproduksi Week 11 dipindahkan ke
`src.mining_historical`; `src.revision` dan `src.week12` tetap untuk riwayat.
Notebook baru `03_four_models.ipynb` memakai runner empat model.

TabPFN secara eksplisit menggunakan checkpoint **TabPFN v2** (empat estimator),
agar generasi model tetap konsisten ketika default paket berubah. Prediksi
validation dibagi per 256 baris untuk membatasi memori. Bobot diunduh melalui
mekanisme paket resminya; login browser otomatis dinonaktifkan. Akses bobot
bisa memerlukan akun dan penerimaan lisensi oleh pemilik akun. Untuk bobot
lokal yang sesuai versi paket:

```powershell
.\.venv\Scripts\python.exe -m src.comparison --tabpfn-model-path 'C:\models\classifier.ckpt'
```

GPU direkomendasikan untuk dataset besar. Batas CPU bergantung versi checkpoint;
dokumentasi resmi mencatat batas 5.000 sampel untuk model generasi 3/3.5 dan
1.000 untuk generasi sebelumnya. Jumlah tersebut dihitung **sesudah ROS**.
Default runner memakai subset 500 baris train asli untuk TabPFN agar dapat
berjalan di CPU, maksimal 998 baris setelah ROS. Generasi v2 memiliki batas
10.000 baris konteks model; pada GPU batas train sebelum ROS dapat dinaikkan
misalnya menjadi 5.000 (`--device cuda --tabpfn-train-limit 5000`).
Jangan menonaktifkan pemeriksaan ukuran untuk memaksa dataset besar ke CPU.

Untuk percobaan CPU kecil, subset terstratifikasi dapat dipilih secara eksplisit:

```powershell
.\.venv\Scripts\python.exe -m src.comparison --device cpu --tabpfn-train-limit 500 --output results/four-models-cpu
```

Batas 500 berlaku sebelum ROS; hasilnya paling banyak 998 baris jika kedua
kelas tersedia. Hasil subset adalah percobaan terbatas dan tidak setara dengan
melatih TabPFN pada seluruh train. Model lain tetap memakai seluruh train.
Runner mencatat jumlah baris asli, subset, distribusi sebelum/sesudah ROS,
serta indeks train asal setiap baris hasil ROS.

## Artefak

- `experiment.json`: status, konfigurasi, versi, metrik dan distribusi train.
- `progress.json`: status setiap model setelah pelatihan.
- `validation_metrics.csv`: empat model, ambang 0,5, status berhasil/gagal.
- `validation_threshold_metrics.csv`: metrik model berhasil pada ambang F1 terpilih.
- `report.md`: laporan yang dihasilkan dari angka aktual.
- `models/`: adapter, sampler, indeks train, prediksi, serta estimator tersimpan.

TabPFN disimpan menggunakan `save_fitted_tabpfn_model`. Kegagalan bobot,
perangkat atau model menghasilkan status `failed` dan skor kosong. Runner CLI
keluar dengan kode gagal jika ada model belum selesai; hasil tiga model lain
tetap tersedia dan tidak dianggap perbandingan empat model yang lengkap.
Gunakan lokasi output berbeda untuk setiap konfigurasi agar riwayat jelas.
Fungsi Python `run(..., tabpfn_train_limit=None)` tersedia untuk seluruh train,
tetapi memerlukan checkpoint/perangkat yang memang mendukung jumlah baris itu.

Sumber implementasi:
[LightGBM LGBMClassifier](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMClassifier.html),
[TabPFN: perangkat, bobot dan penyimpanan](https://github.com/PriorLabs/TabPFN),
[RandomOverSampler](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.RandomOverSampler.html).
