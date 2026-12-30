# Estimasi Nilai Rating Restoran & Kafe (Random Forest)

Repositori ini berisi implementasi **Project UAS Individu Mata Kuliah Pembelajaran Mesin** (IF24, Semester V) oleh **Ni Putu Laksmi Priya Dewi Dasi (2413231030)**, di bawah bimbingan **I Made Anom Mahartha Dinata, S.Kom., M.Kom.** (Fakultas Sains dan Teknologi, Universitas Hindu Negeri I Gusti Bagus Sugriwa Denpasar).

- **Repositori GitHub:** https://github.com/priyadevi121106-arch/uas-ml-zomato-rating
- **Sumber Dataset:** Zomato Restaurants Data (Kaggle) — https://www.kaggle.com/datasets/shrutimehta/zomato-restaurants-data
- **Berkas Presentasi:** `presentation/Presentasi_UAS_PM_2413231030.pptx` (maksimal 5 slide)
- **Berkas Laporan PDF (Edlink):** `2413231030_Ni Putu Laksmi Priya Dewi Dasi_ProjectUAS_PM.pdf`

## 1. Ringkasan Proyek & Target Pengguna

Proyek ini melanjutkan eksperimen UTS untuk memprediksi nilai rating kontinu (skala 1.0 – 5.0) pada restoran dan kafe menggunakan pendekatan *supervised learning* (`RandomForestRegressor`).

- **Masalah bisnis:** Mengukur secara kuantitatif hubungan biaya, volume ulasan, dan fasilitas layanan terhadap rating pelanggan.
- **Pengguna target:** Pemilik dan pengelola restoran/kafe dalam mengevaluasi posisi layanan serta strategi harga.
- **Fitur masukan:** `avg cost (two people)`, `num of ratings`, `online_order`, dan `table booking`.

## 2. Perbaikan Utama dari UTS (Anti Data Leakage)

- **Penghapusan target kosong (`dropna`):** Menghapus 68 baris dengan nilai `rate (out of 5)` kosong dari 7.105 baris awal, sehingga tersisa **7.037 baris** valid dan evaluasi tidak bias ke label imputasi.
- **Split di awal (80:20):** Membagi data menjadi **5.629 baris data latih** dan **1.408 baris data uji** dengan `RANDOM_STATE = 42` sebelum proses *fitting* transformasi.
- **Pipeline bebas kebocoran data:** `SimpleImputer`, `OrdinalEncoder`, dan `StandardScaler` di dalam `ColumnTransformer` hanya di-*fit* pada data latih, lalu di-*transform* pada data uji maupun data baru.

## 3. Struktur Folder

```text
uas-ml-zomato-rating/
├── data/
├── src/
│   ├── config.py
│   ├── train.py
│   ├── predict.py
│   └── make_slides.py
├── notebooks/
├── artifacts/
│   ├── zomato_rf_pipeline.joblib
│   ├── metrics.json
│   ├── model_comparison.csv
│   ├── sample_predictions.csv
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   └── model_comparison.png
├── presentation/
│   └── Presentasi_UAS_PM_2413231030.pptx
├── requirements.txt
├── .gitignore
└── README.md
```

## 4. Instalasi & Reproduksi

```powershell
$PY = "C:\laragon\bin\python\python-3.10\python.exe"
& $PY -m pip install -r requirements.txt
& $PY src\train.py
& $PY src\predict.py
```

## 5. Hasil Evaluasi & Perbandingan Model

| Model | MAE (Utama) | RMSE | $R^2$ Score | CV MAE (5-Fold) | Catatan |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **RandomForestRegressor** | **0.2360** | 0.3354 | 0.4563 | 0.2349 | Model utama (`n_estimators=100`, `max_depth=10`, `min_samples_split=5`) |
| HistGradientBoostingRegressor | 0.2346 | 0.3317 | 0.4682 | 0.2323 | Pembanding pada *split* dan metrik yang sama |

- **Interpretasi metrik utama:** `MAE = 0.2360` berarti rata-rata selisih prediksi sekitar `±0.24` poin pada skala `1.0 - 5.0`; `R^2 = 0.4563` menunjukkan 45,63% variasi rating dijelaskan oleh empat fitur operasional.
- **Kontribusi fitur:** `num of ratings` (85,7%), `avg cost (two people)` (10,9%), `table booking` (1,9%), dan `online_order` (1,5%).

![Kontribusi Fitur](artifacts/feature_importance.png)
![Perbandingan Model](artifacts/model_comparison.png)
![Aktual vs Prediksi](artifacts/actual_vs_predicted.png)

## 6. Contoh Prediksi (Data Uji)

| Profil (`Cost` / `Ulasan` / `Online` / `Booking`) | Aktual | Prediksi | Error | Catatan |
| :--- | :---: | :---: | :---: | :--- |
| 400 / 9 / No / No | 3.30 | 3.300 | 0.000 | Sangat akurat |
| 500 / 11 / No / No | 3.50 | 3.334 | 0.166 | Di bawah MAE |
| 1200 / 224 / No / No | 1.80 | 4.128 | 2.328 | Galat ekstrem |

## 7. Contoh Estimasi Data Baru (`predict.py`)

| Profil (`Cost` / `Ulasan` / `Online` / `Booking`) | Estimasi Rating |
| :--- | :---: |
| 500 / 120 / Yes / No | 3.50 |
| 1500 / 850 / Yes / Yes | 4.06 |

## 8. Keterbatasan & Etika AI

- **Keterbatasan:** Belum mencakup kualitas rasa makanan, kebersihan, kecepatan staf, lokasi area rinci, maupun sentimen teks ulasan.
- **Saran pengembangan:** Menambahkan fitur `cuisines type`, `area`, dan ekstraksi fitur NLP dari ulasan pelanggan.
- **Penggunaan AI:** Penyusunan draf dokumentasi, skrip presentasi, dan pengecekan format dibantu AI, dengan seluruh eksekusi kode, metrik, dan verifikasi dilakukan secara lokal.