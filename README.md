Estimasi Nilai Rating Restoran & Kafe (Random Forest)Repositori ini berisi implementasi Project UAS Individu Mata Kuliah Pembelajaran Mesin (IF24, Semester V) oleh Ni Putu Laksmi Priya Dewi Dasi (2413231030), di bawah bimbingan I Made Anom Mahartha Dinata, S.Kom., M.Kom. (Fakultas Sains dan Teknologi, Universitas Hindu Negeri I Gusti Bagus Sugriwa Denpasar).Repositori GitHub: (https://github.com/priyadevi121106-arch/uas-ml-zomato-rating.git)Sumber Dataset: Zomato Restaurants Data (Kaggle)https://www.kaggle.com/datasets/shrutimehta/zomato-restaurants-data Berkas Presentasi: presentation/Presentasi_UAS_PM_2413231030.pptx (maksimal 5 slide)Berkas Laporan PDF (Edlink): 2413231030_Ni Putu Laksmi Priya Dewi Dasi_ProjectUAS_PM.pdf1. Ringkasan Proyek & Target PenggunaProyek ini melanjutkan eksperimen UTS untuk memprediksi nilai rating kontinu (skala 1.0 - 5.0) pada restoran dan kafe menggunakan pendekatan supervised learning (RandomForestRegressor).Masalah bisnis: Mengukur secara kuantitatif hubungan biaya, volume ulasan, dan fasilitas layanan terhadap rating pelanggan.Pengguna target: Pemilik dan pengelola restoran/kafe dalam mengevaluasi posisi layanan serta strategi harga.Fitur masukan: avg cost (two people), num of ratings, online_order, dan table booking.2. Perbaikan Utama dari UTS (Anti Data Leakage)Penghapusan target kosong (dropna): Menghapus 68 baris dengan nilai rate (out of 5) kosong dari 7.105 baris awal, sehingga tersisa 7.037 baris valid dan evaluasi tidak bias ke label imputasi.Split di awal (80:20): Membagi data menjadi 5.629 baris data latih dan 1.408 baris data uji dengan RANDOM_STATE = 42 sebelum proses fitting transformasi.Pipeline bebas kebocoran data: SimpleImputer, OrdinalEncoder, dan StandardScaler di dalam ColumnTransformer hanya di-fit pada data latih, lalu di-transform pada data uji maupun data baru.3. Struktur Folderuas-ml-zomato-rating/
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
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   └── model_comparison.png
├── presentation/
│   └── Presentasi_UAS_PM_2413231030.pptx
├── requirements.txt
├── .gitignore
└── README.md
4. Instalasi & Cara Menjalankan UlangPastikan Python 3.10+ tersedia, lalu jalankan perintah berikut dari direktori akar repositori:Pasang dependensipip install -r requirements.txt
Latih model & hasilkan artefak evaluasi (5-fold CV GridSearchCV pada data latih, metrik neg_mean_absolute_error)python src/train.py
Jalankan inferensi / prediksi contoh profilpython src/predict.py
Buat ulang salindia presentasi (opsional)python src/make_slides.py
5. Hasil Evaluasi & Perbandingan Model (Data Uji, n = 1.408)ModelParameter / CatatanCV MAE (Train)MAE (Test - Utama)RMSE (Test)R2R^2R2 Score (Test)RandomForestRegressor (Utama)n_estimators=100, max_depth=10, min_samples_split=50.24090.23600.33540.4563HistGradientBoostingRegressorPembanding pada split & metrik yang sama0.23880.23460.33170.4682Interpretasi metrik utama: MAE = 0.2360 berarti rata-rata selisih prediksi sekitar ±0.24 poin pada skala 1.0 - 5.0; R^2 = 0.4563 menunjukkan 45,63% variasi rating dijelaskan oleh empat fitur operasional.Kontribusi fitur: num of ratings (85,7%), avg cost (two people) (10,9%), table booking (1,9%), dan online_order (1,5%).Visualisasi Artefak Evaluasi6. Sampel Prediksi & Analisis KesalahanProfil (Cost / Ulasan / Online / Booking)AktualPrediksiAbs. ErrorKategori400 / 9 / No / No3.303.3000.000Akurat500 / 11 / No / No3.503.3340.166Tipikal1200 / 224 / No / No1.804.1282.328Galat ekstremPenyebab galat ekstrem: Model cenderung mengasosiasikan biaya tinggi dan jumlah ulasan besar dengan rating tinggi, sehingga meleset saat rating aktual rendah (1.80).Keterbatasan: Belum mencakup kualitas rasa makanan, kebersihan, kecepatan staf, lokasi area rinci, serta analisis sentimen teks ulasan.Saran pengembangan: Menambahkan fitur cuisines type, area, dan fitur NLP dari ulasan pelanggan.7. Catatan Keamanan Repositori & Penggunaan AIKebersihan repositori: Pastikan berkas kredensial/API key, file sementara, atau dataset mentah berukuran besar yang tidak diperlukan tidak di-commit (periksa .gitignore sebelum push).Keterbukaan penggunaan AI: Asisten AI digunakan untuk membantu penyusunan struktur skrip, perapian grafik evaluasi, serta draf laporan dan salindia presentasi. Seluruh eksekusi kode, tuning, dan verifikasi hasil dilakukan secara mandiri.