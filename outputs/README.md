# Output AFASkin

| Folder | Isi dan pemakaian |
|---|---|
| `condition_v3/` | Checkpoint tiga CNN, perbandingan eksperimen v3, dan prediksi valid/test untuk fusion. ResNet50 `.keras` menjadi backbone bagi notebook 07. |
| `condition_v31/` | Head dan fitur GAP, evaluasi notebook 07, kalibrasi, model gabungan Keras dan ekspor FP16 default Flutter. |
| `skintype_v2/` | Checkpoint dan manifest split tipe kulit, perbandingan model, prediksi valid/test, dan konfigurasi crop. |
| `fusion/` | Konfigurasi dan evaluasi simulasi serta modul Python untuk demo rekomendasi. Konfigurasi aplikasi aktual ada di repo Flutter. |
| `recommender_local/` | Perbandingan model, katalog dengan skor, estimator, serta `product_split.csv` yang mencatat split menurut ID produk. |
| `deployment/` | Salinan aset yang dibutuhkan untuk deployment: model tipe kulit, model kondisi MobileNetV2 opsional, model landmark, dan katalog. Model kondisi default sudah ada di `condition_v31/condition_resnet50_v31_fp16.tflite`. Aset yang dimuat Flutter tetap berada di `app/flutter/afaskin/assets/ml/`. |
| `models/` | Cache `face_landmarker.task` untuk preprocessing lokal, berbeda dari aset landmark TFLite Flutter. |
| `packages/` | ZIP portabel untuk Colab/Kaggle: kode preprocessing, patch kondisi v3, paket tipe kulit bila dibuat, dan paket rekomendasi. |
| `eda/` | Grafik dan indeks EDA. Indeks ini bukan manifest resmi pemisahan split. |
| [`arsip/`](arsip/README.md) | Hasil eksperimen, evaluasi historis, dan varian yang bukan bagian dari alur utama. |

**Bedakan dua run kondisi.** Prediksi v3 yang tersimpan di `condition_v3/` berasal dari run lama dengan 6.493 patch validasi dan 6.672 patch test. Manifest aktif dan fitur v3.1 memakai 8.781 patch validasi dan 8.777 patch test. Notebook 05 membaca prediksi bersama label dari run yang sama; jangan menyandingkan prediksi v3 lama dengan label manifest aktif.

Dataset siap pakai hasil ekstraksi atau preprocessing tetap di `data/processed/` karena merupakan input pelatihan dan evaluasi, bukan model atau laporan. Lihat [peta dataset dan split](../Dataset/README_datasets.md). `.gitignore` mengecualikan paket data besar, model, hasil turunan, dan log; hanya dokumentasi dan grafik yang dipertahankan untuk laporan.