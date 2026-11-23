# Arsip output

Berkas di sini tidak dipakai alur utama 01–07 atau model default aplikasi. Simpan sebagai bukti eksperimen, bukan sebagai hasil deployment.

- `classifier_upgrade/` dan `recommender_upgrade/` memuat kandidat dan pembanding eksperimental. Kandidat `ResNet50Ensemble` masih dapat dipilih secara eksplisit di checkout Flutter, tetapi bukan default.
- `condition_v3/` menyimpan uji TTA dan salinan manifest lama. Manifest kanonis tetap di `data/processed/condition_v3/condition_manifest.csv`.
- `condition_v31/` menyimpan varian FP32/INT8, head kandidat/ensemble, cache eksperimen, dan evaluasi skala, threshold, serta Scars. Head per seed masih tersedia bagi skrip eksperimen yang sengaja memakai arsip ini.
- `emulator_condition_test/` dan `emulator_face_compare/` menyimpan fixture dan hasil pengujian historis. Angkanya bukan metrik utama notebook.
- `kalibrasi_fusion_lama/` menyimpan eksperimen temperatur sebelumnya. Konfigurasi penelitian yang aktif ada di `outputs/fusion/`.
- `figures/` menyimpan grafik prototipe Sephora dan preprocessing sebelum v3. Grafik EDA saat ini ada di `outputs/eda/figures/`.
- `packages/afaskin_reco_local_tanpa_foto.zip` menyimpan paket rekomendasi lama yang belum memuat `image_url`. Paket aktif berada di `outputs/packages/`.