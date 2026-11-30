# src/

Skrip di sini dipanggil oleh notebook di `notebooks/` dan bisa dijalankan ulang
sendiri. Inilah bagian pipeline yang berbentuk kode, bukan notebook.

| Berkas | Fungsi |
|---|---|
| `config.py` | menemukan akar repo dan path standar, dipakai hampir semua notebook |
| `data_utils.py` | pemisahan bahan dan pembersihan teks katalog |
| `build_condition_v3.py` | membangun petak kondisi v3 dari data mentah |
| `train_condition_v3.py` | melatih model kondisi |
| `selfie_patches.py` | ekstraksi petak dengan geometri yang sama seperti aplikasi |
| `export_tflite.py` | mengekspor model Keras ke `.tflite` |
| `make_skintype_package.py` | mengemas artefak tipe kulit |
| `make_reco_package.py` | mengemas artefak rekomendasi |
| `recommender_upgrade.py` | perbaikan model rekomendasi |
| `make_colab_code.py` | menyiapkan kode yang akan dijalankan di Colab |
| `jalankan_notebook.py` | menjalankan notebook berurutan, melewati yang butuh Colab |

Jalankan dari akar repo, misalnya:

```
python src/build_condition_v3.py --help
python src/jalankan_notebook.py 05
```

Skrip yang tidak lagi dipakai dipindah ke `arsip/src/` di mesin pengembang dan
tidak masuk repo.
