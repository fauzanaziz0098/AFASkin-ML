# AFASkin

Proyek Pembelajaran Mesin Kelas A Kelompok 3, Sekolah Vokasi IPB. AFASkin mengklasifikasikan tipe dan kondisi kulit dari foto wajah dan kuesioner, lalu menampilkan area yang terdeteksi serta rekomendasi bahan aktif dan produk. Hasil bersifat edukatif, bukan diagnosis.

Aplikasi Flutter berada di [repo terpisah](https://github.com/izerhaf7/afaskin/tree/feature/ml-implementation), atau di `app/flutter/afaskin/` dalam workspace lokal. Secara default, inferensi TFLite berjalan di perangkat dan menggunakan katalog lokal. `USE_MOCK=true` hanya untuk pengembangan UI.

## Notebook aktif

| Notebook | Runtime dan input | Keluaran |
|---|---|---|
| [01 — EDA](notebooks/01_eda.ipynb) | Lokal. Arsip tipe kulit, folder acne9, katalog Sociolla. Manifest 02/03 digunakan jika tersedia. | Statistik, audit split, dan visualisasi. |
| [02 — Preprocessing](notebooks/02_preprocessing.ipynb) | Lokal atau Colab CPU. Empat sumber kondisi. Untuk Colab siapkan `afaskin_code.zip` dengan `python src/make_colab_code.py`. | `data/processed/condition_v3/` dan `outputs/packages/afaskin_condition_v3.zip`. Ubah `REBUILD` menjadi `True` hanya untuk membangun ulang. |
| [03 — Model tipe kulit](notebooks/03_model_skintype.ipynb) | Colab GPU. Siapkan `afaskin_skintype_raw.zip` dengan `python src/make_skintype_package.py`. | Perbandingan tiga model dan probabilitas valid/test di `outputs/skintype_v2/`. |
| [04 — Model kondisi kulit](notebooks/04_model_condition.ipynb) | Colab GPU. Paket `afaskin_condition_v3.zip` dari 02. | Perbandingan tiga model dan probabilitas valid/test di `outputs/condition_v3/`. |
| [05 — Late fusion](notebooks/05_fusion.ipynb) | Lokal atau Colab CPU. Artefak evaluasi dari 03 dan 04. | Kalibrasi, laporan simulasi, dan modul demo di `outputs/fusion/`. |
| [06 — Rekomendasi](notebooks/06_recommender.ipynb) | Lokal atau Colab CPU. `afaskin_reco_local.zip`, dibuat dengan `python src/make_reco_package.py` jika katalog dan ulasan mentah tersedia. | Perbandingan model, ranking, dan katalog dengan skor di `outputs/recommender_local/`. |
| [07 — Evaluasi lokal v3.1](notebooks/07_pipeline_lokal.ipynb) | Lokal. Manifest 02, backbone atau fitur 04, dan artefak 03, 05 serta 06. | Head kondisi v3.1, evaluasi per sumber, dan ringkasan simulasi. |
| [08 — Fine-tune backbone](notebooks/08_finetune_backbone.ipynb) | Colab GPU. Opsional, di luar jalur wajib. Paket `afaskin_condition_v3.zip` dari 02, `acnenew_v36.zip`, `finetune_manifest.csv`, dan `condition_resnet50_v31.keras` dari `outputs/condition_v31/hardneg/upload_colab/`. | Model kondisi hasil fine-tune petak geometri aplikasi, evaluasi tingkat wajah, dan TFLite float16 di `outputs/condition_ft/`. |

Varian Kaggle dan utilitas pemulihan ada di [arsip](notebooks/arsip/README.md) dan bukan bagian dari alur utama. Notebook 09 (`09_finetune_lokal`) juga diarsipkan karena hasilnya tercemar bug penamaan petak dan sudah digantikan run `ft_repaired`. Notebook 08 hanya dipakai kalau false positive pada wajah bersih akan dibereskan; jalur wajib 01–07 tidak bergantung padanya. Di Colab, letakkan paket input di `MyDrive/AFASkin/`; keluaran disimpan ke `MyDrive/AFASkin/outputs/`. Salin artefak yang diperlukan ke `outputs/` untuk meneruskan proses secara lokal. Jangan campur probabilitas, label, atau checkpoint dari run berbeda. `AFASKIN_FUSION_OUTPUT` dan `AFASKIN_RECO_OUTPUT` dapat memisahkan hasil eksperimen lokal dari artefak demo.

## Output di dalam notebook

Notebook hanya menampilkan hasil bila output itu **tersimpan di dalam berkas
`.ipynb`**. Berkas yang belum pernah dijalankan akan terbuka kosong sekalipun
kodenya benar. Status saat ini:

| Notebook | Output tersimpan |
|---|---|
| 01, 02, 05, 06, 07 | Ada. Dijalankan penuh di mesin lokal, 0 galat. |
| 03, 04, 08 | Ada. Pelatihannya di Colab GPU, jadi yang tersimpan adalah sel **Ringkasan hasil tersimpan**: tabel perbandingan, laporan per kelas, dan gambar evaluasi yang dibaca dari artefak resmi di `outputs/`. |

### Notebook yang dipakai adalah versi di repo ini

Sudah dibandingkan sel demi sel terhadap 16 versi notebook di Google Drive:

- **03** — `03_model_skintype.ipynb` identik dengan versi Drive terbaru kecuali sel
  ringkasan yang ditambahkan di sini. Repo = versi terkini.
- **08** — sama: repo identik dengan `08_finetune_backbone.ipynb` di Drive kecuali
  sel ringkasan. Repo = versi terkini.
- **04** — repo justru **lebih baru** daripada semua versi Drive. Repo sudah punya
  percabangan `IN_COLAB` sehingga bisa dijalankan di Colab maupun lokal; versi
  Drive masih memanggil `google.colab.drive.mount` tanpa syarat.

Bukti bahwa artefak `condition_v3` di repo memang berasal dari run notebook 04 yang
sekarang dipakai: notebook 07 membaca `outputs/condition_v3/models/ResNet50.keras`
dan mereproduksi angka v3.1 yang dilaporkan (macro F1 0,6903), dan
`probs_test_CustomCNN.npy` menghasilkan Accuracy 0,4258 / F1 macro 0,4122 — sama persis
dengan `comparison_test.csv`.

Karena itu notebook 03, 04, dan 08 **tidak** disalin dari Drive. Versi Drive memakai
kode lebih tua: untuk notebook 04 versi itu menampilkan ResNet50 Accuracy 0.6905,
sedangkan `outputs/condition_v3/comparison_test.csv` mencatat 0.6746 — dua run
berbeda. Angka di notebook harus sama dengan angka yang dilaporkan, jadi sel ringkasan
membaca artefak repo, bukan output run lain.

### Notebook 04 tidak boleh dijalankan ulang di lokal

`outputs/condition_v3/models/` berisi tiga model, tetapi `history_CustomCNN.json` tidak
ada (di Drive pun tidak ada di folder `condition_v3`). Syarat muat di dalam notebook
adalah **model dan history sama-sama ada**, sehingga `train("CustomCNN")` akan
menjalankan 30 epoch dari nol dan menimpa `CustomCNN.keras` yang angkanya sudah
tercatat di laporan. `src/jalankan_notebook.py` karena itu melewati notebook 04;
gunakan `--paksa-latih` hanya setelah mencadangkan `outputs/`.

Untuk menjalankan dan menyimpan output:

```bash
python src/jalankan_notebook.py --cek      # lihat status tanpa menjalankan
python src/jalankan_notebook.py 01 05 07   # jalankan yang disebut
python src/jalankan_notebook.py            # jalankan semua yang bisa lokal
```

Notebook Colab (03, 04, 08) dilewati skrip karena memanggil `google.colab` dan
membutuhkan GPU. Untuk melengkapi outputnya, buka di Colab lalu **simpan**
berkasnya (Ctrl+S); output ikut tersimpan di `.ipynb`.

Yang harus dihindari: menjalankan `jupyter nbconvert --clear-output` sebelum
commit, atau meng-commit notebook tanpa pernah membukanya. Keduanya membuat
berkas terbuka kosong. Untuk mengosongkan output dengan sengaja, pakai
`python src/jalankan_notebook.py --hapus-output`.

## Persiapan lokal

Gunakan Python 3.11 atau 3.12. Dari root repo:

```bash
python -m pip install -r requirements.txt
python -m pip install 'tensorflow==2.19.*' mediapipe
python -m jupyter lab
```

TensorFlow diperlukan untuk notebook 07 dan konversi model. MediaPipe diperlukan untuk membangun ulang patch. Dataset besar, paket ulasan, dan checkpoint tidak dibundel di Git. Di Colab, unggah notebook terbaru lalu jalankan **Run all** setelah input siap.

## Lokasi data, artefak, dan log

- [`Dataset/`](Dataset/README_datasets.md) berisi sumber aktif dan rincian train, validasi, dan test. Dataset historis ada di [`Dataset/arsip/`](Dataset/arsip/README.md).
- [`outputs/`](outputs/README.md) berisi model, evaluasi, grafik, dan paket lokal (`outputs/packages/`). Eksperimen yang tidak dipakai alur utama ada di [`outputs/arsip/`](outputs/arsip/README.md). Dataset siap pakai tetap berada di `data/processed/` karena menjadi input notebook.
- [`logs/`](logs/README.md) menampung log lokal ML, aplikasi Flutter, pengambilan data, dan eksperimen.

## Struktur repo

```
src/                 skrip yang dipanggil notebook, bisa dijalankan ulang
notebooks/           01-08, urutan tahap pelatihan
scripts/eksperimen/  peralatan pengukuran; lihat README di folder itu
docs/                dokumen lokal, diabaikan git kecuali PIPELINE_ML_DAN_FUSION.md
outputs/             artefak hasil, sebagian diabaikan git karena besar
Dataset/             data mentah dan anotasinya, tidak seluruhnya masuk git
processed/           petak hasil preprocessing, diabaikan git
recommender/         bahan katalog dan pemetaan bahan aktif
app/                 aplikasi Flutter, repo terpisah, diabaikan git di sini
arsip/               arsip lokal kode dan model yang tidak dipakai, diabaikan git
```

## Sumber data aktif

| Modul | Sumber |
|---|---|
| Tipe kulit | [Oily, Dry and Normal Skin Types](https://www.kaggle.com/datasets/shakyadissanayake/oily-dry-and-normal-skin-types-dataset), [skin-types2](https://universe.roboflow.com/theaskin/skin-types2) dan [SkinMoni](https://universe.roboflow.com/5-bersaudara-aeejb/klasifikasi-jenis-kulit-wajah-moni-yq7jl). Target `dry`, `normal`, `oily`. |
| Kondisi | [acne9](https://universe.roboflow.com/skin-care-d6meh/acne-detection-nv9i6), [acne-new](https://universe.roboflow.com/buyumedatasets/acne-new), [Pimples-detection-14](https://huggingface.co/datasets/KhaMinh/my-acne-dataset), dan [Acne Dataset Image](https://www.kaggle.com/datasets/tiswan14/acne-dataset-image). Manifest lokal berisi 72.518 patch RGB 224 × 224, dengan 54.960 train, 8.781 valid, dan 8.777 test. |
| Rekomendasi | Katalog dan ulasan [Sociolla](https://www.sociolla.com/) serta `recommender/ingredient_mapping.csv`. Katalog aplikasi berisi 824 produk. |

Dari acne-new terdapat 18.331 patch dengan label `Acne`, `Scars`, `Birthmark`, dan `Clear`. Enam kelas lainnya ada di dataset gabungan, tetapi tidak memiliki anotasi spesifik dari sumber selfie ini.

## Model aplikasi dan evaluasi

Default tipe kulit adalah ResNet50 dan default kondisi adalah
`condition_resnet50_repaired.tflite` (49,4 MB, 319 tensor, sha256 awalan
`6377043c`). Konfigurasi deployment ada di `assets/ml/ml_config.json` pada repo
Flutter. Ensemble bukan default. Dua entri lain di bawah `condition.models`,
`ResNet50` dan `MobileNetV2`, berkas modelnya sudah dipindah ke arsip sehingga
hanya berfungsi sebagai catatan; memilihnya akan gagal dengan pesan yang jelas.

Menjalankan ulang seluruh alur dari data mentah sampai model terpasang
dijelaskan di [docs/PIPELINE_ML_DAN_FUSION.md](docs/PIPELINE_ML_DAN_FUSION.md).

Metrik tipe kulit dihitung per foto, kondisi per patch, dan rekomendasi per
produk/profil. Metrik fusion dengan jawaban yang disimulasikan dari label
referensi bukan akurasi aplikasi pada pengguna nyata.
