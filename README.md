# AFASkin — Klasifikasi Kondisi Kulit Wajah & Rekomendasi Bahan Aktif Skincare

Project PBL Pembelajaran Mesin, Kelas A Kelompok 3 (IPB Sekolah Vokasi).

Pipeline sistem:

```
Foto wajah → quality gate (blur/gelap) → MediaPipe Face Mesh (ROI dahi, pipi, hidung, dagu)
          → CNN tipe kulit (Oily/Dry/Normal)   ┐
          → CNN kondisi kulit (9 kelas + Clear) ┴→ late fusion dengan kuesioner
          → pemetaan bahan aktif → rekomendasi produk (cosine similarity + filter) → aplikasi Flutter
```

## Struktur folder

| Folder | Isi |
|---|---|
| `Dataset/` | Dataset yang dipakai notebook, sejajar satu sama lain, plus skrip unduh di dalamnya. File zip asli jangan diubah. |
| `data/raw/` | Hasil ekstrak zip (dibuat otomatis oleh notebook 01). |
| `data/processed/` | Indeks CSV, hasil crop, dan split train/val/test yang sudah bersih. |
| `notebooks/` | Notebook berurutan (lihat tabel di bawah). |
| `src/` | Kode bersama: path dataset (`config.py`) dan fungsi bantu (`data_utils.py`). |
| `reports/figures/` | Grafik EDA & evaluasi untuk PPT. |
| `models/` | Model hasil training (`.keras`, `.tflite`). |
| `recommender/` | Matriks bahan aktif, tabel sinonim, dan katalog produk. |
| `docs/` | Dokumen minimum requirement, laporan kelompok, dan catatan evaluasi. |
| `app/flutter/afaskin/` | Aplikasi mobile Flutter (repo terpisah, branch `feature/ml-implementation`). Seluruh inferensi berjalan di perangkat memakai `assets/ml/`, tanpa server. |

## Urutan notebook

| No | Notebook | Status |
|---|---|---|
| 01 | `01_eda.ipynb` — EDA ketiga dataset (lokal) | ✅ siap |
| 02 | `02_preprocessing.ipynb` — kondisi kulit: split ulang per foto asli, crop lesi + kelas Clear → `afaskin_condition.zip` (lokal) | ✅ selesai (tidak perlu dijalankan ulang) |
| 03 | `03_model_skintype.ipynb` — tipe kulit: ROI wajah MediaPipe, quality gate, dedup lintas dataset; MobileNetV2 vs ResNet50 vs Custom CNN (**Colab, GPU**) | ✅ selesai (ResNet50, F1 macro 0,47, CI95 0,39–0,56) |
| 04 | `04_model_condition.ipynb` — model 9 kelas + Clear (**Colab**) | ✅ selesai (ResNet50, F1 macro 0,63) |
| 05 | `05_fusion.ipynb` — kalibrasi (temperature scaling), late fusion CNN + kuesioner, tuning α, analisis sensitivitas (**Colab, CPU**) | ✅ siap dijalankan |
| 06 | `06_recommender.ipynb` — rekomendasi hybrid: model kondisi (A) + kecocokan tipe kulit (B) + matriks bahan, dengan filter keamanan (**Colab, CPU**) | ✅ siap dijalankan |

## Cara menjalankan

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_eda.ipynb
```

Notebook 01 otomatis mengekstrak zip dari `Dataset/` ke `data/raw/` (±800 MB) saat pertama dijalankan.

**Catatan TensorFlow:** TensorFlow belum mendukung Python 3.13+. Untuk notebook training (03–05) pakai
Google Colab (GPU gratis) atau environment Python 3.11/3.12, misalnya:

```bash
conda create -n afaskin python=3.11
```

## Training di Google Colab (notebook 03 & 04)

**Data untuk Drive (`MyDrive/AFASkin/`):**
- Notebook 03 → `afaskin_skintype_raw.zip`, dibuat dengan:
  1. (Opsional, butuh API key Roboflow) `py -3.12 Dataset/download_datasets.py --only skintype4 skinmoni`
  2. `C:\Users\fauza\anaconda3\python.exe src/make_skintype_package.py` (di PowerShell perintah `python` tidak dikenali, jadi pakai path Python Anaconda)
- Notebook 04 → `afaskin_condition.zip` (hasil notebook 02)

**Cara menjalankan:** di Colab **File → Upload notebook**, **Runtime → Change runtime type → T4 GPU**, lalu **Run all** dan izinkan akses Drive.

Hasil tersimpan di `MyDrive/AFASkin/outputs/skintype_v2/` (notebook 03, termasuk `roi_config.json` untuk aplikasi)
dan `outputs/condition/` (notebook 04): model `.keras`/`.tflite`, tabel perbandingan, classification report, grafik,
serta probabilitas valid/test untuk notebook 05. Kalau sesi terputus, cukup **Run all** lagi, karena model yang sudah
selesai dimuat dari Drive. Untuk melatih ulang satu model, hapus `models/<Nama>.keras` dan `history_<Nama>.json`.

Catatan riwayat: percobaan awal tipe kulit memakai gambar utuh (`afaskin_skintype.zip`, hasil di `outputs/skintype/`)
dan hasilnya setara tebakan acak (F1 macro 0,36). Angkanya dirangkum di awal notebook 03. Folder `outputs/skintype/`
dan `afaskin_skintype.zip` tidak dipakai lagi.

Perkiraan waktu di T4: notebook 03 ±30–60 menit, notebook 04 ±1,5–3 jam.

**Notebook 05 (late fusion)** cukup memakai runtime CPU. Notebook ini membaca probabilitas dari
`MyDrive/AFASkin/outputs/skintype_v2/` dan `.../condition_v2/` (hasil notebook 03/04), jadi tidak perlu upload apa pun lagi.
Hasil tersimpan di `MyDrive/AFASkin/outputs/fusion/`, termasuk `fusion_config.json` dan `afaskin_fusion.py`.

**Notebook 06 (rekomendasi)** cukup memakai runtime CPU. Upload `data/processed/afaskin_reco_local.zip` (±4 MB) ke
`MyDrive/AFASkin/`. Zip ini dibuat oleh `python src/make_reco_package.py` dari `Dataset/sociolla_local/`
dan `recommender/ingredient_mapping.csv`. Kalau matriks bahan diubah, jalankan ulang script itu lalu upload ulang zip-nya.
Hasil tersimpan di `MyDrive/AFASkin/outputs/recommender_local/`.

## Status dataset (cek 5 Nov 2026)

- **Tipe kulit** (`archive.zip`): 3.153 file, tapi hanya ±1.127 foto asli (sisanya salinan augmentasi Roboflow). Wajib dedup dan split ulang.
- **Kondisi kulit 9 kelas**: Roboflow v1 "All label" di `Dataset/acne9_acne-detection-nv9i6_v1/`
  (unduh: `py -3.12 download_datasets.py --only acne9 --acne9-version 1`). 9.462 gambar, 2.768 foto asli, 122.150 box.
  Kelas sangat tidak seimbang (Acne 93.018 box vs Cysts 918 box). Split bawaan bocor (1.229 foto asli ada di train dan valid), jadi harus di-split ulang per foto asli.
  v4 dan v5 hanya bagian dari v1, jadi tidak dipakai lagi (`data/raw/acne_v4` dan `acne_v5` boleh dihapus).
- **Produk** (`archive3.zip`, cosmetics.csv): 1.472 produk Sephora, dipakai untuk prototipe rekomendasi sebelum data scraping lokal siap.
- `archive2.zip` (skin_defects, 30 orang): tidak dipakai di proposal.

## Sumber dataset

- Acne Detection — Roboflow Universe, skin-care-d6meh/acne-detection-nv9i6, CC BY 4.0
- Oily, Dry and Normal Skin Types — Kaggle, shakyadissanayake/oily-dry-and-normal-skin-types-dataset
- Cosmetics Datasets — Kaggle, kingabzpro/cosmetics-datasets
- Sephora Products and Skincare Reviews — Kaggle, nadyinky/sephora-products-and-skincare-reviews
  (**tidak lagi dipakai**: katalog aplikasi memakai produk lokal Sociolla, sehingga dataset ini
  beserta cabang kode Sephora sudah dihapus)

> AFASkin adalah alat bantu edukasi, bukan pengganti diagnosis dokter kulit.
