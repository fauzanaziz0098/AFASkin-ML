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

## Alur versi 3 (Nov 2026)

Versi 3.1 menutup dua kelemahan v2: skala patch yang tidak sama dengan aplikasi, dan enam
kelas yang nol di data selfie. Dataset v3 terdiri dari 72.518 patch — acne9 42,8%,
pimples 28,0%, **selfie 25,3%**, kaggle 4,0% — jadi metrik `F1 selfie` bisa dihitung.
`build_condition_v3.py` sengaja menolak membangun kalau proporsi selfie hilang.

| Langkah | Di mana | Butuh |
|---|---|---|
| 1. `02_preprocessing.ipynb` bagian A–D | Colab (CPU) | — |
| 1b. `02_preprocessing.ipynb` bagian E | Colab (CPU) | — |
| 2. `04_model_condition.ipynb` | Colab (T4 GPU) | `MyDrive/AFASkin/afaskin_condition_v3.zip` |
| 2a. `04_kaggle.ipynb` | **Kaggle (T4 ×2)** | dataset Kaggle `afaskin-condition-v3` |
| 2b. `04b_lengkapi_v3.ipynb` | Colab (CPU) | hanya kalau pelatihan terputus sebelum sel 19 |
| 3. `05_fusion.ipynb` | Colab (CPU) | `outputs/condition_v3` dari langkah 2 |
| 4. Unduh `outputs/condition_v3` & `outputs/fusion` | Drive → `PJBL/outputs/` | — |
| 5. `python src/export_tflite.py --condition-only` | lokal | — |

**Kuota GPU Colab habis?** Pakai langkah 2a: buka `04_kaggle.ipynb` di Kaggle Notebooks,
Add Input → dataset `afaskin-condition-v3`, Accelerator **GPU T4 x2**, Run all (±40 menit).
Hasil ada di `/kaggle/working/outputs/condition_v3/`; unduh dari panel Output, lalu lanjut
langkah 3 seperti biasa.

**Persiapan: tidak perlu API key apa pun.** Semua dataset (acne9, acnenew,
pimples-detection-14, acne-image-kaggle) sudah dikirim ke `MyDrive/AFASkin/datasets/`.
Notebook 02 mengambilnya dari situ lewat pola yang sama: *pakai cache Drive kalau ada,
kalau belum unduh dari sumbernya lalu simpan ke Drive*. Jadi alurnya seragam dan notebook
bisa dijalankan ulang kapan saja tanpa kredensial.

Catatan:

- **`afaskin_condition_v3.zip` sudah ada di `MyDrive/AFASkin/`**, jadi langkah 1b boleh dilewati
  kalau Anda hanya ingin melatih ulang model.
- Langkah 5 hanya menukar model kondisi; model tipe kulit, landmark, dan katalog rekomendasi
  tidak berubah. Jalankan `python src/export_tflite.py` (tanpa argumen) kalau ingin membangun
  ulang semua aset.
- Notebook 05 otomatis memilih `condition_v3` kalau foldernya sudah ada di Drive.
- **`04b_lengkapi_v3.ipynb`** dipakai kalau pelatihan notebook 04 terputus (mis. kuota GPU
  habis di CustomCNN): model `.keras` yang sudah tersimpan tidak dilatih ulang, hanya dihitung
  ulang probabilitas + metriknya lalu ditulisi `probs_*.npy`, `y_*.npy`, `model_info.json`.
  Runtime CPU, ±2–3 menit. Tanpa ini notebook 05 tidak bisa jalan.

### Kalibrasi angka keyakinan (Nov 2026)

Angka persen yang dilihat pengguna **jauh di bawah akurasi sebenarnya**. Penyebabnya:
notebook 05 mengkalibrasi CNN dengan `T`, tetapi **output fusion** (CNN + kuesioner)
tidak pernah dikalibrasi ulang. Penggabungan geometrik dengan kuesioner melembekkan
distribusi, sehingga sistem tampak ragu padahal akurasinya tinggi.

| Tugas | Akurasi test | Keyakinan ditampilkan | ECE | `T_fusion` baru | Keyakinan baru | ECE baru |
|---|---|---|---|---|---|---|
| Tipe kulit | 82,7% | 67,2% | 0,155 | 0,600 | **78,1%** | 0,026 |
| Kondisi | 82,4% | **41,4%** | **0,410** | 0,350 | **75,5%** | 0,005 |

`T_fusion` dipilih dengan meminimalkan selisih terburuk `|keyakinan − akurasi|` di
seluruh rentang kualitas jawaban kuesioner (σ 0,5 sampai 2,5), bukan hanya pada satu
skenario. Diuji dan **ditolak**: mengkalibrasi pada skenario pesimis saja (σ 2,5) —
tipe kulit justru turun ke 54%.

Dampak ke gate deteksi, diukur pada 947 wajah uji:

| | Wajah berlesi muncul | Wajah bersih kosong |
|---|---|---|
| Tanpa `T_fusion` | 79,3% | 92,4% |
| **Dengan `T_fusion`** | **79,3%** | **94,7%** |

Tidak ada penurunan recall, dan false positive justru berkurang.

Yang perlu jujur dicatat: angka 54% yang muncul pada satu foto uji **bukan bug**.
Distribusinya Normal 54% / Berminyak 39% benar-benar berdekatan, dan akurasi model
tipe kulit pada rentang itu memang sekitar 60% (σ 2,5). Menampilkan 90% di situ akan
menyesatkan. Yang diperbaiki adalah angka yang terlalu merendah saat model sebenarnya
yakin, bukan memaksa semua angka naik.

### Perbaikan gate deteksi kondisi (Nov 2026)

Gejala: selfie berjerawat ringan menampilkan "tidak ada kondisi terdeteksi".
Diagnosis pada 947 wajah uji (8.777 patch): model sebenarnya melihat lesi — ingatan
patch selfie Acne 45,5%, Scars 56,0%, Clear 88,0% — tetapi **aturan gate** membuangnya.

Gate lama menuntut minimal 3 patch dengan p >= 0,35. Di selfie, lesi hanya terlihat di
4–5 patch dari 26, dan keyakinan patch itu rendah karena lesinya kecil. Yang diperbaiki
adalah cara mengukur bukti, bukan ambangnya:

| Bukti visual | Wajah berlesi muncul | Selfie | Wajah bersih tetap kosong |
|---|---|---|---|
| min 3 patch >= 0,35 (lama) | 57,9% | 38,0% | 95,0% |
| **rata-rata top-4 >= 0,38 (baru)** | **79,1%** | **56,1%** | **88,4%** |

Yang diuji dan ditolak, semuanya diukur pada set uji yang sama:

| Percobaan | Hasil |
|---|---|
| Skala patch latihan ≠ aplikasi | Tidak terbukti: lesi 30,4% patch (app) vs 30,3% (latih) |
| Resolusi patch terlalu tinggi | Tidak terbukti: turun ke 32 px malah sedikit membaik |
| Agregasi max / top-3 / top-5 / top-20% | Identik atau lebih buruk |
| Koreksi prior (logit adjustment tau 0,3–1,0) | Recall justru turun |
| Kepala dilatih ulang, selfie x2,5 | Recall +0,3 poin, spesifisitas −8,7 poin → ditolak |

Konfigurasi ada di `assets/ml/ml_config.json`: `scan.gate_top_k = 4`,
`scan.gate_top_conf = 0.38`. `scan.gate_conf` tetap dipakai untuk memilih patch yang
digambar sebagai kotak lesi di peta wajah.

### Model v3.1 sudah dipakai di aplikasi (Nov 2026)

`assets/ml/condition_resnet50_v31.tflite` (47,1 MB, fp16) menggantikan
`condition_resnet50_v3.tflite` yang sudah dihapus. Antarmuka sama (224×224×3 → 10 probabilitas),
dan nama berkas dibaca dari `ml_config.json`, jadi tidak ada kode Dart yang berubah.

Kalibrasi dihitung ulang untuk model baru pada data valid:

| Parameter | v3 lama | v3.1 baru |
|---|---|---|
| `T` (temperature) | 1,3637 | **1,2272** |
| `alpha` (bobot CNN pada fusion) | 0,30 | **0,25** |
| F1 macro valid (fusion) | 0,7772 | **0,8240** |

`test/fixtures/ml_golden.json` ikut dibuat ulang (profil fusion + daftar rekomendasi) karena
`T`/`alpha` berubah. Karena backend Python sudah dihapus, fixture rekomendasi kini berperan
sebagai uji regresi: nilainya dibekukan dari implementasi Dart, bukan dari `recommender.py` lama.

APK naik dari 218,5 MB ke **242,8 MB** — bertambah 24,3 MB karena model kondisi baru lebih besar
(47,1 MB vs 22,8 MB). Versi `int8` (24,3 MB, accuracy 0,7250) tersedia di
`outputs/condition_v31/condition_resnet50_v31_int8.tflite` kalau ukuran APK jadi masalah.

## Notebook lokal lengkap: `07_pipeline_lokal.ipynb`

Satu notebook untuk seluruh sistem (10 kelas kondisi, 3 kelas tipe kulit, rekomendasi skincare)
yang **jalan tanpa Colab/Kaggle/internet**. Dirancang bisa dilanjutkan: setiap tahap memeriksa
dulu apakah hasilnya sudah ada di `outputs/`, dan kalau ada tahap itu **dilewati**.

| Tahap | Hasil diperiksa | Waktu bila dijalankan |
|---|---|---|
| Fitur CNN kondisi (ResNet50 GAP) | `outputs/condition_v31/features/gap_*.npy` | ±38 menit |
| Kepala klasifikasi kondisi | `outputs/condition_v31/kondisi_head.keras` | ±2 menit |
| Evaluasi tipe kulit | `outputs/skintype_v2/probs_*.npy` | detik |
| Fusion + ambang 70% | `outputs/fusion/fusion_config.json` | detik |
| Rekomendasi | `outputs/recommender_local/*.csv` | detik |

Menjalankan dari nol ±42 menit (CPU 12 core, tanpa GPU). Menjalankan ulang **±22 detik**
karena semua tahap dilewati.

### Hasil (test 8.777 patch, 947 wajah)

| Tugas | Metode | Accuracy | F1 macro | Lulus >0,70 |
|---|---|---|---|---|
| Kondisi (10 kelas) | CNN saja | 0,7282 | 0,7336 | ya |
| Kondisi (10 kelas) | **Fusion (dipakai aplikasi)** | **0,8264** | **0,8257** | ya |
| Tipe kulit (3 kelas) | CNN saja | 0,4887 | 0,4745 | tidak |
| Tipe kulit (3 kelas) | **Fusion (dipakai aplikasi)** | **0,8357** | **0,8170** | ya |

CNN kondisi memakai fitur ResNet50 + kepala terlatih (bukan melatih ulang backbone, karena
laptop tidak punya GPU). ROC-AUC kondisi 0,9643.

**Yang perlu jujur dicatat.** Angka fusion memakai jawaban kuesioner **simulasi** (σ = 1),
jadi optimistis. Kekuatan model citra terlihat di baris "CNN saja": kondisi 0,73 (lulus),
tipe kulit 0,49 (belum). F1 per sumber gambar kondisi: acne9 0,72; pimples 0,51; kaggle 0,54;
**selfie 0,29** — domain selfie masih titik terlemah, sesuai temuan sebelumnya.

### Ekspor TFLite model kondisi baru

`outputs/condition_v31/` berisi model gabungan (backbone + L2Norm + kepala) dalam tiga varian:

| Berkas | Ukuran | Accuracy | Catatan |
|---|---|---|---|
| `condition_resnet50_v31_fp16.tflite` | 49,4 MB | 0,7517 | identik dengan Keras (cos 0,9998) |
| `condition_resnet50_v31_int8.tflite` | 25,4 MB | 0,7250 | paling kecil, masih >0,70 |
| `condition_resnet50_v31_float32.tflite` | 98,7 MB | 0,7517 | acuan |

Antarmuka sama dengan model lama (masuk 224×224×3 float, keluar 10 probabilitas), jadi
penukaran di aplikasi tidak perlu mengubah kode Dart — cukup berkas dan `ml_config.json`.

## Status dataset (cek 13 Nov 2026)

- **Tipe kulit** (`archive.zip`): 3.153 file, tapi hanya ±1.127 foto asli (sisanya salinan augmentasi Roboflow). Wajib dedup dan split ulang.
- **Kondisi kulit 9 kelas**: Roboflow v1 "All label" di `Dataset/acne9_acne-detection-nv9i6_v1/`
  (unduh: `py -3.12 download_datasets.py --only acne9 --acne9-version 1`). 9.462 gambar, 2.768 foto asli, 122.150 box.
  Kelas sangat tidak seimbang (Acne 93.018 box vs Cysts 918 box). Split bawaan bocor (1.229 foto asli ada di train dan valid), jadi harus di-split ulang per foto asli.
  v4 dan v5 hanya bagian dari v1, jadi tidak dipakai lagi (`data/raw/acne_v4` dan `acne_v5` boleh dihapus).
- **Kondisi kulit v3 (tambahan)**: dua dataset baru yang menutup kelas yang sebelumnya nol di
  data selfie (Blackhead, Cysts, Papular, Purulent, Whitehead, Milium):
  - `Dataset/pimples-detection-14/` — HuggingFace KhaMinh/my-acne-dataset, CC BY 4.0,
    4.621 gambar dengan bounding box (10 kelas).
  - `Dataset/acne-image-kaggle/` — Kaggle tiswan14/acne-dataset-image, Apache 2.0,
    4.617 gambar (5 kelas, folder per kelas).
- **Produk** (`archive3.zip`, cosmetics.csv): 1.472 produk Sephora, dipakai untuk prototipe rekomendasi sebelum data scraping lokal siap.
- `archive2.zip` (skin_defects, 30 orang): tidak dipakai di proposal.

## Sumber dataset

- Acne Detection — Roboflow Universe, skin-care-d6meh/acne-detection-nv9i6, CC BY 4.0
- Pimples Detection 14 — HuggingFace, KhaMinh/my-acne-dataset, CC BY 4.0
- Acne Dataset Image — Kaggle, tiswan14/acne-dataset-image, Apache 2.0
- Oily, Dry and Normal Skin Types — Kaggle, shakyadissanayake/oily-dry-and-normal-skin-types-dataset
- Cosmetics Datasets — Kaggle, kingabzpro/cosmetics-datasets
- Sephora Products and Skincare Reviews — Kaggle, nadyinky/sephora-products-and-skincare-reviews
  (**tidak lagi dipakai**: katalog aplikasi memakai produk lokal Sociolla, sehingga dataset ini
  beserta cabang kode Sephora sudah dihapus)

> AFASkin adalah alat bantu edukasi, bukan pengganti diagnosis dokter kulit.
