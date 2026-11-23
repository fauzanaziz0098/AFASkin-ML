# Dataset AFASkin

Sumber aktif berada di `Dataset/`. `archive2.zip` (Skin Defects untuk pengujian backend lama) dan `archive3.zip` (katalog Sephora untuk prototipe) berada di [arsip](arsip/README.md) dan tidak dipakai pada split aktif. Sumber yang dilabeli **kandidat** di tabel di bawah bukan data pelatihan atau pengujian.

## Training, validasi, dan testing

Train dipakai untuk fit model, validasi untuk pemilihan model dan kalibrasi, dan test untuk evaluasi. Folder `train/valid/test` dari unduhan bukan acuan split AFASkin.

| Modul dan sumber aktif | Train | Validasi | Test |
|---|---:|---:|---:|
| Kondisi — acne9 | 23.254 | 3.938 | 3.825 |
| Kondisi — acne-new (selfie) | 14.018 | 2.133 | 2.180 |
| Kondisi — [Pimples Detection 14](https://huggingface.co/datasets/KhaMinh/my-acne-dataset) | 15.569 | 2.224 | 2.484 |
| Kondisi — [Acne Dataset Image](https://www.kaggle.com/datasets/tiswan14/acne-dataset-image) | 2.119 | 486 | 288 |
| **Kondisi — total patch RGB 224 × 224** | **54.960** | **8.781** | **8.777** |
| Tipe — [`archive.zip`](https://www.kaggle.com/datasets/shakyadissanayake/oily-dry-and-normal-skin-types-dataset) | 1.195 | 78 | 80 |
| Tipe — [SkinMoni](https://universe.roboflow.com/5-bersaudara-aeejb/klasifikasi-jenis-kulit-wajah-moni-yq7jl) v11 | 1.136 | 38 | 32 |
| Tipe — skin-types2 v1 | 1.090 | 17 | 21 |
| **Tipe — total crop wajah (`variant=face`)** | **3.421** | **133** | **133** |
| **Rekomendasi — produk Sociolla** | **494** | **165** | **165** |

- **Kondisi:** `data/processed/condition_v3/condition_manifest.csv` mencatat patch di `train/`, `valid/`, dan `test/` untuk notebook 04 dan 07. Grup `source_id` unik per split berjumlah 4.866 / 956 / 947, tanpa tumpang tindih. Ini tidak membuktikan bebas duplikat visual lintas sumber.
- **Tipe:** `outputs/skintype_v2/manifest_v2.csv` mencatat split berdasarkan grup foto. Jumlah grup pada varian `face` adalah 619 / 133 / 133, tanpa tumpang tindih. Data train bisa berisi beberapa salinan per grup; validasi dan test memakai satu foto per grup. Jangan menjumlahkan baris ROI sebagai foto independen.
- **Rekomendasi:** `outputs/recommender_local/product_split.csv` mencatat split menurut `product_id` tanpa duplikasi. Estimator terpilih dilatih ulang dengan katalog lengkap hanya untuk membuat aset deployment, bukan untuk menghitung metrik test baru.

Angka kondisi di atas mengikuti manifest aktif yang dipakai v3.1. Hasil pembanding v3 yang sudah tersimpan menggunakan split dari run lama (6.493 validasi dan 6.672 test), jadi tidak boleh dicampur dengan manifest aktif.

Paket lokal untuk unggah ada di `outputs/packages/`. Lihat [peta output](../outputs/README.md).

## Sumber dan riwayat kandidat

Untuk melengkapi sumber Roboflow aktif saja: `python Dataset/download_datasets.py --only acne9 acnenew skintype4 skinmoni --acne9-version 1`.

| Key | Sumber | Isi | Lisensi | Kegunaan |
|---|---|---|---|---|
| acne9 | [Roboflow skin-care-d6meh/acne-detection-nv9i6](https://universe.roboflow.com/skin-care-d6meh/acne-detection-nv9i6) | Versi 9 kelas (Acne, Birthmark, Blackhead, Cysts, Milium, Papular, Purulent, Scars, Whitehead) | CC BY 4.0 | **Dataset utama**: pengganti v4/v5 yang cuma 1 kelas |
| acnenew | [Roboflow buyumedatasets/acne-new](https://universe.roboflow.com/buyumedatasets/acne-new) v36 | Foto wajah penuh: acne, pimple, scar, spot, mole1, mole2 (3.239 img, tanpa augmentasi) | CC BY 4.0 | **Domain selfie** untuk melatih ulang model kondisi (notebook 02 bagian B) |
| acnetypes6 **(kandidat)** | [Roboflow sujal-gupta-u0zee/acne_types_detection](https://universe.roboflow.com/sujal-gupta-u0zee/acne_types_detection) | Blackheads, Whiteheads, Papule, Pustule, Nodules, Cyst | MIT | Menambah sampel kelas lesi |
| faceskin13 **(kandidat)** | [Roboflow yohanes-nuwara/face-skin-health](https://universe.roboflow.com/yohanes-nuwara/face-skin-health) | 13 kelas, 870 gambar (milium, papular, purulent, acne_scars, whitehead, ...) | CC BY 4.0 | Menambah kelas minoritas (Milium, Scars) |
| skinprob6 **(kandidat)** | [Roboflow datsci/skin_problems_detection](https://universe.roboflow.com/datsci/skin_problems_detection-ufw0l) | Acne-Mild, Blackhead, Milia, Rosacea, cystic, pustular | CC BY 4.0 | Menambah Milium/Cysts/Purulent |
| skintype4 | [Roboflow theaskin/skin-types2](https://universe.roboflow.com/theaskin/skin-types2) | normal, combination, dry, oily (~1.4k) | CC BY 4.0 | Data tipe kulit kedua: menambah kelas dry |
| sociolla_local | Scraping [sociolla.com](https://www.sociolla.com) lewat `scrape_sociolla.py` (Nov 2026) | 1.167 skincare dari 79 brand lokal/beredar di Indonesia: harga Rp, ingredients INCI, rating; ulasan dengan tipe kulit pengulas (maks. 100 terbaru/produk, tanpa nama/foto pengguna) | Milik Sociolla, hanya untuk tugas kuliah | Katalog & sinyal rating **lokal** untuk model rekomendasi (pengganti/pelengkap Sephora) |
| sephora **(kandidat lama)** | Kaggle nadyinky/sephora-products-and-skincare-reviews | product_info.csv dengan ingredients | cek di Kaggle | Katalog produk lebih besar dari cosmetics.csv |

## Referensi pemetaan kandidat (tidak dipakai pipeline)

| Kelas AFASkin | acnetypes6 | faceskin13 | skinprob6 |
|---|---|---|---|
| Blackhead | Blackheads | Blackhead, blackhead | Blackhead |
| Whitehead | Whiteheads | whitehead | - |
| Papular | Papule | papular | - |
| Purulent | Pustule | purulent | pustular |
| Cysts | Cyst, Nodules | cystic | cystic |
| Milium | - | milium | Milia |
| Scars | - | acne_scars | - |
| Acne | - | Acne, Pimples | Acne-Mild |
| (buang) | - | crystanlline, sebo-crystan-conglo, seborrheic_dermatitis | Rosacea |

## Pemetaan label acne-new (`src/selfie_patches.py`)

| acne-new | AFASkin |
|---|---|
| acne, pimple | Acne |
| scar, spot | Scars (bopeng & noda bekas jerawat) |
| mole1, mole2 | Birthmark (tahi lalat) |

Banyak foto acne-new berasal dari FFHQ (nama file angka 5 digit), yang berlisensi non-komersial: aman untuk tugas
kuliah, tapi cantumkan sumbernya dan jangan dipakai komersial.

## Catatan penting
- Gabungan dataset bisa berisi **gambar yang sama** (banyak dataset Roboflow berbagi sumber, misalnya ACNE04/DermNet).
  Lakukan dedup pHash lintas semua dataset **sebelum** split train/val/test.
- Pilih versi tanpa augmentasi kalau ada (kolom `augmented=False` di output script).
- Cantumkan setiap sumber + lisensi di PPT dan laporan (syarat CC BY).
- `skintype4` punya kelas combination. Kalau tetap 3 kelas sesuai proposal, buang kelas itu atau ubah proposal jadi 4 kelas.
