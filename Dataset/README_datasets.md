# Dataset tambahan AFASkin

Unduh semua: `pip install roboflow kaggle` lalu `python download_datasets.py` di folder ini.
Setiap dataset masuk ke subfolder sendiri di sini.

| Key | Sumber | Isi | Lisensi | Kegunaan |
|---|---|---|---|---|
| acne9 | [Roboflow skin-care-d6meh/acne-detection-nv9i6](https://universe.roboflow.com/skin-care-d6meh/acne-detection-nv9i6) | Versi 9 kelas (Acne, Birthmark, Blackhead, Cysts, Milium, Papular, Purulent, Scars, Whitehead) | CC BY 4.0 | **Dataset utama**: pengganti v4/v5 yang cuma 1 kelas |
| acnenew | [Roboflow buyumedatasets/acne-new](https://universe.roboflow.com/buyumedatasets/acne-new) v36 | Foto wajah penuh: acne, pimple, scar, spot, mole1, mole2 (3.239 img, tanpa augmentasi) | CC BY 4.0 | **Domain selfie** untuk melatih ulang model kondisi (notebook 02 bagian B) |
| acnetypes6 | [Roboflow sujal-gupta-u0zee/acne_types_detection](https://universe.roboflow.com/sujal-gupta-u0zee/acne_types_detection) | Blackheads, Whiteheads, Papule, Pustule, Nodules, Cyst | MIT | Menambah sampel kelas lesi |
| faceskin13 | [Roboflow yohanes-nuwara/face-skin-health](https://universe.roboflow.com/yohanes-nuwara/face-skin-health) | 13 kelas, 870 gambar (milium, papular, purulent, acne_scars, whitehead, ...) | CC BY 4.0 | Menambah kelas minoritas (Milium, Scars) |
| skinprob6 | [Roboflow datsci/skin_problems_detection](https://universe.roboflow.com/datsci/skin_problems_detection-ufw0l) | Acne-Mild, Blackhead, Milia, Rosacea, cystic, pustular | CC BY 4.0 | Menambah Milium/Cysts/Purulent |
| skintype4 | [Roboflow theaskin/skin-types2](https://universe.roboflow.com/theaskin/skin-types2) | normal, combination, dry, oily (~1.4k) | CC BY 4.0 | Data tipe kulit kedua: menambah kelas dry |
| sociolla_local | Scraping [sociolla.com](https://www.sociolla.com) lewat `scrape_sociolla.py` (Nov 2026) | 1.167 skincare dari 79 brand lokal/beredar di Indonesia: harga Rp, ingredients INCI, rating; ulasan dengan tipe kulit pengulas (maks. 100 terbaru/produk, tanpa nama/foto pengguna) | Milik Sociolla, hanya untuk tugas kuliah | Katalog & sinyal rating **lokal** untuk model rekomendasi (pengganti/pelengkap Sephora) |
| sephora | Kaggle nadyinky/sephora-products-and-skincare-reviews | product_info.csv dengan ingredients | cek di Kaggle | Katalog produk lebih besar dari cosmetics.csv |

## Harmonisasi label ke 9 kelas proposal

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

## Pemetaan label acne-new (notebook 02 bagian B, `src/selfie_patches.py`)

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
