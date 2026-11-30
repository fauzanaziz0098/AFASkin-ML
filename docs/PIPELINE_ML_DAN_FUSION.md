# Pipeline ML dan late fusion

Dokumen ini menjelaskan alur yang menghasilkan model dan angka di laporan, apa
yang sudah otomatis, apa yang masih manual, dan di titik mana rantainya putus.
Tujuannya supaya orang lain bisa menjalankan ulang seluruh proses di mesinnya
sendiri tanpa perlu bertanya.

Seluruh path di sini relatif terhadap akar repo. Model yang menjadi acuan adalah
yang benar-benar dipasang di aplikasi,
`app/flutter/afaskin/assets/ml/condition_resnet50_repaired.tflite` (sha256 awalan
`6377043c`, 319 tensor) dan `skin_type.tflite` (awalan `4bbb9b30`).

## 1. Menyiapkan lingkungan

Dibutuhkan Python 3.11 atau 3.12. TensorFlow belum mendukung 3.13+, sedangkan
skrip pelatihan membutuhkannya.

```
pip install -r requirements.txt
pip install tensorflow==2.17 keras mediapipe imagehash   # hanya bila melatih
```

Notebook 03 dan 08 memanggil `google.colab` dan membutuhkan GPU, jadi dijalankan
di Colab. Notebook 04 punya percabangan `IN_COLAB` sehingga bisa jalan di kedua
tempat, tetapi jangan dijalankan ulang di lokal: `history_CustomCNN.json` tidak
ada, sehingga pelatihan akan mengulang 30 epoch dari nol dan menimpa model yang
angkanya sudah dipakai di laporan. Empat notebook lain aman dijalankan lokal
dengan Jupyter, dimulai dari akar repo.

Data mentah berukuran lebih dari 1 GB sehingga tidak disimpan di repo. Skrip
unduhnya ada di `scripts/eksperimen/` dan daftar sumbernya tercatat di `README.md`.
Tanpa data mentah, tahap 03 sampai 08 tidak bisa dijalankan. Seluruh artefak
hasilnya sudah tersimpan di `outputs/`, jadi angka di laporan tetap bisa
diperiksa tanpa mengunduh ulang apa pun.

## 2. Alur ringkas

```
Data mentah (diunduh, tidak masuk repo)
      |
      v
[02] preprocessing  ->  petak kondisi di processed/  +  manifest
      |
      +--> [03] model tipe kulit  ->  probs_{val,test}_*.npy, y_*.npy
      |                                        |
      +--> [04] model kondisi     ->  probs_{val,test}_*.npy, y_*.npy
      |                                        |
      |                                        v
      |                                 [05] late fusion
      |                                        |
      |                                        v
      |                       fusion_config.json, afaskin_fusion.py
      |                                        |
      |                                        v
      |                     [06] rekomendasi produk -> catalog_scored.csv
      |                                        |
      |                                        v
      |                     [07] evaluasi lokal (head GAP + fusion)
      |                                        |
      |                                        v
      |                     [08] fine-tune backbone -> .tflite
      |                                        |
      |                                        v
      |                          ml_config.json  <-- masih manual
      |                                        |
      |                                        v
      |                                   APK / aplikasi
```

## 3. Tahap dan keluarannya

| # | Berkas | Keluaran | Ukuran |
|---|---|---|---|
| 01 | `notebooks/01_eda.ipynb` | ringkasan data dan gambar di `outputs/eda/` | 18 dari 19 sel berlengkap output |
| 02 | `notebooks/02_preprocessing.ipynb` | `outputs/arsip/condition_v3/condition_v3_manifest.csv`, `processed/` | manifest 17,5 MB |
| 03 | `notebooks/03_model_skintype.ipynb` | `outputs/skintype_v2/`: `probs_{val,test}_{ResNet50,MobileNetV2,CustomCNN}.npy`, `y_{val,test}.npy`, `manifest_v2.csv`, `comparison_test.csv` | manifest 2,0 MB |
| 04 | `notebooks/04_model_condition.ipynb` | `outputs/condition_v3/`: `probs_{val,test}_*.npy`, `y_*.npy`, `comparison_test.csv`, `model_info.json` | probs test 0,3 MB |
| 05 | `notebooks/05_fusion.ipynb` | `outputs/fusion/`: `fusion_config.json`, `afaskin_fusion.py`, `calibration.csv`, `sensitivity.csv`, `fusion_all_models.csv`, `test_results_*.csv` | 15 dari 15 sel berlengkap output |
| 06 | `notebooks/06_recommender.ipynb` | `outputs/recommender_local/`: `catalog_scored.csv`, `recommender_info.json` | katalog 0,8 MB |
| 07 | `notebooks/07_pipeline_lokal.ipynb` | `outputs/condition_v31/`: `features/`, `kondisi_head.keras`, `kalibrasi_v31.json`, `ringkasan.json` | head 13,6 MB |
| 08 | `notebooks/08_finetune_backbone.ipynb` | `outputs/condition_v31/hardneg/`: `finetune_manifest.csv`, `ft_repaired/`, `ft_tiles2/img/` | manifest 17,5 MB, 129.468 petak |

Cara menjalankan. Notebook 02 sampai 08 memakai `DRIVE_DIR` bila dijalankan di
Colab, dan jatuh ke `ROOT` yang dideteksi otomatis dari keberadaan
`src/config.py` bila dijalankan di mesin sendiri. Notebook 05 dan 06 menerima
variabel lingkungan `AFASKIN_FUSION_OUTPUT` dan `AFASKIN_RECO_OUTPUT` untuk
memindahkan direktori keluaran.

Skrip pendukung yang dipanggil notebook ada di `src/`:

| Berkas | Fungsi | Dipakai di |
|---|---|---|
| `src/config.py` | menemukan akar repo dan path standar | hampir semua notebook |
| `src/data_utils.py` | pemisahan bahan dan pembersihan teks katalog | 01, 06 |
| `src/build_condition_v3.py` | membangun petak kondisi v3 | 02 |
| `src/train_condition_v3.py` | melatih model kondisi | 04 |
| `src/selfie_patches.py` | ekstraksi petak bergeometri aplikasi | 03, 07 |
| `src/export_tflite.py` | mengekspor model ke `.tflite` | 08 |
| `src/make_skintype_package.py` | mengemas artefak tipe kulit | 03 |
| `src/make_reco_package.py` | mengemas artefak rekomendasi | 06 |
| `src/recommender_upgrade.py` | perbaikan model rekomendasi | 06 |
| `src/make_colab_code.py` | menyiapkan kode untuk Colab | 07 |
| `src/jalankan_notebook.py` | menjalankan notebook berurutan, melewati yang butuh Colab | manual |

## 4. Late fusion, rinciannya

Notebook 05 adalah satu-satunya tempat penggabungan CNN dengan kuesioner
dihitung. Alurnya, dari probabilitas kedua model lalu dipilih bobot dan
temperatur di data validasi:

1. Muat `probs_val` dan `probs_test` dari tahap 03 dan 04.
2. Bangun jawaban responden sintetis dari label referensi, dengan derau dan
   jawaban hilang (`simulate(y, task, sigma, p_missing, seed)`).
3. Cari `alpha` pada grid 0 sampai 1 dan `T` pada grid temperatur, memakai F1
   makro di data validasi, dirata-ratakan dari 10 simulasi.
4. Uji di data test dengan 20 seed berbeda, laporkan rata-rata dan simpangan.
5. Tulis berkas hasil dan satu modul Python siap pakai.

Berkas yang dihasilkan, semuanya di `outputs/fusion/`:

| Berkas | Isi |
|---|---|
| `fusion_config.json` | model terpilih, aturan fusi, alpha, T per tugas |
| `afaskin_fusion.py` | modul fusi mandiri, bisa diimpor aplikasi atau skrip lain |
| `calibration.csv` | hasil pemilihan bobot di validasi |
| `sensitivity.csv` | perubahan hasil terhadap derau jawaban |
| `fusion_all_models.csv` | perbandingan semua kombinasi model |
| `test_results_{skintype,condition}.csv` | hasil di data test |

Batas yang harus disebut di laporan. Kuesioner di notebook 05 disimulasikan dari
label sebenarnya, sehingga hasilnya optimistis dan **bukan** ukuran performa
aplikasi pada pengguna nyata. Catatan ini sudah tertulis di sel markdown pertama
notebook 05.

## 5. Dua lubang yang belum tertutup

### 5.1 Tidak ada skrip yang menulis `ml_config.json`

`ml_config.json` memuat ambang tampil, `box_conf`, `max_spots_per_condition`,
`T_fusion`, `alpha_tanpa_jawaban`, dan ambang per kelas. Tidak satu pun notebook
atau skrip rutin menghasilkannya. Nilainya dipelihara dengan tangan, dan
penyetelannya dilakukan skrip sekali pakai seperti
`scripts/eksperimen/setel_skintype.py` yang hanya **membaca** konfigurasi lalu
menulis hasil sapuannya ke berkas lain.

Akibatnya salinan konfigurasi untuk keperluan penyerahan sempat memuat ambang
lama tanpa ada yang menangkap. Yang berbeda saat itu 20 kunci, di antaranya
`T_fusion` tipe kulit 0,45 lawan 0,60, `max_spots_per_condition` 8 lawan 24, dan
`box_conf` yang tidak ada sama sekali.

### 5.2 `fusion_config.json` tidak sama dengan yang dipakai aplikasi

| Nilai | Notebook 05 | Aplikasi |
|---|---|---|
| alpha kondisi | 0,3 | 0,25 |
| T kondisi | 1,3637 | 0,92 |
| T_fusion kondisi | tidak ada | 0,35 |
| alpha tipe kulit | 0,25 | 0,25 (sama) |
| T tipe kulit | 1,2568 | 1,2568 (sama) |
| T_fusion tipe kulit | tidak ada | 0,60 |
| alpha tanpa jawaban | tidak ada | 1,0 |

Sebabnya, model kondisi yang dipasang berasal dari pelatihan ulang kepala di
tahap 07 dan 08, dan kalibrasinya disetel ulang lewat skrip. Notebook 05 masih
menghitung untuk model v3. Yang tipe kulit tetap cocok karena modelnya tidak
berubah.

## 6. Rancangan perbaikan

Dua skrip kecil cukup untuk menutup keduanya.

### 6.1 `scripts/pipeline/gabung_konfigurasi.py`

Menghasilkan `app/flutter/afaskin/assets/ml/ml_config.json` dari sumber yang
sudah ada, bukan dari nilai yang diketik ulang.

- Baca `outputs/fusion/fusion_config.json` untuk aturan fusi dan alpha, lalu
  timpa dengan `outputs/condition_v31/kalibrasi_v31.json` untuk model kondisi
  yang benar-benar dipasang.
- Baca ambang per kelas dari berkas hasil sapuan
  (`outputs/condition_v31/hardneg/retrain_appgeom/ambang_birthmark.json`,
  `outputs/condition_v31/hardneg/label_audit/ambang_acne.json`, dan sejenisnya)
  alih-alih menuliskannya langsung.
- Tulis `T_fusion`, `T_fusion_tanpa_jawaban`, dan `alpha_tanpa_jawaban`
  eksplisit, karena tiga nilai ini yang paling sering tertinggal.
- Cetak tabel nilai sebelum dan sesudah, lalu gagal bila ada kunci wajib yang
  kosong.

### 6.2 `scripts/pipeline/uji_konsistensi.py`

Pemeriksaan yang dijalankan sebelum model dirilis.

1. `ml_config.json` memuat semua kunci wajib, tidak ada yang null.
2. Setiap berkas model yang dirujuk `ml_config.json` benar-benar ada di
   `app/flutter/afaskin/assets/ml/`. Saat ini `ResNet50` dan `MobileNetV2` masih
   tercatat di bawah `condition.models` padahal berkasnya sudah tidak ada sejak
   diarsipkan; pemeriksaan ini akan menandainya, dan jalan keluar yang benar
   adalah menghapus dua entri itu dari konfigurasi, bukan mengembalikan berkasnya.
3. `fusion_config.json` cocok dengan `ml_config.json` pada alpha, T, dan
   `T_fusion`.
4. Tidak ada berkas model yang tidak dirujuk, tidak ada `.lama` atau `.bak`.
5. Angka yang dikutip di `README.md` berasal dari
   `outputs/metrik/metrik_model_terpasang.json`.

## 7. Urutan menjalankan ulang dari nol

1. Unduh data mentah dengan skrip di `scripts/eksperimen/`, lalu jalankan tahap
   02 untuk menghasilkan petak dan manifest.
2. Tahap 03 dan 04 melatih dan menyimpan probabilitas validasi dan test.
3. Tahap 05 menghitung late fusion dan menulis `outputs/fusion/`.
4. Tahap 06 membangun rekomendasi dan membekukan skor katalog.
5. Tahap 07 dan 08 melatih ulang kepala dan mengekspor `.tflite`.
6. Jalankan `gabung_konfigurasi.py` untuk memperbarui `ml_config.json`.
7. Jalankan `uji_konsistensi.py` sebelum model dirilis.

Langkah 6 dan 7 belum ada. Selama itu belum ditutup, setiap perubahan model
wajib disertai pemeriksaan manual terhadap `ml_config.json` dan sha256 model.

## 8. Struktur repo

```
src/                 skrip yang dipanggil notebook dan bisa dijalankan ulang
notebooks/           01-08, urutan tahap pelatihan
scripts/pipeline/    (rencana) penggabung konfigurasi dan pemeriksa konsistensi
scripts/eksperimen/  peralatan diagnosis; lihat README di folder itu
outputs/             artefak hasil, sebagian diabaikan git karena besar
processed/           petak hasil preprocessing, diabaikan git
data/                data turunan kecil, diabaikan git
app/                 aplikasi Flutter, repo terpisah, diabaikan git di sini
```

Skrip di `scripts/eksperimen/` bukan bagian pipeline. Sebagian besar adalah
peralatan diagnosis sekali pakai yang menunjuk berkas yang sudah dihapus, dan
sengaja tidak lagi disertakan di repo. Yang tersisa hanya yang masih dipakai dan
yang menjadi bukti angka di laporan; daftarnya ada di
`scripts/eksperimen/README.md`.
