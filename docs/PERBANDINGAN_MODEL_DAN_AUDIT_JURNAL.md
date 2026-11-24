# Perbandingan model dan kesesuaian jurnal

24 November 2026. Seluruh angka diambil dari artefak evaluasi di repo, bukan perkiraan.

## 1. Tabel perbandingan model

Panduan TEK1302 mensyaratkan minimal tiga algoritma dibandingkan pada tiap tugas, dengan
metrik yang sesuai jenis masalah. AFASkin memenuhi itu di tiga tempat: klasifikasi kondisi
kulit, klasifikasi tipe kulit, dan rekomendasi produk.

### 1.1. Klasifikasi kondisi kulit, 3 arsitektur

Sumber: `outputs/condition_v3/comparison_test.csv`, split uji n=8.777 petak, pemetaan label
asli sebelum audit.

| Model        |    Akurasi |   F1 makro |    ROC-AUC |  Parameter | Latensi 1 gambar |
| ------------ | ---------: | ---------: | ---------: | ---------: | ---------------: |
| MobileNetV2  |     0,5940 |     0,6033 |     0,9173 |  2,27 juta |           189 ms |
| **ResNet50** | **0,6746** | **0,6824** | **0,9403** | 23,61 juta |           347 ms |
| Custom CNN   |     0,4258 |     0,4122 |     0,8449 |  1,18 juta |           142 ms |

ResNet50 unggul 8,1 poin akurasi atas MobileNetV2 dan 24,9 poin atas Custom CNN.
Custom CNN terburuk meski paling cepat, sesuai dugaannya: tanpa bobot pralatih, 3.421
gambar latih tidak cukup untuk mempelajari tekstur lesi.

### 1.2. Klasifikasi kondisi kulit, model yang benar-benar dipakai

Sumber: `outputs/condition_v31/hardneg/ft_repaired/metrik_relabel.json`, split uji n=23.282
petak, label hasil audit kontras. Angka ini tidak sebanding langsung dengan tabel 1.1
karena label dan jumlah ujinya berbeda.

| Model                         |    Akurasi |   Macro-F1 |  F1 Scars | F1 Acne | F1 Clear |
| ----------------------------- | ---------: | ---------: | --------: | ------: | -------: |
| v3.1 (label lama)             |     0,7253 |     0,6344 |     0,175 |   0,516 |    0,838 |
| **Latih ulang (label audit)** | **0,8316** | **0,6903** | **0,610** |   0,599 |    0,929 |

Perubahan terbesar ada pada Scars: F1 0,175 menjadi 0,610. Model lama menandai Scars ke
mana-mana, presisinya hanya 0,101. Penyebabnya 89 persen label Scars berasal dari kotak
`spot` yang isinya pigmen, bukan bekas atrofik.

### 1.3. Klasifikasi tipe kulit, 3 arsitektur

Sumber: `outputs/skintype_v2/comparison_test.csv`, split uji n=133 wajah, 3 kelas.

| Model        |    Akurasi |   F1 makro |    ROC-AUC |  Parameter |
| ------------ | ---------: | ---------: | ---------: | ---------: |
| MobileNetV2  |     0,3985 |     0,3919 |     0,6215 |  2,26 juta |
| **ResNet50** | **0,4887** | **0,4745** | **0,6807** | 23,59 juta |
| Custom CNN   |     0,4887 |     0,2932 |     0,5722 |  1,18 juta |

Menarik: Custom CNN menyamai ResNet50 pada akurasi tetapi jauh lebih rendah pada F1 makro
(0,2932 lawan 0,4745). Artinya Custom CNN hanya menebak kelas mayoritas, sedangkan
ResNet50 menyebar lebih baik ke ketiga kelas. Ini contoh persis untuk catatan panduan
bahwa akurasi tertinggi belum tentu model terbaik.

### 1.4. Late fusion, model terdeploy

Sumber: `outputs/fusion/test_deployed.csv`.

| Tugas             | Metode         |    Akurasi |   F1 makro |
| ----------------- | -------------- | ---------: | ---------: |
| Tipe kulit        | CNN saja       |     0,4887 |     0,4745 |
| Tipe kulit        | Kuesioner saja |     0,8105 |     0,7933 |
| **Tipe kulit**    | **Fusion**     | **0,8316** | **0,8118** |
| Kondisi kulit     | CNN saja       |     0,6746 |     0,6824 |
| Kondisi kulit     | Kuesioner saja |     0,3307 |     0,2170 |
| **Kondisi kulit** | **Fusion**     | **0,7609** | **0,7740** |

Pola ini penting untuk pembahasan: pada tipe kulit kuesioner lebih kuat daripada citra
(0,81 lawan 0,49), sedangkan pada kondisi kulit kebalikannya (0,33 lawan 0,67). Fusion
menang di keduanya, jadi keputusan memakai dua sumber informasi terbukti benar secara
terukur.

### 1.5. Modul rekomendasi, 4 algoritma

Sumber: `outputs/recommender_local/recommender_info.json`. Model terbaik per komponen,
bukan satu model tunggal.

| Komponen             | Algoritma terbaik | Metrik          |
| -------------------- | ----------------- | --------------- |
| Kecocokan keluhan    | Random Forest     | P@10 0,63       |
| Kecocokan tipe kulit | Linear SVM        | NDCG@10 0,684   |
| Keamanan bahan       | aturan            | pelanggaran 0,0 |

Coverage katalog 0,358, artinya rekomendasi menyentuh 35,8 persen dari 1.167 produk.

## 2. Status saat ini

| Komponen            | Status                   | Bukti                                                                |
| ------------------- | ------------------------ | -------------------------------------------------------------------- |
| Model kondisi kulit | Selesai, terdeploy       | `condition_resnet50_repaired.tflite`, 49,4 MB float16, paritas 0,003 |
| Model tipe kulit    | Selesai, terdeploy       | `skin_type.tflite`, 23,9 MB                                          |
| Deteksi wajah       | Selesai, dengan fallback | Face Mesh + Face Detector, crop potret 3:4                           |
| Late fusion         | Selesai                  | α 0,25 tipe kulit, 0,30 kondisi                                      |
| Kalibrasi keyakinan | Selesai                  | ECE 0,021, Brier 0,050                                               |
| Rekomendasi         | Selesai                  | 63 aturan, 824 produk di aplikasi                                    |
| Aplikasi Flutter    | Berjalan di perangkat    | APK 289,9 MB, 187 tes lulus                                          |
| Notebook            | 01–08 aktif, 3 di arsip  | lihat bagian 4                                                       |

Yang belum selesai: keluaran Scars dan Acne pada foto pengguna masih konservatif. Gate
tampil menahan keduanya karena bukti patch tipis. Cakupan patch sudah diperlebar
(pipi 0,76 → 0,90) tetapi Acne tetap tidak muncul pada tiga wajah uji, jadi masalahnya
bukan cakupan saja.

## 3. Audit kesesuaian jurnal

File: `docs/Jurnal AFASkin.docx`. Dibandingkan butir per butir dengan artefak.

### 3.1. Yang sudah sesuai

| Klaim jurnal                               | Nilai di repo                | Status |
| ------------------------------------------ | ---------------------------- | ------ |
| 3.687 citra tipe kulit, 885 grup identitas | 3.687 / 885                  | sesuai |
| 9.462 citra close-up                       | 9.462 (acne9)                | sesuai |
| 3.239 citra selfie                         | 3.239 (acnenew)              | sesuai |
| 122.150 anotasi bounding box               | 122.150 (acne9)              | sesuai |
| 63 aturan bahan aktif                      | 63 kunci di `ml_config.json` | sesuai |
| Tipe kulit ResNet50 0,4887                 | 0,4887                       | sesuai |
| Tipe kulit MobileNetV2 0,3985              | 0,3985                       | sesuai |
| Tipe kulit Custom CNN 0,4887               | 0,4887                       | sesuai |
| Median split per kelompok identitas        | `group` di manifest          | sesuai |

### 3.2. Yang berbeda dan perlu diperbaiki

**Akurasi kondisi kulit salah sumber.** Jurnal menulis ResNet50 0,7050, MobileNetV2 0,6409,
Custom CNN 0,5873. Angka sebenarnya pada `comparison_test.csv` adalah **0,6746, 0,5940, dan
0,4258**. Angka 0,7050 yang tertulis ternyata akurasi subset selfie dari run lain
(`outputs/arsip/classifier_upgrade/condition.json`, `test_by_source/selfie`, n=2.180),
bukan akurasi keseluruhan. Selisihnya besar: 0,7050 lawan 0,6746.

**Model yang dipakai tidak disebut.** Jurnal menyajikan tiga arsitektur tetapi tidak
menyebut bahwa model terdeploy adalah hasil latih ulang pada label yang diaudit, dengan
macro-F1 0,6903 dan akurasi 0,8316. Padahal angka inilah yang dilihat pengguna.

**Hasil fusion tidak dilaporkan.** Bagian Hasil hanya memuat akurasi CNN per arsitektur.
Padahal kontribusi utama penelitian ini justru fusion-nya: tipe kulit 0,4887 → 0,8316 dan
kondisi 0,6746 → 0,7609.

**Jumlah produk.** Jurnal menulis 1.167 produk lokal. Itu benar untuk katalog hasil
scraping (`products.csv`), tetapi aplikasi hanya memuat 824 produk setelah penyaringan.
Perlu dibedakan agar tidak dianggap tidak konsisten.

**Temuan audit label belum ada.** Jurnal tidak menyebut bahwa dua pertiga kotak anotasi
tidak punya jejak di piksel dan 89 persen label Scars berasal dari kotak pigmen. Ini
temuan metodologis yang justru memperkuat bagian Pembahasan, dan menjadi alasan mengapa
model dilath ulang.

**Kalibrasi belum dilaporkan.** Jurnal menyebut ECE "disiapkan", padahal sudah diukur:
ECE 0,021 dan Brier 0,050 setelah kalibrasi, dari sebelumnya 0,107 dan 0,110.

### 3.3. Kesimpulan audit

Jurnal **belum sesuai** dengan status saat ini. Bagian Metode masih akurat, tetapi bagian
Hasil memuat angka yang salah sumber untuk klasifikasi kondisi kulit, dan tidak memuat
model terdeploy, hasil fusion, kalibrasi, maupun temuan audit label. Perlu diperbarui
sebelum dikumpulkan.

## 4. Notebook

| Berkas                         | Status                | Alasan                                                                   |
| ------------------------------ | --------------------- | ------------------------------------------------------------------------ |
| `01_eda` … `07_pipeline_lokal` | aktif                 | jalur wajib                                                              |
| `08_finetune_backbone`         | aktif                 | jalur fine-tune Colab                                                    |
| `09_finetune_lokal`            | **dipindah ke arsip** | hasilnya tercemar bug penamaan petak, sudah digantikan run `ft_repaired` |
| `04_kaggle`, `04b_lengkapi_v3` | arsip                 | varian Kaggle dan utilitas pemulihan, sudah ada di arsip                 |

`notebooks/` sekarang berisi 01–08, sedangkan `notebooks/arsip/` berisi 04_kaggle,
04b_lengkapi_v3, dan 09_finetune_lokal.
