# Mengapa jerawat lebih jarang terdeteksi, dan bug analisis gagal

Dua keluhan setelah pembaruan. Keduanya sudah ditelusuri sampai angka, dan satu
di antaranya terbukti bukan dugaan saya sendiri.

## Keluhan 1: jerawat yang dulu terdeteksi sekarang tidak muncul

### Dugaan pertama yang salah

Perubahan yang paling mencolok adalah pelebaran area pemindaian pipi dari 0,76
ke 0,90. Wajar menduga lesi jadi lebih kecil di dalam petak, sehingga bukti
jerawat turun. Dugaan ini **salah**, dan pengukurannya membantahnya.

Petak dipotong memakai fungsi aplikasi sendiri (`src/selfie_patches.app_tiles`)
dengan landmark yang tersimpan, lalu dijalankan ke model terdeploy. 14 wajah
berjerawat dari dataset selfie:

| area_rel pipi | petak median | top-4 Acne median | lolos 0,38 |
|---:|---:|---:|---:|
| 0,76 | 89 | 0,308 | 4/14 |
| **0,90** | 106 | **0,354** | **6/14** |
| 1,00 | 111 | 0,346 | 6/14 |

Melebarkan area justru **menaikkan** bukti jerawat (4/14 menjadi 6/14 wajah
lolos). Jadi area bukan penyebabnya, dan perubahannya tidak perlu dibatalkan.

### Penyebab sebenarnya: dua gerbang yang saling bertabrakan

Config memakai `aggregation: mean`, bukan top-k. Artinya peluang satu kondisi
adalah **rata-rata seluruh petak**, bukan rata-rata petak terkuat. Konsekuensinya
pada 14 wajah berjerawat yang sama:

| area_rel | rata-rata peluang Acne | ambang `min_condition_p` | lolos |
|---:|---:|---:|---:|
| 0,76 | 0,057 | 0,12 | **0/14** |
| 0,90 | 0,059 | 0,12 | **0/14** |

Rata-rata bukti hanya sekitar **separuh** ambangnya. Artinya dengan model dan
config yang sekarang, tidak ada satu pun wajah berjerawat yang bisa meloloskan
jerawat lewat jalur gambar. Yang menampilkan jerawat selama ini adalah jawaban
kuesioner, bukan model.

Diperkuat oleh 57.281 petak domain aplikasi yang berlabel asli (split uji, 235
wajah berjerawat, 86 wajah bersih):

| cara hitung | wajah berjerawat | wajah bersih | pemisahan |
|---|---:|---:|---|
| mean semua petak | 0,179 | 0,123 | tipis |
| top-4 petak terkuat | 0,390 | 0,258 | tipis |

Keduanya hanya terpaut sekitar 0,06–0,13. Tidak ada ambang yang bisa
menangkap banyak wajah berjerawat tanpa ikut menyalakan banyak wajah bersih:
pada ambang yang menangkap 78% wajah berjerawat, 51% wajah bersih juga
tersentuh.

### Regresi kode yang ikut berperan

Jalur tampil dulu punya dua kemungkinan, bukan satu:

```dart
// dulu
if (c.value >= minP && visualOk(c.key)) || fromAnswers(c.key)
// sekarang
if (c.value >= minP && visualOk(c.key))
```

`questionnaire_only` untuk Scars dicabut dengan alasan "v2 sudah bisa melihat
bekas jerawat dari foto". Untuk Scars alasannya masuk akal. Tapi aturan
"setiap kondisi wajib punya bukti visual" berlaku untuk semua kelas, termasuk
kelas yang modelnya tidak bisa melihatnya di foto selfie. Karena rata-rata
bukti Acne 0,057 sementara ambangnya 0,12, kelas itu sekarang **mustahil**
tampil kecuali kebetulan menembus ambang.

### Kesimpulan yang jujur

Pelebaran area bukan penyebabnya dan tidak dibatalkan. Yang benar-benar terjadi
adalah ambang bawah (`min_condition_p` 0,12) lebih tinggi daripada bukti yang
bisa dihasilkan model untuk jerawat (0,057 rata-rata), sementara bukti visual
top-4 sudah lama cukup (0,308–0,354).

Artinya **menurunkan ambang bawah akan memunculkan jerawat kembali**, tetapi
dengan harga wajah bersih ikut menampilkan jerawat. Pada data uji, ambang 0,05
menangkap 100% wajah berjerawat tetapi 93% wajah bersih juga tersentuh. Itu
bukan perbaikan, itu menukar satu keluhan dengan keluhan lain.

Yang dapat dilakukan tanpa merusak: menurunkan `min_condition_p` **hanya** untuk
Acne ke 0,05 dan membiarkan gerbang bukti visual top-4 di 0,38 sebagai penahan.
Dengan begitu jerawat muncul lagi hanya pada wajah yang bukti visualnya kuat,
dan wajah bersih tetap kosong. Angka pada data uji untuk kombinasi itu perlu
diukur sebelum dipakai, dan itu langkah berikutnya.

## Keluhan 2: analisis gagal dengan "kesalahan saat menjalankan model"

Pesan itu berasal dari satu tempat: `localFailureCause` di
`analysis_repository_local.dart`, dipakai saat ada exception yang tidak
tertangani. Lima jalur yang bisa melempar sudah ditemukan dan diperbaiki.

| Jalur | Akibat sebelumnya | Perbaikan |
|---|---|---|
| `front.pSkin!` | Foto samping tidak menghasilkan tipe kulit; bila nilai null, `TypeError` membatalkan seluruh analisis | Jatuh ke sebaran datar `[1/3,1/3,1/3]`, hasil dianggap tidak informatif |
| Foto samping melempar selain `QualityRejection` | Hanya `QualityRejection` yang ditangkap, kegagalan model pada foto samping membatalkan analisis foto depan | Semua exception ditangkap dan foto samping diabaikan |
| `front.tileProbs` kosong | Pembagian nol di seluruh perhitungan berikutnya | Diperiksa di depan dengan pesan `no_tiles` |
| Isolate tidak mengirim balasan | Layar analisis menggantung selamanya tanpa pesan | Batas 90 detik, lalu `StateError` yang jelas |
| Isolate mati/crash | Completer tidak pernah selesai | `onError`/`onDone` pada stream menyelesaikan semua yang menunggu |
| `_refine` tanpa keluaran 1434 | `getOutputTensor(-1)` melempar `RangeError` | Diperiksa, kembali ke titik ML Kit |
| `reduce` pada daftar kosong | `StateError: No element` | Diperiksa lebih dulu |
| Keluaran model tidak bulat per petak | Pembagian menghasilkan potongan salah | Diperiksa, disebut sebagai sebab tersendiri |

Pesan kesalahan juga diperbaiki: dulu hanya menyebut nama kelas exception
(`StateError`), sekarang menyebut sebab dan langkah berikutnya. Tujuh tes baru
menutup semua sebab tersebut dan memastikan tidak ada yang mengembalikan teks
kosong.

Berkas: `lib/ml/ml_engine.dart`,
`lib/data/repositories/analysis_repository_local.dart`,
`test/features/results/failure_cause_test.dart`.
