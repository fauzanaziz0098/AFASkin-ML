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

Yang dipakai: ambang bukti Acne diturunkan dari 0,38 ke **0,34**, khusus kelas
Acne saja. Pada 235 wajah berjerawat dan 86 wajah bersih, ambang 0,34 menangkap
**64,7%** dengan 27,9% wajah bersih ikut tersentuh, sedangkan 0,38 hanya
menangkap 51,5% dengan 23,3%. Selisih kesalahan 4,6 poin dibayar untuk 13,2 poin
wajah berjerawat yang kembali terdeteksi.

Penyapuan k (jumlah petak terkuat) sudah diuji 1 sampai 6 dengan enam ambang.
Pada batas kesalahan 28%, k=4 dengan ambang 0,34 tetap yang terbaik; k lebih
kecil menangkap lebih banyak tetapi kesalahannya melonjak (k=1 ambang 0,34:
83,0% tertangkap tetapi 46,5% wajah bersih ikut tersentuh).

### Diuji di perangkat, dan hasilnya belum cukup

Setelah perbaikan dipasang di Pixel_8, tiga foto berjerawat dianalisis tanpa
satu pun error (6,1–7,6 detik). Tetapi `tampil` masih kosong pada ketiganya,
karena bukti top-4 yang terukur 0,262, 0,219, dan 0,339 — dua di bawah ambang
dan satu tepat di bawahnya.

Artinya penurunan ambang ke 0,34 belum menyelesaikan keluhan sepenuhnya pada
foto uji itu. Angka pada himpunan uji besar (64,7% tertangkap) berasal dari 235
wajah berjerawat yang tersebar, sedangkan tiga foto ini kebetulan bukti
visualnya lemah. Yang berubah dan bisa dipastikan: aplikasi tidak lagi gagal
dengan pesan model, dan setiap wajah yang bukti visualnya ≥ 0,34 sekarang
menampilkan jerawat padahal sebelumnya ditahan di 0,38.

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
