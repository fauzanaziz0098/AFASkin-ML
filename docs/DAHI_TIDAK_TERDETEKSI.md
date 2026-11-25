# Lesi di dahi tidak terdeteksi: dua bug yang ditemukan

Keluhan: pada analisis terakhir ada jerawat atau bekas jerawat di dahi, tetapi
tidak terdeteksi. Setelah ditelusuri, ada **dua bug terpisah** dan keduanya
menjelaskan gejalanya. Yang kedua bahkan lebih besar dari keluhannya.

## Bug 1: setiap analisis dengan dua lesi atau lebih gagal total

`gabungBertumpuk` menggabungkan kotak lesi yang bertumpuk. Di akhir fungsi,
kotak hasil gabungan disusun dengan:

```dart
'view': awal['view']!,     // kunci yang dibaca
```

Padahal spot ditulis dengan kunci **`view_index`** (diperbaiki pada pekerjaan
sebelumnya, ketika lesi foto samping tertukar). Akibatnya `awal['view']`
selalu null, dan `!` melempar:

```
Null check operator used on a null value
#0 gabungBertumpuk (analysis_repository_local.dart:463)
#1 AnalysisRepositoryLocal.analyze
```

Fungsi itu hanya berjalan bila ada **dua lesi atau lebih** (`if (spots.length
< 2) return spots;`). Artinya:

- wajah tanpa lesi → analisis "berhasil", tidak ada yang tampil
- wajah dengan satu lesi → analisis berhasil
- wajah dengan dua lesi atau lebih → **analisis gagal total** dengan pesan
  "kesalahan saat menjalankan model"

Itu sebab keluhan sebelum ini terasa seperti "kadang gagal, kadang tidak".
Bug ini tidak pernah tertangkap tes karena tidak ada tes yang memanggil
`gabungBertumpuk` dengan lebih dari satu lesi.

Bukti dari perangkat, sebelum perbaikan:

```
Local analysis error: Null check operator used on a null value
#0 gabungBertumpuk (analysis_repository_local.dart:463)
```

Keempat foto uji gagal dengan pesan yang sama.

**Perbaikan.** Kunci dibaca sebagai `view_index`, dan seluruh pembacaan angka di
fungsi itu kini memakai nilai cadangan (`angka(m, 'x')`) sehingga satu kunci
yang hilang tidak lagi menggagalkan seluruh analisis.

## Bug 2: syarat rata-rata seluruh petak menahan lesi terlokalisasi

Setelah bug 1 diperbaiki, lesi muncul di mana-mana **kecuali dahi**. Penyebabnya
aturan tampil:

```dart
if (c.value >= minP && visualOk(c.key))   // minP = 0,12
```

`c.value` adalah rata-rata **seluruh** petak (`aggregation: mean`), sedangkan
`visualOk` memakai rata-rata 4 petak terkuat. Dahi hanya mendapat 2–12 petak
dari sekitar 100, sementara pipi 24–59, sehingga satu lesi kuat di dahi
tenggelam oleh puluhan petak kulit bersih.

Diukur pada wajah berlesi di bagian atas:

| Wajah | Bukti top-4 | Rata-rata | Lolos aturan lama |
|---|---:|---:|---|
| `-77-_jpg` | **0,778** | 0,056 | tidak |
| `00016_png` | **0,504** | 0,089 | tidak |
| `00354_png` | **0,476** | 0,107 | tidak |
| `01064-2-_png` | **0,650** | 0,105 | tidak |
| `00763_png` | 0,677 | 0,390 | ya |

Pada 25 wajah berlesi di bagian atas: aturan lama meloloskan **4**, tanpa syarat
rata-rata meloloskan **15**. **11 wajah hilang semata karena syarat itu**,
termasuk wajah dengan bukti 0,778.

Pertanyaan berikutnya wajar: apakah syarat itu melindungi wajah bersih? Diukur
pada 235 wajah berjerawat dan 86 wajah bersih (split uji, label kotak asli):

| | Lolos bukti visual | Ditahan syarat rata-rata |
|---|---:|---:|
| Wajah berjerawat | 152 (64,7%) | **6** |
| Wajah bersih | 24 (27,9%) | **0** |

Syarat itu menahan 6 wajah berjerawat dan **tidak satu pun** wajah bersih. Ia
tidak pernah melindungi apa pun, karena wajah bersih yang lolos bukti visual
sudah lolos rata-rata juga.

**Perbaikan.** Gerbang untuk kondisi lesi kini hanya bukti visual, lewat
`layakTampil()` di `lib/ml/fusion.dart`. Ambang per kelas tetap berlaku
(Acne 0,34; Scars 0,16; lainnya 0,38).

## Bug 3: lesi foto depan dan samping bisa menyatu

Ditemukan oleh tes yang saya tulis untuk bug 1. Penggabungan hanya melihat
jarak, tanpa memeriksa foto asalnya, sehingga lesi foto depan dan foto samping
yang kebetulan berkoordinat dekat digabung menjadi satu dan salah satunya
digambar di foto yang salah. Sekarang hanya lesi dari `view_index` yang sama
yang boleh menyatu.

## Peringatan yang harus dibaca sebelum menganggap ini selesai

> **Koreksi.** Angka pada versi pertama bagian ini tidak sahih dan sudah diganti.
> Pengukurannya memakai urutan kelas acnenew yang keliru
> (`acne, pimple, scar, spot, mole1, mole2`), padahal urutan sebenarnya menurut
> `data.yaml` adalah `acne, mole1, mole2, pimple, scar, spot`. Kelompok yang saya
> sebut "wajah bersih" karena itu sebenarnya berisi wajah dengan `spot + pimple`,
> yaitu wajah berjerawat. Angka di bawah adalah pengukuran ulang dengan urutan
> yang benar, dikonfirmasi lewat `scripts/eksperimen/cek_urutan_kelas.py`.

Pengukuran ulang dengan model terdeploy, 22 wajah per kelompok, urutan kelas
sudah benar:

| Kelompok | Bukti Acne top-4 median | Tampil jerawat (ambang 0,34) |
|---|---:|---:|
| Jerawat aktif | **0,408** | **72,7%** |
| Bekas saja | 0,288 | 40,9% |
| Bersih (tahi lalat saja) | 0,364 | **59,1%** |

Urutannya sekarang benar: jerawat tertinggi. Tetapi dua hal tetap buruk:

1. Wajah bersih (0,364) masih **lebih tinggi** dari wajah berbekas (0,288).
   Model memberi bukti jerawat lebih kuat pada kulit bertahi lalat daripada pada
   kulit berbekas.
2. Ambang 0,34 membuat jerawat tampil pada **59,1% wajah bertahi lalat**.

Dengan kata lain, model ini tidak membedakan jerawat dari kulit normal. Bukti
pada wajah berjerawat 0,408 dan pada kulit bertahi lalat 0,364 hanya terpaut
0,044. Tidak ada ambang yang bisa memisahkan angka sedekat itu: menurunkannya
menambah sensitivitas, menaikkannya mengembalikan keluhan "jerawat tidak
terdeteksi".

## Pemetaan label: bukan masalahnya

Sempat saya duga `CLASS_MAP` yang menggabungkan `spot` (bekas hitam) dan `scar`
(bopeng) ke kelas Scars adalah akar kekacauan. Tiga pemetaan diuji pada 57.281
petak domain aplikasi:

| Pemetaan | macro-F1 | Scars F1 | Bekas hitam dikenali |
|---|---:|---:|---:|
| **sekarang** (spot+scar ke Scars) | **0,180** | **0,294** | **36,8%** |
| spot ke Clear | 0,154 | 0,085 | 8,8% |
| scar ke Clear | 0,173 | 0,270 | 33,9% |

Pemetaan yang sekarang justru yang terbaik. Memisahkan bekas hitam memperburuk
segalanya, karena label UI aplikasi untuk `scars` memang **"bekas jerawat"**
dengan penjelasan "noda gelap **atau** tekstur tidak rata" — jadi mencakup dua
hal itu memang disengaja, bukan salah tulis.

**Kesimpulan: `CLASS_MAP` tidak diubah.** Perbaikan tidak ada di pemetaan label,
dan tidak ada di ambang. Yang kurang adalah model yang bisa membedakan lesi dari
kulit normal, dan itu kembali ke kekurangan data latih berlabel lesi di foto
wajah penuh.

## Hasil di perangkat

Empat foto berlesi di dahi yang sebelumnya **semuanya gagal**, sekarang:

| Foto | Waktu | Bukti top-4 Acne | Kondisi tampil |
|---|---:|---:|---|
| `dahi_1` | 7,6 s | 0,665 | Acne |
| `dahi_2` | 6,0 s | 0,616 | Acne |
| `dahi_3` | 5,6 s | 0,548 | Birthmark, Acne |
| `dahi_4` | 6,6 s | 0,591 | Acne, Birthmark |

Tangkapan layar hasil analisis menunjukkan **5 kotak jerawat, dua di antaranya
di dahi**, plus 4 tanda lahir.

## Tes yang ditambahkan

- `test/features/results/gabung_bertumpuk_test.dart` — 7 tes: dua lesi
  berdekatan, banyak lesi satu area, lesi jauh terpisah, foto depan vs samping
  tidak bercampur, kunci hilang tidak menggagalkan, satu lesi dikembalikan apa
  adanya, kotak tidak melebar melebihi 0,45.
- `test/ml/gerbang_lesi_test.dart` — 6 tes: bukti kuat dengan rata-rata rendah
  tetap tampil, rata-rata tinggi tidak menolong bila bukti lemah, ambang nol
  tidak menampilkan, ambang per kelas, dan `topKMean` mengambil petak terkuat.

Total tes fitur: **117 lulus**.
