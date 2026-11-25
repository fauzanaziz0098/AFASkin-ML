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

Pengukuran lanjutan dengan **model yang benar-benar terdeploy** memberi hasil
yang berlawanan dengan tabel di atas, dan itu harus disebut:

45 wajah berjerawat dibandingkan 45 wajah yang hanya punya kotak spot/mole
(yaitu wajah **bertanda hitam atau tahi lalat**, bukan kulit bersih):

| Aturan | Tangkap | Palsu |
|---|---:|---:|
| sekarang: mean ≥ 0,12 AND top4 ≥ 0,34 | 8,9% | 15,6% |
| top4 ≥ 0,30 saja | 60,0% | 57,8% |
| top4 ≥ 0,34 saja (yang dipakai) | 51,1% | 55,6% |

Bukti top-4 median pada kelompok itu 0,341 untuk wajah berjerawat dan **0,374**
untuk wajah bertanda — kelompok bertanda justru lebih tinggi. Artinya pada foto
selfie, model ini **tidak bisa membedakan jerawat dari bekas hitam dan tahi
lalat**; tidak ada ambang yang memisahkan keduanya.

Konsekuensi yang jujur: pencabutan syarat rata-rata membuat aplikasi lebih peka
terhadap jerawat — itu yang diminta, dan terbukti pada empat foto dahi — tetapi
pada wajah yang bertanda hitam atau bertahi lalat, jerawat juga akan lebih
sering muncul padahal tidak ada.

Catatan kelemahan pengukuran ini: kelompok pembandingnya bukan kulit bersih,
melainkan wajah bertanda, jadi angka "palsu" di atas bukan angka kesalahan pada
kulit murni. Angka untuk kulit bersih sesungguhnya ada di tabel sebelumnya
(0 dari 86 wajah bersih ditahan syarat rata-rata), tetapi itu dihitung dengan
head yang berbeda dari model terdeploy.

Yang bisa disimpulkan dengan aman: perbaikan ini menukar "jerawat tidak muncul"
menjadi "jerawat muncul lebih sering, termasuk pada wajah bertanda". Selisih itu
tidak bisa ditutup dengan ambang, karena bukti kedua kelompok berimpit. Yang bisa
menutupnya adalah model yang lebih baik pada kelas bekas hitam, dan itu kembali
ke kekurangan data latih yang sudah tercatat.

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
