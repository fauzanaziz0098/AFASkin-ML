# Agar Model Mengenali Semua Kelas: Hasil Pengukuran

## Ringkasan

Saya mencoba memperbaiki agar model mengenali kesepuluh kelas tanpa menambah kelas
baru. Hasilnya **sebagian berhasil dan sebagian gagal**, dan yang gagal itu
informatif. Dokumen ini mencatat semuanya apa adanya, termasuk hipotesis saya yang
salah.

| Pertanyaan | Jawaban terukur |
|---|---|
| Perlu kelas baru? | Tidak, dan tidak ditambahkan |
| Model sanggup membedakan 9 kelas lesi? | Ya, tetapi **hanya** pada bingkai close-up |
| Bisa diakali dengan crop di sekitar lesi di foto selfie? | **Tidak**, sudah diuji dan gagal |
| Bisa diakali dengan dua jendela per petak? | **Tidak**, sudah diuji dan gagal |
| Apa yang kurang? | Data latih lesi di domain selfie |

## 1. Keenam kelas tidak punya data latih di domain aplikasi

| Kelas | Petak selfie | Crop close-up | % selfie |
|---|---:|---:|---:|
| Clear | 44.970 | 12.084 | 78,8 |
| Scars | 6.466 | 6.200 | 51,1 |
| Birthmark | 1.482 | 4.442 | 25,0 |
| Acne | 4.363 | 15.230 | 22,3 |
| Blackhead | 0 | 6.995 | 0 |
| Cysts | 0 | 3.410 | 0 |
| Milium | 0 | 3.839 | 0 |
| Papular | 0 | 8.294 | 0 |
| Purulent | 0 | 6.994 | 0 |
| Whitehead | 0 | 5.030 | 0 |

Enam kelas terakhir hanya ada sebagai potongan close-up.

## 2. Skala lesi bukan penyebab — hipotesis pertama saya gugur

Saya duga model belum pernah melihat lesi sekecil di petak aplikasi. Saya ukur
porsi sisi lesi terhadap sisi petak, memakai petak selfie sungguhan:

| Ukuran | Nilai |
|---|---|
| Median porsi lesi di petak aplikasi | 0,260 |
| Porsi di patch latih (margin 2,2) | 0,314 |
| Margin setara | 2,85 |

Selisihnya hanya 5 poin persen. Hipotesis skala **gugur**.

## 3. Di domain close-up, model memang bisa membedakan semua kelas

Patch dari acne9 split test, geometri latih, 100 sampai 150 patch per kelas, tanpa
melatih ulang apa pun:

| Kelas | Benar |
|---|---:|
| Birthmark | 98,0% |
| Milium | 77,3% |
| Acne | 76,0% |
| Blackhead | 72,7% |
| Purulent | 55,3% |
| Cysts | 51,0% |
| Papular | 47,3% |
| Whitehead | 46,7% |
| Scars | 42,1% |

Akurasi 0,640, F1 makro 0,580. Kesalahannya pun masuk akal secara medis: Papular
tertukar Purulent, Cysts tertukar Purulent, Whitehead tertukar Acne. Itu pasangan
yang memang mirip.

## 4. Tetapi di domain selfie, model gagal walaupun lesinya dipotong pas

Ini uji yang paling menentukan. Saya potong gambar **tepat di sekitar lesi** memakai
anotasi asli, jadi tidak ada kesalahan penempatan sama sekali. Ini batas atas, bukan
hasil produksi. Hasilnya pada 120 sampel per kelas dari foto selfie acnenew:

| Kelas | Benar | Tebakan terbanyak |
|---|---:|---|
| Birthmark | 87,5% | Birthmark 105 |
| Clear | 47,5% | Clear 57 |
| Acne | 37,5% | **Clear 57**, Acne 45 |
| Scars | 2,5% | **Clear 66**, Acne 26 |

Akurasi 0,438, F1 makro 0,303.

Artinya: walaupun lesinya dipotong dengan tepat, pada foto selfie model menjawab
"kulit bersih" untuk 57 dari 120 jerawat dan 66 dari 120 bekas jerawat. Jadi
masalahnya **bukan penempatan potongan**, melainkan modelnya memang belum mengenal
lesi pada foto selfie.

Ini juga membatalkan pembacaan saya atas bagian 3. Angka bagus di sana berasal dari
domain close-up, yaitu domain asal datanya. Itu hafalan sumber, bukan kemampuan
yang berpindah.

## 5. Dua hipotesis yang saya uji dan gagal

**Dua jendela per petak.** Gagasan: nilai petak lebar untuk konteks, dan crop tengah
ketat untuk detail, lalu gabungkan. Diukur pada 15.194 petak selfie uji:

| Konfigurasi | Akurasi | F1 makro | Acne | Birthmark | Scars |
|---|---:|---:|---:|---:|---:|
| Petak lebar saja | 0,884 | 0,130 | 36,5% | 74,2% | 1,3% |
| Crop ketat saja | 0,920 | 0,124 | 10,9% | 10,2% | 0,0% |
| Gabungan bobot 0,3 | 0,934 | 0,157 | 33,9% | 45,3% | 0,0% |
| Gabungan bobot 0,5 | 0,944 | 0,151 | 26,0% | 27,3% | 0,0% |

Akurasi naik, tetapi karena Clear makin sering ditebak, bukan karena kelas lesi
membaik. Acne dan Birthmark justru turun, dan Scars tetap nol. **Gagal.**

**Crop oracle.** Gagasan: kalau penempatan potongan adalah masalahnya, potong tepat
di lesi akan menyelesaikannya. Hasil di bagian 4: Acne 37,5%, Scars 2,5%.
**Gagal.**

## 6. Yang gagal karena cara saya menguji, bukan karena idenya

Satu hal perlu dicatat jujur. Uji dua jendela yang pertama gagal total karena saya
membaca folder `ft_tiles2/img` yang menurut catatan proyek memang tercemar oleh
penamaan berbenturan antar-split. Fiturnya jadi sampah dan hasilnya 100 persen
Acne, jelas mustahil. Saya menemukannya, mengganti ke `gap_tiles.npz` yang sejajar
dengan indeks petak, dan mengulang. Angka di bagian 5 adalah hasil ulangan yang
benar.

Kesalahannya ada pada saya, bukan pada data. Saya sebutkan karena kalau angka
pertama itu dipakai, kesimpulannya akan salah.

## 7. Kesimpulan yang bisa dipertanggungjawabkan

**Yang berhasil:** membuktikan bahwa keenam kelas langka bukan masalah arsitektur.
Model dapat membedakannya bila diberi bingkai close-up.

**Yang gagal:** memindahkan kemampuan itu ke foto selfie. Dua cara yang masuk akal
sudah diuji dan keduanya gagal, dan saya laporkan angkanya, bukan pendapat.

**Yang sebenarnya dibutuhkan:** foto selfie berlabel yang mengandung papula,
pustula, komedo, milia, dan kista. 120 contoh per kelas sudah cukup untuk mengukur,
jadi sekitar 300 sampai 500 petak per kelas akan cukup untuk melatih.

Data itu **tidak ada** di berkas yang sekarang. Penelusuran awal menemukan beberapa
dataset Roboflow dengan kelas tersebut, tetapi sebagian besar berupa close-up juga,
jadi belum tentu menolong. Kalau kamu mau menempuh jalur ini, langkah pertamanya
mengukur porsi gambar berwajah seperti yang saya lakukan pada acne9 (35 persen) dan
pimples (6 persen), baru dipakai.

**Yang tidak akan saya lakukan:** menurunkan ambang gerbang supaya kelas langka
muncul. Sudah diuji sebelumnya: ambang 0,20 membuat 60,5 persen wajah bersih
menampilkan kondisi palsu.

## 8. Berkas

| Berkas | Isi |
|---|---|
| `test_all_classes.py` | Uji kemampuan per kelas di domain close-up |
| `twostage2.py` | Uji dua jendela pada petak selfie |
| `oracle_crop.py` | Batas atas dengan potongan tepat di lesi |
| `lesion_fraction.py` | Pengukuran porsi lesi di petak aplikasi |
| `face_rate.py` | Porsi gambar berwajah per dataset |
| `outputs/condition_v31/hardneg/label_audit/twostage/` | Fitur dan keluaran uji |
