# Sepuluh Kelas Sekarang: Isi dan Tumpang Tindihnya

Kekhawatiran yang diajukan tepat, dan hasil pemeriksaan menunjukkan **sebagian
benar**. Kelas Scars memang sudah berisi bekas hitam. Tetapi Bekas bukan sekadar
nama lain dari kelas yang ada — kelas yang ada itu campuran yang belum pernah
dipisahkan, dan aplikasi sudah menjanjikan pemisahan itu kepada pengguna.

## Ringkasan jawaban

| Kemungkinan | Kenyataan |
|---|---|
| Bekas = Scars yang sudah ada, jadi menambah kelas itu duplikat | **Sebagian benar.** 5.756 petak `spot` memang sekarang duduk di kelas Scars |
| Bekas = Clear | Tidak. `spot` justru dibuang ke Clear di jalur repaired |
| Bekas = Acne | Tidak. Acne adalah lesi aktif, Bekas tidak meradang |
| Berarti tidak perlu kelas baru? | **Salah.** Justru karena sudah tercampur, kelas Scars rusak dan perlu dipecah |

## Sepuluh kelas dan artinya di aplikasi

Teks ini yang dibaca pengguna, dari `lib/ml/ml_texts.dart`:

| Kelas | Nama tampil | Definisi di aplikasi | Sumber label |
|---|---|---|---|
| Acne | jerawat | peradangan pori tersumbat sebum, merah, nyeri | acne9, acnenew, pimples |
| Birthmark | tanda lahir | tanda lahir atau tahi lalat, bukan masalah skincare | acne9, acnenew |
| Blackhead | komedo hitam | pori terbuka, sebum teroksidasi, **tidak meradang** | acne9, pimples, kaggle |
| Cysts | jerawat kistik | benjolan dalam berisi nanah, nyeri | acne9, pimples, kaggle |
| Milium | milia | bintik putih keras berisi keratin, **bukan nanah** | acne9, pimples |
| Papular | papula | benjolan merah **tanpa nanah** | acne9, pimples, kaggle |
| Purulent | pustula | jerawat **berisi nanah**, ujung putih kekuningan | acne9, pimples, kaggle |
| Scars | bekas jerawat | **noda gelap atau tekstur tidak rata** setelah jerawat sembuh | acne9, acnenew, pimples |
| Whitehead | komedo putih | pori tertutup, bintik putih tanpa lubang | acne9, kaggle |
| Clear | kulit bersih | tidak ada masalah menonjol | acnenew, acne9 |

Perhatikan definisi Scars di kolom ketiga. Kalimat **"noda gelap atau tekstur tidak
rata"** itu dua hal berbeda yang digabung jadi satu kelas, dan itu bukan kebetulan —
memang begitulah labelnya dibuat.

## Bukti bahwa Scars sudah berisi bekas hitam

**Dari jumlah label.** Di acnenew, `spot` (bekas hitam) punya 7.809 kotak,
`scar` (bopeng) hanya 1.004. Pemetaan lama `CLASS_MAP` menggabungkan keduanya ke
Scars. Hasilnya 89 persen isi kelas Scars adalah pigmen datar, dan hanya 11 persen
tekstur. Presisi Scars di model lama 0,101 — angka yang masuk akal untuk kelas yang
isinya mayoritas bukan barangnya sendiri.

**Dari pemeriksaan visual.** Saya ambil 15 petak Scars acak dari data non-latih dan
memeriksanya:

| Yang terlihat | Jumlah |
|---|---:|
| Tekstur tidak rata atau cekungan | 10 |
| Noda coklat datar | 2 |
| Lesi merah aktif | 3 |

Lalu saya pecah menurut sumbernya, dan penyebabnya jadi jelas:

| Sumber | Isi kelas Scars |
|---|---|
| acnenew | 6 bopeng, 3 bekas hitam, 1 lesi aktif |
| pimples (kelas asli `keloid`) | **6 keloid, 1 bopeng, 1 bekas hitam, 2 lesi aktif** |
| acne9 | mayoritas bopeng asli |

Jadi kelas Scars sekarang adalah keranjang yang berisi tiga hal berbeda: bopeng,
bekas hitam, dan **keloid**. Keloid itu bekas luka menonjol dan keras, bukan
cekungan dan bukan noda datar.

## Kelas lain juga tidak bersih

Pemeriksaan yang sama pada Acne menunjukkan hal serupa. Dari 15 petak berlabel Acne:

| Yang terlihat | Jumlah |
|---|---:|
| Papula atau pustula meradang | 5 |
| Komedo (hitam atau putih) | 3 |
| Noda coklat datar | 2 |
| Cekungan bekas | 1 |
| Tidak ada apa-apa | 4 |

Empat dari 15 petak berlabel Acne sebenarnya kulit bersih. Ini konsisten dengan
temuan audit sebelumnya bahwa dua pertiga kotak anotasi tidak punya jejak di piksel.

Artinya masalahnya bukan khusus Bekas. Seluruh dataset punya derau label, dan
Bekas adalah kasus yang paling jelas karena jumlahnya besar dan terukur.

## Jadi, apakah Bekas itu kelas yang sudah ada?

Jawabannya bertingkat, dan ini yang perlu dipahami sebelum melangkah:

**Bekas bukan nama lain untuk kelas yang ada.** Tidak ada satu pun dari sepuluh
kelas yang berarti "bekas hitam" secara khusus. Yang ada adalah Scars yang
definisinya sengaja mencakup dua hal, dan definisi itu terlalu longgar untuk
dipelajari model dengan baik.

**Tetapi Bekas juga bukan hal yang benar-benar baru bagi pengguna.** Ini bagian yang
penting: aplikasi **sudah** menampilkan bekas hitam hari ini, lewat label Scars.
Deskripsinya pun sudah menyebut "noda gelap". Jadi menambah kelas Bekas tidak
menambah kemampuan baru dari nol; yang terjadi adalah **memisahkan sesuatu yang
sudah ditampilkan tetapi tercampur**, sehingga penjelasannya bisa tepat dan
sinyal latihnya tidak lagi bertabrakan.

**Konsekuensinya, dua hal harus diputuskan bersama:**

Kalau Bekas dijadikan kelas sendiri, Scars harus didefinisikan ulang menjadi
**bopeng saja** — tekstur tidak rata dan cekungan. Kalau tidak, keduanya akan
tetap bertabrakan dan pemisahan tidak menghasilkan apa pun.

Dan muncul satu kelas ketiga yang selama ini tersembunyi: **keloid**, 6 dari 10
petak Scars dari sumber pimples. Keloid bukan bopeng dan bukan bekas hitam. Kalau
Scars didefinisikan ulang sebagai bopeng, keloid jadi salah tempat.

## Tiga pilihan yang jujur

**Pilihan 1, pisahkan Bekas, Scars jadi bopeng saja.** Ini yang saya siapkan
sekarang. Konsekuensinya 1.344 petak keloid harus dipindahkan keluar dari Scars,
kalau tidak ia akan mengotori kelas bopeng. Perlu keputusan: keloid dibuang,
atau dijadikan kelas ke-12.

**Pilihan 2, tidak menambah kelas, perbaiki saja pemetaan.** `spot` dipetakan ke
Scars lagi seperti aslinya, tetapi Scars diberi deskripsi yang jujur mencakup dua
hal. Ini nol risiko teknis, tetapi pengguna tetap mendapat penjelasan kabur untuk
bekas hitam, dan akurasi Scars tetap rendah karena kelasnya memang campuran.

**Pilihan 3, tambah dua kelas: Bekas dan Keloid.** Paling akurat secara medis,
tetapi data keloid hanya 1.344 petak dan dari domain close-up, yang menurut
pengukuran sebelumnya tidak menular ke domain selfie. Ini kemungkinan besar gagal
di perangkat.

Rekomendasi saya: **Pilihan 1, dengan keloid dipindahkan ke Clear atau dibuang**,
bukan dijadikan kelas. Alasannya keloid bukan keluhan yang aplikasi ini tangani,
dan datanya tidak cukup di domain yang benar. Tetapi ini keputusanmu, karena
mengubah cakupan produk.

## Yang belum bisa saya pastikan

Pemeriksaan ini berbasis sampel visual 15 petak per kelas, bukan anotasi ulang
menyeluruh. Angka di tabel adalah hasil pembacaan saya atas gambar, bukan
kebenaran medis. Kalau kamu ingin kepastian lebih kuat sebelum melangkah, saya bisa
memeriksa 100 petak Scars dan menghitung ulang komposisinya, atau membuat lembar
kontak yang bisa kamu periksa sendiri.

Berkas sampel ada di `outputs/condition_v31/hardneg/label_audit/kelas10_samples/`.
