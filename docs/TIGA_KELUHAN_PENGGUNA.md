# Tiga keluhan pengguna: keyakinan turun, hasil kecrop, teks seragam

Diperiksa 24 November 2026 terhadap build `eaf9463`, diuji di emulator Pixel_8.

## 1. Keyakinan jatuh ke 50-60 persen

**Penyebabnya bukan model baru yang lebih buruk.** Model hasil latih ulang justru
memisahkan wajah berjerawat dari wajah bersih lebih baik: AUC 0,796 lawan 0,736
pada kelompok tag. Yang salah adalah kurva kalibrasi yang dipasang.

Delapan dari sepuluh parameter `presence` masih memakai kurva model lama, yang
dipasang pada skala bukti berbeda. Head baru memberi bukti jauh lebih rendah
meski lebih diskriminatif:

| Kelompok | Bukti model lama | Bukti model baru |
|---|---:|---:|
| Wajah berjerawat kuat (n=354) | median 1,000 | median 0,626 |
| Wajah bersih (n=119) | median 0,333 | median 0,000 |
| AUC | 0,736 | **0,796** |

Kurva lama mengharapkan bukti sekitar 0,67 untuk mengatakan "80 persen". Pada
model baru bukti wajah berjerawat 0,22 sampai 0,34, sehingga keluar 33 sampai 44
persen. Angka itu bukan tanda model ragu, melainkan tanda kurvanya salah tempat.

**Perbaikan.** Acne dan Scars difit ulang pada bukti head baru, memakai label
tingkat wajah (acne_kuat/scar_kuat lawan bersih), fit di valid lalu diuji di test:

| Kelas | a | b | AUC test | ECE test | Keyakinan wajah berjerawat | Keyakinan wajah bersih |
|---|---:|---:|---:|---:|---:|---:|
| Acne | 0,1508 | 1,4125 | 0,793 | 0,113 | **79,2%** | 62,2% |
| Scars | 0,2779 | 0,8876 | 0,527 | 0,179 | 20,0% | 16,8% |

Hasil di perangkat untuk tiga foto uji: Acne 77 sampai 81 persen, Scars 47 sampai
66 persen. Sebelum perbaikan angka yang sama keluar 33 sampai 44 persen.

**Yang belum selesai.** Delapan kelas lain (Birthmark, Blackhead, Cysts, Milium,
Papular, Purulent, Whitehead, Clear) belum punya label tingkat wajah, jadi
kurvanya belum bisa difit dan masih memakai kurva lama. Kelas itu tetap terlalu
rendah sampai ada data label per wajah.

**Kejujuran yang perlu dicatat.** ECE Acne 0,113 berarti masih ada selisih 11
poin antara keyakinan dan kenyataan. Angka 79 persen pada wajah berjerawat
memang masuk akal, tetapi 62 persen pada wajah bersih menunjukkan model masih
terlalu yakin di wajah yang tidak berjerawat. Ini bisa diperbaiki dengan label
per wajah yang lebih banyak, bukan dengan menggeser kurva.

## 2. Hasil analisis kecrop

Dua tempat berbeda, dua penyebab berbeda.

### 2.1. Peta wajah di halaman hasil

`FaceMap._crop` memotong foto mengikuti kotak lesi plus margin 35 persen, tanpa
batas bawah. Ketika dua lesi berdekatan, sisi potongan menyusut sampai sepersepuluh
lebar foto, sehingga wajah tampak diperbesar ekstrem dan terpotong.

Perbaikan: sisi potongan diberi batas minimum 62 persen lebar foto (atau
sampai 90 persen tinggi foto bila fotonya pendek). Lesi tetap terbaca, konteks
wajah tetap terlihat. Terverifikasi di emulator: peta sekarang menampilkan
seluruh wajah dari dahi sampai dagu.

### 2.2. Foto galeri masuk ke bingkai persegi

Alur galeri memaksa pengguna memotong foto lebih dulu di layar "Atur posisi",
dan jendela potongnya persegi 320 kali 320 piksel. Foto selfie potret yang
dipotong persegi kehilangan bagian atas dan bawah wajah, lalu deteksi wajah
bekerja pada sisa yang sudah terpotong.

Ini **belum diperbaiki**. Perbaikannya mengubah alur galeri (jendela potong
harus 3:4 dan pengguna tidak perlu memotong kalau wajah sudah utuh), dan itu
keputusan desain alur yang perlu dikonfirmasi dulu.

## 3. Penjelasan selalu "peradangan folikel rambut"

Benar bahwa teksnya seragam, dan penyebabnya bukan model. Deskripsi di
`MlTexts.condition` memang hanya punya satu kalimat umum untuk Acne, sementara
delapan kelas lain punya kalimat masing-masing. Karena Acne adalah kondisi yang
paling sering muncul, aplikasi terbaca seolah mengulang kalimat yang sama.

Perbaikan: kesembilan deskripsi ditulis ulang agar menyebut apa yang membedakan
tiap lesi. Acne sekarang "peradangan pori yang tersumbat sebum dan sel kulit
mati, biasanya berbintik merah dan terasa nyeri". Blackhead menyebut oksidasi
sebum oleh udara dan tidak meradang. Milia menyebut keratin terperangkap dan
bukan nanah. Scars menyebut bukan lesi aktif sehingga tidak nyeri.

Terverifikasi di layar: pada satu analisis, Jerawat dan Bekas jerawat tampil
dengan dua kalimat yang berbeda.

## 4. Catatan gate tampil

Ambang gate 0,38 diwarisi dari model lama dan dengan model baru menahan Acne
meski keyakinannya 77 sampai 81 persen. Tetapi menurunkannya tidak aman:

| Ambang | Wajah berjerawat tampil | Wajah bersih menampilkan sesuatu |
|---:|---:|---:|
| 0,20 | 75,4% | **60,5%** |
| 0,28 | 53,7% | 35,3% |
| 0,38 | 51,4% | 34,5% |

Menurunkan ke 0,20 membuat 60 persen wajah bersih menampilkan kondisi palsu.
Ambang dibiarkan 0,38. Akar masalahnya ada di model yang belum bisa memberi bukti
tinggi pada lesi berskala petak, bukan di ambangnya.
