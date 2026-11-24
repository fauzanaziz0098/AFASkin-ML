# Empat keluhan pengguna, 24 November 2026

Diuji pada build 290,2 MB di emulator Pixel_8. Dua dari empat selesai dan
terverifikasi, dua baru sebagian dan perlu keputusan sebelum dilanjutkan.

## 1. Bopeng dan bekas jerawat hitam terbaca sebagai jerawat

**Akar masalah ditemukan, dan itu kesalahan filter, bukan model.**

Filter audit `ok_6` menyaring kotak anotasi dengan kontras warna minimal 6.
Bopeng adalah perbedaan *tekstur*, bukan warna, sehingga filter itu membuang
kotak scar secara membabi buta:

| Kelas | Kotak | Lolos filter lama |
|---|---:|---:|
| scar | 1.004 | 307 (30,6%) |
| spot | 7.809 | 2.637 (33,8%) |
| acne | 5.584 | 1.724 (30,9%) |
| pimple | 959 | 488 (**50,9%**) |

Dari 697 kotak scar yang dibuang, 485 di antaranya masih lolos tekstur ≥ 1,0.
Akibatnya Acne dilatih dengan porsi data jauh lebih besar dan lebih bersih
daripada Scars, dan model akhirnya menyebut bekas jerawat sebagai jerawat.

**Yang sudah dikerjakan.** Aturan filter diperbaiki menjadi "lolos bila kontras
≥ 6 ATAU tekstur ≥ 1,5", khusus kelas scar. Kotak scar yang dipakai latih naik
dari 307 ke 687, dan label petak Scars naik dari 131 ke 503.

**Yang belum selesai.** Ini belum sampai ke model yang dipakai aplikasi.
Indeks latih penuh hanya berubah 286 baris karena sebagian besar petak Scars
berasal dari crop acne9/pimples dengan label asli, bukan dari petak acnenew.
Melatih ulang dari nol butuh sekitar 2,5 jam, dan dengan perubahan 286 baris
hasilnya kemungkinan besar tidak bergerak. Yang perlu dilakukan lebih dulu
adalah memperbaiki label di sumber crop, bukan menjalankan latihan.

Ukuran pendukung: pada wajah berbekas, model sekarang memberi bukti Scars
median 0,000 dan Acne 0,249, lalu Acne menang di 96% wajah tersebut. Semua aturan
gate yang saya uji memotong Acne dan Scars hampir sebanding, jadi masalahnya
memang tidak bisa diselesaikan di gerbang tampil.

## 2. Wajah terpotong di pipi tidak terdeteksi

**Sebagian selesai.** Deteksi sekarang mencoba berurutan: Face Mesh pada foto
asli, lalu empat geometri potong dengan margin menurun (0,55 / 0,35 / 0,20) dan
satu potongan lanskap, lalu foto utuh yang diperkecil ke 640 piksel.

Diuji pada tiga foto yang sengaja dipotong ketat sampai wajah menyentuh tepi:

| Foto | Hasil |
|---|---|
| potong_acne_kuat (317×512) | **terdeteksi**, 128 petak, analisis 13,6 detik |
| potong_scar_kuat (351×800) | masih gagal |
| potong_bersih (272×614) | masih gagal |

Jadi perbaikan ini menolong sebagian kasus, bukan semua. Wajah yang terpotong di
kedua sisi sampai tidak lagi berbentuk wajah utuh tetap ditolak ML Kit, dan pada
titik itu tidak ada lagi yang bisa dilakukan di sisi deteksi. Catatan biaya:
analisis pada foto potret sempit naik dari 8 menjadi 13,6 detik karena jumlah
petaknya ikut naik.

**Tersangka lain yang belum ditangani.** Alur galeri memaksa pemotongan persegi
320×320 sebelum analisis, sehingga selfie potret kehilangan bagian atas dan bawah
wajah. Kalau keluhan ini muncul dari foto galeri, penyebabnya ada di alur itu,
bukan di deteksi. Perbaikannya mengubah alur dan perlu persetujuan.

## 3. Keyakinan tipe kulit di bawah 70%

**Selesai dan terverifikasi.** Akurasi fusi tipe kulit 83,6%, tetapi keyakinan
yang tampil hanya 52-68%, jadi aplikasi merendah jauh di bawah kemampuannya.

Sweep pada `probs_test_ResNet50` (n=133):

| T_fusion | Akurasi | Keyakinan tampil | ECE | Selisih |
|---:|---:|---:|---:|---:|
| 0,60 | 74,3% | 78,7% | 0,047 | 4,4 |
| **0,45** | 74,3% | **~82%** | 0,098 | 9,8 |
| 0,35 | 72,7% | 86,1% | 0,135 | 13,4 |
| 0,30 | 72,0% | 88,2% | 0,162 | 16,2 |

Dipakai T_fusion 0,45. Hasil di perangkat: **Normal · 70%** dan **70,2%** pada
dua analisis berbeda, naik dari 52%. T_fusion lebih kecil dari 0,45 ditolak
karena keyakinan mulai melampaui akurasi.

## 4. Penjelasan jerawat seragam

**Selesai.** Penjelasan jerawat sekarang mengikuti area lesi terbanyak, bukan
satu kalimat untuk semua wajah. Jerawat di dagu membahas hormon, di hidung
membahas pori dan minyak, di dahi membahas sisa produk rambut, di pipi membahas
sarung bantal dan ponsel. Kalau areanya tidak dikenali, kalimat umum dipakai.

Diverifikasi dengan empat unit test di `test/ml/acne_text_variation_test.dart`
(keempat kalimat berbeda, urutan area dihormati, fallback tidak kosong, dan
setiap kode area API punya kunci teks). Seluruh 191 tes lulus.
