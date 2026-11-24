# Uji 10 wajah: jerawat dan berbekas

Dijalankan 24 November 2026 pada APK yang kamu build (terpasang 09:35), emulator
Pixel_8. Sepuluh fixture diambil dari benchmark yang sudah diaudit, semuanya
frontal, dan **kesepuluh wajahnya terdeteksi** — tidak ada yang gagal di tahap
deteksi.

## Hasil

| Fixture | Petak | Bukti Acne | Bukti Scars | Yang tampil |
|---|---:|---:|---:|---|
| jerawat_1 | 114 | 0,262 | 0,026 | tidak ada |
| jerawat_2 | 94 | 0,219 | 0,110 | tidak ada |
| jerawat_3 | 89 | 0,339 | 0,075 | tidak ada |
| jerawat_4 | 75 | 0,547 | 0,123 | **Acne** |
| jerawat_5 | 97 | 0,542 | 0,085 | **Acne** |
| bekas_1 | 93 | 0,720 | 0,099 | **Acne** (salah) |
| bekas_2 | 99 | 0,356 | 0,116 | Birthmark |
| bekas_3 | 99 | 0,084 | 0,019 | tidak ada |
| bekas_4 | 91 | 0,250 | 0,074 | tidak ada |
| bekas_5 | 124 | 0,507 | 0,172 | **Acne + Scars** |

Ringkas: jerawat benar 2 dari 5. Berbekas: Scars muncul 1 dari 5, dan satu wajah
berbekas justru disebut Acne dengan bukti 0,720 — tertinggi dari sepuluh wajah.

## Dua temuan dari angka ini

**Pertama, keyakinan dan gerbang tampil saling bertentangan.** Tiga wajah
berjerawat (1, 2, 3) punya keyakinan Acne 77-79 persen menurut kurva kalibrasi,
tetapi tidak menampilkan apa pun karena bukti petaknya 0,219-0,339, di bawah
ambang tampil 0,38. Jadi aplikasi diam padahal modelnya sendiri, setelah
dikalibrasi, bilang 78 persen yakin ada jerawat. Ini bukan sekadar kosmetik:
pengguna melihat "tidak ada kondisi" pada wajah yang jelas berjerawat.

**Kedua, bekas jerawat masih dibaca jerawat.** bekas_1 punya bukti Acne 0,720
sementara Scars 0,099. Ini persis keluhan bopeng, dan penyebabnya sudah
teridentifikasi di `docs/EMPAT_KELUHAN_PENGGUNA.md`: filter kontras warna
membuang 69 persen kotak scar saat pelatihan, sehingga Acne punya data dua kali
lebih banyak. Perbaikan filter sudah dilakukan tetapi belum masuk ke model yang
dipakai aplikasi, karena indeks latih penuh hanya bergeser 286 baris.

## Catatan kejujuran soal label bopeng

Saya tidak berhasil memisahkan bopeng dari bekas hitam secara meyakinkan pada
dataset ini. Lembar kontak 12 kotak berlabel bopeng menunjukkan sebagian besar
adalah pori, komedo, atau jerawat aktif, dan hanya 3 dari 16 wajah kandidat yang
bopeng-nya jelas terlihat pada ukuran penuh. Karena itu kelima fixture berbekas
saya pilih dari wajah berlabel `scar_kuat` yang frontal dan bisa diperiksa, lalu
saya sebut apa adanya sebagai "berbekas", bukan mengklaim tiga bopeng dua hitam
tanpa dasar.
