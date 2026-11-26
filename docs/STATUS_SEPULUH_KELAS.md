# Status Sepuluh Kelas: Mana yang Benar-Benar Bekerja

Dokumen ini mencatat hasil pengukuran, bukan klaim. Tujuannya supaya laporan dan
presentasi tidak menjanjikan hal yang tidak terbukti. Angka di sini semuanya
punya skrip dan berkas hasil di repo, jadi bisa diperiksa ulang.

## Ringkasan

Dari sepuluh kelas, **empat berfungsi** dan **enam tidak muncul sama sekali** pada
foto selfie. Bukan "kurang akurat" — benar-benar 0% wajah.

| kelas | status di selfie | bukti median | muncul di wajah |
|---|---|---|---|
| Acne | bekerja | 0,144 | 34,9% |
| Scars | bekerja | 0,199 | 44,8% |
| Birthmark | bekerja | 0,031 | 3,7% |
| Clear | bekerja | 0,998 | 100% |
| Blackhead | tidak berfungsi | 0,0010 | 0% |
| Cysts | tidak berfungsi | 0,0002 | 0% |
| Milium | tidak berfungsi | 0,0004 | 0% |
| Papular | tidak berfungsi | 0,0006 | 0% |
| Purulent | tidak berfungsi | 0,0004 | 0% |
| Whitehead | tidak berfungsi | 0,0005 | 0% |

Diukur pada 241 wajah bergeometri aplikasi (`valid_faces_gap.npz`), bukti =
rata-rata peluang top-4 petak per kelas. Skrip: `scripts/eksperimen/enam_kelas_selfie.py`.

## Mengapa enam kelas itu tidak berfungsi

Bukan karena ambangnya salah, bukan karena pelatihan ulang, dan bukan karena
pemetaan label salah. Tiga dugaan itu sudah diuji dan semuanya gugur:

1. **Bukan ambang.** Menyapu ambang untuk keenam kelas, indeks Youden terbaik
   jatuh di 0,10 untuk semuanya — yang justru akan memunculkan keenam kelas di
   hampir setiap wajah. Skrip: `ambang_enam_kelas.py`.

2. **Bukan akibat pelatihan ulang.** Dibandingkan kepala lama dan kepala baru,
   keduanya memberi bukti ~0,0002–0,001. Skrip: `enam_kelas_dua_kepala.py`.

3. **Bukan pemetaan label yang salah.** Dugaan bahwa label `spot` sebenarnya
   tahi lalat sudah diuji: 25 citra berlabel hanya `spot` dibaca Scars 18/25,
   sedangkan 25 citra berlabel hanya `mole` dibaca Birthmark 12/25. Dua kelas
   berbeda, pemetaannya benar. Skrip: `audit_label_spot.py`.

Penyebab sebenarnya: **dataset selfie tidak punya anotasi untuk keenam kelas
itu.** Label yang tersedia hanya `acne`, `pimple`, `scar`, `spot`, `mole1`,
`mole2` — dipetakan ke Acne, Scars, Birthmark. Enam kelas lain hanya ada di data
close-up, tempat lesi mengisi sebagian besar petak. Di selfie lesi hanya
beberapa piksel, dan model tidak pernah belajar mengenalinya pada ukuran itu.

## Percobaan menambah data (gagal, dan ini hasilnya penting)

Dataset "Acne Dataset 6 Classes" (Roboflow, CC BY 4.0) ditemukan berisi kelas
yang persis dibutuhkan: `blackhead, cyst, nodule, papule, pustule, whitehead`,
24.710 gambar, 171.213 kotak.

**Kegagalan pertama: sebagian besar close-up.** Diukur per sumber, bukan
keseluruhan, karena angka total menyesatkan:

| sumber | gambar | laju wajah | kotak |
|---|---|---|---|
| cubeil | 9.334 | 68% | 46.576 |
| acne_detection_v1 | 1.304 | 78% | 24.264 |
| pimples_detection | 4.592 | 12% | 41.416 |
| skin_problems | 3.786 | 5% | 14.674 |
| acneprediction | 1.330 | 10% | 12.824 |

**Kegagalan kedua, dan yang menentukan:** whitehead dan blackhead tidak punya
satu pun foto wajah utuh. Dari 212 gambar whitehead, **0%** wajah terdeteksi;
dari 230 gambar blackhead, **0%**. Pemeriksaan mata atas 8 gambar menjelaskan
kenapa: semuanya close-up ekstrem — pori dan kulit, tanpa mata, tanpa wajah.
Satu gambar bahkan memuat banner artikel skincare.

Dari sumber yang layak, 28.705 petak selfie berlabel berhasil diekstrak
(Purulent 10.527, Papular 7.247, Cysts 1.330, Clear 9.601). Kepala dilatih ulang
dengan tambahan itu. Hasilnya:

| kelas | sebelum | sesudah | muncul di wajah |
|---|---|---|---|
| Papular | 0,0006 | 0,047 | 2,1% |
| Purulent | 0,0004 | 0,061 | 4,6% |
| Cysts | 0,0002 | 0,016 | 0,4% |
| Blackhead | 0,0010 | 0,0007 | 0% |
| Whitehead | 0,0005 | 0,0005 | 0% |

Naik 47–60 kali lipat, tetapi tetap 2–5% wajah: praktis tidak akan muncul.
Pelatihan itu **tidak merusak apa pun** — F1 per kelas stabil atau naik
(Scars +0,057), akurasi 0,6978 ± 0,0041.

**Kesimpulan yang harus dibawa ke laporan:** masalahnya bukan kekurangan data
latih untuk kepala klasifikasi. Diberi 28.705 petak berlabel dengan geometri
aplikasi yang persis, model tetap tidak bisa. Fitur backbone tidak menyimpan
informasi yang cukup pada skala lesi selfie. Satu-satunya jalan yang tersisa
adalah melatih ulang backbone, yang belum dikerjakan.

## Yang juga belum terselesaikan

Kebocoran antar kelas yang berfungsi. Terlihat di uji perangkat:

- `hanya_bekas_1` (foto bekas jerawat) memunculkan Acne 0,36
- `tahi_lalat` (foto tahi lalat) memunculkan Scars 0,28

Ini batas model, bukan ambang: penyapuan ambang hanya memindahkan kesalahan dari
satu kelas ke kelas lain. Diperbaiki lewat pelatihan backbone dengan batas label
yang lebih tegas.

## Angka yang boleh diklaim

Untuk Acne, Scars, Birthmark, dan Clear, hasil pada 241 wajah geometri aplikasi:

| | sebelum sesi | sesudah |
|---|---|---|
| Jerawat tertangkap | 16/80 | **36/80** |
| Bekas tertangkap | 8/80 | **54/80** |
| Positif palsu di 81 wajah tanpa lesi | 12/81 | **9/81** |

Ambang per kelas aktif: `Acne 0,22`, `Scars 0,22`, `Birthmark 0,10`. Birthmark
butuh ambang sendiri karena kepala baru memberi bukti lebih rendah untuk tanda
lahir yang sama: ambang 0,10 menangkap 95,5% dengan 4,4% palsu, sedangkan kepala
lama butuh 0,46 untuk 96,2% dengan 4,0%.

## Berkas pendukung

- `outputs/condition_v31/hardneg/retrain_appgeom/per_kelas.json` — F1 sepuluh kelas
- `outputs/condition_v31/hardneg/retrain_appgeom/enam_kelas_selfie.json`
- `outputs/condition_v31/hardneg/retrain_appgeom/enam_kelas_dua_kepala.json`
- `outputs/condition_v31/hardneg/retrain_appgeom/ambang_birthmark.json`
- `outputs/condition_v31/hardneg/retrain_appgeom/hasil_akne6.json`
- `Dataset/lesi_langka/akne6_info.json` — laju wajah per sumber
