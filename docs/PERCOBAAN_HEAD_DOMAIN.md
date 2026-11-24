# Percobaan memakai label domain aplikasi untuk head kondisi

## Yang dicoba dan mengapa

Keluhan yang mau dituntaskan: jerawat dan bekas/bopeng sering tidak muncul, atau
muncul sebagai kondisi yang salah. Diagnosis sebelumnya menyebut penyebabnya
adalah tidak adanya data domain selfie untuk beberapa kelas. Berkas ini mencatat
percobaan yang menguji diagnosis itu secara langsung.

Datanya sudah ada tanpa perlu mengunduh apa pun. Di
`outputs/condition_v31/hardneg/label_audit/probe11/tiles11.csv` tersimpan 57.281
petak yang dipotong memakai geometri aplikasi dari foto selfie, dengan label
dari kotak anotasi asli:

| Label | Jumlah petak |
|---|---:|
| Clear | 44.952 |
| Bekas (bekas hitam) | 5.770 |
| Acne | 4.366 |
| Birthmark | 1.482 |
| Scars (bopeng) | 711 |

Fitur GAP 2048 dimensi untuk semua petak itu juga sudah tersimpan di
`label_audit/gap_tiles.npz`, berasal dari backbone yang sekarang terdeploy.
Artinya head bisa dilatih ulang tanpa melewati backbone lagi. Itu penting karena
satu kali lewat backbone memakan 192 ms per petak di CPU, atau sekitar 6,9 jam
untuk 129.799 petak.

## Hasil di tingkat petak: lebih baik

Head dilatih dengan bobot kelas seimbang pada label domain aplikasi, tiga seed:

| | Terdeploy (head f7) | Head domain |
|---|---:|---:|
| Akurasi pada petak lesi | 25,1% | **48,6% ± 2,5%** |
| Macro-F1 pada petak lesi | 0,108 | **0,168** |
| Petak lesi terbaca Clear | 867 / 1.840 | **323 / 1.840** |
| Scars F1 | 0,174 | **0,516** |
| Scars AUC | 0,505 | **0,712** |
| Acne AUC | 0,693 | **0,807** |

Pada tingkat petak, perbaikan ini nyata dan konsisten lintas seed.

Ekspor juga diperiksa: 106 lapis backbone identik dengan model terdeploy, 0
berbeda, dan TFLite memberi peluang yang sama dengan Keras (selisih 0,0000,
argmax sama 100%). Jadi modelnya utuh, bukan rusak saat dirakit.

## Hasil di tingkat wajah: lebih buruk

Ini bagian yang menentukan, karena yang dilihat pengguna adalah hasil per wajah,
bukan per petak. Simulasi memakai aturan gate yang sama persis dengan
`assets/ml/ml_config.json`, pada 235 wajah berjerawat, 263 wajah bopeng/bekas,
dan 86 wajah bersih dari split uji.

| | Terdeploy | Head domain |
|---|---:|---:|
| Jerawat muncul di wajah berjerawat | **31,1%** | 0,0% |
| Jerawat muncul di wajah bersih (salah) | 16,3% | 0,0% |
| Scars muncul di wajah bersih (salah) | 10,5% | **46,5%** |

Jerawat tidak pernah muncul sama sekali dengan head baru, dan Scars justru
menghiasi hampir separuh wajah bersih.

Penyebabnya kalibrasi, bukan ranking. Peluang maksimum median head lama 0,607,
head baru 0,157 — peluangnya memampat. Ambang gate yang ada (0,38) tidak pernah
tercapai, sementara ambang rendah (0,15) menyalakan hampir semua petak.

## Yang dicoba untuk menyelamatkan head baru, dan gagal

1. **Sapuan ambang dan porsi petak.** Pada tangkapan jerawat yang sama (sekitar
   51%), model lama salah pada 23,3% wajah bersih, model baru salah pada 53,5%.
2. **Gerbang tanpa syarat argmax**, hanya memakai peluang kelas. Model baru
   menangkap 66,4% tetapi salah pada 86,0% wajah bersih.
3. **Kalibrasi suhu** dari T=0,5 sampai T=0,1. Semua titik kerja tetap lebih
   buruk daripada model lama. Contoh terbaik T=0,1: tangkap 61,7% dengan palsu
   66,3%.

Head baru memenangkan petak tetapi kalah pada wajah karena ia belajar dari
sebaran yang didominasi Clear lalu diberi bobot kelas yang membuat peluangnya
tidak lagi sebanding dengan ambang mana pun yang masuk akal.

## Juga diuji dan tidak menolong

- **Pembobotan kelas pada himpunan uji seimbang** (72.518 patch close-up, 10
  kelas): macro-F1 0,7183 tanpa bobot, 0,7127 dengan bobot seimbang, 0,7190
  dengan bobot akar. Selisihnya derau. Masalahnya bukan latih yang tak seimbang.
- **Pemisahan tiga lesi tanpa Clear** pada domain aplikasi: Acne F1 0,679,
  Bekas F1 0,763, Scars F1 0,282. Bekas hitam bisa dipisahkan; bopeng belum,
  konsisten dengan temuan sebelumnya.

## Keputusan

**Model terdeploy tidak diganti.** `assets/ml/condition_resnet50_repaired.tflite`
tetap dipakai (md5 `7b202b30b582f09f56b9d424a8e1a38c`, tidak tersentuh), karena
head baru terbukti lebih buruk pada ukuran yang dirasakan pengguna meskipun
lebih baik pada ukuran per petak.

Artefak percobaan disimpan di `outputs/condition_v31/hardneg/ft_domain/` untuk
ditelusuri, bukan untuk dipakai:

- `condition_resnet50_domain.keras` (93 MB)
- `condition_resnet50_domain_float32.tflite` (91,6 MB)
- `condition_resnet50_domain_f16.tflite` (45,8 MB)
- `info.json`, `verifikasi.json`

## Yang benar-benar dibutuhkan berikutnya

Bukan arsitektur, bukan ambang, bukan kelas baru. Yang kurang adalah **data selfie
berlabel lesi dengan jumlah memadai per kelas**. Bukti yang menunjang:

- Enam kelas (Blackhead, Cysts, Milium, Papular, Purulent, Whitehead) tidak punya
  satu pun petak latih berlabel kelasnya di domain aplikasi. Di `tiles11.csv`
  keenamnya nol.
- Kelas yang punya data (Acne 4.366, Bekas 5.770) justru yang bisa dipisahkan.
- Scars hanya 711 petak, dan itulah yang F1-nya paling buruk (0,282).

Artinya jumlah petak berlabel per kelas berkorelasi langsung dengan kemampuan
model memisahkannya. Menambah foto selfie berlabel lesi langka, terutama bopeng,
adalah satu-satunya jalan yang belum dicoba dan punya dasar bukti.

Perintah reproduksi ada di `docs/REPRO_PERCOBAAN_DOMAIN.md`.
