# Pemisahan Bopeng, Bekas Hitam, dan Jerawat

## Ringkasan

Mengoreksi diagnosis sebelumnya. Pemetaan label, bukan ketiadaan label, adalah
akarnya. Bekas hitam bisa dipisahkan sekarang juga. Bopeng belum bisa, dan alasannya
spesifik: di domain selfie yang dipakai aplikasi, contohnya praktis tidak ada.

| Pertanyaan | Jawaban | Bukti |
|---|---|---|
| Perlu pelabelan manual dari nol? | Tidak | Labelnya sudah ada di `acnenew v36` |
| Bekas hitam bisa dipisahkan? | Ya | F1 0,777 di domain selfie, AUC 0,908 |
| Bopeng bisa dipisahkan? | Belum | 10% benar di selfie, 50% terbaca jerawat |
| Menambah bopeng dari acne9 dan keloid membantu? | Tidak | Kenaikan hanya di domain close-up |

## 1. Labelnya sudah ada

Dataset `acnenew_acne-new_v36` sudah membedakan ketiganya sejak awal. Isi 3.239
foto, 17.075 kotak:

| Label asli | Jumlah | Arti |
|---|---:|---|
| `spot` | 7.809 | bekas hitam, hiperpigmentasi pasca radang |
| `acne` | 5.584 | jerawat aktif |
| `pimple` | 959 | jerawat aktif, bentuk lain |
| `scar` | 1.004 | bopeng, bekas atrofik |
| `mole1` + `mole2` | 1.719 | tahi lalat, jadi Birthmark |

Saya periksa sampelnya secara visual. Kotak `scar` menunjukkan cekungan dengan
bayangan tepi. Kotak `spot` mayoritas makula coklat datar tanpa cekungan. Jadi tiga
kelas yang diminta memang dianotasi terpisah oleh pemberi label.

## 2. Akarnya di pemetaan, bukan di label

Pipeline yang berjalan memetakan label itu secara merusak:

```python
# src/selfie_patches.py, dipakai v3.1
CLASS_MAP = {"acne": "Acne", "pimple": "Acne", "scar": "Scars",
             "spot": "Scars", "mole1": "Birthmark", "mole2": "Birthmark"}
```

`spot` digabung ke `Scars`. Akibatnya 7.809 kotak bekas hitam dicampur ke kelas
bopeng yang hanya punya 1.004 kotak. Kelas Scars jadi 89 persen berisi pigmen
datar, dan itulah sebab presisi Scars hanya 0,101 pada model lama.

Perbaikan di jalur repaired membalik kesalahannya: `spot` dipetakan ke `Clear`.
Bekas hitam dianggap kulit bersih, sehingga aplikasi tidak pernah bisa
menampilkannya. Dua-duanya salah karena memaksa tiga hal berbeda masuk ke dua kelas.

## 3. Uji kelayakan: bekas hitam berhasil, bopeng tidak

Fitur GAP backbone ResNet50 yang sudah ter-cache saya latih ulang kepalanya dengan
pemetaan yang benar, hanya pada petak yang berisi lesi, tanpa kelas Clear
mengganggu. Data uji tidak pernah dilihat saat latihan.

Pemetaan: `acne`+`pimple` menjadi Acne, `spot` menjadi Bekas, `scar` menjadi Scars.
Sumber hanya petak selfie acnenew, karena itu domain yang dilihat aplikasi.

| Kelas | n uji | F1 | AUC | Benar |
|---|---:|---:|---:|---:|
| Acne | 590 | 0,653 | 0,798 | 63% |
| Bekas | 908 | **0,777** | **0,816** | 80% |
| Scars | 109 | 0,282 | 0,793 | 28% |

Akurasi tiga kelas 0,700.

**Bekas hitam berhasil.** Ini kelas yang sebelumnya tidak ada sama sekali, karena
seluruh 7.809 kotaknya dibuang ke Clear atau ditenggelamkan ke Scars. Sekarang bisa
dikenali dengan F1 0,777.

**Bopeng tertinggal, tetapi bukan karena fiturnya.** AUC 0,793 hampir setara Bekas,
artinya sinyal diskriminatifnya ada. Yang rendah F1, dan penyebabnya jumlah data:
hanya 109 petak uji dan 515 petak latih. Ambang keputusan tidak bisa stabil dengan
data setipis itu.

## 4. Menambah bopeng dari sumber lain tidak menyelesaikannya

Indeks terdeploy sebenarnya sudah memuat bopeng dari dua sumber lain: 1.216 kotak
dari acne9 dan 1.344 dari pimples (kelas `keloid`). Saya ekstrak fitur GAP untuk
keduanya, gabungkan, lalu latih ulang. Bopeng latih naik dari 515 menjadi 2.069.

Hasil gabungan terlihat bagus: F1 makro 0,789, bopeng F1 0,773, benar 81 persen.

**Tetapi itu ilusi domain.** acne9 dan pimples berisi potongan close-up, sedangkan
aplikasi menerima foto wajah utuh. Setelah dipisah per domain:

| Domain | Kelas | n uji | Benar | F1 | AUC |
|---|---|---:|---:|---:|---:|
| Selfie | Acne | 902 | 80,6% | 0,882 | 0,886 |
| Selfie | Bekas | 180 | 100% | 0,674 | 0,908 |
| Selfie | **Scars** | **40** | **10,0%** | **0,131** | 0,747 |
| Close-up | Acne | 1.290 | 92,2% | 0,944 | 0,971 |
| Close-up | Scars | 370 | 88,6% | 0,822 | 0,971 |

Seluruh kenaikan bopeng berasal dari close-up. Di domain selfie, bopeng justru
**turun** menjadi 10 persen benar, dan **50 persen terbaca sebagai jerawat**. Angka
global 81 persen tadi menyesatkan karena uji didominasi close-up.

Catatan tambahan pada Bekas: recall 100 persen tetapi presisi hanya 0,51, karena
158 petak Acne ikut terbaca Bekas. Model cenderung berlebihan menandai bekas hitam.
Ini perlu disetel ambangnya sebelum dipakai.

## 5. Kesimpulan yang bisa dipertanggungjawabkan

**Bekas hitam layak dijadikan kelas sendiri.** Datanya cukup, hasilnya stabil di
domain yang benar, dan sekarang tidak bisa muncul sama sekali.

**Bopeng belum layak.** Bukan karena label hilang, tetapi karena di domain selfie
hanya ada 40 petak uji dan 196 petak non-latih. Data sebanyak itu tidak cukup untuk
melatih maupun mengukur. Menarik data close-up dari acne9 dan keloid tidak menolong,
karena domainnya berbeda dan model belajar dari tekstur close-up yang tidak muncul
pada foto wajah utuh.

Yang dibutuhkan untuk bopeng bukan pelabelan dari nol, melainkan **menambah foto
selfie berisi bopeng**. Sumbernya foto wajah penuh dengan bekas jerawat, bukan
potongan close-up. Ini pekerjaan pengumpulan data, bukan anotasi ulang seluruh
dataset.

## 6. Langkah berikutnya

**Bisa dikerjakan sekarang.** Jadikan Bekas kelas ke-11, latih ulang model penuh,
sesuaikan aplikasi. Ini memberi kemampuan baru yang nyata tanpa menunggu bopeng.

**Butuh data dulu.** Untuk bopeng, kumpulkan foto selfie dengan bekas atrofik.
Setelah ada sekitar 300 sampai 500 petak di domain selfie, uji kelayakan ini diulang.
Kalau F1 naik mendekati Bekas, baru bopeng ikut dijadikan kelas.

**Jangan dilakukan.** Melatih model penuh dengan bopeng memakai data gabungan.
Angka latihnya akan terlihat bagus dan gagal di perangkat, persis seperti hasil
bagian 4.

## Berkas

| Berkas | Isi |
|---|---|
| `probe11.py` | Uji kelayakan 5 kelas pada petak selfie |
| `lesi3.py` | Uji tiga kelas tanpa Clear, sumber acnenew saja |
| `pool_bopeng.py` | Uji gabungan tiga sumber, hasilkan `gap_lesi_pool.npz` |
| `domain_check.py` | Pemisahan hasil per domain, pembongkar ilusi close-up |
| `tile_sep.py` | Konfusi tingkat petak, terdeploy versus probe |
| `eval11.py` | Evaluasi tingkat wajah |
| `outputs/condition_v31/hardneg/label_audit/probe11/` | Semua keluaran uji |
