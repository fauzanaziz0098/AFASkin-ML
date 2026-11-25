# Uji lima skenario wajah

Lima skenario diuji di Pixel_8 dengan APK produksi (`USE_MOCK=false`), memakai
foto dari acnenew yang labelnya dipilih menurut urutan kelas yang benar
(`acne, mole1, mole2, pimple, scar, spot`). Pemilihan foto dan pemeriksaannya
ada di `scripts/eksperimen/pilih_skenario.py`; setiap foto juga diperiksa dengan
`vision_analyze` sebelum diuji, supaya model tidak disalahkan atas foto yang
salah pilih.

## Ringkasan hasil

| Skenario | Kondisi tampil | Kotak di peta | Putusan |
|---|---|---:|---|
| Hanya jerawat | Acne | ada | **benar** |
| Hanya bekas | Birthmark (2 percobaan) atau Acne | ada | **salah** |
| Jerawat + bekas | Acne saja | 2 kotak Acne | **hanya sebagian** |
| Jerawat 1 titik di dahi | *(tidak tampil)* | tidak ada | **gagal** |
| Tahi lalat saja | Birthmark **dan Acne** | ada | **sebagian salah** |

## 1. Wajah hanya berjerawat

Foto: 26 kotak jerawat, tanpa bekas. Hasil: **Acne tampil**, bukti top-4 0,434,
106 petak, 7,4 detik. Benar.

## 2. Wajah hanya berbekas

Ini yang paling banyak makan waktu, dan hasilnya **salah**.

Foto pertama (14 kotak bekas) **ditolak aplikasi** dengan "Foto perlu diambil
ulang". Penyebabnya bukan wajahnya buruk: `scripts/eksperimen/gerbang_kualitas.py`
menunjukkan foto itu hanya menghasilkan **1 petak** dari 301 kandidat, sedangkan
gerbang menuntut minimal 3. Penelusuran di `telusuri_petak.py`: 179 kandidat
gugur karena di luar topeng wajah, dan **121 (40%) gugur karena penyaring warna
kulit** — foto itu bercahaya hangat dan pipinya memerah, sehingga `skin_stats`
menilainya bukan kulit.

Dua foto pengganti yang lolos gerbang (106 dan 101 petak, 9 dan 10 kotak bekas)
memberi hasil:

| Foto | Acne top-4 | Scars top-4 | Tampil |
|---|---:|---:|---|
| `hanya_bekas_1` | 0,482 | 0,040 | **Acne** (salah) |
| `hanya_bekas_2` | 0,190 | 0,054 | **Birthmark** (salah) |

Tangkapan layar `hanya_bekas_2` menunjukkan **"Tanda lahir 4"** dengan 4 kotak di
peta. Bekas jerawatnya terbaca sebagai tanda lahir. Bukti Scars hanya 0,04–0,05,
jauh di bawah ambang 0,16.

**Kesimpulan:** wajah yang hanya berbekas **tidak** dikenali sebagai bekas.
Model memilih Acne atau Birthmark, tidak pernah Scars.

## 3. Wajah berjerawat dan berbekas

Foto: 24 kotak campuran. Hasil: **Acne saja** yang tampil, bukti 0,929 — paling
kuat dari semua uji. Tangkapan layar menunjukkan **"Jerawat 2"** dengan 2 kotak
merah di pipi dan rahang.

**Kesimpulan:** dua lesi berbeda **tidak** terklasifikasi sebagai dua kondisi
berbeda. Yang dominan (Acne) menang, dan bekasnya hilang. Bukti Scars 0,054.

## 4. Jerawat satu titik di dahi

Foto: satu kotak jerawat di dahi, tanpa lesi lain. Hasil: **tidak ada kondisi
yang tampil**. Bukti top-4 Acne 0,298, di bawah ambang 0,34. Bukti visual:
97 petak, semuanya dinilai Clear.

Perlu dicatat jujur: `vision_analyze` atas foto itu juga menyebut bintik di dahi
"sulit dipastikan jerawat, mungkin tahi lalat". Jadi kegagalan ini **sebagian
karena fotonya ambigu**, bukan semata karena model.

## 5. Tahi lalat saja

Foto: 4 kotak mole, tanpa jerawat atau bekas. Hasil: **Birthmark tampil** (bukti
0,897) — benar — tetapi **Acne juga tampil** (bukti 0,608) — salah. Enam petak
dinilai Acne, 19 dinilai Birthmark.

**Kesimpulan:** tanda lahir dikenali sebagai tanda lahir, tetapi jerawat ikut
muncul padahal tidak ada. Inilah masalah "bukti Acne pada kulit normal" yang
sudah terukur sebelumnya (0,364 median pada wajah bertahi lalat).

## Yang perlu diperbaiki, menurut urutan dampak

1. **Model tidak punya konsep bekas jerawat di foto selfie.** Bukti Scars hanya
   0,04–0,05 pada wajah berbekas, sementara ambangnya 0,16. Ini bukan soal
   ambang: menurunkannya akan membuat semua wajah menampilkan Scars.
2. **Bukti Acne terlalu tinggi pada kulit normal** (0,608 pada wajah bertahi
   lalat). Jerawat muncul di wajah yang tidak berjerawat.
3. **Penyaring warna kulit terlalu ketat untuk cahaya hangat.** 40% petak gugur
   pada satu foto yang jelas tajam dan berwajah satu. Ini bisa diperbaiki tanpa
   data baru: `skin_min` 0,6 dan aturan rasio warnanya layak ditinjau ulang,
   karena foto dengan pencahayaan hangat (umum di Indonesia) akan sering
   ditolak sebelum model sempat menilai apa pun.

Nomor 3 adalah satu-satunya yang bisa dikerjakan tanpa data latih baru, dan
dampaknya nyata: foto yang seharusnya bisa dianalisis malah ditolak.

## Berkas

- `scripts/eksperimen/pilih_skenario.py` — memilih foto per skenario dari label
- `scripts/eksperimen/gerbang_kualitas.py` — gerbang mana yang menolak sebuah foto
- `scripts/eksperimen/telusuri_petak.py` — berapa petak gugur dan karena apa
- `scripts/eksperimen/cari_bekas_lolos.py` — mencari foto berbekas yang lolos gerbang
- `scripts/eksperimen/satu_foto_screenshot.py` — jalankan satu foto + tangkapan layar
- `logs/eksperimen/emu_ver_results.jsonl` — hasil kelima skenario
- `logs/eksperimen/emu_ver_results_bekas.jsonl` — hasil dua foto bekas pengganti
- `logs/eksperimen/gambar/skenario_*.png` — tangkapan layar hasil
