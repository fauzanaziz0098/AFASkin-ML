# Catatan backend FastAPI (sudah tidak dipakai)

> **Status: arsip.** Folder `app/backend/` sudah dihapus dari repo ini. Aplikasi Flutter
> sekarang menjalankan seluruh inferensi di perangkat (`flutter_litert` untuk CNN,
> MediaPipe/ML Kit untuk face mesh), jadi tidak ada lagi server yang dipanggil lewat HTTP.
> Model untuk aplikasi dihasilkan `src/export_tflite.py` menjadi `app/flutter/afaskin/assets/ml/`.
>
> Dokumen di bawah dipertahankan karena memuat hasil pengujian yang dipakai di laporan,
> terutama pada bagian Implementasi Aplikasi dan Keterbatasan. Perintah menjalankan server
> dan `--dart-define=API_BASE_URL` di bagian akhir sudah tidak berlaku.

# Backend AFASkin (FastAPI)

Server inferensi untuk aplikasi Flutter di `app/flutter/afaskin`. Kontraknya sama dengan
`app/flutter/afaskin/tools/mock_server` (prefix `/api/v1`), tetapi di sini **model asli** dijalankan.

| Endpoint | Isi |
|---|---|
| `GET /health` | status + versi model |
| `GET /questionnaire` | kuesioner Q1–Q7 versi proposal (bobot fusion notebook 05 dihitung untuk pertanyaan ini) |
| `POST /analyze` | foto depan (`image`, wajib) + foto samping (`image_side_1`, `image_side_2`, opsional) + `payload` JSON → tipe kulit, kondisi kulit, ROI, info fusion; `422` kalau foto **depan** gagal *quality gate* |
| `GET /recommendations?analysis_id=&category=&max_price=` | produk hasil skor hybrid notebook 06, harga dalam Rupiah |
| `GET /products/{id}` | detail produk + daftar ingredients |

## Alur `POST /analyze`

```
foto selfie
 → MediaPipe Face Landmarker: deteksi wajah + quality gate (no_face, multiple_faces, face_too_small, blurry, too_dark, too_bright)
 → crop wajah 224×224 ────────────────→ CNN tipe kulit (notebook 03, ResNet50)  ─┐
 → 5 area kulit dipindai jendela kecil ─→ CNN kondisi kulit (notebook 04, ResNet50) ┤ agregasi patch → 1 distribusi per wajah
                                                                                  ↓
            late fusion dengan jawaban kuesioner (notebook 05: kalibrasi T + aturan geometrik, α tipe kulit 0,25, α kondisi 0,30)
                                                                                  ↓
            profil disimpan (data/analyses.json) → GET /recommendations memakai profil ini (notebook 06)
```

**Foto 3 sudut (depan + 2 samping)**
- Aplikasi memandu: foto depan (wajib), lalu menoleh ±30° ke satu sisi, lalu ke sisi lainnya (opsional, bisa dilewati).
  Urutan kiri/kanan bebas. Server menentukan pipi mana yang menghadap kamera dari posisi titik wajah (jarak hidung ke
  tepi wajah), lalu hanya memindai pipi itu (pipi yang menjauh terlalu miring).
- Patch dari semua foto digabung sebelum agregasi per wajah. Tipe kulit tetap dari foto depan saja, dan peta wajah (`rois`)
  dari foto depan.
- Foto samping yang gagal quality gate diabaikan tanpa membatalkan analisis. Field `views` di respons menunjukkan foto
  mana yang dipakai.
- Uji pada dataset `archive2` (30 orang × depan/kiri/kanan): 90/90 foto lolos deteksi wajah. Pemisahan subjek acne vs
  non-acne belum membaik secara signifikan (AUC depan 0,42; rata-rata 3 sudut 0,50), karena keterbatasan utamanya ada
  di generalisasi model kondisi kulit ke foto selfie, bukan di sudut foto. Waktu proses 3 foto ±8–12 detik di CPU laptop.

**Catatan desain**
- Model kondisi kulit dilatih dengan *patch* satu lesi, sedangkan pengguna mengirim foto seluruh wajah. Karena itu setiap
  area (dahi, pipi, hidung, dagu) dipindai dengan patch berukuran 15% lebar wajah. Skor tiap kelas lesi per wajah adalah
  rata-rata 3 patch dengan probabilitas tertinggi, sedangkan skor *Clear* adalah rata-rata semua patch. Parameternya
  ada di `afaskin_api/vision.py` dan `afaskin_api/main.py`.
- Kalibrasi dan α di notebook 05 di-tuning pada probabilitas *per patch*. Di sini dipakai pada probabilitas *per wajah*
  hasil agregasi, jadi ini sebuah pendekatan yang perlu disebut di keterbatasan.
- Kondisi ditampilkan bila probabilitas akhirnya ≥ 0,12 (maksimal 4 kondisi).
- Harga Sephora (USD) dikonversi dengan kurs perkiraan Rp16.000/USD (`recommender.py`).
- Respons `/analyze` punya field tambahan `debug` (probabilitas CNN sebelum fusion, jumlah patch, waktu proses), berguna
  untuk laporan. Aplikasi mengabaikan field ini.

## Menjalankan

Butuh Python 3.11/3.12 (TensorFlow belum mendukung 3.13+). Virtual environment sengaja dibuat di path pendek, karena path
panjang memicu error instalasi TensorFlow di Windows.

```bash
py -3.12 -m venv C:/Users/fauza/afaskin-venv
C:/Users/fauza/afaskin-venv/Scripts/python.exe -m pip install -r requirements.txt
```

**1. Siapkan model** (sekali saja, atau setiap kali hasil notebook di `PJBL/outputs/` diperbarui):

```bash
cd app/backend
C:/Users/fauza/afaskin-venv/Scripts/python.exe prepare_models.py
```

Script ini mengambil model dan konfigurasi dari zip hasil notebook di `PJBL/outputs/`, menyimpan ulang kedua model Keras
dalam float32 tanpa state optimizer (383 MB → 95 MB, dan lebih cepat di CPU), lalu mengunduh model MediaPipe ke `models/`.

**2. Jalankan server**:

```bash
cd app/backend
C:/Users/fauza/afaskin-venv/Scripts/python.exe -m uvicorn afaskin_api.main:app --host 0.0.0.0 --port 8000
```

Startup ±15 detik (memuat 2 model). Satu analisis ±2–4 detik di CPU laptop.

**3. Jalankan aplikasi Flutter ke server ini** (lihat juga README aplikasi):

```bash
cd app/flutter/afaskin
flutter run --dart-define=USE_MOCK=false --dart-define=API_BASE_URL=http://10.0.2.2:8000          # emulator Android
flutter run --dart-define=USE_MOCK=false --dart-define=API_BASE_URL=http://<IP-laptop>:8000      # HP fisik, Wi-Fi yang sama
```

Untuk HP fisik: izinkan port 8000 di Windows Firewall, dan pakai build **debug** (build release mewajibkan HTTPS).

## Uji

```bash
# test kontrak bawaan aplikasi (server harus sedang berjalan)
cd app/flutter/afaskin
AFASKIN_API=http://127.0.0.1:8000 flutter test test/integration
```

Sudah diuji 7 Nov 2026: 11 dari 12 foto wajah dataset lolos, 1 ditolak `no_face`. Hasil analisis, rekomendasi, filter
kategori/harga, dan detail produk berhasil di-*parse* oleh repository API aplikasi. Semua 108 test Flutter lolos.
