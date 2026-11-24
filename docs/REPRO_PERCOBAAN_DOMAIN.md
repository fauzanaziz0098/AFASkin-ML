# Reproduksi percobaan head domain

Semua skrip ada di `C:/Users/fauza/AppData/Local/hermes/cache/scratch/`. Jalankan
dari akar repo ML dengan venv proyek.

```bash
cd 'D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL'
PY='/c/Users/fauza/afaskin-venv/Scripts/python.exe'
```

## 1. Ukur biaya CPU (dasar keputusan tidak memakai Colab)

```bash
$PY -u 'C:/Users/fauza/AppData/Local/hermes/cache/scratch/ukur_biaya3.py'
```

Keluaran acuan: 192,3 ms/petak, 416 menit untuk 129.799 petak, atau 6,9 jam satu
kali lewat. Alasan head-only dipilih.

## 2. Pembobotan kelas pada himpunan uji seimbang

```bash
$PY -u 'C:/Users/fauza/AppData/Local/hermes/cache/scratch/uji_bobot_head.py'
```

Keluaran acuan: macro-F1 0,7183 / 0,7127 / 0,7190 untuk tanpa bobot, seimbang,
akar. Selisih derau, jadi bukan ini penyebabnya.

## 3. Pemisahan jerawat, bekas, bopeng di domain aplikasi

```bash
$PY -u 'C:/Users/fauza/AppData/Local/hermes/cache/scratch/pisah_domain.py'
```

Keluaran acuan: lima kelas dengan Clear macro-F1 0,377; tiga lesi tanpa Clear
macro-F1 0,575 (Acne 0,679, Bekas 0,763, Scars 0,282).

## 4. Bandingkan head terdeploy dengan head domain pada petak uji

```bash
$PY -u 'C:/Users/fauza/AppData/Local/hermes/cache/scratch/banding_head.py'
```

Keluaran acuan: petak lesi terbaca Clear 867/1.840 menjadi 323/1.840.

## 5. Latih head domain dengan tiga seed, rakit model penuh

```bash
$PY -u 'C:/Users/fauza/AppData/Local/hermes/cache/scratch/ganti_head_domain.py'
```

Keluaran acuan: akurasi lesi 0,4862 ± 0,0245; model tersimpan di
`outputs/condition_v31/hardneg/ft_domain/`.

## 6. Ekspor dan verifikasi bobot

```bash
$PY -u 'C:/Users/fauza/AppData/Local/hermes/cache/scratch/ekspor_domain2.py'
```

Keluaran acuan: 106 lapis identik, 0 berbeda, TFLite selisih 0,0000, argmax sama
100%.

## 7. Simulasi per wajah, sapuan gate, gerbang tanpa argmax, kalibrasi suhu

```bash
$PY -u 'C:/Users/fauza/AppData/Local/hermes/cache/scratch/simulasi_app.py'
$PY -u 'C:/Users/fauza/AppData/Local/hermes/cache/scratch/sweep_gate.py'
$PY -u 'C:/Users/fauza/AppData/Local/hermes/cache/scratch/gate_ranking.py'
$PY -u 'C:/Users/fauza/AppData/Local/hermes/cache/scratch/kalibrasi_suhu.py'
```

Keluaran acuan ada di `logs/ml/` dengan nama yang sama, dan ringkasannya di
`docs/PERCOBAAN_HEAD_DOMAIN.md`.

## Catatan teknis

- Memuat model `.keras` repo ini butuh dua kelas kustom: `CaffePreprocess` dari
  `src/train_condition_v3.py` dan `L2Norm` yang didefinisikan ulang. Tanpa
  keduanya, Keras melempar `Could not locate class`.
- Di Keras 3, `layer.output_shape` sudah tidak ada; pakai
  `layer.output.shape`.
- `EarlyStopping` tidak mengenal `val_sparse_categorical_accuracy` pada model
  dengan `metrics=['accuracy']`; pakai `val_accuracy`.
- Jangan menebak geometri petak dari kolom `x`, `y`, `s` di `tiles11.csv` untuk
  memotong ulang gambar: hasilnya kotak yang salah dan sempat memicu
  `DecompressionBombError`. Verifikasi bobot lapis demi lapis lebih dapat
  dipercaya.
