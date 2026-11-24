# Skrip eksperimen

Semua skrip di sini bekerja pada repo ini saja. Tidak ada yang menulis ke luar
folder `D:\Document Kuliah\Kuliah\Semester5\PM (Pembelajaran Mesin) - ML\PJBL`.

Keluaran skrip ditulis ke `logs/eksperimen/`. Berkas pendukung ada di `data/`.
Kunci API dibaca dari `.secrets/roboflow_api_key` yang tidak ikut repo.

## Kelompok skrip

| Kelompok | Skrip | Kegunaan |
|---|---|---|
| Label dan audit | `pool_bopeng.py`, `pick_bopeng.py`, `contact_scar*.py`, `diag3.py`, `cakupan` terkait | Memeriksa isi kotak anotasi dan memisahkan bekas hitam dari bopeng |
| Latih head | `train_head_f7.py`, `train_all10.py`, `ganti_head_domain.py`, `lesi3.py`, `probe11.py` | Latih ulang head pada fitur GAP yang tersimpan, tanpa melewati backbone |
| Evaluasi | `test_all_classes.py`, `banding_head.py`, `pisah_domain.py`, `simulasi_app.py`, `sweep_gate.py`, `gate_ranking.py`, `kalibrasi_suhu.py`, `uji_area_acne.py` | Akurasi per kelas, perilaku per wajah, dan sapuan ambang gate |
| Kalibrasi | `refit_deployed.py`, `refit_repaired.py`, `refit_final.py`, `skintype_conf.py`, `kalibrasi_suhu.py` | Menyetel kurva keyakinan dan suhu |
| Ekspor | `ekspor_domain2.py`, `strip_optimizer.py`, `build_folder4.py`, `rebuild_folder4_min.py` | Menghasilkan TFLite dan paket pengumpulan |
| Dataset | `rf_probe.py`, `rf_unduh.py`, `inspect_acne04.py`, `face_rate.py`, `tiles_acne9.py` | Menelusuri kandidat dataset dan mengunduh lewat Roboflow |
| Utilitas | `ukur_biaya3.py`, `perbaiki_path.py`, `nb_summary.py`, `check_nb08.py`, `verify_revert.py` | Mengukur biaya CPU, memeriksa notebook, dan merapikan path |

## Menjalankan

```bash
cd 'D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL'
PY='/c/Users/fauza/afaskin-venv/Scripts/python.exe'
$PY -u scripts/eksperimen/<nama_skrip>.py
```

Skrip yang membutuhkan kunci Roboflow menerimanya sebagai argumen path:

```bash
$PY -u scripts/eksperimen/rf_unduh.py .secrets/roboflow_api_key
```

## Catatan

- Skrip ini tidak diimpor oleh aplikasi maupun oleh `src/`. Aplikasi hanya
  membaca `assets/ml/`.
- `logs/eksperimen/gambar/` berisi tangkapan layar dan gambar pembanding dari
  pemeriksaan sebelumnya.
- `Dataset/lesi_langka/` berisi dataset Roboflow yang diunduh lewat
  `rf_unduh.py`. Ukurannya besar, jadi tidak ikut repo bila sudah ada di
  `.gitignore`.
