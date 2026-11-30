# Skrip eksperimen

Folder ini berisi skrip yang dipakai untuk mengukur sesuatu, lalu hasilnya
dikutip di laporan. Skrip di sini **bukan** bagian pipeline. Pipeline ada di
`notebooks/` dan `src/`, penjelasannya di `docs/PIPELINE_ML_DAN_FUSION.md`.

Aturannya sederhana. Kalau sebuah skrip masih dipakai untuk memeriksa atau
mereproduksi angka yang ada di laporan, ia tinggal di sini. Kalau tidak, ia
dipindah ke `arsip/eksperimen/kode/` dan tidak ikut repo.

Skrip di sini memakai path relatif terhadap akar repo, jadi jalankan dari akar
repo:

```
python scripts/eksperimen/ambang_enam_kelas.py
```

Beberapa membutuhkan berkas besar (data mentah atau model di
`outputs/condition_v31/`) sehingga hanya bisa jalan di mesin yang masih menyimpan
artefak itu. Kalau gagal karena berkas tidak ditemukan, itu tandanya artefaknya
tidak ada, bukan skripnya rusak.

## Daftar skrip

33 berkas, diurutkan menurut nama. Keterangan diambil dari kalimat
pembuka masing-masing berkas.

| Skrip | Isi |
|---|---|
| `ambang_enam_kelas.py` | Cari ambang untuk enam kelas yang belum punya ambang sendiri. |
| `audit_label_spot.py` | Apakah label `spot` sebenarnya tahi lalat? |
| `banding_head.py` | Bandingkan head terdeploy dengan head yang dilatih memakai label domain aplikasi. |
| `build_table.py` | Build the model comparison table from real artefacts only. |
| `cari_bekas_lolos.py` | Cari foto wajah berbekas yang lolos gerbang kualitas aplikasi. |
| `cek_urutan_kelas.py` | Periksa urutan kelas acnenew dan pastikan label audit sebelumnya benar. |
| `domain_check.py` | Honesty check on the pooled 3-class result. |
| `ekspor_domain2.py` | Ekspor model head-domain ke TFLite dan buktikan tidak ada yang berubah diam-diam. |
| `enam_kelas_selfie.py` | Enam kelas lain di wajah selfie: apakah muncul, sering, dan salah? |
| `eval11.py` | Face-level evaluation for the 5-class probe. No retraining. |
| `face_rate.py` | How much of acne9 is actually usable as app-domain tile material? |
| `ganti_head_domain.py` | Ganti head model terdeploy dengan head yang dilatih memakai label domain aplikasi. |
| `gate_ranking.py` | Gerbang tanpa syarat argmax: pakai kemampuan ranking, bukan pemenang tunggal. |
| `gerbang_kualitas.py` | Gerbang kualitas mana yang menolak foto hanya_bekas? |
| `jarak_closeup.py` | Berapa dekat pengguna harus memotret agar mode close-up berfungsi? |
| `kalibrasi_suhu.py` | Kalibrasi suhu untuk head domain, lalu bandingkan lagi di level wajah. |
| `lesi3.py` | Decisive test: remove Clear entirely and ask how well three lesion classes can |
| `lesion_fraction.py` | Measure the lesion fraction at inference vs in training. |
| `oracle_crop.py` | Upper bound: if we crop AROUND THE LESION (oracle), can the deployed model |
| `pilih_skenario.py` | Pilih foto uji untuk tiap skenario, memakai urutan kelas yang benar. |
| `pisah_domain.py` | Pisahkan jerawat, bekas hitam, dan bopeng pada petak domain aplikasi. |
| `pool_bopeng.py` | Does pooling bopeng from all three sources fix the weakest class? |
| `probe11.py` | Feasibility probe: can the frozen backbone separate bopeng / bekas hitam / jerawat? |
| `setel_skintype.py` | Setel ulang T_fusion dan alpha tipe kulit pada kondisi aplikasi yang sebenarnya. |
| `simulasi_app.py` | Simulasi perilaku aplikasi per wajah: model lama vs model baru. |
| `sweep_gate.py` | Cari ambang gate yang adil untuk kedua model, dinilai di level wajah. |
| `telusuri_petak.py` | Mengapa wajah hanya_bekas menghasilkan 1 petak dari ~90 yang seharusnya? |
| `test_all_classes.py` | Can the deployed model classify all ten classes AT ALL? |
| `tile_sep.py` | Tile-level separation test: on tiles that actually contain a lesion, can the |
| `twostage2.py` | Two-window scoring on the selfie domain, with the correct feature source. |
| `uji_bobot_head.py` | Apakah pembobotan kelas memperbaiki macro-F1 pada himpunan uji standar? |
| `uji_petak_resmi.py` | Evaluasi model terpasang pada petak uji resmi proyek (harness proyek sendiri). |
| `ukur_biaya3.py` | Ukur biaya satu kali lewat backbone pada petak 224 di CPU. |
