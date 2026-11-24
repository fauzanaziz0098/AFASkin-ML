# Hasil unduhan dataset Roboflow: tidak dipakai untuk melatih

Kunci API Roboflow tersedia, dan tiga dataset kandidat di `Dataset/README_datasets.md`
memang menyebut kelas-kelas yang selama ini kosong (Papular, Purulent, Cysts,
Blackhead, Whitehead, Milium). Unduhan berhasil. Namun setelah diukur, **tidak
satupun layak dipakai**, dan alasannya bukan kualitas label.

## Yang berhasil diunduh

| Dataset | Gambar | Label | Kelas menurut Roboflow |
|---|---:|---:|---|
| `acnetypes6` (acne_types_detection v1) | 11.504 | 11.504 | Papule, Whiteheads, cyst, Blackheads, Pustule, Nodules |
| `sp6` (skin_problems_detection v1) | 4.650 | 4.650 | Acne-Mild, Milia, Blackhead, pustular, cystic, Rosacea |
| `faceskin13` | 85 | — | dilewati: terlalu kecil |

## Mengapa tetap tidak dipakai

Yang dibutuhkan bukan gambar berlabel, melainkan gambar berlabel **di domain
aplikasi**: lesi kecil di dalam foto wajah penuh, karena aplikasi memotong petak
224 px dari wajah.

Diukur dengan landmark MediaPipe yang sama yang dipakai aplikasi, 60 sampel acak
per dataset:

| Dataset | Ada wajah | Wajah lebar > 25% |
|---|---:|---:|
| `acnetypes6` | **0 / 60 (0,0%)** | 0,0% |
| `sp6` | **5 / 60 (8,3%)** | 8,3% |
| `acnenew` (pembanding) | 60 / 60 (100,0%) | 100,0% |

`acnetypes6` **tidak mengandung satu pun wajah**. Pemeriksaan visual atas enam
sampel memastikan: potret makro kulit, tanpa mata, hidung, mulut, atau garis
wajah. `sp6` hanya 8,3% berisi wajah, dan yang berisi wajah pun dekat crop.

Ini penting karena pola yang sudah terbukti sebelumnya: data close-up memberi
akurasi tinggi saat diuji pada close-up, lalu **tidak menular** ke selfie.
Menambahkan 16.000 gambar close-up akan menaikkan angka pada himpunan uji
close-up tanpa mengubah satu pun perilaku di HP.

## Biaya teknis yang ditemui

- `skinprob6` gagal diekstrak oleh pustaka Roboflow dengan `FileNotFoundError`
  karena nama berkasnya melewati batas 260 karakter Windows. Diakali dengan
  mengambil tautan ekspor lewat API lalu mengekstrak sendiri memakai awalan
  `\\?\`. Berhasil: 9.305 berkas.
- `data.yaml` pada `acnetypes6` rusak: teks README Roboflow ikut tertulis
  sebagai nama kelas (`'- collaborate with your team on computer vision
  projects'`), sehingga `nc: 9` tidak bisa dipercaya. Kelas sebenarnya harus
  diambil dari API (`project.classes`), bukan dari berkas itu.
- Enam sampel `acnetypes6` diperiksa dengan `vision_analyze` untuk memastikan
  bukan wajah, bukan hanya menyimpulkan dari angka.

## Kesimpulan

Dataset ini **tidak dimasukkan ke pelatihan** dan tidak mengubah model
terdeploy. Disimpan hanya sebagai bukti bahwa jalur "tambah dataset" sudah
dicoba dan gagal karena alasan domain, bukan karena tidak ada data.

Yang benar-benar dibutuhkan tetap satu hal: **foto wajah penuh berlabel lesi
langka**, terutama bopeng. Roboflow punya pencarian untuk itu, tetapi kelas
yang dicari harus datang dari proyek yang fotonya berisi wajah, bukan potret
makro kulit. Proyek seperti `acne-new` (yang dipakai sekarang) adalah contoh
yang benar: 100% wajah penuh, dengan kotak per lesi.
