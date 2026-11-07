# Modul Rekomendasi AFASkin

## `ingredient_mapping.csv` — matriks bahan aktif (knowledge base)

Satu baris = satu aturan: untuk `target` (kondisi kulit / tipe kulit / sensitif), bahan `ingredient`
**dianjurkan** (`recommended`) atau **dihindari** (`avoid`) dengan bobot 0–1.
Nama bahan harus sama dengan kunci di `src/config.py → ACTIVE_INGREDIENTS` (tabel sinonim).

> ⚠️ Ini **draf awal** yang disusun dari literatur umum dermatologi. Kelompok wajib memeriksa ulang
> setiap baris, melengkapi rujukan, dan sebaiknya mengonsultasikannya ke apoteker/dosen yang kompeten.

### Rujukan yang dipakai (cek & lengkapi di daftar pustaka)
- Zaenglein, A. L. et al. (2016). Guidelines of care for the management of acne vulgaris. *J Am Acad Dermatol*, 74(5), 945–973.
- Reynolds, R. V. et al. (2024). Guidelines of care for the management of acne vulgaris. *J Am Acad Dermatol*, 90(5), 1006.e1–1006.e30.
- Draelos, Z. D. et al. (2006). The effect of 2% niacinamide on facial sebum production. *J Cosmet Laser Ther*, 8(2), 96–101.
- Hakozaki, T. et al. (2002). The effect of niacinamide on reducing cutaneous pigmentation. *Br J Dermatol*, 147(1), 20–31.
- Telang, P. S. (2013). Vitamin C in dermatology. *Indian Dermatol Online J*, 4(2), 143–146.
- Kornhauser, A. et al. (2010). Applications of hydroxy acids. *Clin Cosmet Investig Dermatol*, 3, 135–142.
- Bylka, W. et al. (2013). Centella asiatica in cosmetology. *Postepy Dermatol Alergol*, 30(1), 46–49.
- Draelos, Z. D. & DiNardo, J. C. (2006). A re-evaluation of the comedogenicity concept. *J Am Acad Dermatol*, 54(3), 507–512.
- Berk, D. R. & Bayliss, S. J. (2008). Milia: a review and classification. *J Am Acad Dermatol*, 59(6), 1050–1063.
- de Groot, A. C. (2019). Fragrances: contact allergy and other adverse effects. *Dermatitis*.
- Draelos, Z. D. (2018). The science behind skin care: Moisturizers. *J Cosmet Dermatol*, 17(2), 138–144.

Rincian bibliografi di atas ditulis dari ingatan, jadi **verifikasi tiap entri** (DOI, volume, halaman) sebelum dipakai di laporan.
