"""Kemas data modul rekomendasi menjadi outputs/packages/afaskin_reco_local.zip untuk notebook 06 (Google Colab).

Sumber: katalog skincare brand lokal Sociolla (Dataset/sociolla_local, hasil scrape_sociolla.py).
Isi zip:
  products.csv              produk: nama, brand, kategori Sociolla, harga Rp, ingredients INCI, deskripsi, statistik rating
  reviews_compact.csv.gz    ulasan TANPA teks: product_id, author_id (hash), rating, rating efektivitas, rekomendasi,
                            repurchase, profil kulit pengulas (tipe & masalah kulit), lama pemakaian, waktu
  ingredient_mapping.csv    matriks bahan aktif (recommender/)
  config.py, data_utils.py  tabel sinonim & fungsi bantu (src/)
  recommender_upgrade.py    evaluator eksperimen pemeringkatan (src/)

Jalankan dari root proyek:  python src/make_reco_package.py
"""
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Dataset" / "sociolla_local"
OUT = ROOT / "data" / "processed" / "reco_local"

if __name__ == "__main__":
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    shutil.copy(SRC / "products.csv", OUT / "products.csv")
    rv = pd.read_csv(SRC / "reviews.csv").drop(columns=["text", "review_id"]).rename(
        columns={"user_hash": "author_id", "created_at": "submission_time"})
    rv.to_csv(OUT / "reviews_compact.csv.gz", index=False, compression="gzip")
    shutil.copy(ROOT / "recommender" / "ingredient_mapping.csv", OUT / "ingredient_mapping.csv")
    for f in ["config.py", "data_utils.py", "recommender_upgrade.py"]:
        shutil.copy(ROOT / "src" / f, OUT / f)
    packs = ROOT / "outputs" / "packages"
    packs.mkdir(parents=True, exist_ok=True)
    z = shutil.make_archive(str(packs / "afaskin_reco_local"), "zip", OUT)
    print(f"{len(pd.read_csv(OUT / 'products.csv')):,} produk | {len(rv):,} ulasan | "
          f"{Path(z).name}: {Path(z).stat().st_size / 1e6:.1f} MB")
