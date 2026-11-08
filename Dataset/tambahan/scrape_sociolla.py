"""Scraper katalog skincare brand lokal dari Sociolla (untuk model rekomendasi AFASkin).

Mengambil data yang sama dengan yang ditampilkan halaman produk sociolla.com (dipanggil oleh situs itu sendiri):
  * produk : nama, brand & negara asal brand, kategori, harga, ingredients (INCI), deskripsi, statistik rating;
  * ulasan : tipe kulit pengulas, rating (total & per aspek), rekomendasi, repurchase, lama pemakaian, teks.

Etika & privasi:
  * pelan (default 1 permintaan/detik) dengan User-Agent yang jelas; hasil di-cache sehingga tidak mengulang permintaan;
  * ulasan TIDAK menyimpan nama, username, foto, atau ID asli pengguna. ID pengguna diganti hash satu arah
    (hanya supaya ulasan dari orang yang sama bisa dikenali untuk collaborative filtering);
  * data hanya untuk tugas kuliah (non-komersial). Cantumkan sumber "Sociolla (sociolla.com)" di laporan.

Pemakaian (dari folder ini):
    python scrape_sociolla.py                       # produk + ulasan (maks 300 ulasan terbaru/produk)
    python scrape_sociolla.py --max-reviews 0       # produk saja
    python scrape_sociolla.py --delay 1.5           # lebih pelan
Hasil: sociolla_local/products.csv, sociolla_local/reviews.csv (+ cache/ untuk melanjutkan kalau terputus).
"""
import argparse
import csv
import hashlib
import html
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "sociolla_local"
CACHE = OUT / "cache"
UA = "AFASkin-student-project/1.0 (IPB University ML course; non-commercial)"
CATALOG = "https://catalog-api2.sociolla.com/v3/products"
REVIEWS = "https://soco-api.sociolla.com/reviews"
SKINCARE_CAT = 140                      # kategori induk "Skincare" di Sociolla
# Brand yang beredar luas & dipasarkan sebagai brand lokal, tapi tercatat negara lain di Sociolla
EXTRA_BRANDS = ["Skintific", "Glad2Glow", "The Originote"]
PRODUCT_FIELDS = ("id,my_sociolla_sql_id,name,slug,url_sociolla,brand,default_category,categories,ingredients,"
                  "description,how_to_use,min_price,max_price,price_range,review_stats,is_active_in_sociolla,is_in_stock,"
                  "default_combination,combinations")   # harga baru terisi kalau field kombinasi ikut diminta
SALT = "afaskin-2026"
PAGE = 20                               # API ulasan mengembalikan maksimal 20 per permintaan

_last = [0.0]


def get_json(url, delay):
    """GET dengan jeda minimum antar permintaan dan 3x percobaan ulang."""
    for attempt in range(3):
        wait = delay - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # jaringan putus / 5xx: tunggu lalu ulangi
            print(f"  gagal ({e}), ulang {attempt + 1}/3")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Gagal mengambil {url}")


def q(obj):
    return urllib.parse.quote(json.dumps(obj, separators=(",", ":")))


def plain(text):
    """HTML -> teks polos."""
    if not text:
        return ""
    text = re.sub(r"<br\s*/?>|</p>|</li>", "\n", text)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", text)).strip()


def list_products(flt, delay):
    out, skip = [], 0
    while True:
        url = f"{CATALOG}?skip={skip}&limit=100&fields={PRODUCT_FIELDS}&filter={q(flt)}"
        batch = get_json(url, delay).get("data", [])
        out += batch
        print(f"  {len(out)} produk")
        if len(batch) < 100:
            return out
        skip += 100


def cover_image(p):
    """URL gambar utama produk dari kombinasi default (is_cover), atau yang pertama ada.

    API Sociolla menyimpan gambar di tiap kombinasi varian, bukan di level produk,
    jadi tanpa ini foto produk ikut terbuang seperti pada ekspor sebelumnya.
    """
    combos = p.get("combinations") or [p.get("default_combination") or {}]
    urls = [im.get("url") for c in combos for im in (c.get("images") or []) if im.get("url")]
    covers = [im.get("url") for c in combos for im in (c.get("images") or [])
              if im.get("url") and im.get("is_cover")]
    return (covers or urls or [""])[0]


def product_row(p):
    b, rs = p.get("brand") or {}, p.get("review_stats") or {}
    stars = rs.get("average_rating_by_types") or {}
    return {
        "product_id": p["id"], "sociolla_id": p.get("my_sociolla_sql_id"), "name": p.get("name"),
        "brand": b.get("name"), "brand_country": b.get("country"),
        "image_url": cover_image(p),
        "category": (p.get("default_category") or {}).get("name"),
        "categories": "|".join(c.get("name", "") for c in p.get("categories") or []),
        "price_min": p.get("min_price"), "price_max": p.get("max_price"),
        "rating": rs.get("average_rating"), "total_reviews": rs.get("total_reviews"),
        "recommended_count": rs.get("total_recommended_count"),
        "repurchase_yes": rs.get("total_repurchase_yes_count"), "repurchase_maybe": rs.get("total_repurchase_maybe_count"),
        "repurchase_no": rs.get("total_repurchase_no_count"),
        "star_effectiveness": stars.get("star_effectiveness"), "star_texture": stars.get("star_texture"),
        "star_packaging": stars.get("star_packaging"), "star_value_for_money": stars.get("star_value_for_money"),
        "size": (((p.get("default_combination") or {}).get("attributes") or {}).get("size") or {}).get("name"),
        "in_stock": p.get("is_in_stock"),
        "ingredients": plain(p.get("ingredients")), "description": plain(p.get("description")),
        "how_to_use": plain(p.get("how_to_use")),
        "url": (p.get("url_sociolla") or "").split("?")[0],
    }


def review_row(r, product_id):
    u = r.get("user") or {}
    uid = u.get("id") or ""
    return {
        "review_id": hashlib.sha256((SALT + str(r.get("_id"))).encode()).hexdigest()[:16],
        "product_id": product_id,
        "user_hash": hashlib.sha256((SALT + uid).encode()).hexdigest()[:16] if uid else "",
        "skin_types": "|".join(s.get("name", "") for s in u.get("skin_types") or []),
        "rating": r.get("average_rating"), "star_effectiveness": r.get("star_effectiveness"),
        "star_texture": r.get("star_texture"), "star_packaging": r.get("star_packaging"),
        "star_value_for_money": r.get("star_value_for_money"),
        "is_recommended": r.get("is_recommended"), "is_repurchase": r.get("is_repurchase"),
        "duration_of_used": r.get("duration_of_used"), "is_verified_purchase": r.get("is_verified_purchase"),
        "created_at": r.get("created_at"), "text": (r.get("details") or "").replace("\r", " ").strip(),
    }


def fetch_reviews(sociolla_pid, max_reviews, delay, skip=0):
    rows = []
    flt = {"is_published": True, "elastic_search": True, "product_id": sociolla_pid}
    while len(rows) < max_reviews:
        n = min(PAGE, max_reviews - len(rows))
        batch = get_json(f"{REVIEWS}?filter={q(flt)}&sort=-created_at&limit={n}&skip={skip}", delay).get("data", [])
        rows += batch
        if len(batch) < n:
            break
        skip += n
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=1.0, help="detik minimum antar permintaan")
    ap.add_argument("--max-reviews", type=int, default=300, help="ulasan terbaru per produk (0 = tanpa ulasan)")
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)

    cat_file = CACHE / "products_raw.json"
    if cat_file.exists():
        products = json.loads(cat_file.read_text(encoding="utf-8"))
    else:
        print("Daftar produk skincare brand Indonesia:")
        products = list_products({"categories.my_sociolla_sql_id": SKINCARE_CAT, "brand.country": "indonesia"}, a.delay)
        print("Brand tambahan:", ", ".join(EXTRA_BRANDS))
        products += list_products({"categories.my_sociolla_sql_id": SKINCARE_CAT,
                                   "brand.name": {"$in": EXTRA_BRANDS}}, a.delay)
        products = list({p["id"]: p for p in products}.values())
        cat_file.write_text(json.dumps(products, ensure_ascii=False), encoding="utf-8")
    rows = [product_row(p) for p in products]
    write_csv(OUT / "products.csv", rows)
    print(f"products.csv: {len(rows)} produk, {len({r['brand'] for r in rows})} brand")

    if a.max_reviews <= 0:
        return
    rdir = CACHE / "reviews"
    rdir.mkdir(exist_ok=True)
    reviews = []
    for i, p in enumerate(products):
        f = rdir / f"{p['id']}.json"
        raw = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        need = min(a.max_reviews, (p.get("review_stats") or {}).get("total_reviews") or 0)
        # Ambil (sisa) ulasan kalau cache belum mencapai target. Cache yang berhenti di kelipatan PAGE berarti
        # sebelumnya terpotong (batas halaman / --max-reviews), bukan karena ulasannya habis.
        if len(raw) < need and (not f.exists() or (raw and len(raw) % PAGE == 0)):
            more = fetch_reviews(p["id"], need - len(raw), a.delay, skip=len(raw))
            # Simpan hanya field yang dipakai (tanpa data pribadi); buang duplikat kalau ada ulasan baru masuk
            seen = {r["review_id"] for r in raw}
            raw += [x for x in (review_row(r, p["id"]) for r in more) if x["review_id"] not in seen]
            f.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        reviews += raw
        if i % 50 == 0:
            print(f"  ulasan: produk {i + 1}/{len(products)} | {len(reviews)} ulasan")
    write_csv(OUT / "reviews.csv", reviews)
    print(f"reviews.csv: {len(reviews)} ulasan")


if __name__ == "__main__":
    main()
