"""Rekomendasi produk: skor hybrid hasil notebook 06 + filter keamanan + penjelasan.

Skor produk = w_kondisi · relevansi kondisi + w_tipe · kecocokan tipe kulit (+ w_bahan · matriks bahan).
Relevansi kondisi (tag_*) dan kualitas per tipe kulit (quality_*) sudah dihitung oleh model Random Forest di
notebook 06 dan disimpan di catalog_scored.csv. Backend hanya menggabungkannya sesuai profil pengguna.
"""
import ast
import json
import re
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd

from .content import ACTIVE_TEXT, CONDITION_TEXT, SKIN_TEXT

USD_TO_IDR = 16_000          # kurs perkiraan untuk menampilkan harga Sephora dalam Rupiah
SKIN = ["dry", "normal", "oily"]
ACNE_GROUP = ["Acne", "Papular", "Purulent", "Cysts", "Blackhead", "Whitehead"]
CLASS_TO_TAG = {"Acne": {"acne": 1}, "Papular": {"acne": 1}, "Purulent": {"acne": 1}, "Cysts": {"acne": 1},
                "Blackhead": {"pores": 1, "acne": .5}, "Whitehead": {"pores": 1, "acne": .5},
                "Scars": {"dark_spots": 1, "texture": .5}, "Milium": {"texture": 1}, "Birthmark": {}, "Clear": {}}
TAG_TEXT = {"acne": "jerawat", "pores": "pori & komedo", "dark_spots": "noda gelap", "texture": "tekstur kulit",
            "redness": "kemerahan", "dryness": "kulit kering"}


def app_category(secondary, tertiary):
    """Kategori Sephora -> kategori aplikasi (cleanser, toner, serum, moisturizer, sunscreen)."""
    if tertiary == "Toners": return "toner"
    if secondary == "Cleansers" and tertiary in ("Face Wash & Cleansers", "Exfoliators", "Makeup Removers"): return "cleanser"
    if secondary == "Treatments": return "serum"
    if secondary == "Moisturizers" and tertiary != "Decollete & Neck Creams": return "moisturizer"
    if secondary == "Sunscreen" and tertiary == "Face Sunscreen": return "sunscreen"
    return None


def split_ingredients(text):
    """Teks ingredients -> daftar nama bahan (logika sama dengan src/data_utils.py)."""
    try:
        parts = ast.literal_eval(text)
    except Exception:
        parts = [text]
    parts = [parts] if isinstance(parts, str) else parts
    text = ", ".join(x for x in parts if not str(x).strip().endswith(":")).lower()
    text = re.sub(r"\(.*?\)", " ", text)
    return [re.sub(r"\s+", " ", t).strip(" .*") for t in re.split(r"[,;]", text) if t.strip(" .*")]


class Recommender:
    def __init__(self, model_dir: Path):
        cat = pd.read_csv(model_dir / "catalog_scored.csv")
        det = pd.read_csv(model_dir / "products_detail.csv")
        df = cat.merge(det, on="product_id", how="left")
        df["category"] = [app_category(s, t) for s, t in zip(df.secondary_category, df.tertiary_category)]
        df = df[df.category.notna()].copy()
        df["price_idr"] = (df.price_usd.fillna(0) * USD_TO_IDR / 1000).round().astype(int) * 1000
        df["ing_list"] = df.ingredients.fillna("").map(split_ingredients)
        self.df = df.set_index("product_id")
        self.actives = [c[4:] for c in cat.columns if c.startswith("has_")]
        self.mapping = pd.read_csv(model_dir / "ingredient_mapping.csv")
        self.synonyms = json.loads((model_dir / "synonyms.json").read_text(encoding="utf-8"))
        info = json.loads((model_dir / "recommender_info.json").read_text())
        self.w = info["weights(concern,skin,knowledge)"]
        self.info = info

    # ---------------------------------------------------------------- profil -> kebutuhan
    def avoid_set(self, p):
        targets = ["Sensitive"] if p["sensitive"] else []
        if sum(p["p_cond"].get(c, 0) for c in ACNE_GROUP) >= 0.3: targets.append("Acne")
        if p["p_cond"].get("Milium", 0) >= 0.3: targets.append("Milium")
        if p["p_skin"].get("dry", 0) >= 0.5: targets.append("Dry")
        m = self.mapping
        return set(m[m.target.isin(targets) & (m.role == "avoid")].ingredient)

    def need_targets(self, p):
        """{target matriks: bobot}: kondisi (p >= 0.1), tipe kulit, dan sensitif."""
        t = {c: v for c, v in p["p_cond"].items() if v >= 0.1 and c != "Clear"}
        t |= {s.capitalize(): v for s, v in p["p_skin"].items()}
        if p["sensitive"]: t["Sensitive"] = 1.0
        return t

    def need_vector(self, p):
        v = pd.Series(0.0, index=self.actives); src = {a: [] for a in self.actives}
        for tgt, w in self.need_targets(p).items():
            for r in self.mapping[self.mapping.target == tgt].itertuples():
                if r.ingredient in v.index and r.role == "recommended":
                    v[r.ingredient] += w * r.weight; src[r.ingredient].append((tgt, w))
        return v, src

    # ---------------------------------------------------------------- skor
    def score(self, p, category=None, max_price=None):
        df = self.df if category is None else self.df[self.df.category == category]
        tag_w = {}
        for c, pc in p["p_cond"].items():
            for t, v in CLASS_TO_TAG.get(c, {}).items(): tag_w[t] = tag_w.get(t, 0) + pc * v
        if p["sensitive"]: tag_w["redness"] = tag_w.get("redness", 0) + 0.5
        conc = (sum(df[f"tag_{t}"] * v for t, v in tag_w.items()) / sum(tag_w.values())) if tag_w else 0.5
        qual = sum(df[f"quality_{s}"] * p["p_skin"].get(s, 0) for s in SKIN)
        need, _ = self.need_vector(p)
        A = df[[f"has_{a}" for a in self.actives]].values.astype(float)
        know = (A @ need.values) / (np.linalg.norm(A, axis=1) * np.linalg.norm(need.values) + 1e-9)
        know = pd.Series(know, index=df.index).rank(pct=True)
        s = self.w[0] * conc + self.w[1] * qual + self.w[2] * know
        bad = [b for b in self.avoid_set(p) if f"has_{b}" in df.columns]
        ok = (df[[f"has_{b}" for b in bad]].sum(1) == 0) if bad else pd.Series(True, index=df.index)
        if max_price is not None: ok &= df.price_idr <= max_price
        return s[ok].sort_values(ascending=False)

    def recommend(self, p, category=None, max_price=None, per_category=3, limit=10):
        s = self.score(p, category, max_price)
        if category is None:   # beberapa produk teratas dari setiap kategori
            ids = [i for c in ["cleanser", "toner", "serum", "moisturizer", "sunscreen"]
                   for i in s[self.df.loc[s.index, "category"] == c].index[:per_category]]
            ids = sorted(ids, key=lambda i: -s[i])
        else:
            ids = list(s.index[:limit])
        items = [self.item(i, s[i], p) for i in ids]
        self._cross_warnings(items)
        return items

    # ---------------------------------------------------------------- penjelasan
    def matched_inci(self, pid, active):
        """Nama bahan asli di produk yang cocok dengan sinonim bahan aktif (per kata utuh, seperti detect_actives
        saat training; jadi 'glycerin' tidak cocok dengan 'ethylhexylglycerin')."""
        pats = [re.compile(rf"\b{re.escape(s)}\b") for s in self.synonyms.get(active, [])]
        return [x for x in self.df.at[pid, "ing_list"] if any(p.search(x) for p in pats)]

    def item(self, pid, score, p, detail=False):
        r = self.df.loc[pid]
        need, src = self.need_vector(p)
        good = [a for a in need[need > 0].sort_values(ascending=False).index if r[f"has_{a}"]]
        matched = sorted({x for a in good for x in self.matched_inci(pid, a)})
        reasons = []
        for a in good[:3]:
            who = sorted(src[a], key=lambda t: -t[1])[:2]
            names = [f"{(CONDITION_TEXT.get(t.lower(), (SKIN_TEXT.get(t.lower(), t.lower()),))[0])}"
                     + (f" ({w:.0%})" if t.lower() in CONDITION_TEXT else "") for t, w in who]
            reasons.append(f"{a}: {ACTIVE_TEXT.get(a, 'Bahan aktif yang relevan')}. Cocok untuk {' dan '.join(names)}.")
        top_skin = max(p["p_skin"], key=p["p_skin"].get)
        q = float(r[f"quality_{top_skin}"])
        if q >= 0.6:
            rating = f"rating {r.rating:.1f}".replace(".", ",") if pd.notna(r.rating) else "rating -"
            n_rev = f"{int(r.reviews) if pd.notna(r.reviews) else 0:,}".replace(",", ".")
            reasons.append(f"Disukai {SKIN_TEXT[top_skin]}: lebih baik dari {q:.0%} produk lain berdasarkan "
                           f"ulasan pengguna Sephora ({rating} dari {n_rev} ulasan).")
        item = {"id": pid, "name": r.product_name, "brand": r.brand_name, "category": r.category,
                "price": int(r.price_idr), "match_score": round(float(score), 3), "image_url": None,
                "matched_ingredients": matched, "reasons": reasons, "warnings": self._own_warnings(r, p)}
        if detail:
            item["ingredients"] = list(r.ing_list)
            item["source_url"] = f"https://www.sephora.com/search?keyword={quote_plus(r.brand_name + ' ' + r.product_name)}"
        return item

    def _own_warnings(self, r, p):
        w, has = [], {a for a in self.actives if r[f"has_{a}"]}
        if "Retinol" in has and has & {"AHA", "Salicylic Acid", "Benzoyl Peroxide"}:
            w.append("Kombinasi kuat: Produk ini mengandung retinoid dan asam eksfolian/benzoyl peroxide sekaligus. "
                     "Mulai 2–3 kali seminggu dan hentikan bila perih.")
        if has & {"Retinol", "AHA"}:
            w.append("Pakai sunscreen: Retinoid dan AHA membuat kulit lebih sensitif terhadap matahari.")
        if "Fragrance" in has and not p["sensitive"]:
            w.append("Mengandung pewangi: Lakukan patch test dulu bila kulitmu mudah iritasi.")
        return w

    def _cross_warnings(self, items):
        """Peringatan antar produk dalam satu daftar, mis. retinoid + AHA/BHA dipakai bersamaan."""
        has = {it["id"]: {a for a in self.actives if self.df.at[it["id"], f"has_{a}"]} for it in items}
        for it in items:
            if "Retinol" not in has[it["id"]]: continue
            others = [o["name"] for o in items if o["id"] != it["id"] and has[o["id"]] & {"AHA", "Salicylic Acid"}]
            if others:
                it["warnings"].append(f"Jangan dipakai bersamaan dengan produk ber-AHA/BHA: Termasuk {others[0]} di daftar ini. "
                                      "Pakai di malam yang berbeda agar kulit tidak iritasi.")
