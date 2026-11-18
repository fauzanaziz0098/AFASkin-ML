"""Bangun dataset patch kondisi kulit versi 3 (condition_v3).

Perubahan dari v2 (afaskin_condition_v2.zip):
  * patch_margin dinaikkan dari 0.5 ke 2.2 supaya lesi menempati ±31% patch,
    sama seperti patch yang dilihat aplikasi di HP (15% lebar wajah, lesi
    ±4,6% lebar wajah). Di v2 lesi mengisi ±67% patch sehingga model
    mengalami domain gap skala.
  * sumber baru: pimples-detection-14 (bbox, 10 kelas, ±4.600 gambar) dan
    acne-image-kaggle (folder, 5 kelas, ±4.600 gambar). Keduanya menambah
    kelas yang sebelumnya nol di data selfie: Blackhead, Cysts, Papular,
    Purulent, Whitehead, Milium.
  * Gambar Kaggle punya bingkai hitam ±80%; bagian klinisnya dipotong lalu
    ditempatkan pada ±31% patch di atas latar kulitnya sendiri (blur) supaya
    skalanya sama dengan patch aplikasi.

Split dihitung per foto asli (source_id) SEBELUM patch diekstrak, jadi satu
foto asli tidak bisa tersebar ke dua split. Hasil:
data/processed/condition_v3/<split>/<kelas>/*.jpg + manifest + zip.
"""
from __future__ import annotations

import json
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C
import data_utils as U
import selfie_patches as SP

OUT = C.PROCESSED_DIR / "condition_v3"
ZIP = C.PROCESSED_DIR / "afaskin_condition_v3.zip"

SPLITS = ["train", "valid", "test"]

PIMPLE_MAP = {
    "Pimples": "Acne",
    "blackhead": "Blackhead",
    "conglobata": "Cysts",
    "crystanlline": "Acne",
    "cystic": "Cysts",
    "folliculitis": "Papular",
    "keloid": "Scars",
    "milium": "Milium",
    "papular": "Papular",
    "purulent": "Purulent",
}
PIMPLE_NAMES = list(PIMPLE_MAP)

KAGGLE_MAP = {
    "Blackheads": "Blackhead",
    "Cyst": "Cysts",
    "Papules": "Papular",
    "Pustules": "Purulent",
    "Whiteheads": "Whitehead",
}

P = dict(
    seed=42,
    val_size=0.15,
    test_size=0.15,
    patch_size=224,
    patch_margin=2.2,          # lesi ±31% patch (domain aplikasi)
    min_box_px=12,
    min_patch_px=32,
    max_dark_frac=0.15,
    kaggle_frac=0.31,
    clear_per_image=2,
    clear_min_skin=0.6,
    # --- bagian B: acnenew (foto wajah penuh, domain selfie) ---
    selfie_scales=(0.8, 1.0, 1.25),     # variasi sisi patch terhadap patch aplikasi
    selfie_jitter=0.25,                 # lesi digeser acak di dalam patch
    selfie_min_box_rel=0.006,           # lesi < 0,6% lebar wajah dibuang
    selfie_clear_per_image=3,
    selfie_repeat={"Birthmark": 2, "Scars": 2},
    selfie_cap={"train": 4000, "valid": 900, "test": 900},
    # batas per kelas pada split train; valid & test proporsional (15%)
    train_cap={"Acne": 9000, "Papular": 6500, "Purulent": 5500, "Blackhead": 5500,
               "Clear": 7000, "Whitehead": 4500, "Milium": 3500, "Cysts": 3500,
               "Birthmark": 2800, "Scars": 2800},
    other_frac=0.15,
)


def collect_yolo(root: Path, names: list[str], mapping: dict[str, str], source: str) -> pd.DataFrame:
    """Metadat box (tanpa mengekstrak citra) untuk satu dataset YOLO."""
    imgs, boxes = U.index_yolo(root, names)
    out = []
    for img_path, g in boxes.groupby("image"):
        im = Image.open(img_path)
        W, H = im.size
        for i, r in enumerate(g.rename(columns={"class": "cls"}).itertuples()):
            cls = mapping.get(r.cls)
            if cls is None:
                continue
            out.append({"img": img_path, "i": i, "cls": cls,
                        "cx": r.x * W, "cy": r.y * H,
                        "side": max(max(r.w * W, r.h * H) * (1 + P["patch_margin"]),
                                    P["min_patch_px"]),
                        "box_px": round(max(r.w * W, r.h * H), 1),
                        "source": source, "source_id": f"{source}/{U.source_id(img_path)}"})
    return pd.DataFrame(out)


def collect_clear(imgs: pd.DataFrame, source: str) -> pd.DataFrame:
    return pd.DataFrame([{"img": r.path, "i": 0, "cls": "Clear", "source": source,
                          "source_id": f"{source}/{U.source_id(r.path)}"}
                         for r in imgs.itertuples()])


def kaggle_patch(im: Image.Image) -> Image.Image | None:
    """Potong bingkai hitam, lalu tempatkan foto klinis pada ±31% patch."""
    arr = np.asarray(im.convert("RGB"))
    mask = arr.mean(axis=2) > 25
    ys, xs = np.where(mask)
    if len(ys) < 200:
        return None
    inset = im.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    size = P["patch_size"]
    bg = inset.resize((size, size), Image.BICUBIC).filter(ImageFilter.GaussianBlur(16))
    side = max(8, int(size * P["kaggle_frac"]))
    fg = inset.copy()
    fg.thumbnail((side, side), Image.BICUBIC)
    bg.paste(fg, ((size - fg.width) // 2, (size - fg.height) // 2))
    return bg


def collect_selfie() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Foto acne-new (domain selfie). Satu baris per foto; patch dibuat saat ekstraksi.

    Patch-nya dipotong dengan `SP.make_patches` — persis seperti yang dilihat aplikasi
    di HP (sisi 15% lebar wajah, filter masker kulit, glare, dsb).
    """
    import yaml

    names = yaml.safe_load((C.ACNENEW_DIR / "data.yaml").read_text(encoding="utf-8"))["names"]
    imgs, boxes = U.index_yolo(C.ACNENEW_DIR, names)
    boxes["cls"] = boxes["class"].map(SP.CLASS_MAP)
    buang = int(boxes.cls.isna().sum())
    boxes = boxes.dropna(subset=["cls"])
    print(f"acnenew: {len(imgs)} foto | {len(boxes)} box | tak terpetakan {buang}", flush=True)

    cache_lm = C.PROCESSED_DIR / "acnenew_landmarks.json"
    LM = json.loads(cache_lm.read_text(encoding="utf-8")) if cache_lm.exists() else {}
    todo = [p for p in imgs.path if p not in LM]
    if todo:
        lm = SP.Landmarker(C.MODEL_CACHE)
        for k, path in enumerate(todo):
            n, pts = lm(np.asarray(Image.open(path).convert("RGB")))
            LM[path] = np.round(pts, 2).tolist() if n == 1 else None
            if k % 500 == 0:
                print(f"  landmark {k}/{len(todo)}", flush=True)
        cache_lm.write_text(json.dumps(LM), encoding="utf-8")

    imgs = imgs[imgs.path.map(lambda p: LM.get(p) is not None)].copy()
    print(f"  tepat satu wajah: {len(imgs)}", flush=True)

    # split per foto, distratifikasi kelas paling langka di foto itu
    freq = boxes.groupby("cls")["image"].nunique()
    strat = boxes.groupby("image")["cls"].agg(lambda x: min(set(x), key=freq.get)).rename("strat")
    imgs = imgs.merge(strat, left_on="path", right_index=True, how="left").fillna({"strat": "Clear"})
    imgs["split"] = U.split_by_group(imgs, group_col="source_id", label_col="strat",
                                     val_size=P["val_size"], test_size=P["test_size"],
                                     seed=P["seed"]).values
    leak = U.leakage_report(imgs)
    assert leak.foto_asli_sama.sum() == 0, "kebocoran foto selfie antar split!"

    df = pd.DataFrame({"img": imgs.path, "source_id": "acnenew/" + imgs.source_id,
                       "split": imgs.split})
    return df, boxes, LM


def cap(df: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    if len(df) <= limit:
        return df
    per = df.groupby("source")
    quota = (per.size() / len(df) * limit).round().astype(int).clip(lower=1)
    take = pd.concat([g.sample(min(len(g), quota.get(s, 0)), random_state=seed)
                      for s, g in per])
    if len(take) < limit:
        rest = df.drop(index=take.index)
        take = pd.concat([take, rest.sample(min(len(rest), limit - len(take)),
                                           random_state=seed)])
    return take.sort_index()


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- 1. kumpulkan metadata box dari semua sumber
    acne9_imgs, acne9_boxes = U.index_yolo(C.ACNE9_DIR, C.CONDITION_CLASSES)
    print(f"acne9: {len(acne9_imgs)} gambar, {len(acne9_boxes)} box", flush=True)
    frames = [collect_yolo(C.ACNE9_DIR, C.CONDITION_CLASSES,
                           {c: c for c in C.CONDITION_CLASSES}, "acne9"),
              collect_clear(acne9_imgs, "acne9")]

    pimples_dir = C.ZIP_DIR / "pimples-detection-14"
    if pimples_dir.exists():
        frames.append(collect_yolo(pimples_dir, PIMPLE_NAMES, PIMPLE_MAP, "pimples"))
        print("pimples: dimuat", flush=True)

    kaggle_rows = []
    kaggle_dir = C.ZIP_DIR / "acne-image-kaggle"
    if kaggle_dir.exists():
        for p in sorted(kaggle_dir.rglob("*")):
            if p.suffix.lower() not in U.IMG_EXT:
                continue
            label = KAGGLE_MAP.get(p.parent.name)
            if label is None:
                continue
            kaggle_rows.append({"img": str(p), "i": 0, "cls": label, "source": "kaggle",
                                "source_id": f"kaggle/{U.source_id(p)}"})
        print(f"acne-image-kaggle: {len(kaggle_rows)} gambar", flush=True)

    pool = pd.concat(frames + [pd.DataFrame(kaggle_rows)], ignore_index=True)
    print("total kandidat:", len(pool), "| kelas:", pool.cls.value_counts().to_dict(), flush=True)

    # ---- 2. split per foto asli
    pool["split"] = U.split_by_group(pool, group_col="source_id", label_col="cls",
                                     val_size=P["val_size"], test_size=P["test_size"],
                                     seed=P["seed"]).values
    leak = U.leakage_report(pool)
    assert leak.foto_asli_sama.sum() == 0, "kebocoran foto antar split!"

    # ---- 3. pangkas per (split, kelas)
    keep = []
    for split in SPLITS:
        d = pool[pool.split == split]
        for label, g in d.groupby("cls"):
            limit = P["train_cap"].get(label, 2000) if split == "train" else \
                max(20, int(P["train_cap"].get(label, 2000) * P["other_frac"]))
            keep.append(cap(g, limit, P["seed"]))
    pool = pd.concat(keep).sort_index()
    print("sesudah dipangkas:", len(pool), flush=True)
    print(pool.groupby(["split", "cls"]).size().unstack(fill_value=0).to_string(), flush=True)

    # ---- 4. ekstrak citra
    rows = []
    cache: dict[str, Image.Image] = {}
    try:
        for r in pool.itertuples():
            path = str(r.img)
            if path not in cache:
                cache.clear()
                cache[path] = Image.open(path).convert("RGB")
            im = cache[path]
            if r.source == "kaggle":
                patch = kaggle_patch(im)
                if patch is None:
                    continue
            elif r.cls == "Clear":
                rng = np.random.default_rng(P["seed"] + zlib.crc32(path.encode()) % 1000)
                W, H = im.size
                side = P["patch_size"] * (1.5 + rng.random())
                patch = U.crop_square(im, rng.random() * W, rng.random() * H, side)
                arr = np.asarray(patch)
                if U.dark_fraction(arr) > 0.02 or U.skin_fraction(arr) < P["clear_min_skin"]:
                    continue
            else:
                patch = U.crop_square(im, r.cx, r.cy, r.side)
                arr = np.asarray(patch)
                if U.dark_fraction(arr) > P["max_dark_frac"]:
                    continue
            dst = OUT / r.split / r.cls / f"{U.short_name(path)}_{r.i}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            patch.resize((P["patch_size"],) * 2, Image.BICUBIC).save(dst, quality=95)
            rows.append({"file": str(dst.relative_to(OUT)), "split": r.split,
                         "label": r.cls, "source_id": r.source_id, "source": r.source,
                         "box_px": getattr(r, "box_px", 0.0)})
    finally:
        for im in cache.values():
            im.close()

    # ---- 5. selfie (acne-new, domain aplikasi) ----
    if C.ACNENEW_DIR.exists():
        sdf, sboxes, LM = collect_selfie()
        cfg_app = SP.load_app_config(C.ROOT)
        by_img = sboxes.groupby("image")
        rng_s = np.random.default_rng(P["seed"])
        cand: list[tuple] = []
        for r in sdf.itertuples():
            im = Image.open(r.img).convert("RGB")
            W, H = im.size
            g = by_img.get_group(r.img) if r.img in by_img.groups else sboxes.iloc[:0]
            bxs = [(b.x * W, b.y * H, b.w * W, b.h * H, b.cls) for b in g.itertuples()]
            if r.split == "train":
                bxs += [b for b in bxs for _ in range(P["selfie_repeat"].get(b[4], 1) - 1)]
            out = SP.make_patches(im, bxs, np.array(LM[r.img]), cfg_app, rng_s,
                                  size=P["patch_size"], jitter=P["selfie_jitter"],
                                  scales=P["selfie_scales"], n_clear=P["selfie_clear_per_image"],
                                  min_box_rel=P["selfie_min_box_rel"])
            im.close()
            for j, (patch, cls, info) in enumerate(out):
                cand.append((patch, r.split, cls, r.source_id,
                             f"s_{U.short_name(r.img)}_{j}.jpg",
                             float(info.get("tile_px", 0.0) or 0.0)))
        print(f"kandidat selfie: {len(cand)}", flush=True)

        kandidat = pd.DataFrame([{"split": c[1], "label": c[2], "i": k, "source": "selfie"}
                                 for k, c in enumerate(cand)])
        simpan = []
        for split in SPLITS:
            d = kandidat[kandidat.split == split]
            for label, g in d.groupby("label"):
                limit = P["train_cap"].get(label, 2000) if split == "train" else \
                    max(20, int(P["train_cap"].get(label, 2000) * P["other_frac"]))
                simpan.extend(cap(g, limit, P["seed"]).i.tolist())
        for k in sorted(simpan):
            patch, split, cls, sid, nama, kotak = cand[k]
            dst = OUT / split / cls / nama
            dst.parent.mkdir(parents=True, exist_ok=True)
            patch.save(dst, quality=95)
            rows.append({"file": str(dst.relative_to(OUT)), "split": split, "label": cls,
                         "source_id": sid, "source": "selfie", "box_px": round(kotak, 1)})
        print(f"selfie tersimpan: {len(simpan)}", flush=True)

    manifest = pd.DataFrame(rows)
    print("patch tersimpan:", len(manifest), flush=True)

    # Pemeriksaan komposisi: domain selfie harus ada, kalau tidak metrik selfie
    # tidak bisa dihitung dan klaim "cocok untuk aplikasi" tidak teruji.
    prop = manifest.source.value_counts(normalize=True)
    print("komposisi sumber:", {k: round(v, 3) for k, v in prop.items()}, flush=True)
    assert "selfie" in prop.index, "patch selfie hilang — data tidak mewakili domain aplikasi!"
    print(manifest.groupby(["split", "label"]).size().unstack(fill_value=0).to_string(), flush=True)

    manifest.to_csv(OUT / "condition_manifest.csv", index=False)
    manifest.to_csv(C.PROCESSED_DIR / "condition_v3_manifest.csv", index=False)
    meta = {"params": P, "condition_classes": C.CONDITION_CLASSES + ["Clear"],
            "sources": {"acne9": "Roboflow skin-care-d6meh/acne-detection-nv9i6 v1",
                        "pimples": "HuggingFace KhaMinh/my-acne-dataset Pimples-detection-14",
                        "kaggle": "Kaggle tiswan14/acne-dataset-image",
                        "selfie": "Roboflow buyumedatasets/acne-new v36"},
            "counts": {s: int((manifest.split == s).sum()) for s in SPLITS},
            "per_class": {c: int((manifest.label == c).sum())
                          for c in C.CONDITION_CLASSES + ["Clear"]}}
    (OUT / "preprocess_params.json").write_text(json.dumps(meta, indent=2, default=int))

    if ZIP.exists():
        ZIP.unlink()
    z = shutil.make_archive(str(ZIP.with_suffix("")), "zip", OUT)
    print(f"{Path(z).name}: {Path(z).stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
