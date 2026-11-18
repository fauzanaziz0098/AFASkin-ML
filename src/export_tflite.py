"""Ekspor semua model & data ML ke asset aplikasi Flutter (inferensi 100% di HP, tanpa server).

Sumber: zip hasil notebook di PJBL/outputs/ (03 tipe kulit, 04 kondisi kulit, 05 fusion, 06 rekomendasi),
Dataset/sephora_reviews/product_info.csv, recommender/ingredient_mapping.csv, src/config.py.
Hasil: app/flutter/afaskin/assets/ml/
  skin_type.tflite                 CNN tipe kulit (ResNet50, input crop wajah 224x224 RGB 0-255)
  condition_<model>.tflite         CNN kondisi kulit (input patch kulit 224x224 RGB 0-255)
                                     v3 dari outputs/condition_v3 kalau sudah ada
  face_landmarks.tflite            model landmark MediaPipe (memperhalus titik ML Kit Face Mesh)
  ml_config.json                   kelas, ROI, quality gate, pemindaian patch, kalibrasi & fusion, kuesioner
  catalog.json                     produk + skor model rekomendasi (notebook 06) + bahan aktif + ingredients
ResNet50 dikuantisasi *dynamic range* (int8, ±4x lebih kecil), MobileNetV2 disimpan float16. Akurasinya dicek ulang pada
patch test lokal (data/processed/condition/test).

Butuh Python dengan TensorFlow 2.16-2.19 (Python 3.11/3.12):
    C:/Users/fauza/afaskin-venv/Scripts/python.exe src/export_tflite.py
"""
import ast
import glob
import io
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "app" / "flutter" / "afaskin" / "assets" / "ml"
TMP = Path(os.environ.get("TEMP", "/tmp")) / "afaskin_export"
USD_TO_IDR = 16_000
CONDITION_MODELS = ["MobileNetV2", "ResNet50"]     # keduanya diekspor; aplikasi memilih lewat ml_config.json


class _DirArchive:
    """Adapter supaya folder hasil Colab bisa dibaca seperti zip (nama -> bytes)."""

    def __init__(self, root):
        self.root = Path(root)

    def namelist(self):
        return [str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()]

    def read(self, name):
        return (self.root / name).read_bytes()


def latest(pattern):
    """Berkas zip terbaru, atau folder bila pola cocok dengan folder."""
    hits = sorted(glob.glob(str(ROOT / "outputs" / pattern)))
    if not hits:
        sys.exit(f"Tidak ditemukan outputs/{pattern}")
    p = hits[-1]
    return zipfile.ZipFile(p) if p.lower().endswith(".zip") else _DirArchive(p)


def read(z, suffix):
    """Baca berkas di dalam zip/folder. Menuju sufiks, lalu jaga-jaga pakai nama dasarnya
    (zip Colab berisi prefiks folder, folder hasil unduhan tidak)."""
    names = z.namelist()
    for n in names:
        if n.endswith(suffix):
            return z.read(n)
    base = Path(suffix).name
    for n in names:
        if Path(n).name == base:
            return z.read(n)
    raise KeyError(f"{suffix} tidak ada di arsip")


# ------------------------------------------------------------------ model -> tflite
def to_tflite(keras_bytes, name, quant="int8"):
    import keras
    import tensorflow as tf

    @keras.saving.register_keras_serializable(package="afaskin")
    class CaffePreprocess(keras.layers.Layer):
        def call(self, x):
            return x[..., ::-1] - tf.constant([103.939, 116.779, 123.68], dtype=x.dtype)

    TMP.mkdir(parents=True, exist_ok=True)
    p = TMP / f"{name}.keras"; p.write_bytes(keras_bytes)
    m = keras.models.load_model(p, compile=False)

    def patch(o):   # mixed_float16 (training di Colab) -> float32
        if isinstance(o, dict):
            if o.get("class_name") == "DTypePolicy" and isinstance(o.get("config"), dict):
                o["config"]["name"] = "float32"
            for v in o.values(): patch(v)
        elif isinstance(o, list):
            for v in o: patch(v)
        return o

    m32 = m.__class__.from_config(patch(m.get_config()))
    m32.set_weights([w.astype("float32") for w in m.get_weights()])
    conv = tf.lite.TFLiteConverter.from_keras_model(m32)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]          # int8: dynamic range (bobot int8, aktivasi float32)
    if quant == "fp16":                                       # fp16: bobot float16 (lebih aman untuk MobileNetV2)
        conv.target_spec.supported_types = [tf.float16]
    data = conv.convert()
    (OUT / f"{name}.tflite").write_bytes(data)
    print(f"  {name}.tflite  {len(data) / 1e6:.1f} MB ({quant})")
    return m32


LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")


def export_landmarker():
    """Ambil face_landmarks_detector.tflite (input 256x256 RGB 0-1, output 478 titik) dari bundle MediaPipe."""
    import urllib.request
    task = TMP / "face_landmarker.task"
    if not task.exists():
        task.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(LANDMARKER_URL, task)
    with zipfile.ZipFile(task) as z:
        (OUT / "face_landmarks.tflite").write_bytes(z.read("face_landmarks_detector.tflite"))
    print("  face_landmarks.tflite        <- MediaPipe Face Landmarker")
    return "face_landmarks.tflite"


def tflite_predict(path, batch):
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(path), num_threads=4); it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    out = []
    for x in batch:
        it.set_tensor(i["index"], x[None].astype("float32")); it.invoke(); out.append(it.get_tensor(o["index"])[0])
    return np.array(out)


def check_condition(models, classes, test_dir=None, suffix=""):
    """Bandingkan Keras vs TFLite pada patch test lokal (sampel bertingkat per kelas)."""
    from PIL import Image

    def f1_score(t, p, average="macro"):
        ks = np.unique(t)
        return float(np.mean([2 * ((p == k) & (t == k)).sum() / max(1, (p == k).sum() + (t == k).sum()) for k in ks]))

    test = Path(test_dir) if test_dir else ROOT / "data" / "processed" / "condition" / "test"
    rng = np.random.default_rng(0); files, y = [], []
    for k, c in enumerate(classes):
        fs = sorted(os.listdir(test / c)); pick = rng.choice(len(fs), min(40, len(fs)), replace=False)
        files += [test / c / fs[j] for j in pick]; y += [k] * len(pick)
    x = np.stack([np.asarray(Image.open(f).convert("RGB"), dtype="float32") for f in files]); y = np.array(y)
    print("  cek akurasi (patch test lokal, 40/kelas):")
    for name, m in models.items():
        pk = m.predict(x, verbose=0); pt = tflite_predict(OUT / f"condition_{name.lower()}{suffix}.tflite", x)
        print(f"    {name:12s} F1 macro keras {f1_score(y, pk.argmax(1), average='macro'):.3f} | tflite "
              f"{f1_score(y, pt.argmax(1), average='macro'):.3f} | argmax sama {(pk.argmax(1) == pt.argmax(1)).mean():.3f}")


# ------------------------------------------------------------------ katalog rekomendasi
def app_category(sec, ter):
    if ter == "Toners": return "toner"
    if sec == "Cleansers" and ter in ("Face Wash & Cleansers", "Exfoliators", "Makeup Removers"): return "cleanser"
    if sec == "Treatments": return "serum"
    if sec == "Moisturizers" and ter != "Decollete & Neck Creams": return "moisturizer"
    if sec == "Sunscreen" and ter == "Face Sunscreen": return "sunscreen"
    return None


def split_ingredients(text):
    try:
        parts = ast.literal_eval(text)
    except Exception:
        parts = [text]
    parts = [parts] if isinstance(parts, str) else parts
    t = re.sub(r"\(.*?\)", " ", ", ".join(x for x in parts if not str(x).strip().endswith(":")).lower())
    return [re.sub(r"\s+", " ", s).strip(" .*") for s in re.split(r"[,;]", t) if s.strip(" .*")]


def build_catalog(reco_zip, synonyms):
    cat = pd.read_csv(io.BytesIO(read(reco_zip, "/catalog_scored.csv")))
    if "price" not in cat.columns:
        raise SystemExit(
            "catalog_scored.csv bukan katalog Sociolla (tidak ada kolom 'price'). "
            "Katalog Sephora tidak lagi didukung: dataset dan cabang kodenya sudah dihapus."
        )
    df = cat.assign(category=cat.secondary_category, price_idr=cat.price)
    # Foto produk: API Sociolla menyimpan gambar per varian, hasil scraping ada di
    # products.csv (kolom image_url). Tanpa join ini kartu produk kehilangan fotonya.
    prod = ROOT / "data" / "processed" / "reco_local" / "products.csv"
    if prod.exists():
        imgs = pd.read_csv(prod, usecols=["product_id", "image_url"])
        df = df.merge(imgs, on="product_id", how="left")
    else:
        df["image_url"] = None
    df = df[df.category.notna()]
    actives = [c[4:] for c in cat.columns if c.startswith("has_")]
    pats = {a: [re.compile(rf"\b{re.escape(s)}\b") for s in syns] for a, syns in synonyms.items()}
    items = []
    for r in df.to_dict("records"):   # dict, karena nama kolom has_* mengandung spasi
        ing = split_ingredients(r["ingredients"]) if isinstance(r["ingredients"], str) else []
        has = [a for a in actives if r[f"has_{a}"] == 1]
        items.append({
            "id": str(r["product_id"]), "name": r["product_name"], "brand": r["brand_name"], "category": r["category"],
            "price": int(round((0 if pd.isna(r["price_idr"]) else r["price_idr"]) / 1000)) * 1000,
            "rating": None if pd.isna(r["rating"]) else round(float(r["rating"]), 2),
            "reviews": 0 if pd.isna(r["reviews"]) else int(r["reviews"]),
            "tag": {t: round(float(r[f"tag_{t}"]), 4) for t in ["acne", "pores", "dark_spots", "texture", "redness", "dryness"]},
            "quality": {s: round(float(r[f"quality_{s}"]), 4) for s in ["dry", "normal", "oily"]},
            "image_url": None if pd.isna(r.get("image_url")) else str(r["image_url"]),
            "actives": has,
            # nama bahan asli yang cocok dengan sinonim tiap bahan aktif (untuk highlight di detail produk)
            "matched": {a: [x for x in ing if any(p.search(x) for p in pats.get(a, []))] for a in has},
            "ingredients": ing,
        })
    return items, actives


def export_condition_only():
    """Perbarui HANYA model kondisi dari outputs/condition_v3.

    Model tipe kulit, landmark, dan katalog rekomendasi tidak berubah, jadi
    output Colab yang lain tidak perlu diunduh ulang.
    """
    cfg = json.loads((OUT / "ml_config.json").read_text(encoding="utf-8"))
    cond_v3 = ROOT / "outputs" / "condition_v3"
    v3_models = sorted((cond_v3 / "models").glob("*.keras")) if (cond_v3 / "models").is_dir() else []
    if not v3_models:
        sys.exit("outputs/condition_v3/models/*.keras tidak ada. Jalankan notebook 04 di Colab dulu.")
    meta3 = json.loads((ROOT / "data" / "processed" / "condition_v3" /
                        "preprocess_params.json").read_text(encoding="utf-8"))
    classes = meta3["condition_classes"]
    print("Model kondisi v3:", [p.stem for p in v3_models])

    cond = {}
    for m in CONDITION_MODELS:
        p = cond_v3 / "models" / f"{m}.keras"
        if p.exists():
            cond[m] = to_tflite(p.read_bytes(), f"condition_{m.lower()}_v3",
                                quant="fp16" if m == "MobileNetV2" else "int8")
    check_condition(cond, classes, ROOT / "data" / "processed" / "condition_v3" / "test", suffix="_v3")

    # kalibrasi T & alpha dari notebook 05 kalau sudah ada
    fconf = None
    try:
        fconf = json.loads(read(latest("fusion*"), "fusion_config.json"))
    except SystemExit:
        pass
    except Exception as e:
        print("kalibrasi fusion dibaca gagal:", e)

    models_cfg = {}
    for m in CONDITION_MODELS:
        if m not in cond:
            continue
        entry = {"model": f"condition_{m.lower()}_v3.tflite"}
        fc = (fconf or {}).get("condition", {})
        if fc.get("model") == m:
            entry.update({"T": fc["T"], "alpha": fc["alpha"], "rule": fc["rule"]})
        elif m in cfg.get("condition", {}).get("models", {}):
            entry.update({k: cfg["condition"]["models"][m][k] for k in ("T", "alpha", "rule")})
        models_cfg[m] = entry

    cfg["condition"] = {**cfg.get("condition", {}), "classes": classes, "input_size": 224,
                        "models": models_cfg}
    if "ResNet50" in cond:
        cfg["condition"]["default_model"] = "ResNet50"
    cfg["version"] = "afaskin-ondevice-2026.11"
    (OUT / "ml_config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")

    # berkas v2 yang tak lagi dirujuk
    for old in OUT.glob("condition_*_v2.tflite"):
        old.unlink()
        print("  dihapus:", old.name)
    print("ml_config.json diperbarui ->", json.dumps(models_cfg, ensure_ascii=False))
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    if "--condition-only" in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        export_condition_only()
        raise SystemExit(0)
    OUT.mkdir(parents=True, exist_ok=True)
    # Model kondisi versi 2 (data selfie, notebook 02 bagian B) dipakai kalau sudah ada di outputs/
    cond_zip = ("condition_v2*" if glob.glob(str(ROOT / "outputs" / "condition_v2*"))
           else "condition-*")
    print("Model kondisi dari", cond_zip)
    # Rekomendasi: katalog brand lokal Sociolla (outputs/recommender_local) kalau sudah ada, kalau tidak Sephora
    reco_zip = ("recommender_local*" if glob.glob(str(ROOT / "outputs" / "recommender_local*"))
            else "recommender-*")
    print("Katalog rekomendasi dari", reco_zip)
    zs, zc, zf, zr = (latest(p) for p in ["skintype_v2*", cond_zip, "fusion*", reco_zip])
    fusion = json.loads(read(zf, "fusion/fusion_config.json"))
    calib = pd.read_csv(io.BytesIO(read(zf, "fusion/calibration.csv")))
    allm = pd.read_csv(io.BytesIO(read(zf, "fusion/fusion_all_models.csv")))
    roi = json.loads(read(zs, "skintype_v2/roi_config.json"))
    skin_info = json.loads(read(zs, "skintype_v2/model_info.json"))
    cond_info = json.loads(read(zc, "/model_info.json"))

    print("Konversi model ke TFLite (dynamic range int8):")
    to_tflite(read(zs, "skintype_v2/models/best_skintype.keras"), "skin_type")
    # MobileNetV2 (depthwise conv) turun banyak dengan int8 dinamis (argmax sama hanya 74%), jadi pakai fp16
    cond_v3 = ROOT / "outputs" / "condition_v3"
    v3_models = sorted((cond_v3 / "models").glob("*.keras")) if (cond_v3 / "models").is_dir() else []
    if v3_models:
        # Model kondisi v3 (outputs/condition_v3, notebook 04 versi 3)
        print("Model kondisi v3 dari outputs/condition_v3")
        meta3 = json.loads((ROOT / "data" / "processed" / "condition_v3" /
                            "preprocess_params.json").read_text())
        cond_classes = meta3["condition_classes"]
        cond = {m: to_tflite((cond_v3 / "models" / f"{m}.keras").read_bytes(),
                             f"condition_{m.lower()}",
                             quant="fp16" if m == "MobileNetV2" else "int8")
                for m in CONDITION_MODELS if (cond_v3 / "models" / f"{m}.keras").exists()}
        check_condition(cond, cond_classes)
        cond_info = {"classes": cond_classes, "input_size": 224,
                     "chosen_model": sorted(cond)[0]}
        # kalibrasi T & alpha v3 dari notebook 05 (outputs/fusion)
        zf3 = latest("fusion*")
        fusion3 = json.loads(read(zf3, "fusion/fusion_config.json"))
        if "condition_v3" in fusion3.get("condition", {}).get("model_dirs", {}):
            fusion = fusion3
    else:
        cond = {m: to_tflite(read(zc, f"/models/{m}.keras"), f"condition_{m.lower()}",
                             quant="fp16" if m == "MobileNetV2" else "int8") for m in CONDITION_MODELS}
        check_condition(cond, cond_info["classes"])

    def fusion_params(task, model):
        """Kalibrasi T & bobot fusion untuk model tertentu (notebook 05)."""
        if fusion[task]["model"] == model:
            f = fusion[task]; return {"T": f["T"], "alpha": f["alpha"], "rule": f["rule"]}
        T = float(calib[(calib.task == task) & (calib.model == model)]["T"].iloc[0])
        a = allm[(allm.task == task) & (allm.model == model)].iloc[0]
        return {"T": T, "alpha": float(a.alpha), "rule": a.rule}

    sys.path.insert(0, str(ROOT / "src")); import config as C
    mapping = pd.read_csv(ROOT / "recommender" / "ingredient_mapping.csv").fillna("")
    reco_info = json.loads(read(zr, "/recommender_info.json"))
    items, actives = build_catalog(zr, C.ACTIVE_INGREDIENTS)

    cfg = {
        "version": "afaskin-ondevice-2026.11",
        "skin_type": {"model": "skin_type.tflite", "arch": skin_info["chosen_model"], "classes": skin_info["classes"],
                      "input_size": skin_info["input_size"], **fusion_params("skintype", skin_info["chosen_model"]),
                      "skin_mu": fusion["skintype"]["skin_mu"], "skin_sigma": fusion["skintype"]["skin_sigma"]},
        "condition": {"default_model": "MobileNetV2", "classes": cond_info["classes"], "input_size": cond_info["input_size"],
                      "beta": fusion["condition"]["beta"], "acne_group": fusion["condition"]["acne_group"],
                      "comedo_group": fusion["condition"]["comedo_group"],
                      "models": {m: {"model": f"condition_{m.lower()}.tflite", **fusion_params("condition", m)}
                                 for m in CONDITION_MODELS}},
        "roi": roi,
        # Titik ML Kit Face Mesh bisa meleset 10-20% lebar wajah; diperhalus dengan model landmark MediaPipe
        # (sama dengan yang dipakai notebook 03) -> selisih ~1%.
        "face": {"landmark_model": export_landmarker(), "refine_iters": 2, "refine_scale": 1.5},
        # aggregation mean + gating: dipilih dari uji on-device (Nov 2026), lihat README aplikasi.
        # feature_mask: patch harus di dalam kontur wajah dan tidak mengenai mata/alis/bibir/hidung bawah.
        # glare_*: patch dengan > 6% piksel kilap (min RGB > 215) dilewati (kilap dibaca "Whitehead").
        "scan": {"area_rel": {"forehead": 0.45, "left_cheek": 0.36, "right_cheek": 0.36, "nose": 0.22, "chin": 0.30},
                 "tile_rel": 0.15, "stride": 0.5, "top_k": 3, "min_condition_p": 0.12, "max_conditions": 4,
                 "skin_min": 0.6, "aggregation": "mean", "gate_conf": 0.6, "gate_frac": 0.10, "gate_min_patches": 2,
                 "feature_mask": True, "glare_level": 215, "glare_max": 0.06},
        "recommender": {"weights": reco_info["weights(concern,skin,knowledge)"], "actives": actives,
                        "mapping": mapping.to_dict(orient="records"), "usd_to_idr": USD_TO_IDR,
                        "class_to_tag": {"Acne": {"acne": 1}, "Papular": {"acne": 1}, "Purulent": {"acne": 1}, "Cysts": {"acne": 1},
                                         "Blackhead": {"pores": 1, "acne": .5}, "Whitehead": {"pores": 1, "acne": .5},
                                         "Scars": {"dark_spots": 1, "texture": .5}, "Milium": {"texture": 1},
                                         "Birthmark": {}, "Clear": {}}},
    }
    (OUT / "ml_config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "catalog.json").write_text(json.dumps(items, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"  ml_config.json | catalog.json: {len(items)} produk, {(OUT / 'catalog.json').stat().st_size / 1e6:.1f} MB")
    shutil.rmtree(TMP, ignore_errors=True)
