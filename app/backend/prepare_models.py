"""Siapkan semua artefak model untuk backend AFASkin di app/backend/models/.

Sumber (hasil notebook yang diunduh dari Google Drive ke folder PJBL/outputs/):
  outputs/skintype_v2-*.zip   -> model tipe kulit (notebook 03) + roi_config.json
  outputs/condition-*.zip     -> model kondisi kulit (notebook 04)
  outputs/fusion-*.zip        -> fusion_config.json + afaskin_fusion.py (notebook 05)
  outputs/recommender-*.zip   -> catalog_scored.csv + recommender_info.json (notebook 06)
  Dataset/sephora_reviews/product_info.csv, recommender/ingredient_mapping.csv, src/config.py

Model Keras disimpan ulang dalam float32 tanpa state optimizer. Model hasil training memakai mixed precision
(float16) yang lambat di CPU, dan file aslinya juga membawa state optimizer AdamW yang tidak diperlukan.

Jalankan dengan Python yang sudah ber-TensorFlow (lihat README):
    C:/Users/fauza/afaskin-venv/Scripts/python.exe prepare_models.py
"""
import glob
import json
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # PJBL/
OUT = HERE / "models"
LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/1/face_landmarker.task")


def latest(pattern: str) -> Path:
    files = sorted(glob.glob(str(ROOT / "outputs" / pattern)))
    if not files:
        sys.exit(f"Tidak ditemukan: outputs/{pattern}. Unduh folder hasil notebook dari Drive ke PJBL/outputs/.")
    return Path(files[-1])


def extract(zip_path: Path, member: str, dest: Path):
    with zipfile.ZipFile(zip_path) as z:
        name = next((n for n in z.namelist() if n.endswith(member)), None)
        if name is None:
            sys.exit(f"{member} tidak ada di {zip_path.name}")
        with z.open(name) as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst)
    print(f"  {dest.name:28s} <- {zip_path.name}")


def convert_float32(src: Path, dst: Path):
    """Muat model mixed precision lalu buat ulang dengan dtype float32 (bobot disalin)."""
    import keras
    sys.path.insert(0, str(HERE))
    from afaskin_api import inference  # noqa: F401  (mendaftarkan layer CaffePreprocess)

    m = keras.models.load_model(src, compile=False)

    def patch(o):
        if isinstance(o, dict):
            if o.get("class_name") == "DTypePolicy" and isinstance(o.get("config"), dict):
                o["config"]["name"] = "float32"
            for v in o.values():
                patch(v)
        elif isinstance(o, list):
            for v in o:
                patch(v)
        return o

    cfg = patch(m.get_config())
    m32 = m.__class__.from_config(cfg)
    m32.set_weights([w.astype("float32") for w in m.get_weights()])
    m32.save(dst)
    print(f"  {dst.name:28s} <- {src.name} (float32, {dst.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tmp = OUT / "_tmp"; tmp.mkdir(exist_ok=True)

    st, cond = latest("skintype_v2-*.zip"), latest("condition-*.zip")
    fus, reco = latest("fusion-*.zip"), latest("recommender-*.zip")
    print("Menyalin artefak:")
    extract(st, "skintype_v2/model_info.json", OUT / "skintype_model_info.json")
    extract(st, "skintype_v2/roi_config.json", OUT / "roi_config.json")
    extract(cond, "condition/model_info.json", OUT / "condition_model_info.json")
    extract(fus, "fusion/fusion_config.json", OUT / "fusion_config.json")
    extract(fus, "fusion/afaskin_fusion.py", OUT / "afaskin_fusion.py")
    extract(reco, "recommender/catalog_scored.csv", OUT / "catalog_scored.csv")
    extract(reco, "recommender/recommender_info.json", OUT / "recommender_info.json")
    shutil.copy(ROOT / "recommender" / "ingredient_mapping.csv", OUT / "ingredient_mapping.csv")

    # Tabel sinonim bahan aktif dari src/config.py
    sys.path.insert(0, str(ROOT / "src"))
    import config as C
    (OUT / "synonyms.json").write_text(json.dumps(C.ACTIVE_INGREDIENTS, indent=1), encoding="utf-8")

    # Kategori tersier + teks ingredients untuk halaman detail produk
    import pandas as pd
    cat = pd.read_csv(OUT / "catalog_scored.csv", usecols=["product_id"])
    p = pd.read_csv(ROOT / "Dataset" / "sephora_reviews" / "product_info.csv",
                    usecols=["product_id", "tertiary_category", "ingredients", "highlights"])
    p[p.product_id.isin(cat.product_id)].to_csv(OUT / "products_detail.csv", index=False)
    print(f"  products_detail.csv          <- product_info.csv ({p.product_id.isin(cat.product_id).sum()} produk)")

    if not (OUT / "face_landmarker.task").exists():
        urllib.request.urlretrieve(LANDMARKER_URL, OUT / "face_landmarker.task")
        print("  face_landmarker.task         <- MediaPipe (unduh)")

    print("Konversi model ke float32:")
    for zp, member, name in [(st, "skintype_v2/models/best_skintype.keras", "skintype.keras"),
                             (cond, "condition/models/best_condition.keras", "condition.keras")]:
        extract(zp, member, tmp / name)
        convert_float32(tmp / name, OUT / name)
    shutil.rmtree(tmp)
    print("Selesai. Jalankan server: uvicorn afaskin_api.main:app --host 0.0.0.0 --port 8000")
