"""AFASkin API (FastAPI), sesuai kontrak aplikasi Flutter di app/flutter/afaskin (prefix /api/v1).

    cd app/backend
    C:/Users/fauza/afaskin-venv/Scripts/python.exe -m uvicorn afaskin_api.main:app --host 0.0.0.0 --port 8000

Alur POST /analyze:
  foto -> MediaPipe (wajah + quality gate + ROI) -> CNN tipe kulit (crop wajah) & CNN kondisi (patch kulit)
       -> agregasi patch per wajah -> late fusion dengan kuesioner (notebook 05) -> simpan profil
GET /recommendations memakai profil itu untuk skor hybrid produk (notebook 06).
"""
import importlib.util
import io
import json
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

from .content import CONDITION_TEXT, DISCLAIMER, QUESTIONNAIRE
from .inference import Models
from .recommender import Recommender
from .vision import FaceAnalyzer, QualityRejected

HERE = Path(__file__).resolve().parents[1]
MODEL_DIR = HERE / "models"
STORE = HERE / "data" / "analyses.json"
WIB = timezone(timedelta(hours=7))

TOP_K_TILES = 3        # skor kelas lesi per wajah = rata-rata 3 patch dengan probabilitas tertinggi
MIN_CONDITION_P = 0.12  # kondisi dengan probabilitas akhir di bawah ini tidak ditampilkan
                        # (Birthmark/Milium tidak punya pertanyaan kuesioner, jadi "lantai"-nya ±0,10)
MAX_CONDITIONS = 4

# ------------------------------------------------------------------ muat semua artefak sekali di awal
_spec = importlib.util.spec_from_file_location("afaskin_fusion", MODEL_DIR / "afaskin_fusion.py")
fusion = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fusion)
FCFG = fusion.CFG
roi_cfg = json.loads((MODEL_DIR / "roi_config.json").read_text())
skin_info = json.loads((MODEL_DIR / "skintype_model_info.json").read_text())
cond_info = json.loads((MODEL_DIR / "condition_model_info.json").read_text())
assert skin_info["classes"] == FCFG["skintype"]["classes"] and cond_info["classes"] == FCFG["condition"]["classes"]

models = Models(MODEL_DIR)
analyzer = FaceAnalyzer(MODEL_DIR / "face_landmarker.task", roi_cfg, input_size=skin_info["input_size"])
reco = Recommender(MODEL_DIR)
MODEL_VERSION = (f"afaskin-2026.11 | tipe kulit {skin_info['chosen_model']} v{skin_info.get('version', 1)} | "
                 f"kondisi {cond_info['chosen_model']} | fusion {FCFG['condition']['rule']}")

_lock = threading.Lock()
_analyses = json.loads(STORE.read_text()) if STORE.exists() else {}


def _save(aid, record):
    with _lock:
        _analyses[aid] = record
        STORE.parent.mkdir(exist_ok=True)
        STORE.write_text(json.dumps(_analyses))


app = FastAPI(title="AFASkin API", version="2026.11")


@app.get("/api/v1/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/api/v1/questionnaire")
def questionnaire():
    return QUESTIONNAIRE


def aggregate_tiles(P, regions, classes):
    """Probabilitas per patch -> satu distribusi per wajah + region tempat tiap kondisi terdeteksi."""
    k = min(TOP_K_TILES, len(P)); out = np.zeros(len(classes)); where = {}
    for j, c in enumerate(classes):
        col = P[:, j]
        out[j] = col.mean() if c == "Clear" else np.sort(col)[-k:].mean()
        by_region = {}
        for p, r in zip(col, regions): by_region[r] = max(by_region.get(r, 0), p)
        hit = [r for r, v in sorted(by_region.items(), key=lambda kv: -kv[1]) if v >= 0.3]
        where[c] = hit or [max(by_region, key=by_region.get)]
    return out / out.sum(), where


async def _read_image(upload: UploadFile):
    try:
        return Image.open(io.BytesIO(await upload.read()))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail=f"{upload.filename or 'image'} must be a JPEG/PNG")


@app.post("/api/v1/analyze")
async def analyze(image: UploadFile = File(...), payload: str = Form(...),
                  image_side_1: UploadFile | None = File(None), image_side_2: UploadFile | None = File(None)):
    """`image` = foto depan (wajib). `image_side_1/2` = foto menoleh ke kiri/kanan (opsional, urutan bebas)."""
    t0 = time.time()
    try:
        body = json.loads(payload); profile, answers_raw = body["profile"], body["questionnaire"]
    except (ValueError, KeyError) as e:
        raise HTTPException(status_code=400, detail=f"bad payload: {e}")
    img = await _read_image(image)

    try:
        face = analyzer.process(img)
    except QualityRejected as q:
        return JSONResponse(status_code=422, content={"error": "quality_rejected", "reasons": q.reasons, "message": q.message})

    # Foto samping: menambah patch pipi/rahang. Kalau gagal quality gate, cukup diabaikan (foto depan sudah valid).
    views = {"front": "ok"}
    tiles, tile_regions = list(face.tiles), list(face.tile_regions)
    for name, up in [("side_1", image_side_1), ("side_2", image_side_2)]:
        if up is None:
            continue
        try:
            sf = analyzer.process(await _read_image(up), side=True)
            tiles += sf.tiles; tile_regions += sf.tile_regions; views[name] = "ok"
        except QualityRejected as q:
            views[name] = "ignored: " + ",".join(q.reasons)

    # Kuesioner aplikasi memakai id q1..q7 = Q1..Q7 di notebook 05
    answers = {f"Q{i}": (int(answers_raw[f"q{i}"]) if answers_raw.get(f"q{i}") is not None else None) for i in range(1, 8)}
    if answers["Q1"] is None: answers["Q1"] = 3
    if answers["Q3"] is None: answers["Q3"] = 1

    p_skin_cnn = models.predict_skin(face.face)
    P = models.predict_tiles(tiles)
    cond_classes = FCFG["condition"]["classes"]
    p_cond_cnn, where = aggregate_tiles(P, tile_regions, cond_classes)
    prof = fusion.predict_profile(p_skin_cnn, p_cond_cnn, answers)

    skin = max(prof["p_skin"], key=prof["p_skin"].get)
    conds = sorted(((c, v) for c, v in prof["p_cond"].items() if c != "Clear" and v >= MIN_CONDITION_P),
                   key=lambda cv: -cv[1])[:MAX_CONDITIONS]
    aid = str(uuid.uuid4())
    result = {
        "analysis_id": aid,
        "created_at": datetime.now(WIB).isoformat(timespec="seconds"),
        "quality": {"passed": True, "sharpness": face.sharpness, "brightness": face.brightness},
        "skin_type": {"label": skin, "confidence": prof["p_skin"][skin], "probs": prof["p_skin"]},
        "conditions": [{"label": c.lower(), "probability": round(v, 4), "regions": where[c],
                        "description": CONDITION_TEXT[c.lower()][1]} for c, v in conds],
        "rois": face.rois,
        "fusion": {"alpha": FCFG["condition"]["alpha"], "alpha_skin_type": FCFG["skintype"]["alpha"],
                   "alpha_condition": FCFG["condition"]["alpha"], "rule": FCFG["condition"]["rule"]},
        "disclaimer": DISCLAIMER,
        "views": views,          # foto yang dipakai (tambahan, aplikasi lama mengabaikannya)
        # Info tambahan untuk debugging/laporan (diabaikan aplikasi)
        "debug": {"cnn_skin": dict(zip(FCFG["skintype"]["classes"], np.round(p_skin_cnn, 4).tolist())),
                  "cnn_condition": dict(zip(cond_classes, np.round(p_cond_cnn, 4).tolist())),
                  "n_patches": len(tiles), "sensitive": prof["sensitive"],
                  "seconds": round(time.time() - t0, 2)},
    }
    _save(aid, {"profile": prof, "user": profile, "created_at": result["created_at"]})
    return result


def _profile(analysis_id):
    rec = _analyses.get(analysis_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="analysis not found")
    return rec["profile"]


@app.get("/api/v1/recommendations")
def recommendations(analysis_id: str, category: str | None = None, max_price: int | None = None):
    if category not in (None, "cleanser", "toner", "serum", "moisturizer", "sunscreen"):
        raise HTTPException(status_code=400, detail="unknown category")
    return {"items": reco.recommend(_profile(analysis_id), category, max_price)}


@app.get("/api/v1/products/{product_id}")
def product(product_id: str, analysis_id: str | None = None):
    if product_id not in reco.df.index:
        raise HTTPException(status_code=404, detail="product not found")
    # Aplikasi tidak mengirim analysis_id ke endpoint ini: pakai analisis terakhir untuk alasan & peringatan
    p = _profile(analysis_id) if analysis_id else (
        _analyses[max(_analyses, key=lambda k: _analyses[k]["created_at"])]["profile"] if _analyses else
        {"p_skin": {"normal": 1.0}, "p_cond": {"Clear": 1.0}, "sensitive": False})
    s = reco.score(p)
    return reco.item(product_id, float(s.get(product_id, 0.0)), p, detail=True)
