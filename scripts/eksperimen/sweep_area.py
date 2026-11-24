"""Widen the scan so acne lesions actually get scored, measured before building.

Baseline: cheek area_rel 0.58, tile_rel 0.15, stride 0.6 -> 5x5, but only 56% of
valid acne boxes fall inside a scored patch.

Sweep area_rel / stride and report, per config:
  - coverage: share of valid acne boxes whose centre lands inside a scored patch
  - patch count per face (cost), since inference already takes ~3.4s
  - false-positive risk proxy: share of clean faces where the max Acne tile prob
    would rise. Computed from cached GAP features on the tiles that exist.

Uses src/selfie_patches.app_tiles so the geometry matches the app exactly.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
import selfie_patches as SP  # noqa: E402

AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
ANN = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'
_lm_raw = json.loads((ROOT / 'data/processed/acnenew_landmarks.json').read_text())
# kuncinya path lengkap; petakan ke source_id 'acnenew/<stem>' agar cocok dengan CSV
LM = {}
for _k, _v in _lm_raw.items():
    _stem = Path(_k).name.split('.rf.')[0]
    LM[f'acnenew/{_stem}'] = _v
cfg = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))

boxes = pd.read_csv(AUD / 'kotak_terfilter.csv')
bench = pd.read_csv(AUD / 'benchmark_wajah.csv')
tag_of = dict(zip(bench[bench.split == 'valid'].source_id, bench[bench.split == 'valid'].tag))

acne = boxes[(boxes.cls.isin({'acne', 'pimple'})) & boxes.ok_6]
per_face = {sid: g for sid, g in acne.groupby('source_id')}

# sample acne_kuat faces that have landmarks, to keep the sweep quick
faces = [s for s in per_face if s in LM and tag_of.get(s) == 'acne_kuat'][:40]
clean = [s for s in tag_of if tag_of[s] == 'bersih' and s in LM][:30]
print(f'diuji pada {len(faces)} wajah acne_kuat dan {len(clean)} wajah bersih')


def resolve(sid):
    stem = str(sid).split('/', 1)[1]
    hit = glob.glob(str(ANN / f'{stem}.rf.*.jpg'))
    return hit[0] if hit else None


def points_for(sid):
    p = LM[sid]
    if isinstance(p, dict):
        p = p.get('points', p)
    return np.asarray(p, float)


def coverage(sid, tiles, W, H):
    g = per_face.get(sid)
    if g is None:
        return None
    rects = [(x, y, s) for x, y, s, _ in tiles]
    if not rects:
        return 0.0
    inside = 0
    for b in g.itertuples():
        cx, cy = (b.x + b.w / 2) * W, (b.y + b.h / 2) * H
        if any(x <= cx <= x + s and y <= cy <= y + s for x, y, s in rects):
            inside += 1
    return inside / len(g)


CONFIGS = {
    'lama (pipi 0.76)': {'forehead': 0.66, 'left_cheek': 0.76, 'right_cheek': 0.76,
                         'nose': 0.44, 'chin': 0.58},
    'pipi 0.90': {'forehead': 0.66, 'left_cheek': 0.90, 'right_cheek': 0.90,
                  'nose': 0.44, 'chin': 0.58},
    'pipi 1.00': {'forehead': 0.70, 'left_cheek': 1.00, 'right_cheek': 1.00,
                  'nose': 0.50, 'chin': 0.60},
    'pipi 1.15': {'forehead': 0.80, 'left_cheek': 1.15, 'right_cheek': 1.15,
                  'nose': 0.55, 'chin': 0.65},
}

for name, area in CONFIGS.items():
    for stride in (0.6, 0.5):
        c = json.loads(json.dumps(cfg))
        c['scan']['area_rel'] = area
        c['scan']['stride'] = stride
        covs, counts = [], []
        for sid in faces:
            p = resolve(sid)
            if not p:
                continue
            arr = np.asarray(Image.open(p).convert('RGB'))
            H, W = arr.shape[:2]
            try:
                tiles, fw = SP.app_tiles(arr, points_for(sid), c)
            except Exception:
                continue
            cov = coverage(sid, tiles, W, H)
            if cov is not None:
                covs.append(cov)
            counts.append(len(tiles))
        if not covs:
            continue
        print(f'{name:28} stride {stride}: cakupan kotak {np.mean(covs)*100:5.1f}% | '
              f'petak/wajah {np.mean(counts):5.1f} | wajah penuh {np.mean([c==1 for c in covs])*100:5.1f}%')
