"""Relabel tiles with the corrected filter, then retrain the head.

Change vs the shipped run: a scar box now passes if colour contrast >= 6 OR
texture >= 1.5. Colour-only filtering deleted 69% of scar boxes, which is why
pitted scars and dark marks surfaced as Acne instead of Scars.

Everything else (spot -> Clear, acne+pimple -> Acne, mole -> Birthmark) is kept
so the only variable that moves is scar coverage.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
import data_utils as U  # noqa: E402

OUT = ROOT / 'outputs/condition_v31/hardneg'
AUD = OUT / 'label_audit'
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]
MAP = {"acne": "Acne", "pimple": "Acne", "scar": "Scars", "spot": "Clear",
       "mole1": "Birthmark", "mole2": "Birthmark"}

boxes = pd.read_csv(AUD / 'kotak_terfilter2.csv')
man = pd.read_csv(OUT / 'finetune_manifest.csv', low_memory=False)
names = yaml.safe_load((ROOT / 'Dataset/acnenew_acne-new_v36/data.yaml')
                       .read_text(encoding='utf8'))['names']
imgs, _ = U.index_yolo(ROOT / 'Dataset/acnenew_acne-new_v36', names)
boxes['source_id'] = ['acnenew/' + s for s in
                      imgs.set_index('path').source_id.loc[boxes.image].to_numpy()]

size = {}
for p, g in boxes.groupby('image'):
    size[p] = Image.open(p).size
boxes['cx'] = [r.x * size[r.image][0] for r in boxes.itertuples()]
boxes['cy'] = [r.y * size[r.image][1] for r in boxes.itertuples()]
boxes['bx'] = [r.w * size[r.image][0] for r in boxes.itertuples()]
boxes['by'] = [r.h * size[r.image][1] for r in boxes.itertuples()]
by_photo = {sid: g for sid, g in boxes.groupby('source_id')}


def label_tile(sid, x0, y0, s):
    g = by_photo.get(sid)
    if g is None:
        return 'Clear'
    best, best_frac = None, 0.0
    for r in g[g['keep']].itertuples():
        ix = max(0.0, min(x0 + s, r.cx + r.bx / 2) - max(x0, r.cx - r.bx / 2))
        iy = max(0.0, min(y0 + s, r.cy + r.by / 2) - max(y0, r.cy - r.by / 2))
        f = (ix * iy) / max(r.bx * r.by, 1e-6)
        if f > best_frac:
            best, best_frac = r.cls, f
    if best is None or best_frac < 0.95:
        return 'Clear'
    return MAP.get(best, 'Clear')


tiles = man[man.source == 'tiles'].copy()
print('petak pindai', len(tiles), flush=True)
rows = []
for r in tiles.itertuples():
    rows.append(dict(name=r.path, x=r.x, y=r.y, s=r.s, source_id=r.source_id,
                     split=r.split, label=label_tile(r.source_id, r.x, r.y, r.s)))
lab = pd.DataFrame(rows)
print('label petak:', lab.label.value_counts().to_dict(), flush=True)
lab.to_csv(AUD / 'tiles_relabel_f7.csv', index=False)
print('tersimpan tiles_relabel_f7.csv', flush=True)
