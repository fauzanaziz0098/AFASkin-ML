"""Are acne lesions falling inside the patch grid the app scans?

Coordinates differ: tile_labels stores pixels, kotak_terfilter stores YOLO
normalised fractions. Convert boxes to pixels with the source image size before
comparing, otherwise every box looks "outside" (0% coverage — the first run's bug).
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
ANN = ROOT / 'Dataset/acnenew_acne-new_v36/train/images'

tl = pd.read_csv(AUD / 'tile_labels.csv')
boxes = pd.read_csv(AUD / 'kotak_terfilter.csv')
bench = pd.read_csv(AUD / 'benchmark_wahah.csv') if (AUD / 'benchmark_wahah.csv').is_file() \
    else pd.read_csv(AUD / 'benchmark_wajah.csv')

tag_of = dict(zip(bench[bench.split == 'valid'].source_id, bench[bench.split == 'valid'].tag))

size_cache = {}


def img_size(sid):
    if sid in size_cache:
        return size_cache[sid]
    stem = str(sid).split('/', 1)[1]
    hit = glob.glob(str(ANN / f'{stem}.rf.*.jpg'))
    size_cache[sid] = Image.open(hit[0]).size if hit else None
    return size_cache[sid]


covered = {sid: [(r.x, r.y, r.s) for r in g.itertuples()]
           for sid, g in tl.groupby('source_id')}

acne = boxes[(boxes.cls.isin({'acne', 'pimple'})) & boxes.ok_6].copy()

rows = []
missing_size = 0
for sid, g in acne.groupby('source_id'):
    rects = covered.get(sid)
    if not rects:
        continue
    wh = img_size(sid)
    if wh is None:
        missing_size += 1
        continue
    W, H = wh
    inside = 0
    for b in g.itertuples():
        cx, cy = (b.x + b.w / 2) * W, (b.y + b.h / 2) * H
        if any(x <= cx <= x + s and y <= cy <= y + s for x, y, s in rects):
            inside += 1
    rows.append(dict(source_id=sid, tag=tag_of.get(sid), boxes=len(g),
                     inside=inside, frac=inside / len(g)))

d = pd.DataFrame(rows)
print(f'wajah diperiksa {len(d)} | tanpa ukuran gambar {missing_size}')
for tag in ('acne_kuat', 'scar_kuat', 'bersih'):
    sub = d[d.tag == tag]
    if len(sub) and sub.boxes.sum():
        print(f'{tag}: {len(sub)} wajah | kotak acne valid {sub.boxes.sum()} | '
              f'tercakup {sub.inside.sum()} ({100*sub.inside.sum()/sub.boxes.sum():.1f}%) | '
              f'median cakupan {sub.frac.median():.2f} | semua tercakup {int((sub.frac==1).sum())}/{len(sub)}')

print(f'\ntotal kotak acne valid {d.boxes.sum()} | tercakup {d.inside.sum()} '
      f'({100*d.inside.sum()/max(d.boxes.sum(),1):.1f}%)')
d.to_csv(AUD / 'cakupan_kotak_patch.csv', index=False)
print('tersimpan', AUD / 'cakupan_kotak_patch.csv')
