"""Are acne lesions falling outside the patch grid the app scans?

AFASkin scans n x n patches per ROI where area = area_rel * face_width and
tile = tile_rel * face_width. For cheeks area_rel 0.58, tile_rel 0.15, stride 0.6
gives a 5x5 grid covering only 0.36 * face_width centred on the cheek landmark.

If valid acne boxes sit outside those covered rects, no threshold can recover
them — the model never sees them. Measure the covered fraction per face.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'

tl = pd.read_csv(AUD / 'tile_labels.csv')
boxes = pd.read_csv(AUD / 'kotak_terfilter.csv')
bench = pd.read_csv(AUD / 'benchmark_wajah.csv')

# which faces are acne-positive per the contrast audit
pos = set(boxes[(boxes.cls.isin({'acne', 'pimple'})) & boxes.ok_6].source_id)
tag_of = dict(zip(bench[bench.split == 'valid'].source_id, bench[bench.split == 'valid'].tag))

# kept tiles per face: their rects are the patches the model actually scored
covered = {}
for sid, g in tl.groupby('source_id'):
    covered[sid] = [(r.x, r.y, r.s) for r in g.itertuples()]

# valid acne boxes per face
acne_boxes = boxes[(boxes.cls.isin({'acne', 'pimple'})) & boxes.ok_6]

rows = []
for sid, g in acne_boxes.groupby('source_id'):
    if sid not in covered:
        continue
    rects = covered[sid]
    inside = 0
    for b in g.itertuples():
        cx, cy = b.x + b.w / 2, b.y + b.h / 2
        hit = any(
            x <= cx <= x + s and y <= cy <= y + s
            for x, y, s in rects
        )
        inside += hit
    rows.append(dict(source_id=sid, tag=tag_of.get(sid), boxes=len(g), inside=inside,
                     frac=inside / len(g)))

d = pd.DataFrame(rows)
for tag in ('acne_kuat', 'scar_kuat'):
    sub = d[d.tag == tag]
    if len(sub):
        print(f'{tag}: {len(sub)} wajah | kotak acne valid {sub.boxes.sum()} | '
              f'tercakup patch {sub.inside.sum()} '
              f'({100*sub.inside.sum()/max(sub.boxes.sum(),1):.1f}%)')
        print(f'   wajah yang semua kotaknya tercakup: {int((sub.frac == 1).sum())}/{len(sub)}')
        print(f'   median cakupan per wajah: {sub.frac.median():.2f}')

print('\nringkasan semua wajah berkotak acne:')
print(f'  total kotak valid {d.boxes.sum()} | tercakup {d.inside.sum()} '
      f'({100*d.inside.sum()/max(d.boxes.sum(),1):.1f}%)')

# how many patches per face does the app produce, and over what extent
print('\npetak per wajah (median / min / max):')
n = [len(v) for v in covered.values()]
print(f'  {np.median(n):.0f} / {min(n)} / {max(n)}')
