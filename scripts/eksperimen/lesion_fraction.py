"""Measure the lesion fraction at inference vs in training.

Training crops were cut with margin 2.2, which puts a lesion at 1/(1+2.2) = 31%
of the patch. If the app's own tiles put lesions at a different fraction, the
model is trained on the wrong scale — and that affects EVERY class, including the
six that exist only as close-ups.

So: take selfie tiles where a lesion box is almost fully inside the tile, and
measure box side / tile side. That is the fraction the app actually presents.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
DS = ROOT / 'Dataset/acnenew_acne-new_v36'

tl = pd.read_csv(AUD / 'tiles_relabel_f7.csv')
names = yaml.safe_load((DS / 'data.yaml').read_text(encoding='utf8'))['names']

# kotak asli dalam piksel
rows = []
for f in (DS / 'train' / 'labels').glob('*.txt'):
    img = DS / 'train' / 'images' / (f.stem + '.jpg')
    if not img.is_file():
        continue
    W, H = Image.open(img).size
    for line in f.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            c, cx, cy, w, h = int(p[0]), *map(float, p[1:5])
            rows.append(dict(source_id='acnenew/' + f.stem.split('.rf.')[0], cls=names[c],
                             cx=cx * W, cy=cy * H, bw=w * W, bh=h * H))
bx = pd.DataFrame(rows)

sub = tl[tl.label != 'Clear']
print('petak berlabel lesi:', len(sub))

frac = []
for r in sub.itertuples():
    g = bx[(bx.source_id == r.source_id)]
    if g.empty:
        continue
    # kotak di dalam petak ini
    inside = g[(g.cx >= r.x) & (g.cx <= r.x + r.s) &
               (g.cy >= r.y) & (g.cy <= r.y + r.s)]
    if inside.empty:
        continue
    b = inside.iloc[(inside.bw - r.s).abs().argsort()].iloc[0]
    frac.append(dict(label=r.label, frac=float(max(b.bw, b.bh) / r.s), bw=b.bw, s=r.s))

d = pd.DataFrame(frac)
print('\n=== porsi sisi lesi terhadap sisi petak, di petak aplikasi (selfie)')
print(d['frac'].describe(percentiles=[.25, .5, .75, .9]).round(3).to_string())
print('\nmedian per kelas:')
print(d.groupby('label')['frac'].agg(['count', 'median']).round(3).to_string())

m = float(d['frac'].median())
print(f'\nmedian keseluruhan: {m:.3f}')
print(f'margin yang setara = 1/frac - 1 = {1/m - 1:.2f}')
print('margin yang dipakai sekarang = 2.2 (porsi 0.31)')
