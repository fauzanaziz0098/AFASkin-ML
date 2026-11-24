"""Test the one statistic that actually separates active acne from scars.

Measured: top-4 Acne spread (std) is 0.252 on acne_kuat but 0.101 on scar_kuat,
while the maximum is ~1.0 for both. Active inflammation produces a few strong
tiles plus many weak ones; scar texture is uniformly mediocre. So gate on the
spread, not the peak.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'

P = np.load(AUD / 'pred_cache.npz')['new']
tl = pd.read_csv(AUD / 'tile_labels.csv').reset_index(drop=True)
tl['pos'] = tl.index.to_numpy()
bench = pd.read_csv(AUD / 'benchmark_wajah.csv')
tag = dict(zip(bench.source_id, bench.tag))

CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]
AI = CLS.index('Acne')

rows = []
for sid, g in tl.groupby('source_id'):
    t = tag.get(sid)
    if t is None or len(g) < 4:
        continue
    col = g.pos.to_numpy()
    top = np.sort(P[col, AI])[-4:]
    rows.append(dict(sid=sid, tag=t, mean=float(top.mean()),
                     std=float(top.std()), rng=float(top.max() - top.min())))
d = pd.DataFrame(rows)

print('=== statistik top-4 Acne per kelompok')
print(d.groupby('tag')[['mean', 'std', 'rng']].median().round(3).to_string())

print('\n=== aturan: Acne tampil bila mean>=0.38 DAN std>=X')
print(f"{'std':>6} {'acne_kuat':>10} {'scar_kuat':>10} {'bersih':>8}")
g = {t: d[d.tag == t] for t in ('acne_kuat', 'scar_kuat', 'bersih')}
for x in (0.0, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20):
    out = []
    for t in ('acne_kuat', 'scar_kuat', 'bersih'):
        s = g[t]
        out.append(np.mean((s['mean'] >= 0.38) & (s['std'] >= x)) * 100)
    print(f'{x:6.2f} {out[0]:9.1f}% {out[1]:9.1f}% {out[2]:7.1f}%')

print('\n=== aturan: Acne tampil bila mean>=0.38 DAN rentang>=Y')
print(f"{'rng':>6} {'acne_kuat':>10} {'scar_kuat':>10} {'bersih':>8}")
for y in (0.0, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70):
    out = []
    for t in ('acne_kuat', 'scar_kuat', 'bersih'):
        s = g[t]
        out.append(np.mean((s['mean'] >= 0.38) & (s['rng'] >= y)) * 100)
    print(f'{y:6.2f} {out[0]:9.1f}% {out[1]:9.1f}% {out[2]:7.1f}%')

print('\n=== gabungan: Acne butuh mean>=0.38, std>=0.12; Scars tetap ambang 0.16')
ok = lambda s: (s['mean'] >= 0.38) & (s['std'] >= 0.12)
for t in ('acne_kuat', 'scar_kuat', 'spot_saja', 'bersih'):
    s = g.get(t, d[d.tag == t])
    if not len(s):
        continue
    print(f'  {t:10} Acne tampil {np.mean(ok(s))*100:5.1f}%  '
          f'(baseline {np.mean(s["mean"]>=0.38)*100:5.1f}%)')
