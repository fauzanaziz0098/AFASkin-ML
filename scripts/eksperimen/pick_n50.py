"""Pick the Acne gate that best separates active acne from scar/pigment faces.

Measured problem: on scar_kuat faces the deployed head gives Scars median 0.000
(it cannot see scars at app scale) while Acne reaches 0.249, so Acne wins 96% of
those faces. Promoting Scars is therefore not possible; the only honest lever is
requiring acne evidence to be *repeated*, which active inflammation produces and
scar texture does not.

Sweep: with top-4 mean >= 0.38 fixed, require N tiles >= 0.5.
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
    pa = P[g.pos.to_numpy(), AI]
    rows.append(dict(tag=t, top4=float(np.sort(pa)[-4:].mean()),
                     n50=int((pa >= 0.5).sum()), n60=int((pa >= 0.6).sum()),
                     n70=int((pa >= 0.7).sum())))
d = pd.DataFrame(rows)
g = {t: d[d.tag == t] for t in ('acne_kuat', 'scar_kuat', 'bersih', 'spot_saja')}

print('=== baseline (top4 >= 0.38)')
for t, s in g.items():
    print(f'  {t:10} {np.mean(s.top4 >= 0.38)*100:5.1f}%')

print('\n=== + minimal N petak Acne >= 0.5')
print(f"{'N':>2} {'acne_kuat':>10} {'scar_kuat':>10} {'bersih':>8} {'spot':>8} {'rasio':>7}")
best = None
for n in (1, 2, 3, 4, 5, 6):
    out = []
    for t in ('acne_kuat', 'scar_kuat', 'bersih', 'spot_saja'):
        s = g[t]
        out.append(np.mean((s.top4 >= 0.38) & (s.n50 >= n)) * 100)
    ratio = out[0] / max(out[1], 1e-9)
    mark = ''
    if out[0] >= 40 and out[1] <= 25:
        mark = ' <== layak'
    print(f'{n:2d} {out[0]:9.1f}% {out[1]:9.1f}% {out[2]:7.1f}% {out[3]:7.1f}% '
          f'{ratio:6.2f}x{mark}')
    if out[0] >= 40 and out[1] <= 25 and best is None:
        best = n

print(f'\nN terpilih: {best}')
