"""Relative-evidence rule: does Acne beat Clear per tile often enough to be acne?

Top-4 mean is dominated by a few tiles, so on scar faces a single spurious tile
can carry it. Count instead the SHARE of tiles where Acne out-scores Clear — an
inflamed lesion should win repeatedly, scar texture should not.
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
AI, SI, CI = CLS.index('Acne'), CLS.index('Scars'), CLS.index('Clear')

rows = []
for sid, g in tl.groupby('source_id'):
    t = tag.get(sid)
    if t is None or len(g) < 4:
        continue
    col = g.pos.to_numpy()
    pa, ps, pc = P[col, AI], P[col, SI], P[col, CI]
    rows.append(dict(
        sid=sid, tag=t, n=len(col),
        top4=float(np.sort(pa)[-4:].mean()),
        share_acne=float((pa > pc).mean()),
        share_acne_strong=float((pa >= 0.5).mean()),
        share_scar=float((ps > pc).mean()),
        n_acne_ge38=int((pa >= 0.38).sum()),
        n_acne_ge50=int((pa >= 0.50).sum()),
    ))
d = pd.DataFrame(rows)

g = {t: d[d.tag == t] for t in ('acne_kuat', 'scar_kuat', 'bersih', 'spot_saja')}
print('=== median statistik per kelompok')
print(d.groupby('tag')[['top4', 'share_acne', 'share_acne_strong', 'n_acne_ge50']].median().round(3).to_string())

print('\n=== baseline Acne tampil (top4>=0.38)')
for t, s in g.items():
    print(f'  {t:10} {np.mean(s.top4 >= 0.38)*100:5.1f}%')

print('\n=== + syarat share_acne >= X (petak di mana Acne mengalahkan Clear)')
print(f"{'share':>6} {'acne_kuat':>10} {'scar_kuat':>10} {'bersih':>8} {'spot':>8}")
for x in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
    out = []
    for t in ('acne_kuat', 'scar_kuat', 'bersih', 'spot_saja'):
        s = g[t]
        out.append(np.mean((s.top4 >= 0.38) & (s.share_acne >= x)) * 100)
    print(f'{x:6.2f} {out[0]:9.1f}% {out[1]:9.1f}% {out[2]:7.1f}% {out[3]:7.1f}%')

print('\n=== + syarat minimal N petak Acne>=0.5')
print(f"{'n':>4} {'acne_kuat':>10} {'scar_kuat':>10} {'bersih':>8} {'spot':>8}")
for n in (0, 1, 2, 3, 4, 5):
    out = []
    for t in ('acne_kuat', 'scar_kuat', 'bersih', 'spot_saja'):
        s = g[t]
        out.append(np.mean((s.top4 >= 0.38) & (s.n_acne_ge50 >= n)) * 100)
    print(f'{n:4d} {out[0]:9.1f}% {out[1]:9.1f}% {out[2]:7.1f}% {out[3]:7.1f}%')
