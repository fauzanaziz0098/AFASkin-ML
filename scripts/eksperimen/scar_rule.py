"""Find a rule that stops scars/bopeng being reported as acne, honestly.

Measured fact: on scar_kuat faces Scars evidence median is 0.000 while Acne is
0.249, and Acne wins 96% of those faces. So the model does not see scars on
app-scale tiles at all. Any rule must therefore work by *suppressing* Acne when
the face shows no active inflammation signal, not by promoting Scars.

Candidates evaluated per face group. A rule is only acceptable if it keeps most
real acne and stops labelling scar faces as acne.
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
I = {c: i for i, c in enumerate(CLS)}

rows = []
for sid, g in tl.groupby('source_id'):
    t = tag.get(sid)
    if t is None or len(g) < 4:
        continue
    col = g.pos.to_numpy()
    top = np.sort(P[col], axis=0)[-4:]
    ev = top.mean(axis=0)
    # sebaran puncak: lesi aktif cenderung punya beberapa petak kuat, bekas
    # jerawat menyebar rata dan lemah.
    rows.append(dict(sid=sid, tag=t,
                     acne=ev[I['Acne']], scars=ev[I['Scars']],
                     clear=ev[I['Clear']],
                     acne_max=float(P[col, I['Acne']].max()),
                     acne_std=float(top[:, I['Acne']].std()),
                     n=int(len(g))))
d = pd.DataFrame(rows)
print('wajah:', len(d), d.tag.value_counts().to_dict())

print('\n=== sebaran Scars pada wajah berbekas (kenapa promotion tidak mungkin)')
s = d[d.tag == 'scar_kuat']
print('  Scars: median', round(s.scars.median(), 3), 'p75', round(s.scars.quantile(.75), 3),
      'maks', round(s.scars.max(), 3))
print('  Acne : median', round(s.acne.median(), 3), 'p75', round(s.acne.quantile(.75), 3))

print('\n=== apakah sebaran puncak memisahkan lesi aktif dari bekas?')
for t in ('acne_kuat', 'scar_kuat', 'bersih'):
    g = d[d.tag == t]
    if not len(g):
        continue
    print(f'  {t:10} acne_max median {g.acne_max.median():.3f} | '
          f'acne_std median {g.acne_std.median():.3f} | acne(top4) {g.acne.median():.3f}')

print('\n=== baseline')
for t in ('acne_kuat', 'scar_kuat', 'bersih'):
    g = d[d.tag == t]
    print(f'  {t:10} Acne tampil {np.mean(g.acne >= 0.38)*100:5.1f}%  '
          f'Scars tampil {np.mean(g.scars >= 0.16)*100:5.1f}%')

print('\n=== kandidat aturan: redam Acne bila puncaknya lemah dibanding rata-rata')
print(f"{'max_acne':>9} {'acne_kuat':>10} {'scar_kuat':>10} {'bersih':>8}")
for thr in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
    a = np.mean((d[d.tag == 'acne_kuat'].acne >= 0.38) & (d[d.tag == 'acne_kuat'].acne_max >= thr)) * 100
    sc = np.mean((d[d.tag == 'scar_kuat'].acne >= 0.38) & (d[d.tag == 'scar_kuat'].acne_max >= thr)) * 100
    b = np.mean((d[d.tag == 'bersih'].acne >= 0.38) & (d[d.tag == 'bersih'].acne_max >= thr)) * 100
    print(f'{thr:9.2f} {a:9.1f}% {sc:9.1f}% {b:7.1f}%')

print('\n=== kandidat aturan: Acne harus mengalahkan Clear dengan selisih')
print(f"{'margin':>7} {'acne_kuat':>10} {'scar_kuat':>10} {'bersih':>8}")
for m in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
    sub = lambda t: d[d.tag == t]
    a = np.mean((sub('acne_kuat').acne >= 0.38) & (sub('acne_kuat').acne > sub('acne_kuat').clear + m)) * 100
    sc = np.mean((sub('scar_kuat').acne >= 0.38) & (sub('scar_kuat').acne > sub('scar_kuat').clear + m)) * 100
    b = np.mean((sub('bersih').acne >= 0.38) & (sub('bersih').acne > sub('bersih').clear + m)) * 100
    print(f'{m:7.2f} {a:9.1f}% {sc:9.1f}% {b:7.1f}%')
