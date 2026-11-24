"""How often does Acne out-score Scars on scar-only and pitted faces?

User report: pitted scars (bopeng) and dark acne marks are labelled as acne.
Measure it on the benchmark: for each face group, which of Acne/Scars wins and
by how much. Then test whether a per-class margin rule fixes it without
killing real acne.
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
AI, SI = CLS.index('Acne'), CLS.index('Scars')

rows = []
for sid, g in tl.groupby('source_id'):
    t = tag.get(sid)
    if t is None or len(g) < 4:
        continue
    col = g.pos.to_numpy()
    ev = np.sort(P[col], axis=0)[-4:].mean(axis=0)
    rows.append(dict(sid=sid, tag=t, acne=ev[AI], scars=ev[SI],
                     bir=ev[CLS.index('Birthmark')], bh=ev[CLS.index('Blackhead')]))
d = pd.DataFrame(rows)
print('wajah:', len(d), d.tag.value_counts().to_dict())

print('\n=== bukti median per kelompok')
print(d.groupby('tag')[['acne', 'scars']].median().round(3).to_string())

print('\n=== siapa yang menang (Acne vs Scars) per kelompok')
for t in ('acne_kuat', 'scar_kuat', 'bersih', 'spot_saja'):
    s = d[d.tag == t]
    if not len(s):
        continue
    aw = (s.acne > s.scars).mean()
    print(f'  {t:10} n={len(s):4} Acne menang {aw*100:5.1f}% | '
          f'Acne>=0.38 {np.mean(s.acne>=0.38)*100:5.1f}% | '
          f'Scars>=0.16 {np.mean(s.scars>=0.16)*100:5.1f}%')

print('\n=== margin Scars - Acne pada wajah berbekas (scar_kuat)')
s = d[d.tag == 'scar_kuat']
print('  median margin', round(float((s.scars - s.acne).median()), 3),
      '| Scar menang', int((s.scars > s.acne).sum()), 'dari', len(s))

print('\n=== kalau Acne butuh margin di atas Scars, apa efeknya?')
print(f"{'margin':>7} {'acne_kuat tetap Acne':>22} {'scar_kuat jadi Scars':>22}")
for m in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30):
    a = d[d.tag == 'acne_kuat']
    keep = np.mean(a.acne > a.scars + m) * 100
    s2 = d[d.tag == 'scar_kuat']
    fix = np.mean(s2.scars + m >= s2.acne) * 100
    print(f'{m:7.2f} {keep:21.1f}% {fix:21.1f}%')

print('\n=== apakah bopeng/bekas hitam punya bukti Birthmark/Blackhead juga?')
for t in ('scar_kuat', 'acne_kuat'):
    s = d[d.tag == t]
    print(f'  {t}: Birthmark median {s.bir.median():.3f}, Blackhead median {s.bh.median():.3f}')
