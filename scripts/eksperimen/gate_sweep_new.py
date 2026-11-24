"""Pick the display gate for the deployed head from its own evidence scale.

Gate 0,38 was chosen for the OLD head, whose clean-face evidence median was
0,333. The repaired head puts clean faces at 0,000, so keeping 0,38 rejects real
acne faces (0,22-0,26) for no reason.

Sweep thresholds and report, per threshold:
  acne_kuat shown  (recall) | bersih shown (false display) | scar_kuat shown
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
CI = {c: i for i, c in enumerate(CLS)}

ev = {}
for sid, g in tl.groupby('source_id'):
    t = tag.get(sid)
    if t is None or len(g) < 4:
        continue
    col = g.pos.to_numpy()
    ev[sid] = (t, {c: float(np.mean(np.sort(P[col, i])[-4:])) for c, i in CI.items()})

groups = {}
for sid, (t, d) in ev.items():
    groups.setdefault(t, []).append(d)

print(f"{'ambang':>7} {'acne tampil':>12} {'bersih tampil':>14} {'scar tampil':>12}")
for thr in (0.12, 0.15, 0.18, 0.20, 0.22, 0.25, 0.28, 0.32, 0.38):
    a = np.mean([d['Acne'] >= thr for d in groups.get('acne_kuat', [])]) if groups.get('acne_kuat') else float('nan')
    b = np.mean([any(d[c] >= thr for c in CLS if c != 'Clear') for d in groups.get('bersih', [])])
    s = np.mean([d['Scars'] >= thr for d in groups.get('scar_kuat', [])]) if groups.get('scar_kuat') else float('nan')
    print(f'{thr:7.2f} {a*100:11.1f}% {b*100:13.1f}% {s*100:11.1f}%')

print('\n--- ambang khusus Scars (Acne tetap 0,20)')
print(f"{'scars':>7} {'scar tampil':>12} {'bersih kena Scars':>18}")
for thr in (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30):
    s = np.mean([d['Scars'] >= thr for d in groups.get('scar_kuat', [])]) if groups.get('scar_kuat') else float('nan')
    b = np.mean([d['Scars'] >= thr for d in groups.get('bersih', [])])
    print(f'{thr:7.2f} {s*100:11.1f}% {b*100:17.1f}%')
