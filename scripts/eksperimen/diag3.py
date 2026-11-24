"""Measure the three-way problem at face level before changing anything.

Questions, on acnenew faces where the label says the dominant lesion is scar
(bopeng) or spot (bekas hitam):
  1. does the deployed head put Scars on top, or Acne?
  2. how much does the mislabelled spot->Scars mapping cost?

Everything is face-level using the app's own top-4 mean statistic, because that
is what the gate sees.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
import data_utils as U  # noqa: E402

HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]

# --- petak acnenew + label asli per kotak ---
tl = pd.read_csv(AUD / 'tiles_relabel_f7.csv')
print('petak:', len(tl), '| split:', tl.split.value_counts().to_dict())

DS = ROOT / 'Dataset/acnenew_acne-new_v36'
names = yaml.safe_load((DS / 'data.yaml').read_text(encoding='utf8'))['names']

# hitung komposisi kotak per foto (acnenew hanya punya split train)
box_rows = []
for f in (DS / 'train' / 'labels').glob('*.txt'):
    for line in f.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            box_rows.append((f.stem.split('.rf.')[0], names[int(p[0])]))
bx = pd.DataFrame(box_rows, columns=['stem', 'name'])
comp = {stem: dict(g['name'].value_counts()) for stem, g in bx.groupby('stem')}

# foto yang mayoritas lesinya scar (bopeng) atau spot (bekas hitam)
def dominant(d):
    if not isinstance(d, dict) or not d:
        return None
    return max(d, key=d.get)

dom = pd.Series({k: dominant(v) for k, v in comp.items()})
face = pd.DataFrame({'source_id': ['acnenew/' + s for s in dom.index],
                     'dominant': dom.to_numpy()})
face = face[face.dominant.notna()].reset_index(drop=True)
print('foto acnenew:', len(face), '| dominan:', face.dominant.value_counts().to_dict())

# --- probs model terdeploy vs head f7 ---
pr = np.load(AUD / 'pred_cache.npz')
P_old, P_new = pr['old'], pr['new']
print('probs lama', P_old.shape, '| baru', P_new.shape)


def top4(P, idx):
    """Rata-rata 4 nilai teratas per kelas, seperti gate aplikasi."""
    out = np.zeros((len(idx), len(CLS)))
    for c in range(len(CLS)):
        v = np.sort(P[idx, c])[::-1][:4]
        out[:, c] = v.mean()
    return out


# kelompokkan petak per foto
by = {sid: g.index.to_numpy() for sid, g in tl.groupby('source_id')}


def report(tag, P, min_tiles=4):
    rows = []
    for r in face.itertuples():
        idx = by.get(r.source_id)
        if idx is None or len(idx) < min_tiles:
            continue
        T = top4(P, idx)[0]
        rows.append(dict(source_id=r.source_id, dominant=r.dominant,
                         top=T.argmax(), scars=T[CLS.index('Scars')],
                         acne=T[CLS.index('Acne')], n=len(idx)))
    d = pd.DataFrame(rows)
    print(f'\n===== {tag}: {len(d)} foto terukur')
    for grp in ['scar', 'spot', 'acne', 'pimple']:
        s = d[d.dominant == grp]
        if not len(s):
            continue
        top = s.top.map(lambda i: CLS[i]).value_counts()
        scars_wins = int((s.top == CLS.index('Scars')).sum())
        acne_wins = int((s.top == CLS.index('Acne')).sum())
        print(f'  dominan={grp:7} n={len(s):3} | Scars menang {scars_wins:3} '
              f'({100*scars_wins/len(s):4.0f}%) | Acne menang {acne_wins:3} '
              f'({100*acne_wins/len(s):4.0f}%)')
        print(f'          top: {top.head(4).to_dict()}')
    return d


d_old = report('MODEL TERDEPLOY (old)', P_old)
d_new = report('HEAD f7 (relabel kontrol)', P_new)

d_old.to_csv(AUD / 'diag3_old.csv', index=False)
d_new.to_csv(AUD / 'diag3_new.csv', index=False)
print('\ntersimpan diag3_old.csv / diag3_new.csv')
