"""Face-level evaluation for the 5-class probe. No retraining.

Reads probs11.npy + tiles11.csv written by probe11.py, and answers the only
question that matters: on faces whose dominant lesion is bopeng (scar) or dark
mark (spot), does the model pick the right class instead of Acne/Clear?
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = AUD / 'probe11'
DS = ROOT / 'Dataset/acnenew_acne-new_v36'
CLS = ["Acne", "Bekas", "Birthmark", "Scars", "Clear"]

names = yaml.safe_load((DS / 'data.yaml').read_text(encoding='utf8'))['names']
rows = []
for f in (DS / 'train' / 'labels').glob('*.txt'):
    img = DS / 'train' / 'images' / (f.stem + '.jpg')
    if not img.is_file():
        continue
    for line in f.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            rows.append((f.stem.split('.rf.')[0], names[int(p[0])]))
bx = pd.DataFrame(rows, columns=['stem', 'cls'])

comp = {stem: dict(g['cls'].value_counts()) for stem, g in bx.groupby('stem')}
dom = pd.Series({k: max(v, key=v.get) for k, v in comp.items()})
face = pd.DataFrame({'source_id': ['acnenew/' + s for s in dom.index],
                     'dominant': dom.to_numpy()})

tl = pd.read_csv(OUT / 'tiles11.csv')
P = np.load(OUT / 'probs11.npy')
print('petak:', len(tl), '| probs:', P.shape)
by = {sid: g.index.to_numpy() for sid, g in tl.groupby('source_id')}

rec = []
for r in face.itertuples():
    idx = by.get(r.source_id)
    if idx is None or len(idx) < 4:
        continue
    T = np.array([np.sort(P[idx, c])[::-1][:4].mean() for c in range(len(CLS))])
    rec.append(dict(dominant=r.dominant, top=CLS[T.argmax()],
                    p_scars=T[CLS.index('Scars')], p_bekas=T[CLS.index('Bekas')],
                    p_acne=T[CLS.index('Acne')], p_clear=T[CLS.index('Clear')],
                    n=len(idx)))
d = pd.DataFrame(rec)
print('wajah terukur:', len(d))

print('\n===== kelas baru 5 (Acne / Bekas / Scars / Birthmark / Clear)')
for grp in ['scar', 'spot', 'acne', 'pimple', 'mole1']:
    s = d[d.dominant == grp]
    if not len(s):
        continue
    print(f'  dominan={grp:7} n={len(s):4} | Scars {100*(s.top=="Scars").mean():5.1f}%'
          f' | Bekas {100*(s.top=="Bekas").mean():5.1f}%'
          f' | Acne {100*(s.top=="Acne").mean():5.1f}%'
          f' | Clear {100*(s.top=="Clear").mean():5.1f}%'
          f' | Birthmark {100*(s.top=="Birthmark").mean():5.1f}%')

key = {'scar': 'Scars', 'spot': 'Bekas', 'acne': 'Acne', 'pimple': 'Acne'}
sub = d[d.dominant.isin(key)]
ok = sum(int((g.top == key[k]).sum()) for k, g in sub.groupby('dominant'))
print(f'\nAKURASI 3-KELAS (wajah berlesi): {100*ok/len(sub):.1f}% ({ok}/{len(sub)})')

# rincian yang diminta: bopeng dan bekas hitam tidak boleh jadi jerawat
for k, v in [('scar', 'bopeng'), ('spot', 'bekas hitam')]:
    s = d[d.dominant == k]
    print(f'  {v}: benar {100*(s.top==key[k]).mean():.0f}% '
          f'| salah jadi Acne {100*(s.top=="Acne").mean():.0f}% '
          f'| jadi Clear {100*(s.top=="Clear").mean():.0f}%')

d.to_csv(OUT / 'diag11.csv', index=False)

# --- bandingkan dengan model terdeploy pada wajah yang sama ---
pr = np.load(AUD / 'pred_cache.npz')
tl7 = pd.read_csv(AUD / 'tiles_relabel_f7.csv')
by7 = {sid: g.index.to_numpy() for sid, g in tl7.groupby('source_id')}
CLS10 = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
         "Purulent", "Scars", "Whitehead", "Clear"]
rec2 = []
for r in face.itertuples():
    idx = by7.get(r.source_id)
    if idx is None or len(idx) < 4:
        continue
    T = np.array([np.sort(pr['old'][idx, c])[::-1][:4].mean() for c in range(10)])
    rec2.append(dict(dominant=r.dominant, top=CLS10[T.argmax()]))
o = pd.DataFrame(rec2)
print('\n===== pembanding: model terdeploy 10 kelas')
for k, v in [('scar', 'bopeng'), ('spot', 'bekas hitam'), ('acne', 'jerawat')]:
    s = o[o.dominant == k]
    print(f'  {v:12} n={len(s):4} | Scars {100*(s.top=="Scars").mean():4.0f}%'
          f' | Acne {100*(s.top=="Acne").mean():4.0f}%'
          f' | Clear {100*(s.top=="Clear").mean():4.0f}%')
