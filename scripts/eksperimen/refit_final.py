"""Final calibration for the deployed head: fit Acne and Scars on tag ground truth.

Why tag ground truth: the app's actual question is "does a human see acne on this
face?", not "is there an annotation box". Tag labels (acne_kuat / scar_kuat vs
bersih) are the closest thing to that, and they are what the face-level
benchmark used all along.

Fit on VALID, report TEST (benchmark has no train split for these faces).
Writes the chosen a,b into ml_config.json under ResNet50Repaired.presence.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
CFG = ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json'

z = np.load(AUD / 'pred_cache.npz')
P_new = z['new']

tl = pd.read_csv(AUD / 'tile_labels.csv').reset_index(drop=True)
tl['pos'] = tl.index.to_numpy()
bench = pd.read_csv(AUD / 'benchmark_wajah.csv')
tag = dict(zip(bench.source_id, bench.tag))
split = dict(zip(bench.source_id, bench.split))

CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]


def fit_logistic(x, y, iters=2000, lr=0.15):
    a, b = 1.0, 0.0
    x, y = np.asarray(x, float), np.asarray(y, float)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * x + b)))
        a -= lr * ((p - y) * x).mean()
        b -= lr * (p - y).mean()
    return float(a), float(b)


def auc(pos, neg):
    a = np.asarray(pos)[:, None]
    b = np.asarray(neg)[None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y)
    idx = np.argsort(p)
    out = 0.0
    for bv in np.array_split(idx, bins):
        if len(bv):
            out += len(bv) / len(p) * abs(y[bv].mean() - p[bv].mean())
    return float(out)


cfg = json.loads(CFG.read_text(encoding='utf8'))
pres = cfg['condition']['models']['ResNet50Repaired']['presence']
chosen = {}

for cls, ci, pos_tag in (('Acne', 0, 'acne_kuat'), ('Scars', 7, 'scar_kuat')):
    rows = []
    for sid, g in tl.groupby('source_id'):
        t = tag.get(sid)
        if t is None or len(g) < 4:
            continue
        if t == pos_tag:
            y = 1.0
        elif t == 'bersih':
            y = 0.0
        else:
            continue
        ev = float(np.mean(np.sort(P_new[g.pos.to_numpy(), ci])[-3:]))
        rows.append((split.get(sid), ev, y))
    tr = [(e, y) for sp, e, y in rows if sp == 'valid']
    ls = lambda v: float(np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4))))
    a, b = fit_logistic([ls(e) for e, _ in tr], [y for _, y in tr])
    print(f'\n{cls}: fit di valid (n={len(tr)}), a={a:.3f} b={b:.3f}')
    for sp in ('valid', 'test'):
        sub = [(e, y) for s2, e, y in rows if s2 == sp]
        if not sub:
            continue
        p = 1 / (1 + np.exp(-(a * np.array([ls(e) for e, _ in sub]) + b)))
        y = np.array([y for _, y in sub])
        print(f'  {sp}: n={len(sub)} pos {int((y==1).sum())} neg {int((y==0).sum())} | '
              f'AUC {auc(p[y==1], p[y==0]):.3f} ECE {ece(p,y):.3f} | '
              f'keyakinan pos {p[y==1].mean()*100:.1f}% neg {p[y==0].mean()*100:.1f}%')
    chosen[cls] = (a, b, ci)

for cls, (a, b, ci) in chosen.items():
    pres['a'][ci] = round(a, 4)
    pres['b'][ci] = round(b, 4)

pres['_catatan_refit'] = (
    'Kurva lama dipasang pada skala bukti model lama, yang jauh lebih tinggi: '
    'median bukti Acne 0,667 pada model lama versus 0,334 pada model hasil latih '
    'ulang, sementara wajah bersih turun dari 0,333 ke 0,000. Memakai kurva lama '
    'pada bukti baru menekan wajah berjerawat ke 33-44 persen. Acne dan Scars '
    'karena itu difit ulang pada bukti head baru memakai label tingkat wajah '
    '(acne_kuat/scar_kuat lawan bersih), fit di valid lalu diuji di test. '
    'Delapan kelas lain belum punya label tingkat wajah sehingga kurvanya belum '
    'bisa difit; kelas itu tetap memakai kurva lama.')

CFG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
print('\nditulis ke ml_config.json')
for cls, (a, b, ci) in chosen.items():
    print(f'  {cls}: a={pres["a"][ci]} b={pres["b"][ci]}')
json.dump({k: {'a': v[0], 'b': v[1]} for k, v in chosen.items()},
          open(AUD / 'presence_refit_tag_final.json', 'w'), indent=1)
