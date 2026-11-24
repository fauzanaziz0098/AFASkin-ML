"""Refit presence calibration for the deployed (repaired) head, fit on TRAIN.

Found: the shipped `presence` a/b for 8 of 10 classes were fit on the OLD head's
evidence distribution. The repaired head emits much lower evidence (Acne median
0,334 vs 0,667) while separating BETTER (AUC 0,674 vs 0,634). Applying the old
curve to the new lower evidence is what collapsed displayed confidence to
~40-50%: the curve expects evidence around 0,67 to say "80%".

So fit a/b on the repaired head's own evidence, on TRAIN faces, evaluate on
VALID/TEST. Report AUC/ECE and mean confidence on positives/negatives.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import keras
import tensorflow as tf
from keras import layers

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
FT = ROOT / 'outputs/condition_v31/hardneg/ft_repaired'
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]


class CaffePreprocess(layers.Layer):
    def call(self, x):
        return tf.reverse(x, axis=[-1]) - tf.constant([103.939, 116.779, 123.68], tf.float32)


class L2Norm(layers.Layer):
    def call(self, x):
        return x / (tf.norm(x, axis=-1, keepdims=True) + 1e-6)


C = {'CaffePreprocess': CaffePreprocess, 'afaskin>CaffePreprocess': CaffePreprocess,
     'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm}

m = keras.models.load_model(FT / 'repaired_ep1.keras', compile=False, custom_objects=C)
ln = next(l for l in m.layers if l.name == 'l2norm')
head = keras.Model(inputs=ln.output, outputs=m.output)

F = np.load(AUD / 'gap_tiles.npz')['F']
tl = pd.read_csv(AUD / 'tile_labels.csv').reset_index(drop=True)
tl['pos'] = tl.index.to_numpy()
boxes = pd.read_csv(AUD / 'kotak_terfilter.csv')

GT = {'Acne': {'acne', 'pimple'}, 'Scars': {'scar'}}
has = {}
for cls, srcs in GT.items():
    sub = boxes[(boxes.cls.isin(srcs)) & (boxes.ok_6)]
    for sid in sub.source_id.unique():
        has.setdefault(sid, set()).add(cls)

faces = []
for sid, g in tl.groupby('source_id'):
    if len(g) < 4:
        continue
    faces.append(dict(source_id=sid, split=g.split.iloc[0],
                      pos=g.pos.to_numpy(),
                      has_acne='Acne' in has.get(sid, set()),
                      has_scar='Scars' in has.get(sid, set())))

sp = pd.Series([f['split'] for f in faces]).value_counts().to_dict()
print(f'wajah {len(faces)} | split {sp}')

P = head.predict(F, batch_size=512, verbose=0)
print('prediksi head:', P.shape)


def auc(pos, neg):
    if not len(pos) or not len(neg):
        return float('nan')
    a = np.asarray(pos)[:, None]
    b = np.asarray(neg)[None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def ece(p, y, bins=10):
    p, y = np.asarray(p), np.asarray(y)
    idx = np.argsort(p)
    out = 0.0
    for b in np.array_split(idx, bins):
        if len(b):
            out += len(b) / len(p) * abs(y[b].mean() - p[b].mean())
    return float(out)


def fit_logistic(x, y, iters=600, lr=0.3):
    a, b = 1.0, 0.0
    x, y = np.asarray(x, float), np.asarray(y, float)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * x + b)))
        a -= lr * ((p - y) * x).mean()
        b -= lr * (p - y).mean()
    return float(a), float(b)


out = {}
for cls, ci, flag in (('Acne', 0, 'has_acne'), ('Scars', 7, 'has_scar')):
    ev = {}
    for f in faces:
        col = P[f['pos'], ci]
        v = float(np.mean(np.sort(col)[-3:]))
        v = min(max(v, 1e-4), 1 - 1e-4)
        ev[f['source_id']] = (np.log(v / (1 - v)), f['split'], float(f[flag]))
    tr = [v for v in ev.values() if v[1] == 'train']
    # Ground truth di audit hanya tersedia untuk wajah berlabel; untuk kelas
    # 'bersih' nilainya 0. Kalau tidak ada split train berlabel, jangan mengarang.
    if len({v[2] for v in tr}) < 2:
        print(f'{cls}: split train tidak punya kedua kelas, dilewati')
        continue
    a, b = fit_logistic([v[0] for v in tr], [v[2] for v in tr])
    rec = {'a': round(a, 4), 'b': round(b, 4)}
    for split in ('valid', 'test'):
        rows = [v for v in ev.values() if v[1] == split]
        if not rows:
            continue
        z = np.array([v[0] for v in rows])
        y = np.array([v[2] for v in rows])
        p = 1 / (1 + np.exp(-(a * z + b)))
        rec[split] = dict(
            n=len(rows), pos=int((y == 1).sum()),
            auc=round(auc(p[y == 1], p[y == 0]), 3),
            ece=round(ece(p, y), 3),
            conf_pos=round(float(p[y == 1].mean()) * 100, 1) if (y == 1).any() else None,
            conf_neg=round(float(p[y == 0].mean()) * 100, 1) if (y == 0).any() else None,
        )
        print(f'{cls} {split}: a={a:.3f} b={b:.3f} | AUC {rec[split]["auc"]} '
              f'ECE {rec[split]["ece"]} | pos {rec[split]["conf_pos"]}% neg {rec[split]["conf_neg"]}%')
    out[cls] = rec

json.dump(out, open(AUD / 'presence_refit_repaired.json', 'w'), indent=1)
print('\ntersimpan presence_refit_repaired.json')
