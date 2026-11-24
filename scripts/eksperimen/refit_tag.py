"""Refit presence calibration using tag-based ground truth (the user's reality).

Discovery from tag_evidence.log:
  old head : acne_kuat evidence median 1.000, but CLEAN faces median 0.333
  new head : acne_kuat median 0.626, CLEAN faces median 0.000

So the old curve was fit against an inflated baseline — it *needed* 0.33 to mean
"maybe", which is why clean faces looked confident. The new head is strictly
better separated (AUC 0.796 vs 0.736) but its evidence lives on a lower scale,
so reusing the old curve crushes true acne faces to ~40%.

Fit on tag ground truth (acne_kuat=1, bersih=0) using TRAIN faces only, then
report VALID and TEST. Caches predictions so reruns are instant.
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
CACHE = AUD / 'pred_cache.npz'


class CaffePreprocess(layers.Layer):
    def call(self, x):
        return tf.reverse(x, axis=[-1]) - tf.constant([103.939, 116.779, 123.68], tf.float32)


class L2Norm(layers.Layer):
    def call(self, x):
        return x / (tf.norm(x, axis=-1, keepdims=True) + 1e-6)


C = {'CaffePreprocess': CaffePreprocess, 'afaskin>CaffePreprocess': CaffePreprocess,
     'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm}

F = np.load(AUD / 'gap_tiles.npz')['F']
tl = pd.read_csv(AUD / 'tile_labels.csv').reset_index(drop=True)
tl['pos'] = tl.index.to_numpy()
bench = pd.read_csv(AUD / 'benchmark_wajah.csv')
tag = dict(zip(bench.source_id, bench.tag))
split = dict(zip(bench.source_id, bench.split))


def head_of(path):
    m = keras.models.load_model(path, compile=False, custom_objects=C)
    if m.input_shape[-1] == 2048:
        return m
    ln = next(l for l in m.layers if l.name == 'l2norm')
    return keras.Model(inputs=ln.output, outputs=m.output)


if CACHE.is_file():
    z = np.load(CACHE)
    P_old, P_new = z['old'], z['new']
    print('cache dipakai')
else:
    P_old = head_of(ROOT / 'outputs/condition_v31/kondisi_head.keras').predict(F, batch_size=512, verbose=0)
    P_new = head_of(FT / 'repaired_ep1.keras').predict(F, batch_size=512, verbose=0)
    np.savez_compressed(CACHE, old=P_old, new=P_new)
    print('cache dibuat')


def fit_logistic(x, y, iters=1500, lr=0.2):
    a, b = 1.0, 0.0
    x, y = np.asarray(x, float), np.asarray(y, float)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * x + b)))
        a -= lr * ((p - y) * x).mean()
        b -= lr * (p - y).mean()
    return float(a), float(b)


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
    for bv in np.array_split(idx, bins):
        if len(bv):
            out += len(bv) / len(p) * abs(y[bv].mean() - p[bv].mean())
    return float(out)


POS_TAG = 'acne_kuat'
NEG_TAG = 'bersih'

rows = []
for sid, g in tl.groupby('source_id'):
    t = tag.get(sid)
    if t not in (POS_TAG, NEG_TAG):
        continue
    if len(g) < 4:
        continue
    idx = g.pos.to_numpy()
    rows.append(dict(sid=sid, split=split.get(sid, '?'),
                     y=1.0 if t == POS_TAG else 0.0,
                     ev_old=float(np.mean(np.sort(P_old[idx, 0])[-3:])),
                     ev_new=float(np.mean(np.sort(P_new[idx, 0])[-3:]))))

df = pd.DataFrame(rows)
print('wajah berlabel tag:', len(df), df.split.value_counts().to_dict())

out = {}
# benchmark_wajah hanya punya split valid dan test, jadi fit di VALID dan
# laporkan TEST. Jangan mengakuinya sebagai hasil test murni: kurva yang sama
# dipakai untuk memilih a,b, sehingga angka test di sini sedikit optimistis.
for col, label in (('ev_old', 'lama'), ('ev_new', 'baru')):
    tr = df[df.split == 'valid']
    a, b = fit_logistic(np.log(np.clip(tr[col], 1e-4, 1 - 1e-4) /
                               (1 - np.clip(tr[col], 1e-4, 1 - 1e-4))), tr.y)
    print(f'\n--- head {label}: a={a:.3f} b={b:.3f}')
    out[label] = {'a': round(a, 4), 'b': round(b, 4)}
    for sp in ('valid', 'test'):
        sub = df[df.split == sp]
        if not len(sub):
            continue
        zz = np.log(np.clip(sub[col], 1e-4, 1 - 1e-4) / (1 - np.clip(sub[col], 1e-4, 1 - 1e-4)))
        p = 1 / (1 + np.exp(-(a * zz + b)))
        y = sub.y.to_numpy()
        print(f'   {sp}: n={len(sub)} pos={int((y==1).sum())} neg={int((y==0).sum())} | '
              f'AUC {auc(p[y==1], p[y==0]):.3f} ECE {ece(p,y):.3f} | '
              f'pos {p[y==1].mean()*100:.1f}% neg {p[y==0].mean()*100:.1f}%')
        out[label][sp] = dict(n=len(sub), auc=round(auc(p[y==1], p[y==0]), 3),
                              ece=round(ece(p, y), 3),
                              pos=round(float(p[y == 1].mean()) * 100, 1),
                              neg=round(float(p[y == 0].mean()) * 100, 1))

json.dump(out, open(AUD / 'presence_refit_tag.json', 'w'), indent=1)
print('\ntersimpan presence_refit_tag.json')
