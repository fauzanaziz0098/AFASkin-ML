"""Refit presence calibration for the *deployed* model, on audit ground truth.

Why: the shipped `presence` a/b for 8 of 10 classes still come from the old
model. The retrained model emits lower per-tile evidence, so the displayed
confidence collapsed. But simply rescaling would be wrong if the evidence no
longer separates clean faces from acne faces — so measure AUC first.

Features in gap_tiles.npz are taken from the frozen v31 backbone. The retrained
model reuses that same frozen backbone, so its head can be applied to these
features directly. Verify with the class ordering from ml_config.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import keras
from keras import layers

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
FT = ROOT / 'outputs/condition_v31/hardneg/ft_repaired'

CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]


import tensorflow as tf


class CaffePreprocess(layers.Layer):
    def call(self, x):
        x = tf.reverse(x, axis=[-1])
        return x - tf.constant([103.939, 116.779, 123.68], tf.float32)


class L2Norm(layers.Layer):
    def call(self, x):
        return x / (tf.norm(x, axis=-1, keepdims=True) + 1e-6)


CUSTOM = {"CaffePreprocess": CaffePreprocess,
          "afaskin>CaffePreprocess": CaffePreprocess,
          "L2Norm": L2Norm, "afaskin>L2Norm": L2Norm}


def load_head(path):
    return keras.models.load_model(path, compile=False, custom_objects=CUSTOM)


def topk(col, k=3):
    return float(np.mean(np.sort(col)[-k:]))


def ece(p, y, bins=10):
    out = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float('nan')
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(allv) + 1)
    n1, n0 = len(pos), len(neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logistic(z, y, iters=200):
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * z + b)))
        w = np.clip(p * (1 - p), 1e-6, None)
        r = y - p
        ga = (w * z * r).sum()
        gb = (w * r).sum()
        haa = (w * z * z).sum() + 1e-9
        hbb = w.sum() + 1e-9
        hab = (w * z).sum()
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        a += (hbb * ga - hab * gb) / det
        b += (haa * gb - hab * ga) / det
    return float(a), float(b)


cfg = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
cond = cfg['condition']
assert cond['classes'] == CLS, cond['classes']

F = np.load(AUD / 'gap_tiles.npz')['F']
F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
tl = pd.read_csv(AUD / 'tile_labels.csv').reset_index(drop=True)
bench = pd.read_csv(AUD / 'benchmark_wajah.csv')
tag = dict(zip(bench.source_id, bench.tag))
split = dict(zip(bench.source_id, bench.split))

print(f'petak {F.shape[0]} | wajah di benchmark {len(tag)}')

models = {
    'lama': cond['models']['ResNet50']['presence'],
    'baru': cond['models']['ResNet50Repaired']['presence'],
}

for name, keras_path in (('lama', ROOT / 'outputs/condition_v31/kondisi_head.keras'),
                         ('baru', FT / 'repaired_ep1.keras')):
    if not keras_path.is_file():
        print(f'{name}: checkpoint tidak ada')
        continue
    m = load_head(keras_path)
    P = m.predict(F, batch_size=1024, verbose=0)
    print(f'\n===== head {name}: {keras_path.name} -> {P.shape}')
    for cls, ci, flag in (('Acne', 0, 'acne_kuat'), ('Scars', 7, 'scar_kuat')):
        # bukti per wajah, hanya wajah yang punya petak
        rows = []
        for sid, idx in tl.groupby('source_id').groups.items():
            t = tag.get(sid)
            if t is None:
                continue
            ev = topk(P[np.asarray(idx), ci])
            rows.append((sid, split.get(sid), ev, 1.0 if t == flag else 0.0,
                         1.0 if t == 'bersih' else 0.0))
        tr = [r for r in rows if r[1] == 'train']
        te = [r for r in rows if r[1] in ('valid', 'test')]
        if not tr:
            # tidak ada split train pada audit: pakai seluruh data untuk fit,
            # laporkan bahwa evaluasinya in-sample
            tr, te = rows, rows
            note = ' (fit in-sample, tidak ada split train)'
        else:
            note = ''
        z = np.array([np.log(min(max(r[2], 1e-4), 1 - 1e-4) /
                             (1 - min(max(r[2], 1e-4), 1 - 1e-4))) for r in tr])
        yy = np.array([max(r[3], r[4]) for r in tr])
        a, b = fit_logistic(z, yy)
        pz = np.array([np.log(min(max(r[2], 1e-4), 1 - 1e-4) /
                              (1 - min(max(r[2], 1e-4), 1 - 1e-4))) for r in te])
        py = np.array([max(r[3], r[4]) for r in te])
        p = 1 / (1 + np.exp(-(a * pz + b)))
        pos = p[py == 1]
        neg = p[py == 0]
        cur = models[name]
        print(f'  {cls}: n={len(te)} pos={len(pos)} neg={len(neg)}{note}')
        print(f'     refit a={a:.3f} b={b:.3f} | AUC {auc(pos, neg):.3f} '
              f'ECE {ece(p, py):.3f} | pos {pos.mean()*100 if len(pos) else float("nan"):.1f}% '
              f'neg {neg.mean()*100 if len(neg) else float("nan"):.1f}%')
        za = cur['a'][ci]
        zb = cur['b'][ci]
        p_cur = 1 / (1 + np.exp(-(za * pz + zb)))
        print(f'     sekarang a={za:.3f} b={zb:.3f} | AUC {auc(p_cur[py==1], p_cur[py==0]):.3f} '
              f'ECE {ece(p_cur, py):.3f} | pos {p_cur[py==1].mean()*100 if (py==1).any() else float("nan"):.1f}% '
              f'neg {p_cur[py==0].mean()*100 if (py==0).any() else float("nan"):.1f}%')
