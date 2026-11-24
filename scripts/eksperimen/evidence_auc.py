"""Measure whether the deployed model's tile evidence even separates acne faces.

If evidence on acne_kuat faces is statistically indistinguishable from clean
faces, no calibration can honestly show 80-99% — that would be fabrication.
So measure AUC of raw evidence first, then fit calibration only if it separates.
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


def head_of(path):
    """Return a model that maps 2048-d GAP features -> 10 class probs."""
    m = keras.models.load_model(path, compile=False, custom_objects=C)
    if m.input_shape[-1] == 2048:
        return m, m                      # sudah berupa head atas fitur GAP
    ln = next(l for l in m.layers if l.name == 'l2norm')
    return keras.Model(inputs=ln.output, outputs=m.output), m


F = np.load(AUD / 'gap_tiles.npz')['F']
# F is raw GAP output; the head starts with L2Norm, so feed it raw.
tl = pd.read_csv(AUD / 'tile_labels.csv').reset_index(drop=True)
bench = pd.read_csv(AUD / 'benchmark_wajah.csv')
tag = dict(zip(bench.source_id, bench.tag))
split = dict(zip(bench.source_id, bench.split))
boxes = pd.read_csv(AUD / 'kotak_terfilter.csv')

# Ground truth from contrast-passing annotation boxes (audit-verified).
GT = {'Acne': {'acne', 'pimple'}, 'Scars': {'scar'}}
has = {}
for cls, srcs in GT.items():
    sub = boxes[(boxes.cls.isin(srcs)) & (boxes.ok_6)]
    for sid in sub.source_id.unique():
        has.setdefault(sid, set()).add(cls)

print(f'petak {F.shape[0]} | wajah benchmark {len(tag)}')
print('tag:', pd.Series(list(tag.values())).value_counts().to_dict())

for name, path in (('lama ResNet50', ROOT / 'outputs/condition_v31/kondisi_head.keras'),
                   ('baru Repaired', FT / 'repaired_ep1.keras')):
    if not path.is_file():
        print(f'{name}: tidak ada {path.name}')
        continue
    hm, full = head_of(path)
    P = hm.predict(F, batch_size=512, verbose=0)
    print(f'\n===== head {name} -> {P.shape}')

    for cls, ci in (('Acne', 0), ('Scars', 7)):
        rows = []
        for sid, g in tl.groupby('source_id'):
            if len(g) < 4:
                continue
            ev = float(np.mean(np.sort(P[g.index.to_numpy(), ci])[-3:]))
            pos = 1.0 if cls in has.get(sid, set()) else 0.0
            rows.append((sid, split.get(sid, '?'), ev, pos, tag.get(sid)))
        pos = np.array([r[2] for r in rows if r[3] == 1])
        neg = np.array([r[2] for r in rows if r[3] == 0])
        if not len(pos) or not len(neg):
            print(f'  {cls}: pos={len(pos)} neg={len(neg)} — tidak cukup')
            continue
        # rank AUC
        allv = np.concatenate([pos, neg])
        order = allv.argsort()
        ranks = np.empty(len(allv))
        ranks[order] = np.arange(1, len(allv) + 1)
        a = (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
        print(f'  {cls}: n={len(rows)} pos={len(pos)} neg={len(neg)} | '
              f'bukti pos median {np.median(pos):.3f} neg median {np.median(neg):.3f} | '
              f'AUC bukti mentah {a:.3f}')
