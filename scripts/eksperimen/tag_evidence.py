"""The user-visible question: on faces a human calls 'acne_kuat' vs 'bersih',
what does the deployed head's evidence look like, and what confidence is honest?

Reports for both heads, using tag-based groups only (the practical case).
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


def head_of(path):
    m = keras.models.load_model(path, compile=False, custom_objects=C)
    if m.input_shape[-1] == 2048:
        return m
    ln = next(l for l in m.layers if l.name == 'l2norm')
    return keras.Model(inputs=ln.output, outputs=m.output)


def auc(pos, neg):
    a = np.asarray(pos)[:, None]
    b = np.asarray(neg)[None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


for name, path in (('lama ResNet50', ROOT / 'outputs/condition_v31/kondisi_head.keras'),
                   ('baru Repaired', FT / 'repaired_ep1.keras')):
    P = head_of(path).predict(F, batch_size=512, verbose=0)
    print(f'\n===== {name}')
    for cls, ci in (('Acne', 0), ('Scars', 7)):
        ev = {}
        for sid, g in tl.groupby('source_id'):
            if len(g) < 4:
                continue
            t = tag.get(sid)
            if t is None:
                continue
            v = float(np.mean(np.sort(P[g.pos.to_numpy(), ci])[-3:]))
            ev[sid] = (v, t)
        pos = [v for v, t in ev.values() if t == 'acne_kuat' if cls == 'Acne'] or \
              [v for v, t in ev.values() if t == 'scar_kuat']
        neg = [v for v, t in ev.values() if t == 'bersih']
        ppos = np.array(pos)
        pneg = np.array(neg)
        print(f'  {cls}: acne_kuat/scar_kuat n={len(ppos)} median {np.median(ppos):.3f} '
              f'p25 {np.percentile(ppos,25):.3f} p75 {np.percentile(ppos,75):.3f} | '
              f'bersih n={len(pneg)} median {np.median(pneg):.3f}')
        print(f'       AUC {auc(ppos, pneg):.3f}')

# What the shipped config now says, per head, at a few evidence levels
cfg = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
print('\n===== keyakinan yang tampil pada beberapa tingkat bukti (Acne)')
print('bukti   lama(a=1.245,b=2.391)   repaired lama-kurva(a=0.770,b=0.256)   repaired refit(a=0.318,b=-0.132)')
for evv in (0.05, 0.10, 0.20, 0.334, 0.50, 0.667, 0.85):
    z = np.log(evv / (1 - evv))
    def sig(a, b):
        return 1 / (1 + np.exp(-(a * z + b)))
    print(f'{evv:.3f}   {sig(1.245,2.391)*100:6.1f}%              '
          f'{sig(0.770,0.256)*100:6.1f}%                      {sig(0.318,-0.132)*100:6.1f}%')
