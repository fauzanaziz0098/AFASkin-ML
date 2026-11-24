"""What Acne top-4 evidence do the specific test faces carry?

The three acne_kuat fixtures used on the device all returned tampil=[]. Acne p_cond
was 0.169-0.176, above min_condition_p 0.12, so the blocker is visualOk:
topKMean(tiles, Acne, 4) < gate_top_conf. Read the actual value so the threshold
is chosen from data instead of guessed.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import keras
import tensorflow as tf
from keras import layers

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]


class CaffePreprocess(layers.Layer):
    def call(self, x):
        return tf.reverse(x, axis=[-1]) - tf.constant([103.939, 116.779, 123.68], tf.float32)


class L2Norm(layers.Layer):
    def call(self, x):
        return x / (tf.norm(x, axis=-1, keepdims=True) + 1e-6)


CO = {"CaffePreprocess": CaffePreprocess, "afaskin>CaffePreprocess": CaffePreprocess,
      "L2Norm": L2Norm, "afaskin>L2Norm": L2Norm}
m = keras.models.load_model(HN / 'ft_repaired/repaired_ep1.keras', compile=False,
                            custom_objects=CO)
head = keras.Sequential([l for l in m.layers[-5:]])
head.build((None, 2048))
F = np.load(AUD / 'gap_tiles.npz')['F']
F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
P = head.predict(F, batch_size=2048, verbose=0)

tl = pd.read_csv(AUD / 'tile_labels.csv')
tl['pos'] = tl.index.to_numpy()
bench = pd.read_csv(AUD / 'benchmark_wajah.csv')
tag_of = dict(zip(bench[bench.split == 'valid'].source_id, bench[bench.split == 'valid'].tag))
tl['tag'] = tl.source_id.map(tag_of)
val = tl[(tl.split == 'valid') & tl.tag.notna()].reset_index(drop=True)

# the fixtures were the first 3 valid acne_kuat faces in file order
acne_ids = list(bench[(bench.split == 'valid') & (bench.tag == 'acne_kuat')].source_id)[:3]
scar_ids = list(bench[(bench.split == 'valid') & (bench.tag == 'scar_kuat')].source_id)[:3]
print('acne fixtures:', acne_ids)
print('scar fixtures:', scar_ids)

print(f"\n{'source_id':50} {'kelas':10} {'top4 Acne':>9} {'top4 Scars':>10} {'median Acne':>11}")
for tag, ids in (('acne_kuat', acne_ids), ('scar_kuat', scar_ids)):
    for sid in ids:
        g = val[val.source_id == sid]
        if len(g) < 4:
            print(f'{sid[:48]:50} {tag:10} (petak < 4)')
            continue
        rows = P[g.pos.to_numpy()]
        t4 = np.sort(rows, axis=0)[-4:].mean(0)
        med = np.median(rows, axis=0)
        print(f'{sid[:48]:50} {tag:10} {t4[0]:9.3f} {t4[7]:10.3f} {med[0]:11.3f}')

print('\nsebaran top4 Acne pada semua kelompok (median / p25 / p75):')
for tag, g in val.groupby('tag'):
    vals = []
    for sid, gg in g.groupby('source_id'):
        rows = P[gg.pos.to_numpy()]
        if len(rows) >= 4:
            vals.append(float(np.sort(rows, axis=0)[-4:].mean(0)[0]))
    if vals:
        print(f'  {tag:11} n={len(vals):3d} {np.median(vals):.3f} / '
              f'{np.percentile(vals,25):.3f} / {np.percentile(vals,75):.3f}')

print('\nambang Acne vs recall dan false positive wajah bersih:')
bersih = []
acne = []
for sid, g in val.groupby('source_id'):
    rows = P[g.pos.to_numpy()]
    if len(rows) < 4:
        continue
    t4 = float(np.sort(rows, axis=0)[-4:].mean(0)[0])
    tag = g.tag.iloc[0]
    if tag == 'bersih':
        bersih.append(t4)
    elif tag == 'acne_kuat':
        acne.append(t4)
bersih, acne = np.array(bersih), np.array(acne)
for X in (0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.34, 0.38):
    print(f'  X {X:.2f} -> Acne tampil {100*(acne >= X).mean():5.1f}% | '
          f'wajah bersih kena {100*(bersih >= X).mean():5.1f}%')
