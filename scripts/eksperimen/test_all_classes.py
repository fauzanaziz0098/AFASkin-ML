"""Can the deployed model classify all ten classes AT ALL?

The six rare classes exist only as tight lesion crops, so that is the only place
the model has ever seen them. Cut patches at the training geometry (margin 2.2,
the same recipe the training crops used) and score the deployed model there.

If accuracy is high, the model HAS the knowledge and the problem is purely that
the app presents a different framing — a two-stage design (detect, then classify
a tight crop) would recover it. If accuracy is low even here, the knowledge is
not in the model and only retraining helps.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import keras
import tensorflow as tf
import yaml
from keras import layers
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
DS = ROOT / 'Dataset/acne9_acne-detection-nv9i6_v1'
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]
MARGIN = 2.2
PER_CLASS = 120


class CaffePreprocess(layers.Layer):
    def call(self, x):
        return tf.reverse(x, axis=[-1]) - tf.constant([103.939, 116.779, 123.68], tf.float32)


class L2Norm(layers.Layer):
    def call(self, x):
        return x / (tf.norm(x, axis=-1, keepdims=True) + 1e-6)


CUSTOM = {'CaffePreprocess': CaffePreprocess, 'afaskin>CaffePreprocess': CaffePreprocess,
          'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm}

model = keras.models.load_model(
    ROOT / 'outputs/condition_v31/hardneg/ft_repaired/repaired_ep1.keras',
    compile=False, custom_objects=CUSTOM)

names = yaml.safe_load((DS / 'data.yaml').read_text(encoding='utf8'))['names']

rows = []
for f in sorted((DS / 'valid' / 'labels').glob('*.txt')):
    img = DS / 'valid' / 'images' / (f.stem + '.jpg')
    if not img.is_file():
        continue
    rows.append((f, img))
print('file valid:', len(rows))
import random
random.seed(3)
random.shuffle(rows)

per = {c: 0 for c in CLS}
batch, labels = [], []


def cut(arr, cx, cy, side):
    H, W = arr.shape[:2]
    x0 = int(min(max(0, cx - side / 2), max(0, W - side)))
    y0 = int(min(max(0, cy - side / 2), max(0, H - side)))
    s = int(min(side, W - x0, H - y0))
    if s < 32:
        return None
    return arr[y0:y0 + s, x0:x0 + s]

for lp, img in rows:
    if all(v >= PER_CLASS for v in per.values() if v != 'Clear'):
        break
    arr = np.asarray(Image.open(img).convert('RGB'))
    H, W = arr.shape[:2]
    for line in lp.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c = names[int(p[0])]
        if c in per and per[c] >= PER_CLASS:
            continue
        cx, cy, bw, bh = float(p[1]) * W, float(p[2]) * H, float(p[3]) * W, float(p[4]) * H
        side = max(bw, bh) * MARGIN
        t = cut(arr, cx, cy, side)
        if t is None:
            continue
        batch.append(np.asarray(Image.fromarray(t).resize((224, 224), Image.BICUBIC), np.float32))
        labels.append(c)
        per[c] += 1

print('patch dibuat:', dict(per))
X = np.stack(batch)
P = model.predict(X, batch_size=64, verbose=0)
pred = P.argmax(1)
y = np.array([CLS.index(l) for l in labels])

print('\n=== akurasi model terdeploy pada patch geometri latih (margin 2.2)')
print(f'keseluruhan: {(pred == y).mean():.3f} | F1 makro '
      f'{__import__("sklearn.metrics", fromlist=["f1_score"]).f1_score(y, pred, average="macro"):.3f}')
print()
for i, c in enumerate(CLS):
    sel = y == i
    if sel.sum() < 5:
        continue
    acc = (pred[sel] == i).mean()
    top = pd.Series([CLS[j] for j in pred[sel]]).value_counts()
    print(f'  {c:10} n={sel.sum():4} | benar {100*acc:5.1f}% | tebakan: {top.head(3).to_dict()}')
