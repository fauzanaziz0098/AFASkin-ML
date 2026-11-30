"""Upper bound: if we crop AROUND THE LESION (oracle), can the deployed model
classify every class correctly on selfie photos?

This separates two very different problems:
  * framing — solvable by a two-stage app (detect, then crop, then classify)
  * knowledge — only retraining fixes it

The oracle crop uses ground-truth boxes, so the number is an upper bound, not a
result. It answers one question: is the knowledge there for selfie photos at all?
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import keras
import tensorflow as tf
import yaml
from keras import layers
from PIL import Image
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
OUT = AUD / 'twostage'
OUT.mkdir(exist_ok=True)
DS = ROOT / 'Dataset/acnenew_acne-new_v36'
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

dep = keras.models.load_model(HN / 'ft_repaired' / 'repaired_ep1.keras',
                              compile=False, custom_objects=CUSTOM)
names = yaml.safe_load((DS / 'data.yaml').read_text(encoding='utf8'))['names']
# label acnenew huruf kecil dan harus dipetakan ke 10 kelas
MAP = {'acne': 'Acne', 'pimple': 'Acne', 'scar': 'Scars', 'spot': 'Clear',
       'mole1': 'Birthmark', 'mole2': 'Birthmark'}

# semua kotak acnenew (hanya split train tersedia; evaluasi pada foto yang tidak
# dipakai melatih petak = valid/test tidak ada, jadi pakai seluruhnya sebagai
# cek kelayakan, bukan angka produksi)
rows = []
for split in ('train', 'valid', 'test'):
    ld = DS / split / 'labels'
    if not ld.is_dir():
        continue
    for f in ld.glob('*.txt'):
        img = DS / split / 'images' / (f.stem + '.jpg')
        if not img.is_file():
            continue
        rows.append((f, img))
print('foto acnenew:', len(rows))

random.seed(21)
random.shuffle(rows)

per = {c: 0 for c in CLS}
arrs, labels = [], []
for lp, img in rows:
    if all(per[c] >= PER_CLASS for c in CLS if c != 'Clear'):
        break
    arr = np.asarray(Image.open(img).convert('RGB'))
    H, W = arr.shape[:2]
    for line in lp.read_text().splitlines():
        q = line.split()
        if len(q) < 5:
            continue
        c0 = names[int(q[0])]
        c = MAP.get(c0)
        if c is None or c not in per or per[c] >= PER_CLASS:
            continue
        cx, cy = float(q[1]) * W, float(q[2]) * H
        bw, bh = float(q[3]) * W, float(q[4]) * H
        side = max(bw, bh) * MARGIN
        if side < 40:
            side = 40.0
        x0 = int(min(max(0, cx - side / 2), max(0, W - side)))
        y0 = int(min(max(0, cy - side / 2), max(0, H - side)))
        s = int(min(side, W - x0, H - y0))
        if s < 32:
            continue
        t = arr[y0:y0 + s, x0:x0 + s]
        arrs.append(np.asarray(Image.fromarray(t).resize((224, 224), Image.BICUBIC), np.float32))
        labels.append(c)
        per[c] += 1

print('crop oracle dibuat:', per)
X = np.stack(arrs)
P = dep.predict(X, batch_size=64, verbose=0)
pred = P.argmax(1)
y = np.array([CLS.index(l) for l in labels])

print('\n=== BATAS ATAS: crop di sekitar lesi (pakai anotasi) pada foto selfie acnenew')
print(f'  akurasi {(pred == y).mean():.3f} | F1 makro {f1_score(y, pred, average="macro"):.3f}')
for i, c in enumerate(CLS):
    sel = y == i
    if sel.sum() < 5:
        continue
    top = pd.Series([CLS[j] for j in pred[sel]]).value_counts()
    print(f'  {c:10} n={sel.sum():4} benar {100*(pred[sel]==i).mean():5.1f}% | '
          f'tebakan {top.head(2).to_dict()}')
