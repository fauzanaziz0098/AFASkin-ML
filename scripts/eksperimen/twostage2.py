"""Two-window scoring on the selfie domain, with the correct feature source.

Previous attempt read ft_tiles2/img, which is contaminated, and produced nonsense
(all-Acne). Here the wide window comes from gap_tiles.npz (already aligned with
tiles_relabel_f7) and the tight window is cut from the real acnenew sources.

Question: does adding a tight centre crop help the classes that exist in the
selfie test split (Acne, Birthmark, Scars, Clear), and does it leave the others
untouched? The six rare classes have no selfie ground truth at all, which this
test cannot and will not claim to fix.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import keras
import tensorflow as tf
from keras import layers
from PIL import Image
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
OUT = AUD / 'twostage'
OUT.mkdir(exist_ok=True)
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]
TIGHT = 0.45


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
cut_i = max(i for i, l in enumerate(dep.layers) if l.name in ('l2norm', 'gap'))
feat_m = keras.Model(dep.input, dep.layers[cut_i].output)

hin = keras.Input((2048,))
z = hin
for l in dep.layers[cut_i + 1:]:
    z = l(z)
head = keras.Model(hin, z)

tl = pd.read_csv(AUD / 'tiles_relabel_f7.csv')
te = tl[tl.split == 'test'].reset_index(drop=True)
Fw = np.load(AUD / 'gap_tiles.npz')['F'][(tl.split == 'test').to_numpy()]
Fw = Fw / (np.linalg.norm(Fw, axis=1, keepdims=True) + 1e-6)
print('petak uji:', len(te), '| fitur lebar', Fw.shape)

cacheT = OUT / 'tight_test.npz'
if cacheT.is_file():
    Ft = np.load(cacheT)['F']
else:
    # petak uji hanya: crop tengah dari gambar sumber asli
    src_cache = {}
    arr = []
    for r in te.itertuples():
        p = ROOT / r.name
        im = src_cache.get(str(p))
        if im is None:
            im = np.asarray(Image.open(p).convert('RGB'))
            src_cache[str(p)] = im
        s = int(r.s * TIGHT)
        x0 = int(r.x + (r.s - s) / 2)
        y0 = int(r.y + (r.s - s) / 2)
        t = im[max(0, y0):y0 + s, max(0, x0):x0 + s]
        arr.append(np.asarray(Image.fromarray(t).resize((224, 224), Image.BICUBIC), np.float32))
        if len(arr) % 2000 == 0:
            k = len(arr)
            part = feat_m.predict(np.stack(arr[-2000:]), batch_size=96, verbose=0)
            if k == 2000:
                F_list = [part]
            else:
                F_list.append(part)
            print(f'  {k}/{len(te)}', flush=True)
    rest = len(arr) % 2000
    if rest:
        F_list.append(feat_m.predict(np.stack(arr[-rest:]), batch_size=96, verbose=0))
    Ft = np.concatenate(F_list)
    Ft = Ft / (np.linalg.norm(Ft, axis=1, keepdims=True) + 1e-6)
    np.savez_compressed(cacheT, F=Ft)
print('fitur ketat', Ft.shape)

y = np.array([CLS.index(l) for l in te.label])
Pw = head.predict(Fw, batch_size=1024, verbose=0)
Pt = head.predict(Ft, batch_size=1024, verbose=0)


def rep(tag, pred):
    print(f'\n=== {tag}')
    print(f'  akurasi {(pred == y).mean():.3f} | F1 makro '
          f'{f1_score(y, pred, average="macro"):.3f}')
    for i, c in enumerate(CLS):
        sel = y == i
        if sel.sum() < 5:
            continue
        print(f'  {c:10} n={sel.sum():5} benar {100*(pred[sel]==i).mean():5.1f}%')


rep('petak lebar saja (kondisi sekarang)', Pw.argmax(1))
rep('crop ketat saja', Pt.argmax(1))
for w in (0.3, 0.5, 0.7):
    rep(f'gabungan (bobot ketat {w})', ((Pw ** (1 - w)) * (Pt ** w)).argmax(1))
