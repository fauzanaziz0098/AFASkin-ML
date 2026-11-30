"""Does pooling bopeng from all three sources fix the weakest class?

Acnenew only gives 196 held-out bopeng tiles. The deployed index already holds
1,216 Scars tiles from acne9 and 1,344 from pimples (keloid) that the probe above
never saw. Extract GAP features for those, then retrain the 3-class lesion head
with the bigger bopeng pool and compare F1 against the acnenew-only run.

Only the head moves; the backbone stays frozen. Features are computed once and
cached so the comparison can be repeated cheaply.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import keras
import tensorflow as tf
from keras import layers
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
HN = ROOT / 'outputs/condition_v31/hardneg'
AUD = HN / 'label_audit'
OUT = AUD / 'probe11'
IMG = HN / 'ft_tiles2' / 'img'
LES = ['Acne', 'Bekas', 'Scars']


class CaffePreprocess(layers.Layer):
    def call(self, x):
        return tf.reverse(x, axis=[-1]) - tf.constant([103.939, 116.779, 123.68], tf.float32)


class L2Norm(layers.Layer):
    def call(self, x):
        return x / (tf.norm(x, axis=-1, keepdims=True) + 1e-6)


CUSTOM = {'CaffePreprocess': CaffePreprocess, 'afaskin>CaffePreprocess': CaffePreprocess,
          'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm}

# ---------- 1. kumpulkan petak lesi dari SEMUA sumber ----------
idx = pd.read_csv(HN / 'ft_repaired_index.csv')
MAP_OLD = {'Acne': 'Acne', 'Scars': 'Scars'}
loc = idx[idx.label.isin(MAP_OLD)].copy()
loc['lesi'] = loc.label.map(MAP_OLD)

# tambahkan petak acnenew dengan pemetaan BENAR (spot -> Bekas)
tl11 = pd.read_csv(OUT / 'tiles11.csv')
tl11 = tl11[tl11.label11.isin(LES)][['name', 'split', 'label11']].rename(
    columns={'label11': 'lesi'})

# acne9/pimples: 'Scars' asli -> Scars ; Acne -> Acne
other = loc[['name', 'split', 'lesi']]
pool = pd.concat([other, tl11], ignore_index=True)
# buang duplikat: petak acnenew dari tiles11 menang (label lebih tepat)
pool = pool.drop_duplicates(subset='name', keep='last')
print('petak lesi terkumpul:', len(pool), '|', pool.lesi.value_counts().to_dict())
print('per split:'); print(pd.crosstab(pool.lesi, pool.split).to_string())

# ---------- 2. fitur GAP, cache ----------
cache = OUT / 'gap_lesi_pool.npz'
if cache.is_file():
    F = np.load(cache)['F']
    assert len(F) == len(pool)
    print('fitur dari cache', F.shape)
else:
    model = keras.models.load_model(
        ROOT / 'outputs/condition_v31/condition_resnet50_v31.keras',
        compile=False, custom_objects=CUSTOM)
    cut = max(i for i, l in enumerate(model.layers) if l.name in ('l2norm', 'gap')) + 1
    feat = keras.Model(model.input, model.layers[cut - 1].output)
    print('layer fitur:', model.layers[cut - 1].name, feat.output_shape, flush=True)

    names = pool.name.tolist()
    out = []
    B = 96
    for i in range(0, len(names), B):
        arr = []
        for n in names[i:i + B]:
            p = IMG / n
            try:
                arr.append(np.asarray(Image.open(p).convert('RGB').resize((224, 224)), np.float32))
            except Exception:
                arr.append(np.zeros((224, 224, 3), np.float32))
        out.append(feat.predict(np.stack(arr), batch_size=B, verbose=0))
        if (i // B) % 20 == 0:
            print(f'  {i}/{len(names)}', flush=True)
    F = np.concatenate(out)
    np.savez_compressed(cache, F=F)
    print('fitur tersimpan', F.shape, flush=True)

F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
y = np.array([LES.index(v) for v in pool.lesi])
sp = pool.split.to_numpy()
tr, va, te = sp == 'train', sp == 'valid', sp == 'test'

cw = compute_class_weight('balanced', classes=np.unique(y[tr]), y=y[tr])
cw_map = {int(i): float(w) for i, w in zip(np.unique(y[tr]), cw)}
print('class weight:', {LES[i]: round(w, 2) for i, w in cw_map.items()})

inp = keras.Input((F.shape[1],))
h = layers.Dense(256, activation='relu')(inp)
h = layers.Dropout(0.4)(h)
outp = layers.Dense(3, activation='softmax')(h)
m = keras.Model(inp, outp)
m.compile(keras.optimizers.Adam(1e-3), 'sparse_categorical_crossentropy', metrics=['accuracy'])
m.fit(F[tr], y[tr], validation_data=(F[va], y[va]), epochs=30, batch_size=128,
      class_weight=cw_map, verbose=2,
      callbacks=[keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)])

P = m.predict(F[te], batch_size=512, verbose=0)
pred = P.argmax(1)
print('\n===== TEST dengan bopeng gabungan 3 sumber')
print(f'akurasi : {(pred == y[te]).mean():.3f}')
print(f'F1 makro: {f1_score(y[te], pred, average="macro"):.3f}')
for i, c in enumerate(LES):
    print(f'  {c:6} F1 {f1_score(y[te]==i, pred==i):.3f} | '
          f'AUC {roc_auc_score(y[te]==i, P[:, i]):.3f} | n_test {int((y[te]==i).sum())}')
cm = pd.crosstab([LES[i] for i in y[te]], [LES[j] for j in pred],
                 rownames=['asli'], colnames=['prediksi'])
print('\nconfusion:'); print(cm.to_string())
for i, c in [(2, 'bopeng'), (1, 'bekas hitam')]:
    s = y[te] == i
    print(f'{c}: benar {100*(pred[s]==i).mean():.0f}% | jadi Acne {100*(pred[s]==0).mean():.0f}%')

m.save(OUT / 'head_lesi3_pool.keras')
