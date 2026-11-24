"""Train a head on cached GAP features with the corrected scar labels.

Only the head moves (frozen backbone), so this is minutes, not hours. Compare
against the deployed head at face level using the app's own top-4 statistic,
with the real question: on scar_kuat faces does Scars beat Acne?
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import keras
from keras import layers
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = AUD / 'head_f7'
OUT.mkdir(exist_ok=True)
CLS = ["Acne", "Birthmark", "Blackhead", "Cysts", "Milium", "Papular",
       "Purulent", "Scars", "Whitehead", "Clear"]

F = np.load(AUD / 'gap_tiles.npz')['F']
F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
tl = pd.read_csv(AUD / 'tiles_relabel_f7.csv').reset_index(drop=True)

# gap_tiles.npz berisi petak acnenew saja, dan urutannya sama dengan
# tiles_relabel_f7 (keduanya dibangun dari manifest urutan yang sama).
assert len(tl) == len(F), (len(tl), len(F))
print('label petak:', tl.label.value_counts().to_dict())
y = np.array([CLS.index(l) for l in tl.label])
print('kelas yang hadir:', sorted(set(tl.label)))

tr = (tl.split == 'train').to_numpy()
va = (tl.split == 'valid').to_numpy()
print('train', tr.sum(), 'valid', va.sum())

present = np.unique(y[tr])
cw = compute_class_weight('balanced', classes=present, y=y[tr])
print('class weight:', {CLS[i]: round(float(w), 2) for i, w in zip(present, cw)})
cw_map = {int(i): float(w) for i, w in zip(present, cw)}

inp = keras.Input((2048,), name='gap')
h = layers.Dense(512, activation='relu')(inp)
h = layers.Dropout(0.3)(h)
h = layers.Dense(256, activation='relu')(h)
h = layers.Dropout(0.2)(h)
out = layers.Dense(len(CLS), activation='softmax')(h)
m = keras.Model(inp, out)
m.compile(keras.optimizers.Adam(1e-3), 'sparse_categorical_crossentropy', metrics=['accuracy'])
m.fit(F[tr], y[tr], validation_data=(F[va], y[va]), epochs=12, batch_size=256,
      class_weight=cw_map, verbose=2,
      callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

np.save(OUT / 'probs.npy', m.predict(F, batch_size=1024, verbose=0))
m.save(OUT / 'head_f7.keras')
print('tersimpan', OUT)
