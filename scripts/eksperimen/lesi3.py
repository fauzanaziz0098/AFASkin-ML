"""Decisive test: remove Clear entirely and ask how well three lesion classes can
be told apart. If they cannot be separated even here, the limit is the features
or the label noise, not the class design.

Reports per-class F1 and one-vs-rest AUC on held-out tiles, plus the specific
confusion that the user complains about (bopeng and dark marks read as acne).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = AUD / 'probe11'

import keras  # noqa: E402
from keras import layers  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

tl = pd.read_csv(OUT / 'tiles11.csv')
F = np.load(AUD / 'gap_tiles.npz')['F']
F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
assert len(F) == len(tl)

LES = ['Acne', 'Bekas', 'Scars']
sel = tl['label11'].isin(LES).to_numpy()
X, y = F[sel], np.array([LES.index(v) for v in tl.loc[sel, 'label11']])
sp = tl.loc[sel, 'split'].to_numpy()
tr, va, te = sp == 'train', sp == 'valid', sp == 'test'
print(f'petak lesi: {sel.sum()} | train {tr.sum()} valid {va.sum()} test {te.sum()}')
print('sebaran train:', {LES[i]: int((y[tr] == i).sum()) for i in range(3)})
print('sebaran test :', {LES[i]: int((y[te] == i).sum()) for i in range(3)})

cw = compute_class_weight('balanced', classes=np.unique(y[tr]), y=y[tr])
cw_map = {int(i): float(w) for i, w in zip(np.unique(y[tr]), cw)}
print('class weight:', {LES[i]: round(w, 2) for i, w in cw_map.items()})

inp = keras.Input((2048,))
h = layers.Dense(256, activation='relu')(inp)
h = layers.Dropout(0.4)(h)
out = layers.Dense(3, activation='softmax')(h)
m = keras.Model(inp, out)
m.compile(keras.optimizers.Adam(1e-3), 'sparse_categorical_crossentropy', metrics=['accuracy'])
m.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=25, batch_size=128,
      class_weight=cw_map, verbose=0,
      callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

P = m.predict(X[te], batch_size=512, verbose=0)
pred = P.argmax(1)
print('\n--- TEST (petak lesi saja, tanpa Clear)')
print(f'akurasi 3 kelas : {(pred == y[te]).mean():.3f}')
print(f'F1 makro        : {f1_score(y[te], pred, average="macro"):.3f}')
for i, c in enumerate(LES):
    f1 = f1_score(y[te] == i, pred == i)
    auc = roc_auc_score(y[te] == i, P[:, i])
    print(f'  {c:6} F1 {f1:.3f} | AUC one-vs-rest {auc:.3f} | n_test {int((y[te]==i).sum())}')

# confusion
cm = pd.crosstab([LES[i] for i in y[te]], [LES[j] for j in pred],
                 rownames=['asli'], colnames=['prediksi'])
print('\nconfusion:'); print(cm.to_string())

# keluhan spesifik
for i, c in [(2, 'bopeng'), (1, 'bekas hitam')]:
    s = y[te] == i
    print(f'{c}: benar {100*(pred[s]==i).mean():.0f}% | '
          f'jadi Acne {100*(pred[s]==0).mean():.0f}%')

json.dump({'akurasi': float((pred == y[te]).mean()),
           'f1_makro': float(f1_score(y[te], pred, average='macro')),
           'n_test': int(te.sum())},
          open(OUT / 'lesi3_metrik.json', 'w'), indent=1)
m.save(OUT / 'head_lesi3.keras')
print('\ntersimpan head_lesi3.keras + lesi3_metrik.json')
