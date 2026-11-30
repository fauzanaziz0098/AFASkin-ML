"""Pisahkan jerawat, bekas hitam, dan bopeng pada petak domain aplikasi.

Ini himpunan paling relevan yang tersedia: 57.281 petak dipotong dengan
geometri aplikasi dari foto selfie, dan labelnya berasal dari kotak anotasi
asli (Acne 4.366, Bekas 5.770, Scars 711, Birthmark 1.482, Clear 44.952).

Fitur GAP sudah tersimpan, jadi head bisa dilatih tanpa melewati backbone.
Tujuannya menjawab satu pertanyaan: di domain yang benar-benar dipakai
aplikasi, apakah tiga kondisi yang selama ini tertukar bisa dibedakan?

Dibandingkan tiga hal:
  - akurasi 5 kelas dengan Clear
  - akurasi 3 kelas lesi saja, Clear dibuang (uji paling jujur)
  - confusion Scars->Acne dan Bekas->Acne, keluhan utamanya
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
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

tl = pd.read_csv(OUT / 'tiles11.csv')
F = np.load(AUD / 'gap_tiles.npz')['F']
F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
assert len(F) == len(tl), (len(F), len(tl))

ALL = ['Acne', 'Bekas', 'Birthmark', 'Scars', 'Clear']
LE3 = ['Acne', 'Bekas', 'Scars']


def train_eval(classes, tag):
    sel = tl['label11'].isin(classes).to_numpy()
    y = np.array([classes.index(v) for v in tl.loc[sel, 'label11']])
    X = F[sel]
    sp = tl.loc[sel, 'split'].to_numpy()
    tr, va, te = sp == 'train', sp == 'valid', sp == 'test'
    print(f'\n=== {tag}: {sel.sum()} petak | latih {tr.sum()} valid {va.sum()} uji {te.sum()}')
    print('   sebaran uji:', {classes[i]: int((y[te] == i).sum()) for i in range(len(classes))})

    cw = compute_class_weight('balanced', classes=np.unique(y[tr]), y=y[tr])
    cw_map = {int(i): float(w) for i, w in zip(np.unique(y[tr]), cw)}

    inp = keras.Input((2048,))
    h = layers.Dense(256, activation='relu')(inp)
    h = layers.Dropout(0.4)(h)
    out = layers.Dense(len(classes), activation='softmax')(h)
    m = keras.Model(inp, out)
    m.compile(keras.optimizers.Adam(1e-3), 'sparse_categorical_crossentropy', metrics=['accuracy'])
    m.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=30, batch_size=128,
          class_weight=cw_map, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

    P = m.predict(X[te], batch_size=512, verbose=0)
    pred = P.argmax(1)
    f1 = f1_score(y[te], pred, labels=range(len(classes)), average=None, zero_division=0)
    mf1 = float(f1_score(y[te], pred, labels=range(len(classes)), average='macro', zero_division=0))
    print(f'   akurasi {(pred == y[te]).mean():.4f} | macro-F1 {mf1:.4f}')
    res = {'tag': tag, 'acc': float((pred == y[te]).mean()), 'macro_f1': mf1, 'per_class': {}}
    for i, c in enumerate(classes):
        auc = float(roc_auc_score(y[te] == i, P[:, i])) if (y[te] == i).sum() > 1 else float('nan')
        print(f'     {c:<10} F1 {f1[i]:.3f}  AUC {auc:.3f}  n={int((y[te]==i).sum())}')
        res['per_class'][c] = {'f1': float(f1[i]), 'auc': auc, 'n': int((y[te] == i).sum())}

    cm = confusion_matrix(y[te], pred, labels=range(len(classes)))
    print('   confusion (baris = benar):')
    print('     ' + ' '.join(f'{c[:6]:>7}' for c in classes))
    for i, c in enumerate(classes):
        print(f'     {c[:6]:>7} ' + ' '.join(f'{cm[i][j]:>7}' for j in range(len(classes))))
    res['confusion'] = cm.tolist()
    res['classes'] = classes
    return res


def main():
    keras.utils.set_random_seed(0)
    res = [train_eval(ALL, '5 kelas dengan Clear'), train_eval(LE3, '3 kelas lesi, Clear dibuang')]
    out = OUT / 'hasil_pisah_domain.json'
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
