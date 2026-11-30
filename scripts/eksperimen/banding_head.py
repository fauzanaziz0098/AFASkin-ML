"""Bandingkan head terdeploy dengan head yang dilatih memakai label domain aplikasi.

Dua-duanya dinilai pada petak uji yang sama (split test dari tiles11.csv), jadi
angkanya sebanding. probs.npy berisi keluaran head terdeploy untuk seluruh 57.281
petak; head baru dilatih dari fitur GAP yang sama.

Tujuannya menjawab: apakah memakai label domain selfie benar-benar menolong
jerawat dan bekas, bukan hanya terlihat bagus di kertas?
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

# label 10 kelas yang dipakai model terdeploy
CLS10 = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
         'Scars', 'Whitehead', 'Clear']
# pemetaan label audit -> 10 kelas. Bekas hitam selama ini masuk Scars, dan
# memang begitu kontrak aplikasi sekarang (tidak menambah kelas baru).
MAP10 = {'Acne': 'Acne', 'Bekas': 'Scars', 'Birthmark': 'Birthmark',
         'Scars': 'Scars', 'Clear': 'Clear'}

tl = pd.read_csv(OUT / 'tiles11.csv')
F = np.load(AUD / 'gap_tiles.npz')['F']
F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
P_OLD = np.load(AUD / 'head_f7' / 'probs.npy')
assert len(F) == len(tl) == len(P_OLD), (len(F), len(tl), len(P_OLD))

y10 = np.array([CLS10.index(MAP10[v]) for v in tl['label11']])
sp = tl['split'].to_numpy()
tr, va, te = sp == 'train', sp == 'valid', sp == 'test'


def score(name, pred, prob_lesion, mask):
    """mask: True untuk petak lesi (bukan Clear) pada split uji."""
    y = y10[mask]
    p = pred[mask]
    f1 = f1_score(y, p, labels=range(10), average=None, zero_division=0)
    mf1 = float(f1_score(y, p, labels=range(10), average='macro', zero_division=0))
    acc = float((p == y).mean())
    print(f'\n=== {name} (petak lesi uji, Clear dibuang)')
    print(f'  akurasi {acc:.4f}  macro-F1 {mf1:.4f}')
    out = {'name': name, 'acc': acc, 'macro_f1': mf1, 'per_class': {}}
    for i in (0, 1, 7):  # Acne, Birthmark, Scars
        n = int((y == i).sum())
        if n == 0:
            continue
        auc = float(roc_auc_score(y == i, prob_lesion[i][mask])) if n > 1 else float('nan')
        print(f'    {CLS10[i]:<10} F1 {f1[i]:.3f}  AUC {auc:.3f}  n={n}')
        out['per_class'][CLS10[i]] = {'f1': float(f1[i]), 'auc': auc, 'n': n}
    # berapa petak lesi yang jatuh ke Clear
    to_clear = int((p == 9).sum())
    print(f'    lesi -> Clear: {to_clear}/{len(y)}')
    out['ke_clear'] = to_clear
    return out


def main():
    keras.utils.set_random_seed(0)

    # --- model terdeploy (head f7) pada split uji
    pred_old = P_OLD.argmax(1)
    prob_old = P_OLD.T
    res = [score('terdeploy (head f7)', pred_old, prob_old, te & (y10 != 9))]

    # --- head baru: dilatih dengan label domain aplikasi, 10 kelas, Clear tetap ada
    X = F
    cw = compute_class_weight('balanced', classes=np.unique(y10[tr]), y=y10[tr])
    cw_map = {int(i): float(w) for i, w in zip(np.unique(y10[tr]), cw)}

    inp = keras.Input((2048,))
    h = layers.Dense(256, activation='relu')(inp)
    h = layers.Dropout(0.4)(h)
    out = layers.Dense(10, activation='softmax')(h)
    m = keras.Model(inp, out)
    m.compile(keras.optimizers.Adam(1e-3), 'sparse_categorical_crossentropy', metrics=['accuracy'])
    m.fit(X[tr], y10[tr], validation_data=(X[va], y10[va]), epochs=30, batch_size=128,
          class_weight=cw_map, verbose=0,
          callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

    P_new = m.predict(X[te], batch_size=512, verbose=0)
    full = np.zeros((len(tl), 10), dtype='float32')
    full[te] = P_new
    res.append(score('head label domain aplikasi', full.argmax(1), full.T, te & (y10 != 9)))

    # akurasi keseluruhan pada semua petak uji (termasuk Clear)
    for name, P in (('terdeploy', P_OLD), ('head baru', full)):
        p = P[te].argmax(1)
        print(f'\n[{name}] semua petak uji: akurasi {(p == y10[te]).mean():.4f} '
              f'macro-F1 {f1_score(y10[te], p, labels=range(10), average="macro", zero_division=0):.4f}')

    p = OUT / 'banding_head_domain.json'
    p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf8')
    print('\ntersimpan:', p)


if __name__ == '__main__':
    main()
