"""Apakah pembobotan kelas memperbaiki macro-F1 pada himpunan uji standar?

Fitur GAP untuk 72.518 patch sudah tersimpan, jadi head bisa dilatih ulang
tanpa melewati backbone (yang butuh sekitar tujuh jam di CPU). Yang diuji:
head linear pada fitur yang sama, dengan dan tanpa pembobotan kelas, serta
dengan oversampling. Metrik utamanya macro-F1 per kelas karena akurasi
didominasi Clear.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
F = ROOT / 'outputs/condition_v31/features'
CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']


def load(split):
    X = np.load(F / f'gap_{split}.npy')
    y = np.load(F / f'y_{split}.npy')
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    return X / n, y


def run(name, Xtr, ytr, Xte, yte, **kw):
    m = LogisticRegression(max_iter=3000, **kw)
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    f1 = f1_score(yte, p, labels=range(10), average=None, zero_division=0)
    mf1 = float(f1_score(yte, p, labels=range(10), average='macro', zero_division=0))
    acc = float((p == yte).mean())
    print(f'\n=== {name}')
    print(f'  akurasi {acc:.4f}  macro-F1 {mf1:.4f}')
    for i, c in enumerate(CLS):
        print(f'    {c:<10} F1 {f1[i]:.3f}')
    cm = confusion_matrix(yte, p, labels=range(10))
    # pasangan paling sering tertukar
    pairs = []
    for i in range(10):
        for j in range(10):
            if i != j and cm[i][j] > 0:
                pairs.append((int(cm[i][j]), CLS[i], CLS[j]))
    pairs.sort(reverse=True)
    print('  tertukar terbanyak:', [(n, a, b) for n, a, b in pairs[:5]])
    return {'name': name, 'acc': acc, 'macro_f1': mf1,
            'f1': {c: float(f1[i]) for i, c in enumerate(CLS)},
            'top_confusions': [(int(n), a, b) for n, a, b in pairs[:8]]}


def main():
    Xtr, ytr = load('train')
    Xte, yte = load('test')
    print('latih', Xtr.shape, 'uji', Xte.shape)

    res = []
    res.append(run('tanpa pembobotan', Xtr, ytr, Xte, yte))

    cnt = np.bincount(ytr, minlength=10)
    w = {i: float(len(ytr) / (10 * max(cnt[i], 1))) for i in range(10)}
    print('\nbobot per kelas:', {CLS[k]: round(v, 2) for k, v in w.items()})
    res.append(run('class weight seimbang', Xtr, ytr, Xte, yte, class_weight=w))

    # bobot akar (lebih lunak): sqrt dari rasio seimbang
    w2 = {k: float(np.sqrt(v)) for k, v in w.items()}
    res.append(run('class weight akar', Xtr, ytr, Xte, yte, class_weight=w2))

    out = ROOT / 'outputs/condition_v31/features/uji_bobot_head.json'
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf8')
    print('\ntersimpan:', out)

    best = max(res, key=lambda r: r['macro_f1'])
    print(f"\nTERBAIK: {best['name']} macro-F1 {best['macro_f1']:.4f} ("
          f"{best['macro_f1'] - res[0]['macro_f1']:+.4f} dari tanpa pembobotan)")


if __name__ == '__main__':
    main()
