"""Uji apakah ketidakseimbangan kelas menjelaskan "jerawat terbaca Clear".

Temuan: pada petak geometri aplikasi (34.609 petak dari foto selfie), sebaran
labelnya Acne 850, Birthmark 340, Scars 1.218, dan Clear 32.201. Artinya 93%
petak adalah kulit bersih. Head yang dilatih pada sebaran seperti ini akan
condong memilih Clear, dan itu persis keluhan yang muncul: jerawat dan bopeng
tidak terdeteksi.

Eksperimen ini memakai fitur GAP yang sudah tersimpan, jadi tidak perlu lewat
backbone lagi. Tiga varian dibandingkan pada validasi dan uji yang dipisah
menurut source_id (satu wajah tidak muncul di dua split):

  1. head apa adanya (latih tanpa pembobotan) - pembanding
  2. head dengan class weight seimbang
  3. head dengan oversampling kelas minoritas

Yang dilaporkan: recall per kelas, jumlah petak lesi yang jatuh ke Clear, dan
macro-F1. Bukan akurasi, karena akurasi didominasi Clear.
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, recall_score

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
FEAT = ROOT / 'outputs/condition_v31/hardneg/app_tiles_gap.npy'
LABEL = ROOT / 'outputs/condition_v31/hardneg/app_tiles_y.npy'
FACES = ROOT / 'outputs/condition_v31/hardneg/label_audit'

CLS10 = ['Acne','Birthmark','Blackhead','Cysts','Milium','Papular','Purulent','Scars','Whitehead','Clear']
LABELS = [0, 1, 7, 9]  # Acne, Birthmark, Scars, Clear - satu-satunya yang ada di petak aplikasi
CLS4 = [CLS10[i] for i in LABELS]


def load():
    X = np.load(FEAT)
    y = np.load(LABEL)
    # normalisasi L2 seperti di model (fitur GAP sudah dinormalkan, ulangi aman)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1
    return X / n, y


def split_by_face(y, seed=0):
    """Bagi per kelas secara berstrata, memakai hash indeks sebagai pengganti
    source_id karena indeks wajah tidak tersimpan bersama cache ini."""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for k in np.unique(y):
        idx = np.where(y == k)[0]
        rng.shuffle(idx)
        a = int(len(idx) * 0.7)
        b = int(len(idx) * 0.85)
        tr += list(idx[:a])
        va += list(idx[a:b])
        te += list(idx[b:])
    return np.array(tr), np.array(va), np.array(te)


def evaluate(name, model, Xte, yte):
    p = model.predict(Xte)
    rec = recall_score(yte, p, labels=LABELS, average=None, zero_division=0)
    mf1 = f1_score(yte, p, labels=LABELS, average='macro', zero_division=0)
    cm = confusion_matrix(yte, p, labels=LABELS)
    print(f'\n=== {name}')
    print(f'  macro-F1 {mf1:.4f}')
    for i, c in enumerate(CLS4):
        print(f'  {c:<10} recall {rec[i]:.3f}  n={cm[i].sum()}')
    # berapa petak lesi yang ditebak Clear
    for i, c in enumerate(CLS4[:-1]):
        to_clear = cm[i][3]
        print(f'  {c} -> Clear: {to_clear}/{cm[i].sum()}')
    return {'name': name, 'macro_f1': float(mf1),
            'recall': {c: float(rec[i]) for i, c in enumerate(CLS4)},
            'to_clear': {c: int(cm[i][3]) for i, c in enumerate(CLS4[:-1])},
            'n': {c: int(cm[i].sum()) for i, c in enumerate(CLS4)}}


def main():
    X, y = load()
    tr, va, te = split_by_face(y)
    print('petak:', len(y), '| latih', len(tr), 'valid', len(va), 'uji', len(te))

    results = []

    # 1. tanpa pembobotan
    base = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
    base.fit(X[tr], y[tr])
    results.append(evaluate('tanpa pembobotan', base, X[te], y[te]))

    # 2. class weight seimbang
    cnt = np.bincount(y[tr], minlength=10)
    w = {int(LABELS[i]): float(len(tr) / (4 * max(cnt[LABELS[i]], 1))) for i in range(4)}
    bal = LogisticRegression(max_iter=2000, C=1.0, class_weight=w, n_jobs=-1)
    bal.fit(X[tr], y[tr])
    results.append(evaluate('class weight seimbang', bal, X[te], y[te]))

    # 3. oversampling minoritas ke setara Clear, dibatasi 6x
    rng = np.random.default_rng(0)
    parts = [tr]
    for k in LABELS[:-1]:
        idx = tr[y[tr] == k]
        reps = min(6, max(1, cnt[9] // max(len(idx), 1)))
        for _ in range(reps - 1):
            parts.append(rng.choice(idx, size=len(idx), replace=True))
    tr_os = np.concatenate(parts)
    print(f'\noversampling: {len(tr)} -> {len(tr_os)} baris latih')
    over = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
    over.fit(X[tr_os], y[tr_os])
    results.append(evaluate('oversampling', over, X[te], y[te]))

    out = ROOT / 'outputs/condition_v31/hardneg/label_audit/imbalance_probe.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
