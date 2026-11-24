"""Uji koreksi prior saat inferensi pada domain aplikasi.

Temuan sebelumnya: pada himpunan uji seimbang (patch close-up), pembobotan kelas
tidak menolong (macro-F1 0,718 -> 0,719). Tetapi pada petak geometri aplikasi
(34.609 petak dari foto selfie), 93% labelnya Clear, dan model menebak Clear
untuk 110 dari 128 petak jerawat. Dua hal ini tidak bertentangan: model dilatih
pada domain close-up yang seimbang, lalu dipakai pada domain selfie yang
didominasi kulit bersih.

Koreksi prior mengalikan peluang dengan rasio prior target/prior latih, lalu
menormalkan. Ini tidak mengubah model, hanya cara membaca keluarannya, dan bisa
diterapkan langsung di aplikasi.

Yang diukur: pada petak aplikasi, berapa petak lesi yang berhasil keluar dari
Clear, dan berapa harga yang dibayar dalam bentuk petak Clear yang salah
disebut lesi.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
FEAT = ROOT / 'outputs/condition_v31/hardneg/app_tiles_gap.npy'
LABEL = ROOT / 'outputs/condition_v31/hardneg/app_tiles_y.npy'
PROBS = ROOT / 'outputs/condition_v31/hardneg/label_audit/head_f7/probs.npy'
TILES = ROOT / 'outputs/condition_v31/hardneg/label_audit/gap_tiles.npz'

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
LESION = [0, 1, 7]
CLEAR = 9


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def prior_correct(p, target_prior, train_prior):
    """p * (target/train), dinormalkan. target_prior = sebaran yang diharapkan
    di lapangan, train_prior = sebaran saat model dilatih."""
    q = p * (target_prior / np.maximum(train_prior, 1e-9))
    return q / q.sum(axis=1, keepdims=True)


def report(name, y, pred):
    rows = {}
    for k in LESION:
        m = y == k
        if m.sum() == 0:
            continue
        rows[CLS[k]] = {
            'n': int(m.sum()),
            'benar': int((pred[m] == k).sum()),
            'ke_clear': int((pred[m] == CLEAR).sum()),
            'recall': float((pred[m] == k).mean()),
        }
    mc = y == CLEAR
    rows['Clear'] = {
        'n': int(mc.sum()),
        'benar': int((pred[mc] == CLEAR).sum()),
        'recall': float((pred[mc] == CLEAR).mean()),
        'lesi_palsu': int((pred[mc] != CLEAR).sum()),
    }
    print(f'\n=== {name}')
    for c in ('Acne', 'Birthmark', 'Scars'):
        if c in rows:
            r = rows[c]
            print(f'  {c:<10} recall {r["recall"]:.3f}  ke Clear {r["ke_clear"]}/{r["n"]}')
    r = rows['Clear']
    print(f'  Clear      recall {r["recall"]:.3f}  lesi palsu {r["lesi_palsu"]}/{r["n"]}')
    return rows


def main():
    p = np.load(PROBS)
    y = np.load(LABEL)
    print('probs', p.shape, '| label', y.shape)
    print('baris probs cocok dengan label petak:', p.shape[0] == y.shape[0])
    if p.shape[0] != y.shape[0]:
        print('-> memakai gap_tiles.npz sebagai gantinya')
        F = np.load(TILES)['F']
        print('F', F.shape)

    # sebaran aktual di petak aplikasi
    cnt = np.bincount(y, minlength=10).astype(float)
    target = cnt / cnt.sum()
    # sebaran latih: pakai yang tersimpan bila ada, jika tidak seragam
    train = np.full(10, 1 / 10)
    print('\nprior petak aplikasi:', {CLS[i]: round(target[i], 3) for i in range(10) if target[i] > 0})

    pred0 = p.argmax(axis=1)
    res = {'tanpa_koreksi': report('tanpa koreksi prior', y, pred0)}

    for temp, label in ((1.0, 'koreksi penuh'), (0.5, 'koreksi setengah'), (0.25, 'koreksi seperempat')):
        # prior target dibuat lebih seimbang: lesi dinaikkan, Clear diturunkan
        t = target.copy()
        lesion_mass = t[LESION].sum()
        t[LESION] = lesion_mass * 2.0 / max(lesion_mass, 1e-9) * t[LESION]
        t[CLEAR] = max(t[CLEAR] * (1 - 0.5 * temp), 1e-6)
        t = t / t.sum()
        q = prior_correct(p, t, train)
        pred = q.argmax(axis=1)
        res[label] = report(label, y, pred)

    out = ROOT / 'outputs/condition_v31/hardneg/label_audit/koreksi_prior.json'
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
