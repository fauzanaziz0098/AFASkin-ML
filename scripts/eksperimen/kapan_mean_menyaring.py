"""Kapan gerbang rata-rata benar-benar menyaring, dan siapa yang dirugikan?

Gerbang `mean >= 0,12` hanya berpengaruh pada wajah yang bukti visual top-4-nya
sudah lolos tetapi rata-ratanya rendah. Itu terjadi ketika lesi hanya muncul di
sedikit petak: ciri lesi terlokalisasi, bukan wajah bersih yang semua petaknya
rendah.

Skrip ini menghitung, pada 57.281 petak domain aplikasi, berapa wajah yang:
  - lolos top-4 tetapi ditahan gerbang rata-rata
dipisah antara wajah berjerawat dan wajah bersih. Kalau angka kedua mendekati
nol, gerbang rata-rata memang hanya merugikan.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = AUD / 'probe11'

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
MAP = {'Acne': 'Acne', 'Bekas': 'Scars', 'Birthmark': 'Birthmark',
       'Scars': 'Scars', 'Clear': 'Clear'}
AI = CLS.index('Acne')


def main():
    tl = pd.read_csv(OUT / 'tiles11.csv')
    P = np.load(AUD / 'head_f7' / 'probs.npy').astype('float32')
    y = np.array([CLS.index(MAP[v]) for v in tl['label11']])
    te = tl['split'].to_numpy() == 'test'
    tl_te = tl.loc[te].reset_index(drop=True)
    P_te, y_te = P[te], y[te]

    fi = defaultdict(list)
    for i, sid in enumerate(tl_te['source_id'].to_numpy()):
        fi[sid].append(i)

    MINP, TOP = 0.12, 0.34
    hasil = {'acne': {'lolos_top': 0, 'ditahan_mean': 0, 'n': 0},
             'bersih': {'lolos_top': 0, 'ditahan_mean': 0, 'n': 0}}

    for sid, idx in fi.items():
        idx = np.asarray(idx)
        col = P_te[idx, AI]
        mean = float(col.mean())
        top4 = float(np.sort(col)[::-1][:4].mean())
        lab = set(CLS[k] for k in np.unique(y_te[idx]))
        gol = 'acne' if 'Acne' in lab else ('bersih' if lab == {'Clear'} else None)
        if gol is None:
            continue
        hasil[gol]['n'] += 1
        if top4 >= TOP:
            hasil[gol]['lolos_top'] += 1
            if mean < MINP:
                hasil[gol]['ditahan_mean'] += 1

    print(f'gerbang diuji: mean >= {MINP} setelah top4 >= {TOP}\n')
    for gol, nama in (('acne', 'wajah berjerawat'), ('bersih', 'wajah bersih')):
        h = hasil[gol]
        n = max(h['n'], 1)
        print(f'{nama} (n={h["n"]})')
        print(f'  lolos top4        : {h["lolos_top"]:3d} ({h["lolos_top"]/n*100:.1f}%)')
        print(f'  ditahan gerbang mean: {h["ditahan_mean"]:3d} '
              f'({h["ditahan_mean"]/n*100:.1f}%)')
        persen = h['ditahan_mean'] / max(h['lolos_top'], 1) * 100
        print(f'  dari yang lolos top4, ditahan mean: {persen:.1f}%')

    a, b = hasil['acne'], hasil['bersih']
    print(f"\ngerbang rata-rata menahan {a['ditahan_mean']} wajah berjerawat "
          f"dan {b['ditahan_mean']} wajah bersih.")
    if a['ditahan_mean'] > b['ditahan_mean']:
        print('-> gerbang ini lebih banyak merugikan daripada melindungi.')

    out = AUD / 'kapan_mean_menyaring.json'
    out.write_text(json.dumps(hasil, indent=2), encoding='utf8')
    print('tersimpan:', out)


if __name__ == '__main__':
    main()
