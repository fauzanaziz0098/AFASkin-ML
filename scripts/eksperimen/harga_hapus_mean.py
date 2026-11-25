"""Harga menghapus syarat rata-rata: berapa wajah bersih ikut tersentuh?

Gerbang `min_condition_p` pada nilai rata-rata seluruh petak membunuh lesi
terlokalisasi: dari 25 wajah berlesi di bagian atas, hanya 4 lolos, sementara
tanpa syarat itu 15 lolos. Tetapi menghapusnya pasti menaikkan kesalahan pada
wajah bersih, dan itu harus diukur sebelum dipakai.

Diuji pada 57.281 petak domain aplikasi (split uji): 235 wajah berjerawat
berlawanan 86 wajah bersih, dengan gerbang bukti visual top-4 tetap sebagai
penahan pada beberapa nilai.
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

    pos, neg = [], []
    for sid, idx in fi.items():
        idx = np.asarray(idx)
        col = P_te[idx, AI]
        rec = {'mean': float(col.mean()), 'top4': float(np.sort(col)[::-1][:4].mean())}
        lab = set(CLS[k] for k in np.unique(y_te[idx]))
        if 'Acne' in lab:
            pos.append(rec)
        if lab == {'Clear'}:
            neg.append(rec)
    print(f'wajah uji: berjerawat {len(pos)}, bersih {len(neg)}\n')

    print('aturan                        | tangkap | palsu')
    hasil = []
    for pakai_mean, nama in ((True, 'mean>=0,12 AND top4>=0,34'),
                             (False, 'top4>=0,34 saja (mean dihapus)')):
        for top in ((0.34,) if pakai_mean else (0.34, 0.38, 0.42, 0.46)):
            def lolos(w):
                if pakai_mean and w['mean'] < 0.12:
                    return False
                return w['top4'] >= top
            tp = sum(1 for w in pos if lolos(w)) / max(len(pos), 1)
            fp = sum(1 for w in neg if lolos(w)) / max(len(neg), 1)
            label = nama if pakai_mean else f'top4>={top:.2f} saja'
            hasil.append({'aturan': label, 'tangkap': tp, 'palsu': fp})
            print(f'{label:<28} | {tp*100:5.1f}% | {fp*100:5.1f}%')

    # titik kerja: tangkap >= 60% dengan palsu terkecil
    layak = [r for r in hasil if r['tangkap'] >= 0.60]
    if layak:
        pilih = min(layak, key=lambda r: r['palsu'])
        print(f"\ndipilih: {pilih['aturan']} -> tangkap {pilih['tangkap']*100:.1f}%, "
              f"palsu {pilih['palsu']*100:.1f}%")
    else:
        pilih = None
        print('\ntidak ada yang mencapai tangkap 60%')

    out = AUD / 'harga_hapus_mean.json'
    out.write_text(json.dumps({'baris': hasil, 'pilih': pilih}, indent=2), encoding='utf8')
    print('tersimpan:', out)


if __name__ == '__main__':
    main()
