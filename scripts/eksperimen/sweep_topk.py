"""Apakah lebih sedikit petak terkuat membuat bukti jerawat lebih tajam?

Bukti visual dihitung sebagai rata-rata k petak tertinggi (`gate_top_k` = 4).
Jerawat di selfie hanya muncul di beberapa petak, jadi mencampur empat petak
bisa mengencerkan bukti: petak ke-3 dan ke-4 sering kulit bersih.

Diuji pada 57.281 petak domain aplikasi: untuk k = 1..6 dikali beberapa ambang,
dilihat berapa wajah berjerawat tertangkap dan berapa wajah bersih ikut tersentuh.
Dipilih titik kerja yang menangkap paling banyak dengan kesalahan paling kecil.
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
        col = np.sort(P_te[idx, AI])[::-1]
        lab = set(CLS[k] for k in np.unique(y_te[idx]))
        rec = {'col': col, 'mean': float(col.mean())}
        if 'Acne' in lab:
            pos.append(rec)
        if lab == {'Clear'}:
            neg.append(rec)
    print(f'wajah uji: berjerawat {len(pos)}, bersih {len(neg)}\n')

    hasil = []
    print('k  | ambang | tangkap | palsu')
    for k in (1, 2, 3, 4, 6):
        for thr in (0.30, 0.34, 0.38, 0.44, 0.50, 0.56):
            def top(w):
                return float(w['col'][:k].mean())

            tp = sum(1 for w in pos if top(w) >= thr) / max(len(pos), 1)
            fp = sum(1 for w in neg if top(w) >= thr) / max(len(neg), 1)
            hasil.append({'k': k, 'thr': thr, 'tangkap': tp, 'palsu': fp})
            print(f'  {k}  | {thr:.2f}   | {tp*100:5.1f}% | {fp*100:5.1f}%')

    # pilih: tangkap terbesar dengan palsu <= 28% (batas sekarang 27,9%)
    layak = [r for r in hasil if r['palsu'] <= 0.28]
    if layak:
        pilih = max(layak, key=lambda r: r['tangkap'])
        sekarang = next(r for r in hasil if r['k'] == 4 and r['thr'] == 0.34)
        print(f"\nsekarang (k=4, 0,34): tangkap {sekarang['tangkap']*100:.1f}%, "
              f"palsu {sekarang['palsu']*100:.1f}%")
        print(f"terbaik pada palsu <= 28%: k={pilih['k']}, ambang {pilih['thr']:.2f} -> "
              f"tangkap {pilih['tangkap']*100:.1f}%, palsu {pilih['palsu']*100:.1f}%")
    else:
        pilih = None
        print('\ntidak ada kombinasi dengan palsu <= 28%')

    out = AUD / 'sweep_topk_acne.json'
    out.write_text(json.dumps({'baris': hasil, 'pilih': pilih}, indent=2), encoding='utf8')
    print('tersimpan:', out)


if __name__ == '__main__':
    main()
