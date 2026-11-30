"""Kalibrasi suhu untuk head domain, lalu bandingkan lagi di level wajah.

Head yang dilatih dengan bobot kelas keluar dengan peluang memampat: ambang 0,15
sudah menyalakan hampir semua petak, sehingga wajah bersih ikut tertandai. Itu
masalah kalibrasi, bukan masalah ranking: AUC-nya lebih tinggi dari model lama.

Suhu T membagi log-peluang sebelum softmax. T < 1 mempertajam. Kalau dengan
suhu yang tepat head ini bisa menangkap lebih banyak wajah jerawat pada
kesalahan yang sama, model baru layak dipakai; kalau tidak, model lama tetap.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = AUD / 'probe11'

CLS10 = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
         'Scars', 'Whitehead', 'Clear']
MAP10 = {'Acne': 'Acne', 'Bekas': 'Scars', 'Birthmark': 'Birthmark',
         'Scars': 'Scars', 'Clear': 'Clear'}


def sharpen(p, T):
    logp = np.log(np.clip(p, 1e-12, 1.0)) / T
    logp -= logp.max(axis=1, keepdims=True)
    e = np.exp(logp)
    return e / e.sum(axis=1, keepdims=True)


def faces(tl):
    d = defaultdict(list)
    for i, sid in enumerate(tl['source_id'].to_numpy()):
        d[sid].append(i)
    return {k: np.asarray(v) for k, v in d.items()}


def sweep_best(P, tl, y10, kelas):
    ci = CLS10.index(kelas)
    fi = faces(tl)
    acne = [s for s, idx in fi.items() if (y10[idx] == 0).any()]
    clean = [s for s, idx in fi.items()
             if set(CLS10[k] for k in np.unique(y10[idx])) == {'Clear'}]
    best = None
    for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        for share in (0.05, 0.10, 0.20):
            def fires(ids):
                n = 0
                for s in ids:
                    idx = fi[s]
                    hit = P[idx][:, ci] >= thr
                    if hit.sum() >= 1 and hit.sum() / len(idx) >= share:
                        n += 1
                return n
            tp, fp = fires(acne), fires(clean)
            r = {'thr': thr, 'share': share,
                 'tangkap': tp / max(len(acne), 1), 'palsu': fp / max(len(clean), 1)}
            if r['tangkap'] >= 0.5 and (best is None or r['palsu'] < best['palsu']):
                best = r
    return best


def main():
    z = np.load(OUT / 'probs_dua_model.npz')
    P_old, P_new, y = z['old'], z['new'], z['y']
    tl = pd.read_csv(OUT / 'tiles11.csv')
    te = tl['split'].to_numpy() == 'test'
    tl_te = tl.loc[te].reset_index(drop=True)

    print('sebaran peluang maksimum:')
    print(f'  lama  median {np.median(P_old.max(1)):.3f}  p90 {np.percentile(P_old.max(1),90):.3f}')
    print(f'  baru  median {np.median(P_new.max(1)):.3f}  p90 {np.percentile(P_new.max(1),90):.3f}')

    hasil = {'lama': sweep_best(P_old, tl_te, y, 'Acne')}
    print(f"\nlama (Acne): {hasil['lama']}")

    for T in (0.5, 0.35, 0.25, 0.15, 0.10):
        P = sharpen(P_new, T)
        b = sweep_best(P, tl_te, y, 'Acne')
        b_scars = sweep_best(P, tl_te, y, 'Scars')
        hasil[f'T={T}'] = {'acne': b, 'scars': b_scars,
                           'max_median': float(np.median(P.max(1)))}
        print(f"T={T:<5} median max {np.median(P.max(1)):.3f} | Acne {b} | Scars {b_scars}")

    p = OUT / 'kalibrasi_suhu.json'
    p.write_text(json.dumps(hasil, indent=2, default=float), encoding='utf8')
    print('\ntersimpan:', p)


if __name__ == '__main__':
    main()
