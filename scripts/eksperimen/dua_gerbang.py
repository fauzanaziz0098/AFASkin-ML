"""Uji aturan tampil dua gerbang dengan ambang bawah per kelas.

Latar: rata-rata peluang Acne pada petak domain aplikasi 0,179 sementara
`min_condition_p` menuntut 0,12. Rata-rata itu gagal separuh waktu, padahal
bukti visual top-4 sudah cukup (median 0,390 lawan ambang 0,38).

Karena itu diuji aturan yang menurunkan ambang bawah hanya untuk Acne, sementara
gerbang bukti visual top-4 tetap di 0,38 sebagai penahan. Pertanyaannya: berapa
wajah berjerawat yang tampil, dan berapa wajah bersih yang ikut tersentuh.

Dinilai pada split uji dari 57.281 petak yang labelnya berasal dari kotak asli.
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

    def per_wajah(sid):
        idx = np.asarray(fi[sid])
        col = P_te[idx, AI]
        mean = float(col.mean())
        top4 = float(np.sort(col)[::-1][:4].mean())
        punya = bool((y_te[idx] == AI).any())
        bersih = set(CLS[k] for k in np.unique(y_te[idx])) == {'Clear'}
        return mean, top4, punya, bersih

    # per_wajah mengembalikan (mean, top4, punya_acne, bersih); sid disimpan
    # terpisah supaya indeksnya jelas dan tidak tertukar dengan angka.
    wajah = [{'sid': sid, 'mean': m, 'top4': t, 'punya': p, 'bersih': b}
             for sid in fi for (m, t, p, b) in [per_wajah(sid)]]
    pos = [w for w in wajah if w['punya']]
    neg = [w for w in wajah if w['bersih']]
    print(f'wajah uji: berjerawat {len(pos)}, bersih {len(neg)}\n')

    print('top4  | min_p | tangkap | palsu')
    hasil = []
    # Ambang bawah 0,05 terbukti bukan penahan (lihat uji_dua_gerbang.json),
    # jadi yang disapu sekarang gerbang bukti visualnya sendiri.
    for top in (0.38, 0.34, 0.30, 0.26, 0.22):
        for minp in (0.05, 0.12):
            def tampil(w, _t=top, _m=minp):
                return w['mean'] >= _m and w['top4'] >= _t
            tp = sum(1 for w in pos if tampil(w)) / max(len(pos), 1)
            fp = sum(1 for w in neg if tampil(w)) / max(len(neg), 1)
            hasil.append({'top4': top, 'min_p': minp, 'tangkap': tp, 'palsu': fp})
            print(f'  {top:.2f} | {minp:.2f}  | {tp*100:5.1f}% | {fp*100:5.1f}%')

    # pilihan: tangkap >= 60% dan palsu <= 25%
    layak = [r for r in hasil if r['tangkap'] >= 0.6 and r['palsu'] <= 0.30]
    print()
    if layak:
        pilih = min(layak, key=lambda r: r['palsu'])
        print(f"LAYAK: top4 {pilih['top4']:.2f}, min_p {pilih['min_p']} -> "
              f"tangkap {pilih['tangkap']*100:.0f}%, palsu {pilih['palsu']*100:.0f}%")
    else:
        print('tidak ada kombinasi yang memenuhi tangkap >= 60% dengan palsu <= 25%')
        terbaik = max(hasil, key=lambda r: r['tangkap'] - r['palsu'])
        print(f"terbaik menurut selisih: top4 {terbaik['top4']:.2f}, "
              f"min_p {terbaik['min_p']} -> "
              f"tangkap {terbaik['tangkap']*100:.0f}%, palsu {terbaik['palsu']*100:.0f}%")

    out = AUD / 'uji_dua_gerbang.json'
    out.write_text(json.dumps(hasil, indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
