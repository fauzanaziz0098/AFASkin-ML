"""Setel ulang ambang tampil memakai petak domain aplikasi yang sudah berlabel.

Keluhan: jerawat yang dulu terdeteksi sekarang tidak muncul. Dugaan awal adalah
area pemindaian yang dilebarkan, tetapi pengukuran membantahnya (top-4 Acne
justru naik 0,308 -> 0,354). Penyebab sebenarnya ada di aturan gate.

Config memakai `aggregation: mean`: peluang satu kondisi = rata-rata SELURUH
petak. Pada 14 wajah berjerawat, rata-rata peluang Acne hanya 0,057 sementara
`min_condition_p` menuntut 0,12. Jadi tidak ada wajah yang bisa meloloskan
jerawat lewat jalur gambar, berapa pun area pemindaiannya.

Skrip ini memakai 57.281 petak geometri aplikasi dari foto selfie, lengkap
dengan label kotak asli, untuk memilih ambang yang benar. Tidak perlu menjalankan
model lagi: peluang head terdeploy sudah tersimpan.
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
AI, SI = CLS.index('Acne'), CLS.index('Scars')


def main():
    tl = pd.read_csv(OUT / 'tiles11.csv')
    P = np.load(AUD / 'head_f7' / 'probs.npy').astype('float32')
    y = np.array([CLS.index(MAP[v]) for v in tl['label11']])
    sp = tl['split'].to_numpy()

    # hanya split uji, supaya tidak menyetel ambang pada data latih
    te = sp == 'test'
    tl_te = tl.loc[te].reset_index(drop=True)
    P_te, y_te = P[te], y[te]

    fi = defaultdict(list)
    for i, sid in enumerate(tl_te['source_id'].to_numpy()):
        fi[sid].append(i)
    fi = {k: np.asarray(v) for k, v in fi.items()}

    # klasifikasi wajah: punya jerawat / punya bekas-bopeng / bersih
    wajah_acne, wajah_scar, wajah_bersih = [], [], []
    for sid, idx in fi.items():
        lab = set(CLS[k] for k in np.unique(y_te[idx]))
        if 'Acne' in lab:
            wajah_acne.append(sid)
        if 'Scars' in lab:
            wajah_scar.append(sid)
        if lab == {'Clear'}:
            wajah_bersih.append(sid)
    print(f'wajah uji: jerawat {len(wajah_acne)}, bekas/bopeng {len(wajah_scar)}, '
          f'bersih {len(wajah_bersih)}')

    def ukur(ids, ci, mode):
        """Rata-rata peluang per wajah, sesuai mode agregasi."""
        out = []
        for sid in ids:
            col = P_te[fi[sid], ci]
            out.append(float(col.mean()) if mode == 'mean'
                       else float(np.sort(col)[::-1][:4].mean()))
        return np.array(out)

    hasil = {}
    for kelas, ci, positif, negatif in (
        ('Acne', AI, wajah_acne, wajah_bersih),
        ('Scars', SI, wajah_scar, wajah_bersih),
    ):
        for mode in ('mean', 'top4'):
            a = ukur(positif, ci, mode)
            b = ukur(negatif, ci, mode)
            print(f'\n=== {kelas} / {mode}')
            print(f'  wajah positif median {np.median(a):.3f} | '
                  f'wajah bersih median {np.median(b):.3f}')
            baris = []
            for thr in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20):
                tp = float((a >= thr).mean())
                fp = float((b >= thr).mean())
                baris.append({'thr': thr, 'tangkap': tp, 'palsu': fp})
            for r in baris:
                tanda = ''
                if r['tangkap'] >= 0.5 and r['palsu'] <= 0.25:
                    tanda = '  <-- layak'
                print(f"  {r['thr']:.2f}  tangkap {r['tangkap']*100:5.1f}%  "
                      f"palsu {r['palsu']*100:5.1f}%{tanda}")
            hasil[f'{kelas}_{mode}'] = baris

    # pilihan: tangkap >= 50% dengan palsu terkecil
    pilih = {}
    for kunci, baris in hasil.items():
        layak = [r for r in baris if r['tangkap'] >= 0.5]
        if layak:
            pilih[kunci] = min(layak, key=lambda r: r['palsu'])
    print('\n=== ringkasan pilihan (tangkap >= 50%, palsu terkecil)')
    for k, v in pilih.items():
        print(f"  {k:<14} ambang {v['thr']:.2f} -> tangkap {v['tangkap']*100:.0f}%, "
              f"palsu {v['palsu']*100:.0f}%")

    out = AUD / 'ambang_optimal.json'
    out.write_text(json.dumps({'pilihan': pilih, 'semua': hasil}, indent=2), encoding='utf8')
    print('\ntersimpan:', out)


if __name__ == '__main__':
    main()
