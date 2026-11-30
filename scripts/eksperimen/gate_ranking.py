"""Gerbang tanpa syarat argmax: pakai kemampuan ranking, bukan pemenang tunggal.

Model baru memberi ranking yang lebih baik (AUC Acne 0,693 -> 0,807, Scars
0,505 -> 0,712), tetapi saat dipakai dengan aturan lama yang mewajibkan
argmax sama dengan kelas, hasil di layar justru memburuk: petak bekas hitam
dimenangkan Scars, sehingga jerawat tidak pernah muncul.

Aturan lama menguji `argmax == kelas`. Aturan yang diuji di sini hanya menguji
`peluang kelas >= ambang`, lalu memakai porsi petak sebagai syarat kedua. Kalau
ranking-nya memang lebih baik, cara ini akan menangkap lebih banyak wajah
jerawat pada tingkat kesalahan yang sama.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # akar repo, tidak bergantung lokasi mesin
AUD = ROOT / 'outputs/condition_v31/hardneg/label_audit'
OUT = AUD / 'probe11'
FT = ROOT / 'outputs/condition_v31/hardneg/ft_domain'

CLS10 = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
         'Scars', 'Whitehead', 'Clear']
MAP10 = {'Acne': 'Acne', 'Bekas': 'Scars', 'Birthmark': 'Birthmark',
         'Scars': 'Scars', 'Clear': 'Clear'}


def faces(tl):
    d = defaultdict(list)
    for i, sid in enumerate(tl['source_id'].to_numpy()):
        d[sid].append(i)
    return {k: np.asarray(v) for k, v in d.items()}


def sweep(P, tl, y10, kelas, mode):
    ci = CLS10.index(kelas)
    fi = faces(tl)
    acne = [s for s, idx in fi.items() if (y10[idx] == 0).any()]
    clean = [s for s, idx in fi.items()
             if set(CLS10[k] for k in np.unique(y10[idx])) == {'Clear'}]
    best = None
    rows = []
    for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60):
        for share in (0.05, 0.10, 0.20, 0.30):
            def fires(ids):
                n = 0
                for s in ids:
                    idx = fi[s]
                    Q = P[idx]
                    hit = Q[:, ci] >= thr
                    if mode == 'argmax':
                        hit &= Q.argmax(1) == ci
                    if hit.sum() >= 1 and hit.sum() / len(idx) >= share:
                        n += 1
                return n
            tp, fp = fires(acne), fires(clean)
            r = {'thr': thr, 'share': share,
                 'tangkap': tp / max(len(acne), 1), 'palsu': fp / max(len(clean), 1),
                 'tp': tp, 'fp': fp}
            rows.append(r)
            # pilih titik kerja: minimal tangkap 50%, palsu sekecil mungkin
            if r['tangkap'] >= 0.5 and (best is None or r['palsu'] < best['palsu']):
                best = r
    return rows, best, len(acne), len(clean)


def main():
    tl = pd.read_csv(OUT / 'tiles11.csv')
    F = np.load(AUD / 'gap_tiles.npz')['F']
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
    y10 = np.array([CLS10.index(MAP10[v]) for v in tl['label11']])
    te = tl['split'].to_numpy() == 'test'
    tl_te = tl.loc[te].reset_index(drop=True)
    y_te = y10[te]

    import keras
    import tensorflow as tf
    import sys
    sys.path.insert(0, str(ROOT / 'src'))
    from train_condition_v3 import CaffePreprocess

    class L2Norm(keras.layers.Layer):
        def call(self, inputs):
            return inputs / (tf.norm(inputs, axis=-1, keepdims=True) + 1e-6)

    model = keras.models.load_model(
        str(FT / 'condition_resnet50_domain.keras'), compile=False,
        custom_objects={'CaffePreprocess': CaffePreprocess,
                        'L2Norm': L2Norm, 'afaskin>L2Norm': L2Norm})
    inp = keras.Input((2048,))
    head = keras.Model(inp, model.get_layer('domain_out')(
        model.get_layer('domain_dense')(inp)))
    P_new = head.predict(F[te], batch_size=512, verbose=0).astype('float32')
    P_old = np.load(AUD / 'head_f7' / 'probs.npy')[te].astype('float32')

    np.savez_compressed(OUT / 'probs_dua_model.npz', old=P_old, new=P_new, y=y_te)

    hasil = {}
    for nama, P in (('terdeploy', P_old), ('head_domain', P_new)):
        for kelas in ('Acne', 'Scars'):
            for mode in ('argmax', 'peluang'):
                rows, best, n_a, n_c = sweep(P, tl_te, y_te, kelas, mode)
                kunci = f'{nama}|{kelas}|{mode}'
                hasil[kunci] = {'rows': rows, 'best': best, 'n_acne': n_a, 'n_clean': n_c}
                b = best or {}
                print(f'{kunci:<34} tangkap {b.get("tangkap",0)*100:5.1f}%  '
                      f'palsu {b.get("palsu",0)*100:5.1f}%  '
                      f'(thr {b.get("thr")}, share {b.get("share")})')

    print('\n--- terbaik per model (Acne, palsu terkecil dengan tangkap >= 50%)')
    for nama in ('terdeploy', 'head_domain'):
        baris = [hasil[f'{nama}|Acne|{m}']['best'] for m in ('argmax', 'peluang')]
        ter = [r for r in baris if r]
        if ter:
            b = min(ter, key=lambda r: r['palsu'])
            print(f'  {nama}: tangkap {b["tangkap"]*100:.1f}% palsu {b["palsu"]*100:.1f}%')

    p = OUT / 'gate_tanpa_argmax.json'
    p.write_text(json.dumps(hasil, indent=2), encoding='utf8')
    print('\ntersimpan:', p)


if __name__ == '__main__':
    main()
