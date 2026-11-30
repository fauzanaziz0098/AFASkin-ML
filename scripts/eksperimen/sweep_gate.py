"""Cari ambang gate yang adil untuk kedua model, dinilai di level wajah.

Pelajaran dari percobaan sebelumnya: petak yang lebih akurat tidak otomatis
berarti aplikasi yang lebih baik. Model baru menaikkan akurasi petak lesi dari
25% ke 51%, tetapi di layar jerawat tidak pernah muncul sama sekali, karena
ambang gate disetel untuk skala peluang model lama.

Skrip ini menyapu ambang per kelas untuk kedua model dan melaporkan titik kerja
yang sebanding: berapa wajah jerawat yang benar-benar menampilkan jerawat,
berlawanan dengan berapa wajah bersih yang ikut menampilkan jerawat.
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

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / 'src'))
from train_condition_v3 import CaffePreprocess  # noqa: E402


class L2Norm(keras.layers.Layer):
    def call(self, inputs):
        return inputs / (tf.norm(inputs, axis=-1, keepdims=True) + 1e-6)


def face_index(tl):
    d = defaultdict(list)
    for i, sid in enumerate(tl['source_id'].to_numpy()):
        d[sid].append(i)
    return {k: np.asarray(v) for k, v in d.items()}


def sweep(probs, tl, y10, kelas='Acne'):
    ci = CLS10.index(kelas)
    fi = face_index(tl)
    acne_faces = [s for s, idx in fi.items() if (y10[idx] == 0).any()]
    clean_faces = [s for s, idx in fi.items() if set(CLS10[k] for k in np.unique(y10[idx])) == {'Clear'}]
    rows = []
    for thr in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        for share in (0.05, 0.10, 0.20):
            def fires(ids):
                n = 0
                for s in ids:
                    idx = fi[s]
                    P = probs[idx]
                    hit = (P.argmax(1) == ci) & (P[:, ci] >= thr)
                    if hit.sum() >= 1 and hit.sum() / len(idx) >= share:
                        n += 1
                return n
            tp, fp = fires(acne_faces), fires(clean_faces)
            rows.append({'thr': thr, 'share': share,
                         'tangkap': tp / max(len(acne_faces), 1),
                         'palsu': fp / max(len(clean_faces), 1),
                         'tp': tp, 'fp': fp,
                         'n_acne': len(acne_faces), 'n_clean': len(clean_faces)})
    return rows


def main():
    tl = pd.read_csv(OUT / 'tiles11.csv')
    F = np.load(AUD / 'gap_tiles.npz')['F']
    F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)
    y10 = np.array([CLS10.index(MAP10[v]) for v in tl['label11']])
    sp = tl['split'].to_numpy()
    te = sp == 'test'
    tl_te = tl.loc[te].reset_index(drop=True)
    y_te = y10[te]

    P_old = np.load(AUD / 'head_f7' / 'probs.npy')[te]

    model = keras.models.load_model(str(FT / 'condition_resnet50_domain.keras'),
                                    compile=False,
                                    custom_objects={'CaffePreprocess': CaffePreprocess,
                                                    'L2Norm': L2Norm,
                                                    'afaskin>L2Norm': L2Norm})
    inp = keras.Input((2048,))
    head = keras.Model(inp, model.get_layer('domain_out')(
        model.get_layer('domain_dense')(inp)))
    P_new = head.predict(F[te], batch_size=512, verbose=0)

    out = {}
    for nama, P in (('terdeploy', P_old), ('head_domain', P_new)):
        for kelas in ('Acne', 'Scars'):
            rows = sweep(P, tl_te, y_te, kelas)
            print(f'\n=== {nama} / {kelas}  (wajah jerawat {rows[0]["n_acne"]}, '
                  f'bersih {rows[0]["n_clean"]})')
            print('  thr  share  tangkap  palsu')
            for r in rows:
                tanda = ' <-' if (r['tangkap'] >= 0.5 and r['palsu'] <= 0.2) else ''
                print(f"  {r['thr']:.2f}  {r['share']:.2f}   {r['tangkap']*100:5.1f}%  "
                      f"{r['palsu']*100:5.1f}%{tanda}")
            out[f'{nama}_{kelas}'] = rows

    p = OUT / 'sweep_gate_model.json'
    p.write_text(json.dumps(out, indent=2), encoding='utf8')
    print('\ntersimpan:', p)


if __name__ == '__main__':
    main()
