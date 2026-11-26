"""Apakah enam kelas mati juga di model lama, atau hanya di kepala baru?

Temuan: pada 241 wajah selfie, enam kelas (Blackhead, Cysts, Milium, Papular,
Purulent, Whitehead) punya bukti median 0,0002-0,001 — praktis nol, muncul di 0%
wajah, sementara Acne 0,144 dan Scars 0,199.

Dua kemungkinan, dan obatnya berbeda:
  (a) pelatihan ulang kepala mematikannya  -> perbaiki pelatihan
  (b) model lama juga begitu dari awal      -> tidak ada yang rusak, tapi enam
      kelas itu memang tidak berfungsi di selfie sejak awal

Skrip ini mengukur keduanya pada wajah yang sama, dengan kepala terpasang
sebagai pembanding.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('D:/Document Kuliah/Kuliah/Semester5/PM (Pembelajaran Mesin) - ML/PJBL')
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'scripts/eksperimen'))

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

CLS = ['Acne', 'Birthmark', 'Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent',
       'Scars', 'Whitehead', 'Clear']
HARD = ROOT / 'outputs/condition_v31/hardneg'
KELUAR = HARD / 'retrain_appgeom'
CFG = json.loads((ROOT / 'app/flutter/afaskin/assets/ml/ml_config.json').read_text(encoding='utf8'))
SCAN = CFG['scan']
TOP_K = int(SCAN.get('gate_top_k', 4))
MIN_PATCH = int(SCAN.get('gate_min_patches', 3))
ENAM = ['Blackhead', 'Cysts', 'Milium', 'Papular', 'Purulent', 'Whitehead']


class L2(keras.layers.Layer):
    def call(self, t):
        return t / (tf.norm(t, axis=-1, keepdims=True) + 1e-6)


def kepala_lama():
    co = {'L2Norm': L2, 'afaskin>L2Norm': L2}
    try:
        from train_condition_v3 import CaffePreprocess
        co['CaffePreprocess'] = CaffePreprocess
        co['afaskin>CaffePreprocess'] = CaffePreprocess
    except Exception:
        pass
    src = keras.models.load_model(str(HARD / 'ft_repaired/repaired_best.keras'),
                                  compile=False, custom_objects=co)
    dense = [l for l in src.layers if isinstance(l, keras.layers.Dense)]
    m = keras.Sequential([
        keras.layers.Input(shape=(2048,)),
        L2(name='l2'),
        keras.layers.Dense(dense[-3].units, activation='relu', name='d1'),
        keras.layers.Dense(dense[-2].units, activation='relu', name='d2'),
        keras.layers.Dense(dense[-1].units, activation='softmax', name='d3'),
    ])
    m.get_layer('d1').set_weights(dense[-3].get_weights())
    m.get_layer('d2').set_weights(dense[-2].get_weights())
    m.get_layer('d3').set_weights(dense[-1].get_weights())
    return m


def kepala_baru(seed=22):
    m = keras.Sequential([
        keras.layers.Input(shape=(2048,)),
        L2(name='l2'),
        keras.layers.Dense(512, activation='relu', name='d1'),
        keras.layers.Dense(256, activation='relu', name='d2'),
        keras.layers.Dense(10, activation='softmax', name='d3'),
    ])
    m.load_weights(KELUAR / f'kepala_seed{seed}.weights.h5')
    return m


def ukur(m, wajah):
    hasil = {c: [] for c in CLS}
    for F in wajah:
        P = m.predict(F, batch_size=512, verbose=0)
        for i, c in enumerate(CLS):
            hasil[c].append(float(np.sort(P[:, i])[::-1][:TOP_K].mean()))
    return hasil


def main():
    z = np.load(HARD / 'valid_faces_gap.npz', allow_pickle=True)
    kunci = [k for k in z.keys() if k[0] == 'f' and k[1:].isdigit()]
    wajah = [z[k] for k in kunci if len(z[k]) >= MIN_PATCH]
    print(f'{len(wajah)} wajah selfie')

    lama = ukur(kepala_lama(), wajah)
    baru = ukur(kepala_baru(), wajah)

    print(f'\n{"kelas":<12}{"lama median":>13}{"baru median":>13}{"lama p90":>10}{"baru p90":>10}')
    for c in CLS:
        al, ab = np.array(lama[c]), np.array(baru[c])
        print(f'{c:<12}{np.median(al):>13.4f}{np.median(ab):>13.4f}'
              f'{np.percentile(al, 90):>10.4f}{np.percentile(ab, 90):>10.4f}')

    print('\nkesimpulan untuk enam kelas:')
    for c in ENAM:
        ml = float(np.median(lama[c]))
        mb = float(np.median(baru[c]))
        if ml < 0.01 and mb < 0.01:
            print(f'  {c:<12} mati di KEDUA kepala ({ml:.4f} / {mb:.4f}) '
                  f'-> bukan akibat pelatihan ulang')
        elif mb < 0.01 <= ml:
            print(f'  {c:<12} MATI karena pelatihan ulang ({ml:.4f} -> {mb:.4f})')
        else:
            print(f'  {c:<12} lama {ml:.4f} -> baru {mb:.4f}')

    (KELUAR / 'enam_kelas_dua_kepala.json').write_text(json.dumps({
        'lama': {c: {'median': float(np.median(lama[c])),
                     'p90': float(np.percentile(lama[c], 90))} for c in CLS},
        'baru': {c: {'median': float(np.median(baru[c])),
                     'p90': float(np.percentile(baru[c], 90))} for c in CLS},
    }, indent=2), encoding='utf8')
    print('\ntersimpan:', KELUAR / 'enam_kelas_dua_kepala.json')


if __name__ == '__main__':
    main()
