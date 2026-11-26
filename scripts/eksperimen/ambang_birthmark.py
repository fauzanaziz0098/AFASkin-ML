"""Birthmark: ambang yang benar, diukur pada wajah yang memang punya tanda lahir.

241 wajah geometri aplikasi ternyata tidak memuat satu pun wajah berlabel
Birthmark (80 Acne, 80 Scars, 81 tanpa lesi), sehingga uji di situ hanya bisa
mengukur positif palsu, bukan daya tangkapnya.

Skrip ini memakai himpunan uji close-up yang punya 530 petak Birthmark. Yang
diukur: tertangkap vs positif palsu untuk kepala terpasang dan kepala baru, lalu
ambang dipilih dengan indeks Youden. Dipakai petak, bukan wajah, karena hanya petak
yang punya label Birthmark.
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
BI = CLS.index('Birthmark')
CLEAR = CLS.index('Clear')
FEAT = ROOT / 'outputs/condition_v31/features'
HARD = ROOT / 'outputs/condition_v31/hardneg'
KELUAR = HARD / 'retrain_appgeom'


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


def main():
    X = np.load(FEAT / 'gap_test.npy')
    y = np.load(FEAT / 'y_test.npy')
    ambang_list = [round(x, 2) for x in np.arange(0.10, 0.70, 0.04)]

    hasil = {}
    for nama, m in (('terpasang', kepala_lama()), ('baru', kepala_baru())):
        P = m.predict(X, batch_size=512, verbose=0)
        pos = P[y == BI, BI]
        neg = P[y == CLEAR, BI]
        print(f'\n=== Birthmark - kepala {nama} '
              f'(positif {len(pos)}, negatif {len(neg)}) ===')
        print(f'{"ambang":>7}{"tertangkap":>12}{"palsu":>8}{"youden":>9}')
        baris = []
        for a in ambang_list:
            t = float((pos >= a).mean())
            f = float((neg >= a).mean())
            baris.append((a, t, f))
            print(f'{a:>7.2f}{t*100:>11.1f}%{f*100:>7.1f}%{t-f:>+9.3f}')
        terbaik = max(baris, key=lambda b: b[1] - b[2])
        hasil[nama] = {'ambang': terbaik[0], 'tertangkap': terbaik[1],
                       'palsu': terbaik[2], 'median_pos': float(np.median(pos))}
        print(f'  -> Youden terbaik {terbaik[0]:.2f}: '
              f'{terbaik[1]*100:.1f}% tertangkap, {terbaik[2]*100:.1f}% palsu')

    print(f'\nringkasan Birthmark:')
    for k, v in hasil.items():
        print(f'  {k:<12} ambang {v["ambang"]:.2f}  tertangkap {v["tertangkap"]*100:.1f}%'
              f'  palsu {v["palsu"]*100:.1f}%  median positif {v["median_pos"]:.3f}')

    (KELUAR / 'ambang_birthmark.json').write_text(json.dumps(hasil, indent=2),
                                                 encoding='utf8')
    print('\ntersimpan:', KELUAR / 'ambang_birthmark.json')


if __name__ == '__main__':
    main()
